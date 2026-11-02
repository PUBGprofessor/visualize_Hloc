"""共视裁剪图的检索拼图和匹配连线渲染。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .data import foreground_mask, read_rgb


def _resize_tile(image: np.ndarray, height: int = 220) -> np.ndarray:
    """将一张图片等比例缩放到拼图所需高度。"""
    scale = height / image.shape[0]
    return cv2.resize(image, (max(1, round(image.shape[1] * scale)), height))


def render_retrieval_sheet(rows: list[dict], image_paths: list[tuple[Path, Path]], output: Path) -> None:
    """为一个 query 生成 Top-N 共视区域缩略拼图。

    每个候选显示 query crop 和 map crop 两列，并标出 rank、MegaLoc 相似度、
    共视 3D 点数。这个图用于检查“检索到的候选”和“实际共视区域”是否一致。
    """
    title_h, tile_h, gap = 42, 220, 8
    rows_img: list[np.ndarray] = []
    for row, (query_path, map_path) in zip(rows, image_paths):
        q, m = _resize_tile(read_rgb(query_path), tile_h), _resize_tile(read_rgb(map_path), tile_h)
        width = max(q.shape[1], m.shape[1])
        canvas = np.full((tile_h + title_h, width * 2 + gap, 3), 235, np.uint8)
        canvas[title_h:, :q.shape[1]] = q
        canvas[title_h:, width + gap:width + gap + m.shape[1]] = m
        score = row.get("cosine_similarity")
        score_text = f"  sim={float(score):.4f}" if score is not None else ""
        shared = row.get("shared_frustum_points", "?")
        label = f"rank{int(row['rank']):02d}  {row['query']} -> {row['map']}{score_text}  shared3D={shared}"
        cv2.putText(canvas, label[:180], (8, 27), cv2.FONT_HERSHEY_SIMPLEX, .52, (20, 20, 20), 1, cv2.LINE_AA)
        rows_img.append(canvas)
    if not rows_img:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet = np.full((sum(x.shape[0] for x in rows_img) + gap * (len(rows_img) - 1), max(x.shape[1] for x in rows_img), 3), 245, np.uint8)
    y = 0
    for index, tile in enumerate(rows_img):
        sheet[y:y + tile.shape[0], :tile.shape[1]] = tile
        y += tile.shape[0] + (gap if index + 1 < len(rows_img) else 0)
    cv2.imwrite(str(output), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def render_pair_matches(query_image: np.ndarray, map_image: np.ndarray,
                        query_points: np.ndarray, map_points: np.ndarray,
                        pairs: np.ndarray, output: Path, label: str,
                        ransac_threshold: float = 3.0) -> dict[str, int]:
    """在共视 PNG 上绘制所有匹配连线。

    共视掩码只用于统计“匹配点是否处于双方共视区域”，不再用于丢弃匹配。
    所有有效的 LightGlue 匹配都会显示；绿色/红色仍表示基础矩阵 RANSAC 的
    几何内点/外点。PNG 保持原始 1280×720 坐标系，关键点无需裁剪偏移；
    右图仅在拼接画布中增加左图宽度。
    """
    valid = (pairs[:, 0] >= 0) & (pairs[:, 1] >= 0)
    valid &= (pairs[:, 0] < len(query_points)) & (pairs[:, 1] < len(map_points))
    pairs = pairs[valid]
    qxy, mxy = query_points[pairs[:, 0]], map_points[pairs[:, 1]]

    # 共视掩码只做统计。即使任一端点位于黑色背景上，该条真实匹配仍绘制。
    qmask, mmask = foreground_mask(query_image), foreground_mask(map_image)
    rounded_q, rounded_m = np.rint(qxy).astype(int), np.rint(mxy).astype(int)
    in_bounds = (
        (rounded_q[:, 0] >= 0) & (rounded_q[:, 0] < qmask.shape[1]) &
        (rounded_q[:, 1] >= 0) & (rounded_q[:, 1] < qmask.shape[0]) &
        (rounded_m[:, 0] >= 0) & (rounded_m[:, 0] < mmask.shape[1]) &
        (rounded_m[:, 1] >= 0) & (rounded_m[:, 1] < mmask.shape[0])
    )
    in_covis = np.zeros(len(pairs), dtype=bool)
    in_covis[in_bounds] = qmask[rounded_q[in_bounds, 1], rounded_q[in_bounds, 0]] & mmask[rounded_m[in_bounds, 1], rounded_m[in_bounds, 0]]

    inliers = np.zeros(len(qxy), dtype=bool)
    if len(qxy) >= 8:
        _fundamental, mask = cv2.findFundamentalMat(qxy, mxy, cv2.FM_RANSAC, ransac_threshold, 0.999)
        if mask is not None and len(mask) == len(qxy):
            inliers = mask.ravel().astype(bool)

    canvas = np.zeros((max(query_image.shape[0], map_image.shape[0]), query_image.shape[1] + map_image.shape[1], 3), np.uint8)
    canvas[:query_image.shape[0], :query_image.shape[1]] = query_image
    canvas[:map_image.shape[0], query_image.shape[1]:] = map_image
    for index, (qpoint, mpoint) in enumerate(zip(qxy, mxy)):
        color = (45, 215, 75) if inliers[index] else (235, 70, 55)
        start = tuple(np.rint(qpoint).astype(int))
        end = tuple(np.rint(mpoint + [query_image.shape[1], 0]).astype(int))
        cv2.line(canvas, start, end, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, start, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, end, 3, color, -1, cv2.LINE_AA)
    text = f"{label} | matches={len(qxy)} | in_covis={int(in_covis.sum())} | ransac_inliers={int(inliers.sum())}"
    cv2.rectangle(canvas, (0, 0), (min(canvas.shape[1], 1500), 34), (20, 20, 20), -1)
    cv2.putText(canvas, text[:220], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 1, cv2.LINE_AA)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return {
        "raw_matches": int(len(pairs)),
        "displayed_matches": int(len(qxy)),
        "in_covis_matches": int(in_covis.sum()),
        "ransac_inliers": int(inliers.sum()),
    }
