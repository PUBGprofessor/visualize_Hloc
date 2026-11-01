"""读取 Indoor_127_covis 实验产物的工具。

这次实验的关键点是：匹配器输出的索引仍然对应原始 query/map 特征，
而展示图片是保持原始分辨率、将非共视区域涂黑后的 PNG。因此只要在
绘图前用裁剪 PNG 的非黑掩码过滤匹配点，就可以把原始坐标直接画到裁剪图上，
无需猜测裁剪偏移量。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np


def read_json(path: Path) -> Any:
    """读取 UTF-8 JSON 文件。"""
    import json

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def group_retrieval(summary_path: Path) -> dict[str, list[dict[str, Any]]]:
    """按 query 分组 retrieval_summary.json，并按 rank 排序。"""
    rows = read_json(summary_path)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["query"], []).append(row)
    for rows_for_query in grouped.values():
        rows_for_query.sort(key=lambda row: int(row.get("rank", 10**9)))
    return grouped


def pair_dir(covis_root: Path, query: str, map_name: str, rank: int) -> Path:
    """定位一个共视 pair 目录，例如 rank01_frame00053。"""
    qstem = Path(query).stem
    mstem = Path(map_name).stem
    return covis_root / qstem / f"rank{rank:02d}_{mstem}"


def crop_paths(covis_root: Path, row: dict[str, Any]) -> tuple[Path, Path]:
    """返回 pair 目录中的 query/map 共视 PNG。"""
    folder = pair_dir(covis_root, row["query"], row["map"], int(row["rank"]))
    qstem, mstem = Path(row["query"]).stem, Path(row["map"]).stem
    return folder / f"query_{qstem}.png", folder / f"map_{mstem}.png"


def read_rgb(path: Path) -> np.ndarray:
    """读取 RGB 图片；PNG 的黑色背景会原样保留。"""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def foreground_mask(image: np.ndarray, threshold: int = 8) -> np.ndarray:
    """把共视 PNG 的非黑区域转换成布尔掩码。"""
    return np.any(image > threshold, axis=2)


def load_keypoints(path: Path, image_name: str) -> np.ndarray:
    """从 HLoc 局部特征 HDF5 读取 ``N×2`` 关键点坐标。"""
    with h5py.File(path, "r") as handle:
        return np.asarray(handle[image_name]["keypoints"], dtype=np.float32)


def read_pair_matches(path: Path, query: str, map_name: str) -> np.ndarray | None:
    """读取 HLoc 嵌套组中的 matches0，返回 ``[query_idx, map_idx]``。

    ``matches0[i]`` 是 query 第 i 个关键点对应的 map 关键点索引；-1 表示
    未匹配。这里不使用 matching_scores0 重新筛选，因为 LightGlue 输出的
    matches0 已经是该次实验实际采用的匹配结果。
    """
    with h5py.File(path, "r") as handle:
        reverse = False
        if query in handle and map_name in handle[query]:
            group = handle[query][map_name]
        elif map_name in handle and query in handle[map_name]:
            group = handle[map_name][query]
            reverse = True
        else:
            return None
        matches0 = np.asarray(group["matches0"], dtype=np.int64)
    query_indices = np.flatnonzero(matches0 >= 0)
    pairs = np.column_stack((query_indices, matches0[query_indices]))
    return pairs[:, ::-1] if reverse else pairs


def load_shared_points(path: Path) -> dict[str, np.ndarray]:
    """读取共视 3D 点投影 NPZ，便于在结果图中记录共视点数量。"""
    with np.load(path) as archive:
        return {name: np.asarray(archive[name]) for name in archive.files}
