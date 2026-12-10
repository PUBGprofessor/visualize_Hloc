"""全局描述子检索排序，以及检索结果拼图的生成。"""

from pathlib import Path

import cv2
import numpy as np

from .io_utils import h5_image_names, load_descriptors, read_rgb, resolve_image


def read_pairs(
    path: Path,
    query_names: list[str] | None = None,
    map_names: set[str] | None = None,
) -> dict[str, list[str]]:
    """读取 HLoc 的 ``query reference`` 配对文本。

    HLoc 通常每行写一个 query-reference 图片对；也接受一行中跟随多个
    reference 的格式。没有全局描述子时，query 名称和候选顺序直接从文件
    建立。若提供名称集合，则只保留这些集合中存在的图片。
    """
    allowed_queries = set(query_names) if query_names is not None else None
    pairs = {name: [] for name in query_names or []}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) < 2:
                continue
            query = fields[0]
            if allowed_queries is not None and query not in allowed_queries:
                continue
            candidates = pairs.setdefault(query, [])
            for name in fields[1:]:
                if map_names is not None and name not in map_names:
                    continue
                # 有些导出脚本会重复写入候选；保留首次出现顺序并去重。
                if name not in candidates:
                    candidates.append(name)
    return pairs


def rank_from_descriptors(query_file: Path, map_file: Path, top_k: int) -> dict[str, list[tuple[str, float]]]:
    """没有 pairs.txt 时，直接用全局描述子计算余弦相似度并排序。"""
    query_names, map_names = h5_image_names(query_file), h5_image_names(map_file)
    if not query_names or not map_names:
        raise ValueError("Global descriptor HDF5 file contains no image keys")
    query_desc = load_descriptors(query_file, query_names)
    map_desc = load_descriptors(map_file, map_names)
    # [Q,D] @ [D,M] -> [Q,M]，每个元素是一个 query-map 余弦相似度。
    scores = query_desc @ map_desc.T
    rankings = {}
    for row, query in enumerate(query_names):
        indices = np.argsort(-scores[row])[:top_k]
        rankings[query] = [(map_names[index], float(scores[row, index])) for index in indices]
    return rankings


def render_contact_sheet(query_path: Path, ranked: list[tuple[str, float | None]], map_root: Path, output: Path, query_name: str) -> None:
    """保存 query 与 Top-k map 图片的竖向拼图，并标注排名/分数。"""
    # 第一行是 query，后面按 pairs 文件顺序或相似度排序放置 map 候选。
    images = [read_rgb(query_path)] + [read_rgb(resolve_image(map_root, name)) for name, _ in ranked]
    tiles = []
    title_height, target_height = 34, 240
    for index, image in enumerate(images):
        scale = target_height / image.shape[0]
        resized = cv2.resize(image, (max(1, int(image.shape[1] * scale)), target_height))
        if index == 0:
            label = f"QUERY: {query_name}"
        else:
            map_name, score = ranked[index - 1]
            score_label = f"  score={score:.4f}" if score is not None else ""
            label = f"TOP-{index}: {map_name}{score_label}"
        tile = np.full((target_height + title_height, resized.shape[1], 3), 250, dtype=np.uint8)
        tile[title_height:] = resized
        cv2.putText(tile, label[: max(10, resized.shape[1] // 9)], (7, 23), cv2.FONT_HERSHEY_SIMPLEX, .48, (25, 25, 25), 1, cv2.LINE_AA)
        tiles.append(tile)
    width = max(tile.shape[1] for tile in tiles)
    sheet = np.full((len(tiles) * tiles[0].shape[0], width, 3), 235, dtype=np.uint8)
    for row, tile in enumerate(tiles):
        sheet[row * tile.shape[0]:row * tile.shape[0] + tile.shape[0], :tile.shape[1]] = tile
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
