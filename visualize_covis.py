"""可视化 Indoor_127_covis 的共视区域匹配结果。

示例：
    python visualize_covis.py --max-queries 5 --top-k 10

程序不重新运行 MegaLoc、SuperPoint 或 LightGlue。它读取：

* ``retrieval_summary.json``：每个 query 的 Top-N 和相似度；
* ``frameXXXXX/rankXX_frameYYYYY/*.png``：共视区域裁剪图；
* ``alll_pipeline/matches-covis-megaloc10.h5``：LightGlue 匹配索引；
* ``alll_pipeline/feats-...-combined.h5`` 与 map 特征 HDF5：原始关键点坐标。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from covis_visualizer.data import (
    crop_paths,
    group_retrieval,
    load_keypoints,
    pair_dir,
    read_pair_matches,
    read_rgb,
)
from covis_visualizer.render import render_pair_matches, render_retrieval_sheet


def parse_args() -> argparse.Namespace:
    """解析共视实验的输入和输出路径。"""
    parser = argparse.ArgumentParser(description="Visualize HLoc covisibility-cropped matches.")
    parser.add_argument("--covis-root", type=Path, default=Path(r"D:\project\Hierarchical-Localization\output\Indoor_127_covis"))
    parser.add_argument("--query", type=Path, default=Path(r"D:\Datasets\Indoor_query_38_38"))
    parser.add_argument("--map", type=Path, default=Path(r"D:\Datasets\Indoor_map_51"))
    parser.add_argument("--output", type=Path, default=Path("output/Indoor_127_covis_visualizations"))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-queries", type=int, default=0, help="0 表示处理全部 query")
    parser.add_argument("--max-local-pairs", type=int, default=0, help="0 表示不限制匹配图数量")
    parser.add_argument("--ransac-threshold", type=float, default=3.0)
    return parser.parse_args()


def main() -> None:
    """按 retrieval 排名生成共视拼图和匹配连线图。"""
    args = parse_args()
    root = args.covis_root
    pipeline = root / "alll_pipeline"
    summary = root / "retrieval_summary.json"
    matches_file = pipeline / "matches-covis-megaloc10.h5"
    query_features = pipeline / "feats-superpoint-n2048-rmax1024-combined.h5"
    map_features = args.map / "hloc_outputs" / "feats-superpoint-n2048-rmax1024.h5"
    for path in (summary, matches_file, query_features, map_features):
        if not path.is_file():
            raise FileNotFoundError(f"缺少输入文件: {path}")

    grouped = group_retrieval(summary)
    selected = list(grouped.items())
    if args.max_queries > 0:
        selected = selected[:args.max_queries]
    stats: list[dict] = []
    local_count = 0

    for query, rows in selected:
        rows = rows[:args.top_k]
        paths = []
        valid_rows = []
        for row in rows:
            qpath, mpath = crop_paths(root, row)
            if qpath.is_file() and mpath.is_file():
                valid_rows.append(row)
                paths.append((qpath, mpath))
        if not valid_rows:
            continue
        qstem = Path(query).stem
        render_retrieval_sheet(valid_rows, paths, args.output / "retrieval" / f"{qstem}_top{len(valid_rows)}.jpg")

        for row, (qcrop, mcrop) in zip(valid_rows, paths):
            if args.max_local_pairs > 0 and local_count >= args.max_local_pairs:
                break
            map_name, rank = row["map"], int(row["rank"])
            pairs = read_pair_matches(matches_file, query, map_name)
            if pairs is None:
                stats.append({"query": query, "map": map_name, "rank": rank, "status": "no_match_group"})
                continue
            qpoints = load_keypoints(query_features, query)
            mpoints = load_keypoints(map_features, map_name)
            safe_map = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(map_name).stem)
            output = args.output / "matches" / f"{qstem}__rank{rank:02d}_{safe_map}.jpg"
            result = render_pair_matches(read_rgb(qcrop), read_rgb(mcrop), qpoints, mpoints, pairs, output,
                                         f"{query} <-> {map_name} rank={rank}", args.ransac_threshold)
            stats.append({"query": query, "map": map_name, "rank": rank, **result})
            local_count += 1

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps({"queries": len(selected), "match_images": local_count, "pairs": stats}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(selected)} retrieval sheets and {local_count} crop-match images to {args.output}")


if __name__ == "__main__":
    main()
