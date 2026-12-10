"""命令行入口：组织全局检索拼图和局部匹配图的生成流程。"""

import argparse
import re
from pathlib import Path

from .io_utils import discover, discover_local_features, resolve_image
from .matches import render_matches
from .retrieval import read_pairs, rank_from_descriptors, render_contact_sheet


def parse_args() -> argparse.Namespace:
    """定义并校验命令行参数。"""
    parser = argparse.ArgumentParser(description="Visualize HLoc global retrieval and local feature matches.")
    parser.add_argument("--query", type=Path, default=Path(r"D:\Datasets\Aachen-Day-Night\colmap_out_1_5\query"), help="Query dataset root")
    parser.add_argument("--map", type=Path, default=Path(r"D:\Datasets\Aachen-Day-Night\colmap_out_1_5\database"), help="Map dataset root")
    parser.add_argument("--retrieval", default="megaloc", help="Global retrieval method or filename tag")
    parser.add_argument("--matcher", default="auto", help="Matcher tag in matches HDF5 filename, or 'auto'")
    parser.add_argument("--top-k", type=int, default=10, help="Number of map images to visualize per query")
    parser.add_argument("--output", type=Path, default=Path("output/Aachen_colmap_out_1_5_visualizations"), help="Output directory")
    parser.add_argument("--query-output", type=Path, help="HLoc outputs directory for query-side files; defaults to <query>/hloc_outputs")
    parser.add_argument("--map-output", type=Path, help="HLoc outputs directory for map-side files; defaults to <map>/hloc_outputs")
    parser.add_argument("--pairs", type=Path, help="Override retrieval pairs text file")
    parser.add_argument("--query-global", type=Path, help="Override query global descriptor HDF5")
    parser.add_argument("--map-global", type=Path, help="Override map global descriptor HDF5")
    parser.add_argument("--matches", type=Path, help="Override local matches HDF5")
    parser.add_argument("--query-features", type=Path, help="Override query local features HDF5")
    parser.add_argument("--map-features", type=Path, help="Override map local features HDF5")
    parser.add_argument("--max-queries", type=int, default=0, help="Limit query count; zero means all")
    parser.add_argument("--max-local-pairs", type=int, default=0, help="Limit match images; zero means all available pairs")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    return args


def selected_rankings(args: argparse.Namespace, query_out: Path, map_out: Path):
    """确定每张 query 的候选 map 排名。

    优先使用 HLoc 已生成的 pairs 文件，因为它代表实际定位流程采用的候选
    顺序；pairs 文件不存在时，才从全局描述子重新计算余弦相似度。注意：
    pairs 文件本身不保存分数，所以前一种路径的分数显示为 ``None``。
    """
    pairs_file = args.pairs
    if pairs_file is None:
        # 先按检索方法标签定位 pairs；只有一个 pairs 文件时允许其文件名
        # 使用其他约定。多个候选时不猜测，避免展示了错误的一次检索结果。
        candidates = sorted(query_out.glob(f"pairs*{args.retrieval}*.txt"))
        if not candidates:
            candidates = sorted(query_out.glob("pairs*.txt"))
        if len(candidates) == 1:
            pairs_file = candidates[0]
        elif len(candidates) > 1:
            raise ValueError(
                f"Multiple pairs files found in {query_out}; specify the intended one with --pairs: "
                + ", ".join(str(path) for path in candidates)
            )
    if pairs_file:
        # 有 pairs 时完全以文件为准，不加载或遍历全局描述子 HDF5。
        pairs = read_pairs(pairs_file)
        rankings = {query: [(name, None) for name in names[:args.top_k]] for query, names in pairs.items()}
        if any(rankings.values()):
            return rankings
        raise ValueError(f"No query-reference pairs found in {pairs_file}")

    # 仅当没有 pairs 文件时，才从全局描述子重新计算候选排序。
    query_global = args.query_global or discover(
        query_out, f"global-feats-{args.retrieval}*.h5", f"{args.retrieval} query descriptors"
    )
    map_global = args.map_global or discover(
        map_out, f"global-feats-{args.retrieval}*.h5", f"{args.retrieval} map descriptors"
    )
    return rank_from_descriptors(query_global, map_global, args.top_k)


def discover_matches(folder: Path, matcher: str, retrieval: str) -> Path:
    """在不同命名约定中发现 matches HDF5，并处理多文件歧义。"""
    candidates = sorted(folder.glob("*matches*.h5"))
    if matcher != "auto":
        candidates = [path for path in candidates if matcher.lower() in path.stem.lower()]
    if not candidates:
        detail = f" matching '{matcher}'" if matcher != "auto" else ""
        raise FileNotFoundError(f"No local matches HDF5{detail} found in {folder}")

    # 若有多个匹配器输出，优先选文件名中带检索标签的结果。
    tagged = [path for path in candidates if retrieval.lower() in path.stem.lower()]
    if len(tagged) == 1:
        return tagged[0]
    if len(candidates) == 1:
        return candidates[0]
    choices = tagged or candidates
    raise ValueError(
        f"Multiple local matches HDF5 files found in {folder}; specify one with --matches: "
        + ", ".join(str(path) for path in choices)
    )


def main() -> None:
    """执行一次完整可视化任务。"""
    args = parse_args()
    # 默认兼容常见的每数据集 hloc_outputs 布局，也允许 query/map 共用一个
    # outputs 目录或分别使用其他目录结构。
    query_out = args.query_output or args.query / "hloc_outputs"
    map_out = args.map_output or args.map / "hloc_outputs"
    rankings = selected_rankings(args, query_out, map_out)
    query_features = discover_local_features(query_out, args.query_features, "query local features")
    map_features = discover_local_features(map_out, args.map_features, "map local features")
    if args.matches:
        matches_file = args.matches
    else:
        matches_file = discover_matches(query_out, args.matcher, args.retrieval)

    selected = list(rankings.items())
    if args.max_queries > 0:
        selected = selected[:args.max_queries]
    local_count = 0
    for query_name, ranked in selected:
        ranked = ranked[:args.top_k]
        if not ranked:
            continue
        safe_query = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(query_name).stem)
        # 先保存全局检索拼图；即使某个候选没有局部匹配，也仍应保留该拼图。
        render_contact_sheet(resolve_image(args.query, query_name), ranked, args.map,
                            args.output / "retrieval" / f"{safe_query}.jpg", query_name)
        for map_name, _score in ranked:
            if args.max_local_pairs > 0 and local_count >= args.max_local_pairs:
                break
            safe_map = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(map_name).stem)
            output = args.output / "matches" / f"{safe_query}__{safe_map}.jpg"
            # matches 文件中没有该图片对时，render_matches 返回 False，
            # 这通常表示该候选只有检索结果、没有执行局部匹配。
            if render_matches(args.query, args.map, query_name, map_name, matches_file,
                              query_features, map_features, output):
                local_count += 1
    print(f"Saved retrieval images for {len(selected)} queries and {local_count} match images to {args.output}")


if __name__ == "__main__":
    main()
