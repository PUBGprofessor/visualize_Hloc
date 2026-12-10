# HLoc Visualization

用于查看 HLoc 的全局图像检索排序和局部特征匹配结果。脚本读取已有的 pairs 文本、全局/局部特征 HDF5 和 matches HDF5，不重新运行特征提取或匹配。提供 pairs 时不要求全局描述子文件。

## 目录结构

```text
visualize_Hloc/
├── visualize_hloc.py        # CLI 启动入口
├── hloc_visualizer/
│   ├── cli.py               # 参数解析、输入发现和任务编排
│   ├── io_utils.py          # HDF5 与图像读取、路径发现
│   ├── retrieval.py         # pairs/全局描述子排序和检索拼图
│   └── matches.py           # 读取局部匹配索引并绘制连线
└── README.md
```

## 环境与运行

依赖使用 Conda `dl` 环境中已有的 `numpy`、`h5py` 和 `opencv-python`，不需要安装新包。默认数据路径为 `D:\Datasets\Indoor_query_38_38` 和 `D:\Datasets\Indoor_map_51`。

```powershell
conda run -n dl python visualize_hloc.py --retrieval netvlad --top-k 10 --output output/visualizations
```

选择 MegaLoc：

```powershell
conda run -n dl python visualize_hloc.py --retrieval megaloc --top-k 10 --output output/visualizations_megaloc
```

指定 LightGlue 匹配结果：

```powershell
conda run -n dl python visualize_hloc.py --retrieval megaloc --matcher lightglue --max-queries 5 --max-local-pairs 20
```

### InLoc 示例

InLoc 的 query 和 cutout 图片都位于 `D:\Datasets\InLoc`，局部特征与匹配结果集中在 HLoc 仓库的 `outputs\inloc`。InLoc 已有 NetVLAD 检索 pairs，但没有全局描述子 HDF5，因此直接使用 pairs 并显式指定结果文件：

```powershell
conda run -n dl python visualize_hloc.py `
  --query D:\Datasets\InLoc --map D:\Datasets\InLoc `
  --query-output D:\project\Hierarchical-Localization\outputs\inloc `
  --map-output D:\project\Hierarchical-Localization\outputs\inloc `
  --pairs D:\project\Hierarchical-Localization\pairs\inloc\pairs-query-netvlad20-local.txt `
  --query-features D:\project\Hierarchical-Localization\outputs\inloc\feats-superpoint-n2048-rmax1024.h5 `
  --map-features D:\project\Hierarchical-Localization\outputs\inloc\feats-superpoint-n2048-rmax1024.h5 `
  --matches D:\project\Hierarchical-Localization\outputs\inloc\feats-superpoint-n2048-rmax1024_matches-superpoint-lightglue_pairs-query-netvlad20-local.h5 `
  --retrieval netvlad --matcher lightglue --top-k 10 `
  --max-queries 1 --max-local-pairs 2 `
  --output output\inloc_visualizations
```

先用 `--max-queries 1 --max-local-pairs 2` 检查路径和文件；确认后移除两个限制即可处理全部 query。

## 常用参数

| 参数 | 说明 |
| --- | --- |
| `--query`, `--map` | Query 与 map 图片根目录；可以相同或分开。图片键按根目录相对路径解析，也会尝试 `images/` 子目录 |
| `--query-output`, `--map-output` | query/map 特征和 matches 文件目录；默认分别为 `<query>/hloc_outputs` 与 `<map>/hloc_outputs`，也可指向同一目录 |
| `--retrieval` | 检索器名称或文件名标签；也用于无 pairs 时寻找 `global-feats-<标签>*.h5` |
| `--matcher` | matches 文件名中的匹配器标签，例如 `lightglue`；默认 `auto` |
| `--top-k` | 每张 query 展示的 map 候选数量 |
| `--output` | 可视化图片输出目录 |
| `--max-queries` | 限制处理的 query 数量；`0` 表示全部 |
| `--max-local-pairs` | 限制局部匹配图数量；`0` 表示不限制 |
| `--pairs` | 手动指定 retrieval pairs 文本文件 |
| `--query-global`, `--map-global` | 手动指定全局描述子 HDF5；只在没有 pairs 时需要 |
| `--matches` | 手动指定局部匹配 HDF5 |
| `--query-features`, `--map-features` | 手动指定两侧局部特征 HDF5；可以传同一个文件 |

输出中 `retrieval/` 保存 query 与 Top-k map 图像的排名拼图；`matches/` 保存 query-map 匹配连线图。连线直接来自 matches HDF5 的 `matches0`，绿色表示 HLoc 匹配器输出的对应点，不代表 RANSAC 几何内点或定位阶段的 PnP 内点。局部特征 HDF5 中关键点的行号用于还原坐标；无效或越界索引会被忽略。若 matches 文件没有对应图片对，该对只出现在检索拼图中，不会生成局部匹配图。

有 pairs 文件时，候选按文件顺序展示；pairs 不保存相似度分数，也不要求全局描述子。没有 pairs 时，脚本才从 query/map 全局描述子计算余弦相似度。自动发现遇到多个 pairs 或 matches 候选时会报错提示显式传入 `--pairs` 或 `--matches`，以免误选不同运行的结果。
