# 实验记录：GeoTransformer 前端补跑（3DMatch/3DLoMatch 与 KITTI）

- 日期：2026-12-14
- 负责人：备用会话（Claude），用户要求补跑
- 关联方案：`plan.md`（sha256 f2e189ae…）、`plan_kitti.md`（sha256 8b4472a2…）。两份方案都在运行前写定。

## 目的

论文里 E06 只在 FPFH、FCGF、Predator 匹配上评过。审稿人可能会问：换成更强的学习型匹配器后，E06 的全扫描几何打分还有没有用？这次把 GeoTransformer（CVPR 2022）的匹配作为前端，E06 原样运行（候选数、权重、阈值、判据都不改），与 GeoTransformer 自带的 LGR 位姿和论文中的其他选择器比较。结果只作描述，不作判定。

## 设置

- 代码：GeoTransformer 提交 e7a135af4c318ff3b8d7f6c963df094d7e4ea540（MIT），源码未改。CPU 扩展用 `scripts/build_ext.py` 本地编译。
- 权重：官方发布的 3dmatch（39.4 MB，SHA-256 5c5ffe35…595c）和 kitti（102.1 MB，SHA-256 39cd6a01…3237）。
- 3DMatch 数据：只用开发期已用过的 4 个标准测试场景（7-scenes-redkitchen、sun3d-home_md、sun3d-hotel_umd-maryland_hotel3、sun3d-mit_lab_hj），共 3DLoMatch 876 对、3DMatch 845 对。锁定的 4 个场景和 V4 没有碰；dev/V1/V2 在 3DMatch 训练分区里，GeoTransformer 见过，也不用。
- KITTI 数据：KITTI-LC 判定集中序列 08 的 423 对（0–10 m 118 对，10–20 m 148 对，20–30 m 157 对）。GeoTransformer 和 HyperGCT 的 KITTI 权重都用 00–05 训练，序列 08 是两者的测试序列。另跑标准 KITTI-10m 554 对（序列 08–10），只用来核对 GeoTransformer 能否复现自己公布的结果。
- 匹配：GeoTransformer 输出的对应点，每对最多取 5000 个（种子 1000+配对编号）。3DMatch 按官方 ref=frag_id0 方向运行，再换算到存档的 first→second 方向。neighbor limits 在本地校准：3DMatch [38,35,36,39]，KITTI [70,68,76,79,79]。
- 判据：室内 15° / 0.30 m；KITTI 5°，平移按距离段 0.6/1.2/1.8 m，另报严格 0.6 m。文献口径另算：3DMatch/3DLoMatch 用 RMSE<0.2 m，KITTI-10m 用 RRE<5° 且 RTE<2 m。
- 统计：3DMatch 按片段自助 5000 次，种子 2026；KITTI 按关联扫描组自助，10–30 m 共 305 对、14 组。括号内为 95% 区间。
- 环境：WSL Ubuntu 24.04，Python 3.12.3，torch 2.11.0+cu128，RTX 5060 Laptop 8 GB。
- 耗时：3DMatch 匹配 665 s，E06 3611 s；KITTI 匹配 1695 s，E06 1338 s。

## 结果

### 3DLoMatch（4 个已用场景，876 对）

| 方法 | 召回率 % | E06 领先 pp [95% 区间] | E06 胜:负 |
|---|---|---|---|
| E06 | 86.53 | — | — |
| GeoTransformer 自带 LGR | 81.28 | +5.25 [3.41, 7.25] | 51:5 |
| HyperGCT 精化 | 84.70 | +1.83 [0.75, 2.92] | 21:5 |
| 同池硬阈值 | 84.47 | +2.05 [0.91, 3.40] | |
| 仅支持度 | 83.33 | +3.20 | |
| RegScorer | 76.83 | +9.70 | |
| 池内上限（72 候选） | 88.81 | | |

文献口径（RMSE<0.2 m，858 对非相邻配对）：GeoTransformer 80.77，E06 85.78。

### 3DMatch（845 对）

E06 98.11，GeoTransformer 97.04，HyperGCT 精化 97.75。E06 比 GeoTransformer 高 +1.07 [0.25, 2.03]（10:1），比 HyperGCT 精化高 +0.36 [−0.12, 0.92]，区间跨零。文献口径：GeoTransformer 94.11，E06 96.02。

GeoTransformer 在这 4 个场景上的文献口径成绩高于它公布的 8 场景平均（3DLoMatch 74.0，3DMatch 91.5），说明本地运行没有削弱它。

### 同一批配对上换前端（E06 召回率 %）

| 前端 | 3DLoMatch | 3DMatch |
|---|---|---|
| FPFH | 64.84 | 92.78 |
| FCGF | 77.28 | 96.09 |
| Predator | 82.65 | 74.08（SUN3D 存档错位，不可用） |
| GeoTransformer | 86.53 | 98.11 |

### KITTI 序列 08（常规判据，召回率 %）

| 方法 | 0–10 m | 10–20 m | 20–30 m | 10–30 m |
|---|---|---|---|---|
| E06 | 100.0 | 97.30 | 78.98 | 87.87 |
| GeoTransformer 自带 | 88.14 | 52.03 | 30.57 | 40.98 |
| HyperGCT 精化 | 96.61 | 65.54 | 28.03 | 46.23 |
| SC2-PCR 精化 | 98.31 | 70.95 | 40.13 | 55.08 |
| 同池硬阈值 | 100.0 | 96.62 | 78.34 | 87.21 |
| 仅支持度 | 98.31 | 75.68 | 45.22 | 60.00 |
| 去掉自由空间项 | 100.0 | 88.51 | 57.96 | 72.79 |
| 池内上限 | 100.0 | 97.30 | 78.98 | 87.87 |

10–30 m 上 E06 领先：对 GeoTransformer +46.89 [30.82, 57.49]（143:0）；对 HyperGCT 精化 +41.64 [25.48, 53.19]；对 SC2-PCR 精化 +32.79 [20.88, 43.45]；对仅支持度 +27.87 [18.28, 37.97]；对去掉自由空间 +15.08 [8.69, 20.23]（46:0）；对硬阈值 +0.66 [0.00, 1.75]（2:0）。

严格判据（0.6 m）下，10–30 m 上 GeoTransformer 32.13，E06 领先 +55.74 [36.91, 73.91]。

同一批 423 对上，原 FPFH 前端的 E06 在 10–30 m 为 43.28（池内上限 46.23）；换成 GeoTransformer 前端后为 87.87。

KITTI-10m 按 GeoTransformer 自己的判据：GeoTransformer 100%（公布值 99.8%），复现成功。

## 结论

- 前端换成 GeoTransformer 后，E06 仍高于 GeoTransformer 自带的位姿和各学习型、非学习型选择器。3DLoMatch 领先 5.25 pp，KITTI 序列 08 的 10–30 m 领先 46.89 pp 且没有一对输。3DMatch 高重叠时差距小，对 HyperGCT 精化的区间跨零。
- 前端越强，E06 越高（FPFH→GeoTransformer：3DLoMatch 64.84→86.53）。E06 吃前端提升，不与之冲突。
- KITTI 上 E06 等于 72 候选池上限，剩下的失败来自候选生成，与论文现有结论一致。去掉自由空间项掉 15 pp，自由空间仍是主要来源；支持度项在这里不起作用（去掉后结果不变）。
- 同池硬阈值在 KITTI 上与 E06 几乎一样（+0.66，区间下界为 0），在 3DLoMatch 上低 2.05 pp。与论文"硬阈值在部分设置下接近"的说法一致，不算新问题。

## 偏差与局限

- 4 个 3DMatch 场景在 E06 开发期用过，不是独立测试。KITTI 序列 08 的配对第二次被描述性使用（第一次是 KITTI 判定）。两者都只作描述，不能当确证。
- 3DMatch 只覆盖 8 个标准场景中的 4 个；另 4 个是锁定场景，按规则不用。（后来按 `plan_locked.md` 补跑，见文末）
- 每个配对只跑一次，没有多种子重复。
- （“偏保守”的说法有误，见文末更正 1）附带发现：HyperGCT 的 KITTI 权重用序列 00–05 训练，而论文 KITTI 判定集 2706 对里约 1650 对来自序列 0/2/5。这对 HyperGCT 有利，所以论文里 E06 对 HyperGCT 的 24.0 pp 领先偏保守，应在 KITTI 表注说明。
- 一次运行作废：最初按存档顺序（大号片段在前）跑了 95 对，与 GeoTransformer 官方方向相反，已停掉，产物移入 `results/_discarded_archive_order/` 保留，未用于任何数字。

## 文件

- 结果：`results/report.json`（3DMatch/3DLoMatch），`results/report_kitti.json`（KITTI）
- 逐对输出：`results/geotr_used/`、`results/used_geotr/`、`results/geotr_kitti/`、`results/kitti_e06/`
- 脚本：`scripts/`（入口 `run_all.sh`、`run_kitti_e06.sh`，汇总 `gt_report.py`、`gt_kitti_report.py`，FPFH 对照 `kitti_fpfh_context.py`）

## 下一步

是否写进论文由用户决定。可选做法：在 5 节或补充材料加一张"GeoTransformer 前端"表，注明描述性质；KITTI 表注补 HyperGCT 训练序列重叠；更新局限节里只用 FPFH 类前端的说法。正文已 7379 词，接近 7500 上限，加正文要删别处。


# 追加：锁定场景补跑与两处更正（2026-12-14 夜至 12-15 凌晨，主控会话）

## 补跑内容

- 方案 `plan_locked.md`（sha256 2f98d8e2a55e732b…），在任何锁定场景输出产生之前写定，正文和摘要的句子按三种结果预先写好，由 `gt_locked_report.py` 按区间自动选填。
- 4 个锁定的 3DLoMatch 场景，905 对。这些配对此前已用 FPFH、FCGF、Predator 读过一次，这次是第二次，属事后描述，不是确证。778 对 3DMatch 没有跑。
- 新增对照：GeoTransformer 自带位姿再做其他基线同样的五步密集精化，开发场景和 KITTI 也补了这一行。重建表面的核对：44 对上精化已存基线位姿，逐项差中位数 0，成败判定无变化；KITTI 上重算参考位姿证据，差为 0。
- 首次启动在加载代码处报错退出，当时没有打开锁定场景文件、输出为 0。改了 `gt_locked_match.py` 一行后继续；改前、改后的哈希是 `plan_locked_first.sha256` 和 `plan_locked.sha256`。
- 耗时：匹配 424 s，E06 与对照 1202 s。

## 结果（锁定 3DLoMatch，905 对，205 个片段组，95% 片段自助区间，5000 次，种子 2026）

| 方法 | 召回率 % | E06 减该行 pp | 胜:负 |
|---|---|---|---|
| E06 | 80.88 | | |
| GeoTransformer 自带，原始 | 73.70 | +7.18 [4.67, 9.82] | 77:12 |
| GeoTransformer 自带，精化 | 73.92 | +6.96 [4.75, 9.27] | 68:5 |
| HyperGCT 精化（十个对应点基线中最强） | 76.46 | +4.42 [2.39, 6.59] | 51:11 |
| 同池硬阈值 | 79.01 | +1.88 [0.95, 2.96] | 19:2 |
| 仅支持度 | 74.92 | +5.97 [3.89, 8.12] | 57:3 |
| 池内上限 | 85.97 | | |

- 4 个场景里 E06 都高于 GeoTransformer 精化位姿（+8.65、+4.59、+5.70、+7.92）。173 个失败中 127 个的候选池里没有正确位姿。
- 八场景合计 83.66%（1,781 对，其中 4 个场景开发期用过）。
- `recheck_locked.py` 只用 numpy 从存盘位姿重算，905 对判定全部一致。
- 区间只反映这 4 个场景内部的片段差异，不能推到场景之间。

## 更正

1. 前文说“E06 对 HyperGCT 的 24.0 pp 领先偏保守”，不成立。`front_end_trend.py` 按 HyperGCT 的官方划分拆开 10–30 m 的 1,968 对：训练序列 00–05 有 1,160 对，领先 29.1 pp；验证序列 06 有 503 对，领先 16.7 pp（只有 2 个扫描组，不给区间）；从未见过的序列 08 有 305 对，领先 16.7 pp [6.3, 23.8]。领先在训练序列上反而更大，不能说 24.0 偏保守。
2. 前文与 GeoTransformer 自带位姿的比较用的是未精化版本。补上精化后，开发场景 3DLoMatch 的领先由 +5.25 降到 +3.31 [1.96, 4.86]；3DMatch 不变；KITTI 10–30 m 由 +46.89 变为 +45.57 [30.54, 55.49]。
