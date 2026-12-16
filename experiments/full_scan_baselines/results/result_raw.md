# KITTI：原始点云版 SVC

由 `scripts/report_raw.py` 生成，规则见 `addendum_kitti_raw.md`。差值为 E06 减对照，单位百分点；95% 整组自助区间，1,968 对，68 个扫描组。

真值位姿通过率（原始点云，全部 1,968 对）：72.41%。无一候选通过的对数（抽稀、原始）：{'a': [626, 71], 'b': [1550, 1272]}

| 行 | 对照召回 | 差值 | 95% 区间 | 救回:丢失 | 判定 |
|---|---:|---:|---|---:|---|
| A grid | 16.67 | +49.44 | [40.01, 57.77] | 973:0 | lead |
| A raw clouds | 49.9 | +16.21 | [4.31, 29.80] | 325:6 | lead |
| B grid | 26.37 | +39.74 | [35.00, 45.95] | 786:4 | lead |
| B grid, refined | 27.18 | +38.92 | [33.95, 45.24] | 771:5 | lead |
| B raw clouds | 32.16 | +33.94 | [30.30, 38.17] | 673:5 | lead |
| B raw clouds, refined | 33.28 | +32.83 | [29.33, 36.68] | 653:7 | lead |
| inlier order grid | 16.51 | +49.59 | [39.54, 58.54] | 976:0 | lead |
| inlier order raw clouds | 47.31 | +18.80 | [8.58, 30.43] | 375:5 | lead |
| support order grid | 13.16 | +52.95 | [44.67, 60.21] | 1042:0 | lead |
| support order raw clouds | 41.87 | +24.24 | [14.78, 35.08] | 483:6 | lead |
| support+overlap, no check | 41.51 | +24.59 | [20.97, 30.14] | 485:1 | lead |
| inlier order, no check | 41.31 | +24.80 | [21.04, 30.68] | 488:0 | lead |

## 换入后的整项判定和句子

- A：KITTI 取 `A raw clouds`，整项 lead
- B：KITTI 取 `B raw clouds, refined`，整项 lead

**main A**

> On identical refined pools, we ranked poses by support and overlap and kept the first that passed SVC's two-way visibility check. E06 had higher recall in all six settings, by 3.31 to 16.21\,pp. The smallest gain was on 3DLoMatch with Predator ($[1.79, 4.96]$). Both rules share the support and overlap terms, so the difference lies in how they treat conflict. SVC's 2\% limit was not recalibrated for any sensor, and a calibrated limit remains untested.

**abstract A**

> Post hoc, E06 exceeded our implementation of the SVC visibility check, with its original 2\% limit, on the same poses in all six settings (3.31 to 16.21 points).

**main B**

> The published SVC pipeline, with 200 SC$^2$-PCR hypotheses, trailed E06 in all six settings by 3.65 to 32.83\,pp. This is a difference between systems: candidate generation, refinement and selection all change.

