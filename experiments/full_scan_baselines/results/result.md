# SVC 与 SCVC 事后补跑：结果

由 `scripts/report.py` 生成。差值为 E06 减对照，单位百分点；区间为 95% 整组自助。

SCVC 复现：{"fpfh": {"pairs": 1726, "recall": [62.46, 62.46, 62.63], "limits": [60.2, 64.6], "holds": true}, "fcgf": {"pairs": 1726, "recall": [65.06, 65.01, 65.12], "limits": [62.4, 67.3], "holds": true}}


## A：SVC 规则，同一批候选，整项判定 lead

| 组 | 对数 | E06 | 对照 | 版本 | 差值 | 95% 区间 | 救回:丢失 | 判定 |
|---|---:|---:|---:|---|---:|---|---:|---|
| V4 | 721 | 77.95 | 64.49 | support_overlap_svc | +13.45 | [9.88, 17.23] | 99:2 | lead |
| 3DLoMatch with FPFH | 905 | 58.34 | 53.81 | support_overlap_svc | +4.53 | [2.66, 6.53] | 50:9 | lead |
| 3DLoMatch with FCGF | 905 | 74.48 | 70.17 | support_overlap_svc | +4.31 | [2.15, 6.70] | 51:12 | lead |
| 3DLoMatch with Predator | 905 | 79.34 | 76.02 | support_overlap_svc | +3.31 | [1.79, 4.96] | 38:8 | lead |
| 3DLoMatch with GeoTransformer | 905 | 80.88 | 76.46 | support_overlap_svc | +4.42 | [2.65, 6.26] | 43:3 | lead |
| KITTI | 1968 | 66.11 | 16.67 | support_overlap_svc | +49.44 | [40.01, 57.77] | 973:0 | lead |

## B：SVC 原论文系统，整项判定 lead

| 组 | 对数 | E06 | 对照 | 版本 | 差值 | 95% 区间 | 救回:丢失 | 判定 |
|---|---:|---:|---:|---|---:|---|---:|---|
| V4 | 721 | 77.95 | 53.54 | svc_refined | +24.41 | [20.76, 28.24] | 178:2 | lead |
| 3DLoMatch with FPFH | 905 | 58.34 | 38.9 | svc_refined | +19.45 | [16.65, 22.30] | 185:9 | lead |
| 3DLoMatch with FCGF | 905 | 74.48 | 65.19 | svc_refined | +9.28 | [6.53, 12.14] | 114:30 | lead |
| 3DLoMatch with Predator | 905 | 79.34 | 72.93 | svc_refined | +6.41 | [4.34, 8.57] | 73:15 | lead |
| 3DLoMatch with GeoTransformer | 905 | 80.88 | 77.24 | svc_refined | +3.65 | [1.75, 5.48] | 47:14 | lead |
| KITTI | 1968 | 66.11 | 27.18 | svc_refined | +38.92 | [33.95, 45.24] | 771:5 | lead |

## C：SCVC 官方系统，整项判定 zero

| 组 | 对数 | E06 | 对照 | 版本 | 差值 | 95% 区间 | 救回:丢失 | 判定 |
|---|---:|---:|---:|---|---:|---|---:|---|
| V4 | 721 | 77.95 | 77.25 | scvc_refined_1 | +0.69 | [-2.67, 3.96] | 49:44 | zero |
| 3DLoMatch with FPFH | 905 | 58.34 | 56.24 | scvc_refined_1 | +2.10 | [-1.30, 5.63] | 108:89 | zero |
| 3DLoMatch with FCGF | 905 | 74.48 | 62.1 | scvc_refined_1 | +12.38 | [9.22, 15.51] | 147:35 | lead |
| KITTI | 1968 | 66.11 | 71.49 | scvc_raw_1 | -5.39 | [-12.63, 1.97] | 158:264 | zero |

## 自动选出的句子

**main open**

> After the analyses above, we ran two published full-scan methods post hoc on V4, the four locked 3DLoMatch scenes and KITTI at 10--30\,m. SVC is our implementation, because its authors released no code. SCVC is the authors' released code with their parameters. The intervals are not adjusted for multiple comparisons (Supplementary Section~S10).

**main A**

> On identical refined pools, we ranked poses by support and overlap and kept the first that passed SVC's two-way visibility check. E06 had higher recall in all six settings, by 3.31 to 49.44\,pp. The smallest gain was on 3DLoMatch with Predator ($[1.79, 4.96]$). Both rules share the support and overlap terms, so the difference lies in how they treat conflict. SVC's 2\% limit was not recalibrated for any sensor, and a calibrated limit remains untested.

**main B**

> The published SVC pipeline, with 200 SC$^2$-PCR hypotheses, trailed E06 in all six settings by 3.65 to 38.92\,pp. This is a difference between systems: candidate generation, refinement and selection all change.

**main C**

> Against SCVC, the interval included zero in three of four settings (V4, $+0.69$\,pp $[-2.67, 3.96]$; 3DLoMatch with FPFH, $+2.10$\,pp $[-1.30, 5.63]$; KITTI, $-5.39$\,pp $[-12.63, 1.97]$), so E06 shows no reliable gain over this system there. SCVC builds its own candidates, and on 3DLoMatch it uses its authors' released features.

**abstract A**

> Post hoc, E06 exceeded our implementation of the SVC visibility check, with its original 2\% limit, on the same poses in all six settings (3.31 to 49.44 points).

**abstract C**

> Against the released SCVC system, it showed no reliable gain in three of four settings (-5.39 to 12.38 points).

