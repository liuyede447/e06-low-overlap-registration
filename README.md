# How Much Does Full-Scan Geometry Help Low-Overlap Point Cloud Registration?

**E06 · Yede Liu · Sichuan Normal University**

[Zenodo, all versions · 10.5281/zenodo.25219338](https://doi.org/10.5281/zenodo.25219338) · [Citation](CITATION.cff)

E06 refines up to 72 candidate poses and ranks them using correspondence support, surface overlap and free-space conflict. This repository contains the study code, evaluation protocols and derived results. Release v1.0.5 adds the in-pool diagnostics and per-scene counts of Supplementary Sections S11 and S12. Release v1.0.6 adds the complete 12-pool LP and exact-rational verification audit (Table S28), the 17-pool grouped out-of-fold hard-threshold calibration audit (06_hard_joint.csv, Table S29), the 123-scene physical-space mapping, the 50-scene SceneFun3D inclusion/exclusion manifest, the unrounded Eq. (5) training audit, the table provenance manifest, and the Supplementary Material PDF; release v1.0.8 adds the unified physical-space/group cluster-bootstrap Fixed-Hard CI table and generating script (`fixed_hard_space_ci_17pools.csv`, `compute_fixed_hard_space_ci.py`), a negative space-overlap unit test in `verify_final_audit.py`, and the final 18-page Supplementary Material PDF; release v1.0.9 fixes the relative `sys.path` import in `compute_fixed_hard_space_ci.py` (`HERE.parents[1]`) so it runs directly from the repository root without setting `PYTHONPATH` (no frozen experiment results or E06 implementation changed).

## What changes when the selector sees both scans?

Each comparison uses the same refined poses within a matcher on 905 low-overlap pairs from four 3DLoMatch scenes. Gains are paired recall differences in percentage points relative to support-only selection. The intervals resample fragment groups within these scenes.

| Matches | E06 recall | Gain over support alone | 95% interval |
|---|---:|---:|---:|
| FPFH | 58.34% | +18.23 | 15.01 to 21.44 |
| FCGF | 74.48% | +13.59 | 11.19 to 16.09 |
| Predator | 79.34% | +7.18 | 5.34 to 9.14 |
| GeoTransformer | 80.88% | +5.97 | 3.89 to 8.12 |

FPFH and FCGF were the two matchers evaluated under criterion A′. Predator was descriptive and GeoTransformer was tested post hoc. The four scenes were opened after an earlier indoor run missed two criteria. The run history is in [unlock.json](experiments/registration_evaluation/results/final/unlock.json).

[Source data](experiments/geotransformer/results/front_end_trend.json)

## SVC and SCVC

Two published methods that also use full scans were run after the main results were known. Differences are E06 recall minus the other method in percentage points, with 95% intervals.

| Setting | Pairs | SVC check, same poses | SVC pipeline | SCVC system |
|---|---:|---:|---:|---:|
| SceneFun3D, FPFH | 721 | +13.45 [9.88, 17.23] | +24.41 [20.76, 28.24] | +0.69 [−2.67, 3.96] |
| 3DLoMatch, FPFH | 905 | +4.53 [2.66, 6.53] | +19.45 [16.65, 22.30] | +2.10 [−1.30, 5.63] |
| 3DLoMatch, FCGF | 905 | +4.31 [2.15, 6.70] | +9.28 [6.53, 12.14] | +12.38 [9.22, 15.51] |
| 3DLoMatch, Predator | 905 | +3.31 [1.79, 4.96] | +6.41 [4.34, 8.57] | not run |
| 3DLoMatch, GeoTransformer | 905 | +4.42 [2.65, 6.26] | +3.65 [1.75, 5.48] | not run |
| KITTI 10–30 m, FPFH | 1,968 | +16.21 [4.31, 29.80] | +32.83 [29.33, 36.68] | −5.39 [−12.63, 1.97] |

SVC has no public code, so it was reimplemented here with its original 2% limit. On KITTI that limit also rejects the reference pose in 543 of the 1,968 pairs; on the other 1,425 pairs the first difference is +3.09. The KITTI rows for SVC use raw scans, a run added after the voxel-scan result was known. SCVC is the released code. Its interval includes zero in three of four settings.

[Plan, scripts and per-pair results](experiments/full_scan_baselines)

## Reproduce the checks

Run from the repository root with Python, NumPy and SciPy. These checks use archived outputs. They do not require raw scans or a GPU.

~~~sh
python -m pip install numpy scipy
python -B recompute.py
python -B verify_low.py
python -B verify_rules.py
python -B experiments/geotransformer/scripts/recheck_locked.py
python -B verify_full_scan.py
~~~

The first three scripts check recall, low-overlap labels and calibration weights. The fourth independently checks GeoTransformer results. Its bootstrap uses 20,000 draws with seed 99. The paper reports the original 5,000 draws with seed 2026, so interval endpoints differ slightly. The archived full-split check for Predator has two discrepant high-overlap labels on the studyroom pair 25–27. The paper excludes that subset. The last script recomputes the 16 SVC and SCVC comparisons.

## Repository layout

| Path | Contents |
|---|---|
| [visualization](visualization) | Figure and table scripts, plot coordinates and rendered point clouds |
| [Candidate selection](experiments/candidate_selection) | E06, calibration experiments, development and validation |
| [Registration evaluation](experiments/registration_evaluation) | Indoor runs, KITTI, standard benchmark and acceptance |
| [SceneFun3D](experiments/scenefun3d) | iPad LiDAR evaluation |
| [GeoTransformer](experiments/geotransformer) | Post hoc indoor and outdoor comparisons |
| [Full-scan baselines](experiments/full_scan_baselines) | SVC and SCVC comparisons |
| [In-pool diagnostics](experiments/in_pool_diagnostics) | Linear feasibility, weak dominance and per-scene counts |
| [Match thresholds](experiments/match_thresholds) | True-match thresholds and failure stages |
| [Same-pool controls](experiments/same_pool_controls) | Rule comparisons |
| [Verification controls](experiments/verification_controls) | Visibility checks and sensitivity analyses |

For figures, install PyMuPDF, ReportLab and Pillow. Set ARIAL_DIR to a directory containing arial.ttf and arialbd.ttf on systems without Windows fonts. Run the following in a working copy.

~~~sh
python -m pip install pymupdf reportlab pillow
python -B visualization/render.py
python -B visualization/make_supp_v4.py
python -B visualization/make_lomatch.py
python -B visualization/make_s9.py
python -B visualization/make_s10.py
python -B visualization/make_s11.py
~~~

The renderer writes to build/figures. Archived camera views and fitted plot coordinates keep the displays reproducible without distributing raw scans. Generated tables are written to visualization.

## Reproducibility and licensing

SHA256SUMS.txt covers the distributed files apart from the manifest itself. Historical plans, logs and frozen hash records retain their original path references. Names of review tools were replaced by neutral labels; [EDITED_RECORDS.md](EDITED_RECORDS.md) lists these files with the SHA-256 of each original, and the originals are in [v1.0.3](https://github.com/liuyede447/e06-low-overlap-registration/releases/tag/v1.0.3). The public directory names and path references in runnable scripts have been standardized. For the original layout see the [preceding archive](https://github.com/liuyede447/e06-low-overlap-registration/releases/tag/v1.0.2). Full reruns depend on external datasets, model weights, third-party repositories and hardware. The abandoned indoor split is retained for its failed reference check and shared calibration code.

Study materials are distributed under [AGPL-3.0-only](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for external dependencies. Raw scans and third-party models are excluded.
