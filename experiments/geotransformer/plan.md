# Plan: E06 behind GeoTransformer matches (descriptive)

Written 2026-12-14 before any GeoTransformer correspondence was evaluated. The user asked for this run after the round10 audit listed "only FPFH-class front ends; GeoTransformer not run" as a reviewer risk.

## Question

With correspondences from GeoTransformer (Qin et al., CVPR 2022), a strong learned matcher, does frozen E06 still choose better poses than GeoTransformer's own local-to-global registration (LGR) and the correspondence-based baselines?

## Data (what may and may not be read)

- Allowed: the four standard 3DMatch/3DLoMatch test scenes that were already used during development (`usedhalf.USED`): 7-scenes-redkitchen, sun3d-home_md, sun3d-hotel_umd-maryland_hotel3, sun3d-mit_lab_hj. Pairs = `usedhalf.Half().keys()`: 876 3DLoMatch and 845 3DMatch pairs. Fragments from `04_data/external/predator/data.zip` (`data/indoor/test`), the same files GeoTransformer's official loader reads.
- Read for GeoTransformer's official neighbour-limit calibration only: `data/indoor/train` clouds listed in GeoTransformer's `metadata/train.pkl`. No registration is run on them.
- Not read: the four locked scenes, V4, dev, V1, V2 (V1/V2/dev spaces are inside 3DMatch training, which GeoTransformer's weights have seen).

## Fixed settings

- GeoTransformer: commit e7a135af4c318ff3b8d7f6c963df094d7e4ea540, released `geotransformer-3dmatch.pth.tar` (SHA-256 5c5ffe35…595c), the official 3DMatch config unchanged (test point_limit None, 256 coarse correspondences, 5 LGR refinement steps, acceptance radius 0.1 m). Official C++ extension compiled from the repository sources (`scripts/build_ext.py`; a stub header replaces an unused CUDA include).
- Neighbour limits: `calibrate_neighbors_stack_mode` on the official train dataset object with `np.random.seed(0)`, as in the official `test_data_loader`.
- The model receives the identity as its `transform` input, so no reference pose enters inference (the official model uses it only for training targets).
- Correspondences: every fine-level correspondence GeoTransformer returns. Point direction (which cloud is source) is set to match the MAC++ archive convention used for all other descriptors, verified in the smoke step by inlier ratio under the archive reference pose; the same check fixes how GeoTransformer's estimated transform is inverted. The smoke step looks at no E06 or baseline result.
- Cap: the existing 5,000-match rule (`usedhalf.MAX_MATCHES`, seeded by pair index) applies unchanged.
- E06 and every control: `v2.Everything` with the frozen V2 rules, exactly as `final.py`; frozen files are imported, not edited. Same-pool hard threshold and support-only selection are computed afterwards as in `v4_report.py` (hard rule trained on the development funnel results, no refit on these scenes).
- Success: rotation error ≤ 15° and translation error ≤ 0.30 m against the archive `GTmat`, for every row including GeoTransformer LGR.

## Rows reported

E06; GeoTransformer LGR (its own output); the five correspondence-based baselines raw and refined (TurboReg IN/MAE/MSE, SC²-PCR, HyperGCT) and `line_fine`, all on GeoTransformer matches; RegScorer, same-pool hard threshold and support only on E06's refined pool; correct pose in pool. Differences with 95% fragment-bootstrap intervals (5,000 resamples, seed 2026, as `final_report.py`). For literature context only, GeoTransformer's own 3DLoMatch metric (RMSE ≤ 0.2 m) for LGR and E06.

## Status of the result

Descriptive. Nothing is judged and no frozen parameter, criterion or comparator is changed. One run; whatever it shows is reported, including a negative or zero margin. Known bias: these four scenes were used while developing E06 (no weight was fitted on them), whereas GeoTransformer sees them blind. GeoTransformer's training split excludes all eight test scenes.

## Later, separate addendum

KITTI with `geotransformer-kitti.pth.tar` needs its own check (voxel size of the MAC++ KITTI scans, test sequences outside GeoTransformer's training sequences) before any run.
