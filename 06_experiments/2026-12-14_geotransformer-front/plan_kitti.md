# Plan addendum: E06 behind GeoTransformer matches on KITTI (descriptive)

Written 2026-12-14 before any GeoTransformer KITTI correspondence was evaluated; the user asked for KITTI as well.

## Which pairs may be used

The archive's KITTI-LC pairs map row for row onto HyperGCT's `misc/kitti_lc/test_*.txt` lists (reference poses identical, checked for every pair of test_0_10, test_20_30 and test_10m). Those lists name the KITTI sequence of each pair. KITTI-LC uses sequences 00, 02, 05, 06 and 08. GeoTransformer's KITTI weights were trained on 00-05 and validated on 06-07, so only sequence 08 is unseen by it.

- Main set: the judged KITTI-LC check split (`results/kitti/split.json`, "check") restricted to sequence 08: 423 pairs (118 at 0-10 m, 148 at 10-20 m, 157 at 20-30 m). E06's frozen KITTI result was judged on the whole check split once; this is a second, descriptive use of 423 of those pairs with a different matcher. Nothing is judged.
- Reproduction check: all 554 archive KITTI-10m pairs (sequences 08-10, the standard benchmark GeoTransformer reports). E06 used 493 of them for code checks.
- Neighbour-limit calibration only: scans of tune-split pairs from training sequences 00/02/05.

## Fixed settings

GeoTransformer commit e7a135af, released `geotransformer-kitti.pth.tar` (SHA-256 39cd6a01…3237), official KITTI config unchanged. Input clouds: the archive's raw Velodyne scans downsampled with open3d `voxel_down_sample(0.3)` as the official `downsample_pcd.py`; ref = target, src = source; identity passed as `transform`. Neighbour limits from the official calibration with the official train augmentation, on the training-sequence scans above (deviation: the official train files are not available).

E06 and the KITTI controls: `kitti_test.collect` unchanged (frozen indoor weights, scaling by 1/6, SC²-PCR official KITTI config, TurboReg MAE and wide, HyperGCT official KITTI weights), with the archive FPFH matches replaced by GeoTransformer's correspondences (same unit conversion, at most 5,000 with the seeded rule) and output written to this experiment.

Success: rotation ≤ 5° and translation ≤ 0.6 / 1.2 / 1.8 m by distance band (strict: 0.6 m everywhere), as the judged KITTI run; GeoTransformer's own estimate scored the same way. KITTI-10m additionally with GeoTransformer's own criterion (RRE < 5°, RTE < 2 m) to compare with its published 99.8%.

## Status

Descriptive, one run, reported whatever it shows. Sequence 06 pairs (GeoTransformer validation) are not run.
