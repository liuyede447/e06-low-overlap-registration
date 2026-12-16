# Third-party code and data

This package contains only code and derived results written for the E06 study. Third-party code, weights and raw data are
not redistributed. The baselines were run from the upstream repositories below, at the commits listed. All of them except
RegScorer and SCVC are under the MIT License.

| Component | Upstream | Commit | Licence | Use in this study |
|---|---|---|---|---|
| TurboReg | https://github.com/Laka-3DV/TurboReg | 827025f | MIT | baseline (three settings). The one-line device patch is described in `06_experiments/2026-12-09_banditclique-reg/src/turboreg_ext/PATCHES.md`; the compiled extension listed in `results/v2/freeze.json` was built from that patched source |
| SC²-PCR | https://github.com/ZhiChen902/SC2-PCR | 19961ea | MIT | baseline; benchmark evaluation formula |
| SC²-PCR++ | https://github.com/ZhiChen902/SC2-PCR-plusplus | 5a654fd | MIT | reference scripts only |
| HyperGCT | https://github.com/zhangxy0517/HyperGCT | 948659c | MIT | baseline with official weights; 3DLoMatch `gt.log` and `gt.info` |
| MAC | https://github.com/zhangxy0517/3D-Registration-with-Maximal-Cliques | b0d1963 | MIT | reference scripts only |
| MAC++ | https://github.com/zhangxy0517/MAC-PLUS-PLUS | 360ab11 | MIT | its released FPFH, FCGF and Predator correspondence archives for 3DMatch/3DLoMatch |
| FastMAC | https://github.com/Forrest-110/FastMAC | b6aa26f | MIT | reference scripts only |
| TEASER++ | https://github.com/MIT-SPARK/TEASER-plusplus | 52a9c52 | MIT | reference scripts only |
| GeoTransformer | https://github.com/qinzheng93/GeoTransformer | e7a135a | MIT | matcher and its own pose in the post hoc runs, with official weights; its C++ extension was compiled from the unmodified sources |
| RegScorer | https://github.com/WHU-USI3DV/RegScorer | c907b16 | no licence file found | rescoring rival with official weights; obtain code and weights from the authors |
| SCVC | https://github.com/xingxuejun1989/SCVC | 18bed8d | no licence file found | released system in the post hoc comparison. Its code is not included: `experiments/full_scan_baselines/scripts/build.sh` builds our driver against a local clone and edits three lines so that it compiles and runs under g++ |

SVC (Zhang et al., 2024) has no public code. The version used here was written from the article.

Datasets (obtain from the original providers under their own terms): 3DMatch and 3DLoMatch, KITTI odometry, SceneFun3D
(built on ARKitScenes). The Predator authors' preprocessed indoor archive (`data.zip`, SHA-256
`08dccb9bf3fff358a1bc3ccbdf5a2881e54432b3eb447d48d02bb7f54e58ba3f`) supplied the 3DMatch fragments; the hashes of the
correspondence archives are recorded in `06_experiments/2026-12-11_registration-accept/results/final/unlock.json`.
