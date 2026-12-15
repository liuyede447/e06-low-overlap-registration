# E06 · Low-overlap point cloud registration

**How Much Does Full-Scan Geometry Help Low-Overlap Point Cloud Registration?**

Yede Liu · Sichuan Normal University

This research archive contains the study implementation, evaluation protocols, derived per-pair records and figure assets. It uses the original research-relative directory layout. The manuscript distinguishes pre-specified tests from exploratory replays. Diagnostics on previously evaluated scenes are retrospective.

## Recompute from per-pair outputs

Use CPython 3.12 with NumPy and SciPy. From the repository root, run

```sh
python -m pip install numpy scipy
python -B recompute.py
python -B verify_low.py
python -B verify_rules.py
python -B 06_experiments/2026-12-14_geotransformer-front/scripts/recheck_locked.py
```

The first command after setup checks low-overlap recall for the development split, V1, V2, V4 and held-out feature runs, plus KITTI in the 10–30 m bands. It uses frozen scores on stored pool evidence for development and V1, archived pose matrices on the other indoor splits, and stored errors on KITTI. The low-overlap checker independently recalculates pose labels and raw and refined baseline labels using rotations projected by SciPy. Its locked subset is not the full eight-scene benchmark. `verify_rules.py` refits the V4 acceptance rules on the 2,822 calibration pairs and compares them with the frozen V4 parameters. `recheck_locked.py` recomputes the success labels and margins of the post hoc GeoTransformer run on the 905 locked 3DLoMatch pairs. The original scripts for each experiment describe additional tables and prerequisites. Some regenerate outputs or require external data and CUDA. Run them only in a working copy.

**Known diagnostic difference.** The archived full-split script `recheck_final.py locked` stops at the Predator high-overlap refined-baseline assertion. Two labels for the same high-overlap studyroom pair (25–27) differ near the 15-degree boundary between the original trace convention and the independent rotation convention. The manuscript excludes this Predator high-overlap subset. The original script and result labels are preserved.

## Study map

All dated folders below are under `06_experiments/`.

| Directory | Role in the paper |
|---|---|
| 2026-12-09_banditclique-reg | Feature preparation and build notes for the experimental setup |
| 2026-12-10_fofs-reg-fast | Earlier system, comparison code and geometric checks |
| 2026-12-10_candidate-funnel | Method, frozen selector, development and V1 controls |
| 2026-12-11_registration-accept | V2, KITTI, held-out indoor tests and acceptance protocols |
| 2026-12-11_sun3d-new | Cancelled third indoor split (V3): its plan, the failed reference-pose check, and the acceptance-rule code that V4 imports. No registration was run on it |
| 2026-12-12_scenefun3d-validation | V4 transfer experiments and scene-level statistics |
| 2026-12-13_k-dose | True-match thresholds and stage-wise failures |
| 2026-12-13_positive-evidence | Same-information comparisons and uncertainty |
| 2026-12-13_v4-posthoc | Post hoc description of V4 (Supplementary Section S2), with the scope note written before the computation |
| 2026-12-14_codex_comparison | Retrospective verification controls and diagnostic replays |
| 2026-12-14_geotransformer-front | Post hoc runs behind GeoTransformer matches on 3DMatch/3DLoMatch and KITTI sequence 08 (Supplementary Section S9), with three plans written before the runs. `plan_locked.md` holds the sentences fixed for each outcome |

The paper directory under `08_writing/E06_joint_1214/round10/` is the manuscript snapshot. These scripts under `08_writing/` produced its figures and generated tables:

| Script | Output |
|---|---|
| E06_joint_1214/round6/codex_msgs/redraw_r10e.py | All figures. Needs PyMuPDF, ReportLab, Pillow, the Poppler tools and Arial (Windows font path). Point-cloud renderings and fitted curves are read from the earlier figure set in `round10/paper/figures_agy_backup` |
| E06_joint_1214/round6/codex_msgs/redraw_r7.py, redraw_r8.py | That earlier figure set. They read the source point clouds and intermediate files outside this archive, so they are a record and do not run here |
| paper_ivc/scripts/make_supp_v4.py | Supplementary Tables S1–S13. Afterwards one sentence in the opening of Section S2 was shortened and "visit" was reworded as "scene" by hand |
| E06_joint_1214/round9/make_lomatch.py | Supplementary Table S18 and a draft of the 3DLoMatch table. Create `round9/paper/_r5floats` and `round9/paper/supp` before running it |
| E06_joint_1214/round10/make_s9.py | Supplementary Tables S19–S21 |

Auxiliary plotting code can refer to other study assets. This is not a complete environment for rerunning external baselines.

## Inputs and integrity

Obtain [3DMatch](https://3dmatch.cs.princeton.edu/), [3DLoMatch and Predator preprocessing](https://github.com/prs-eth/OverlapPredator), [KITTI](https://www.cvlibs.net/datasets/kitti/), [SceneFun3D](https://scenefun3d.github.io/), [ARKitScenes](https://github.com/apple/ARKitScenes) and model weights from their original providers. See [third-party notices](THIRD_PARTY_NOTICES.md). No upstream datasets or third-party repositories are bundled.

Verify the exported tree with `sha256sum -c SHA256SUMS.txt` from the root. This manifest covers the distributed copies except itself. Historical hashes in study records refer to the original research environment. Local paths have been generalized in the export, and private authorization notes and machine-specific wrappers may be omitted. Historical hashes are not expected to validate redacted copies. No experiment was rerun to alter a result.

## Changes in v1.0.2

- Added post hoc runs of E06 and all baselines behind GeoTransformer matches: the four 3DMatch/3DLoMatch scenes used in development, the four locked 3DLoMatch scenes (read for the second time), and KITTI sequence 08. Plans, scripts, per-pair outputs and reports are in `06_experiments/2026-12-14_geotransformer-front`. The matched points are left out because they are samples of the source point clouds; `gt_match.py`, `gt_locked_match.py` and `gt_kitti.py` regenerate them.
- The scripts in that folder had machine-specific paths replaced, so they do not match the hashes in `plan_locked.sha256`. The plans are unaltered.
- The manuscript snapshot reports these runs (Section 4.3, Supplementary Section S9), has a shorter title, and states which KITTI sequences the released HyperGCT weights were trained on.
- No earlier result changed, and files that were already under `06_experiments/` are identical to v1.0.1.

## Changes in v1.0.1

- The manuscript and supplement snapshot is now round 10. Text, tables and figures were revised, and the title now says "Full-Scan" in place of "Full-Cloud". No experiment was rerun and no stored result changed.
- The V4 post hoc scripts and results were added.
- The acceptance-rule code that `v4.py` and `v4_report.py` import was added. It was missing from v1.0.0, so the steps of those scripts that fit the rules could not run from the archive.
- The scripts for the figures and generated supplementary tables were added, as was `verify_rules.py`.

Files under `06_experiments/` that were already in v1.0.0 are unchanged.

Study code and original materials are licensed under AGPL-3.0-only. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff). No license to external assets is granted.

