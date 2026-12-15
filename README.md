# How Much Does Full-Scan Geometry Help Low-Overlap Point Cloud Registration?

**E06 · Yede Liu · Sichuan Normal University**

[Paper](paper/main.pdf) · [Supplementary material](paper/supplementary.pdf) · [Zenodo · 10.5281/zenodo.25229551](https://zenodo.org/records/25229551) · [Citation](CITATION.cff)

E06 refines up to 72 candidate poses and ranks them using correspondence support, surface overlap and free-space conflict. This repository contains the study code, evaluation protocols, derived results and manuscript.

## What changes when the selector sees both scans?

Each comparison uses the same refined poses within a matcher on 905 low-overlap pairs from four 3DLoMatch scenes. Gains are paired recall differences in percentage points relative to support-only selection. The intervals resample fragment groups within these scenes.

| Matches | E06 recall | Gain over support alone | 95% interval |
|---|---:|---:|---:|
| FPFH | 58.34% | +18.23 | 15.01 to 21.44 |
| FCGF | 74.48% | +13.59 | 11.19 to 16.09 |
| Predator | 79.34% | +7.18 | 5.34 to 9.14 |
| GeoTransformer | 80.88% | +5.97 | 3.89 to 8.12 |

FPFH and FCGF were the two matchers evaluated under criterion A′. Predator was descriptive and GeoTransformer was tested post hoc. The four scenes were opened after an earlier indoor run missed two criteria. See Supplementary Sections S8–S9 for the evaluation history, alternative metrics and uncertainty.

[Source data](experiments/geotransformer/results/front_end_trend.json) · [Paired comparisons](paper/figures/fig3_same_info.pdf)

## Reproduce the checks

Run from the repository root with Python, NumPy and SciPy. These checks use archived outputs. They do not require raw scans or a GPU.

~~~sh
python -m pip install numpy scipy
python -B recompute.py
python -B verify_low.py
python -B verify_rules.py
python -B experiments/geotransformer/scripts/recheck_locked.py
~~~

The first three scripts check recall, low-overlap labels and calibration weights. The fourth independently checks GeoTransformer results. Its bootstrap uses 20,000 draws with seed 99. The paper reports the original 5,000 draws with seed 2026, so interval endpoints differ slightly. The archived full-split check for Predator has two discrepant high-overlap labels on the studyroom pair 25–27. The paper excludes that subset.

## Repository layout

| Path | Contents |
|---|---|
| [paper](paper) | Current manuscript, supplement, LaTeX sources and figures |
| [visualization](visualization) | Figure and table scripts, plot coordinates and rendered point clouds |
| [Candidate selection](experiments/candidate_selection) | E06, calibration experiments, development and validation |
| [Registration evaluation](experiments/registration_evaluation) | Indoor runs, KITTI, standard benchmark and acceptance |
| [SceneFun3D](experiments/scenefun3d) | iPad LiDAR evaluation |
| [GeoTransformer](experiments/geotransformer) | Post hoc indoor and outdoor comparisons |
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
~~~

The renderer writes to build/figures. Archived camera views and fitted plot coordinates keep the displays reproducible without distributing raw scans. Generated tables are written to visualization. To compile the paper, run pdfLaTeX, BibTeX and pdfLaTeX twice in paper for each of main and supplementary.

## Reproducibility and licensing

SHA256SUMS.txt covers the distributed files apart from the manifest itself. Historical plans, logs and frozen hash records retain their original names and path references inside the documents. The public directory names and path references in runnable scripts have been standardized. For the original layout see the [preceding archive](https://github.com/liuyede447/e06-low-overlap-registration/releases/tag/v1.0.2). Full reruns depend on external datasets, model weights, third-party repositories and hardware. The abandoned indoor split is retained for its failed reference check and shared calibration code.

Study materials are distributed under [AGPL-3.0-only](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for external dependencies. Raw scans and third-party models are excluded.
