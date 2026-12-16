# SVC and SCVC comparisons

Post hoc comparison of E06 with two published full-scan methods. The rules were fixed in [plan.md](plan.md) before any main result was read. [addendum_kitti_raw.md](addendum_kitti_raw.md) adds a KITTI run on raw scans and was written after the first KITTI result. [experiment_log.md](experiment_log.md) records what was done and what was not.

| Path | Contents |
|---|---|
| results/result.json, result_raw.json | Differences, intervals and cases. KITTI values for SVC come from result_raw.json |
| results/svc, results/svc_raw | Our SVC check and pipeline per pair; svc_raw uses raw KITTI scans |
| results/scvc | Poses of the released SCVC code, three repeats per pair |
| results/refined | The same poses after the five-step dense refinement |
| results/kitti_pool | Rebuilt E06 candidate poses on KITTI |
| results/recheck.json, recheck_raw.json | Second computation with separate code |

From the repository root, `python -B verify_full_scan.py` recomputes the 16 comparisons without datasets or a GPU.

A full rerun needs the datasets, the SC²-PCR code and a clone of SCVC at 18bed8d. Set SCVC_ROOT, run `scripts/build.sh`, then `scripts/run_all.sh svc`, `scvc` and `finish`, and `scripts/run_raw.sh`. The 200 SC²-PCR hypotheses per pair are not stored; `sc2_200.py` writes them again.

plan.sha256 and addendum.sha256 hold the hashes of the original files. Paths in the public scripts were changed, so those scripts no longer match. scvc_gcc.patch is written by `build.sh` and is not distributed, because SCVC has no licence.
