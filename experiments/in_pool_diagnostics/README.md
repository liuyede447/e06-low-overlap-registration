# In-pool mis-selections and per-scene counts

Post hoc analysis behind Supplementary Sections S11 and S12. It reads stored candidate pools and changes no E06 result.

| Path | Contents |
|---|---|
| scripts/feasibility.py | Can any non-negative weighting of the three score terms pick a correct pose? Linear programs for 99 frozen mis-selections, plus the archived other-seed run |
| scripts/dominance.py | Weak dominance of every correct pose by a wrong one, in five and three dimensions |
| scripts/compare_runs.py | Frozen run against the archived other-seed run |
| scripts/per_scene.py | E06 and support-only recall in each locked 3DLoMatch scene, for four matchers |
| scripts/pools.py | Reads the stored pools |
| scripts/sc2_evidence.py | Computed the evidence in results/sc2_pool. Needs the datasets and a GPU; it was not rerun from this layout |
| results | Counts and per-pair tables |
| results/sc2_pool | Evidence of the 200 SC²-PCR hypotheses per pair, 6,309 pairs in six settings |

From the repository root, with NumPy and SciPy:

~~~sh
python -B experiments/in_pool_diagnostics/scripts/feasibility.py
python -B experiments/in_pool_diagnostics/scripts/dominance.py
python -B experiments/in_pool_diagnostics/scripts/compare_runs.py
python -B experiments/in_pool_diagnostics/scripts/per_scene.py
python -B visualization/make_s11.py
~~~

The first four overwrite the tables in results. With SciPy 1.15.3 they reproduce every file byte for byte. No step needs raw scans or a GPU.
