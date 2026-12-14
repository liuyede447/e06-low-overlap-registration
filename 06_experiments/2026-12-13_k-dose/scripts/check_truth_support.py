"""Archived truth support inj_bij[0] (stages/inject) versus the frozen support recomputed at the true pose on the
subsampled matches, for every development pair. Usage: python -I scripts/check_truth_support.py"""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H / "scripts"))
from k_dose_lib import sub, support
E = H.parent; R = E.parent; F = E / "2026-12-10_candidate-funnel"
d = []
for p in sorted((F / "results/stages/inject").glob("*.npz")):
    with np.load(p) as q: a = float(q["inj_bij"][0])
    with np.load(R / "04_data/processed/dev_fpfh" / p.name) as m:
        S, D, G = m["kpts_src"], m["kpts_dst"], m["trans_gt"].astype(float)
    j = sub(len(S), int(p.stem)); n = len(S)
    d.append((p.stem, n, a, support(G, S[j].astype(float), D[j].astype(float)), support(G, S.astype(float), D.astype(float))))
x = np.array([[r[2] - r[3], r[2] - r[4]] for r in d]); big = [r for r in d if abs(r[2] - r[3]) > .1]
out = {"pairs": len(d), "abs_diff_vs_subsampled": {"median": float(np.median(abs(x[:, 0]))), "max": float(abs(x[:, 0]).max()), "pairs_over_0.1": len(big)},
       "abs_diff_vs_all_matches_for_those": float(np.max(np.abs([r[2] - r[4] for r in big]))) if big else None,
       "examples": [[r[0], r[1], round(r[2], 3), round(r[3], 3), round(r[4], 3)] for r in big[:8]]}
(H / "results/check_truth_support.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); print(json.dumps(out, indent=1))
