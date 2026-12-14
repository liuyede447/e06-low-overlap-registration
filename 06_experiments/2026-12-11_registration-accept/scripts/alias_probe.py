"""Exploration on used data only: can another combination of the stored signals catch stable wrong poses? Confirms nothing.

Every score is out of space: fitted on all other physical spaces, dev + V1 + V2 + used test scenes with FPFH, low overlap.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.pipeline import make_pipeline

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "scripts"), str(HERE.parent / "2026-12-10_candidate-funnel/scripts")]
from make_split import space
from signals_report import accept, errors_in_top, excess

K = ("lbij", "lov10", "free", "lead", "agree", "back", "lcells")
D = []
for name, folder in (("dev", "signal/dev"), ("V1", "signal/v1"), ("V2", "v2/pairs"), ("test4", "final/used_fpfh")):
    for p in sorted((HERE / "results" / folder).glob("*.npz")):
        with np.load(p) as z:
            if str(z["dataset"]) in ("lo", "dev_lo"):
                D.append((name, space(str(z["scene"])), bool(z["ok"]), [float(np.log1p(z["cells"]) if k == "lcells" else z[k]) for k in K]))
src, sp, ok = (np.array([d[i] for d in D]) for i in range(3))
X, ok = np.array([d[3] for d in D]), ok.astype(float)
print({s: (int((src == s).sum()), int((1 - ok[src == s]).sum()), len(np.unique(sp[src == s]))) for s in np.unique(src)}, "(pairs, wrong, spaces)")
print("conflict of the chosen pose, quantiles 50/90/95/99: right", np.quantile(X[ok == 1, 2], [.5, .9, .95, .99]).round(4), "wrong", np.quantile(X[ok == 0, 2], [.5, .9, .95, .99]).round(4))
M = {"logistic, as frozen": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0)),
     "splines": lambda: make_pipeline(SplineTransformer(5, 3), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
     "boosted trees": lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.05, min_samples_leaf=40, random_state=0)}
out = {}
for name, make in M.items():
    c = np.zeros(len(ok))
    for s in np.unique(sp):
        i = sp == s
        c[i] = make().fit(X[~i], ok[~i]).predict_proba(X[i])[:, 1]
    out[name] = {g: [round(float(v), 2) for v in (excess(ok[m], c[m]), accept(ok[m], c[m], 0.05))] for g, m in [("all", ok >= 0)] + [(g, src == g) for g in ("dev", "V1", "V2", "test4")]}
    print(f"{name:22s} excess area / most accepted at 5% error:", out[name])
(HERE / "results/v2/alias_probe.json").write_text(json.dumps(out, indent=1))
