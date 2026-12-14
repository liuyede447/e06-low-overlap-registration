"""Fitted curves behind kstar_hard.json, for the paper figure (2026-12-13, autopilot stage 3: a missing statistic
for a figure, no new analysis). Rebuilds the same three pools with the same rules as kstar_hard.py (imported code,
same hard threshold and weights), fits the same logit(p) = a + b log(1 + k) on all pairs of each pool, and writes
a, b, k* (must equal kstar_hard.json), a prediction grid, and the per-pair (k, correct) rows for binned points.
No bootstrap here: intervals stay those of kstar_hard.json.
Usage: python -I scripts/kstar_curves.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

H = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0]]
src = (H / "scripts/kstar_hard.py").read_text(encoding="utf-8")
cut = src.index("res = {\"hard_rule\"")  # run pool construction only, not the bootstrap
ns = {"__file__": str(H / "scripts/kstar_hard.py"), "__name__": "kstar_hard_pools"}
exec(compile(src[:cut], "kstar_hard.py", "exec"), ns)
pools, kstar = ns["pools"], ns["kstar"]
ref = json.loads((H / "results/kstar_hard.json").read_text(encoding="utf-8"))

grid = np.unique(np.round(np.geomspace(1, 1000, 120)).astype(int))
out = {"source": "scripts/kstar_hard.py pools, same rules; fit logit(p) = a + b*log1p(k) on all pairs",
       "hard_rule": ref["hard_rule"], "grid_k": grid.tolist()}
for name, rows in pools.items():
    k = np.log1p([r["k"] for r in rows])
    P = {"pairs": len(rows), "rows": [{"k": r["k"], "space": r["space"], **{n: bool(r[n]) for n in ("support", "hard", "full")}} for r in rows]}
    for n in ("support", "hard", "full"):
        y = np.array([float(r[n]) for r in rows])
        a, b = sm.Logit(y, sm.add_constant(k)).fit(disp=0, maxiter=200).params
        ks = kstar(rows, n)
        assert abs(round(ks, 1) - ref[name][n]["k_star"]) < 0.051, (name, n, ks, ref[name][n]["k_star"])
        P[n] = {"a": float(a), "b": float(b), "k_star": round(ks, 1), "boot_95": ref[name][n]["boot_95"],
                "p_grid": (1 / (1 + np.exp(-(a + b * np.log1p(grid))))).tolist()}
    out[name] = P
(H / "results/kstar_curves.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print({n: {m: (round(out[n][m]["a"], 3), round(out[n][m]["b"], 3), out[n][m]["k_star"]) for m in ("support", "hard", "full")} for n in pools})
