"""Independent recomputation of the KITTI table from the stored errors, and how the trust scores fitted indoors rank the outdoor results."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from signals_report import NEW, OLD, accept, area, excess, fit, load

R = [dict(np.load(p)) for p in sorted((HERE / "results/kitti/check").glob("*.npz"))]
sub, grp = np.array([str(r["sub"]) for r in R]), np.array([int(r["group"]) for r in R])
metres = np.array([{"lc0": 0.6, "lc1": 1.2, "lc2": 1.8}[s] for s in sub])
E = {"frozen": np.stack([r["err1"][int(r["best"])] for r in R])} | {f"{n}_{v}": np.stack([np.where(r["native_found"][i], r[f"native_{v}"][i], 999.0) for r in R]) for i, n in enumerate(("sc2pcr", "turbo", "turbo_wide", "hypergct")) for v in ("raw", "refined")}
ok = {k: (e[:, 0] <= 5) & (6 * e[:, 1] <= metres) for k, e in E.items()}
far, rng = sub != "lc0", np.random.default_rng(7)
res = {"recall": {k: [round(100 * v[sub == s].mean(), 2) for s in ("lc0", "lc1", "lc2")] for k, v in ok.items()}}
G = [np.flatnonzero(far & (grp == g)) for g in np.unique(grp[far])]
for k in ok:
    if k != "frozen":
        d = ok["frozen"].astype(float) - ok[k]
        b = [100 * d[np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))])].mean() for _ in range(5000)]
        res.setdefault("far_minus", {})[k] = [round(100 * d[far].mean(), 2), np.round(np.quantile(b, [0.025, 0.975]), 2).tolist()]
res["median_error_of_correct"] = {s: [round(float(np.median(E["frozen"][(sub == s) & ok["frozen"], j])) * f, 3) for j, f in ((0, 1), (1, 6))] for s in ("lc0", "lc1", "lc2")}
D = load("dev")
X = lambda A, v: np.stack([A[k] for k in v], 1)
A = {k: np.array([float(r[k]) for r in R]) for k in ("score", "lbij", "lov10", "free", "lead", "agree", "back")} | {"lcells": np.array([np.log1p(float(r["cells"])) for r in R])}
y = ok["frozen"].astype(float)
P = {k: fit(X(D, v), D["ok"])(X(A, v)) for k, v in (("main", OLD + NEW), ("lead", ("lead",)), ("refit", OLD))} | {"score": A["score"]}
for name, c in P.items():
    res.setdefault("trust_far", {})[name] = {"excess": round(excess(y[far], c[far]), 2), "area": round(area(y[far], c[far]), 2), "at5": round(accept(y[far], c[far], 0.05), 1), "at10": round(accept(y[far], c[far], 0.1), 1)}
old = json.loads((HERE / "results/kitti/check.json").read_text())
res["agrees"] = all(abs(res["recall"]["frozen"][i] - old["usual"]["recall"]["frozen"][s]) < 0.006 for i, s in enumerate(("lc0", "lc1", "lc2")))
(HERE / "results/kitti/recheck.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, *(f"\n   {a}: {b}" for a, b in v.items()) if isinstance(v, dict) else [v])
