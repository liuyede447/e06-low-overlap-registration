"""Independent recomputation of results/result_raw.json: labels from the stored poses (reference poses from gtmat.txt), own intervals (recheck.py, 20,000 draws, seed 77).
Imports neither report.py, report_raw.py nor inputs.good."""
import json
from collections import Counter, defaultdict

import numpy as np

from recheck import R, W, interval, load, pairs

X, C, sub, bad, ids = defaultdict(list), [], [], Counter(), []
for k, z, c, label in pairs("kitti"):
    n, o, f, fo = (load(R / d / f"{k}.npz") for d in ("svc_raw/kitti", "svc/kitti", "svc_raw/refined", "refined/kitti"))
    pool = label(z["T1"])
    so = W["lbij"] * np.log(np.maximum(z["bij"], 0.3)) + W["lov10"] * (np.log(z["e"][:, 1] + 0.02) + np.log(z["e"][:, 6] + 0.02))
    orders = {"a": sorted(range(len(so)), key=lambda j: (-so[j], j)), "ded": sorted(range(len(so)), key=lambda j: (-z["bij"][j], j))}
    for q, order in orders.items():
        for s in (n, o):
            bad["rank position"] += order[max(int(s[f"{q}_rank"]), 1) - 1] != int(s[f"{q}_win"])
    row = {"e06": (pool[int(z["best"])], n["e06"])}
    for name, s, r in (("grid", o, fo), ("raw clouds", n, f)):
        row |= {f"A {name}": (pool[int(s["a_win"])], s["a_ok"]), f"B {name}": (label(s["b_pose"])[0], s["b_ok"]), f"B {name}, refined": (label(r["b_pose"])[0], r["b_ok"]),
                f"inlier order {name}": (pool[int(s["ic_win"])], s["ic_ok"]), f"support order {name}": (pool[int(s["ded_win"])], s["ded_ok"])}
    row["support+overlap, no check"] = (pool[orders["a"][0]], n["a_first_ok"])
    for q, (new, old) in row.items():
        X[q].append(bool(new))
        bad[q] += bool(new) != bool(old)
    C.append(c)
    sub.append(k[:3])
    ids.append(k)
X, sub = {q: np.array(v, float) for q, v in X.items()}, np.array(sub)
print("pairs", len(C), "labels or ranks that differ:", {q: n for q, n in bad.items() if n} or "none")
rep, out, wide = json.loads((R / "result_raw.json").read_text(encoding="utf-8"))["kitti"], {}, 0.0
for q in X:
    if q == "e06":
        continue
    d = 100 * (X["e06"] - X[q])
    (lo, hi), u = interval(d, C)
    v, case = rep[q], "lead" if lo > 0 else "behind" if hi < 0 else "zero"
    same = abs(d.mean() - v["delta"]) < 0.0051 and (d > 0).sum() == v["rescued"] and (d < 0).sum() == v["lost"] and len(d) == v["n"] and u == v["clusters"] and case == v["case"]
    wide = max(wide, abs(lo - v["lo"]), abs(hi - v["hi"]))
    out[q] = dict(delta=round(d.mean(), 2), lo=round(lo, 2), hi=round(hi, 2), case=case, agrees=bool(same))
    print(f"{q:28s}{100 * X[q].mean():6.2f} {d.mean():+6.2f} [{lo:6.2f}, {hi:6.2f}] {case} {'agrees' if same else 'DIFFERS'}")
print("rows", len(out), "agree", sum(v["agrees"] for v in out.values()), "largest change of an interval end", round(wide, 2))
for s in ("lc1", "lc2"):
    m = sub == s
    print(s, m.sum(), {q: round(100 * X[q][m].mean(), 2) for q in ("e06", "support+overlap, no check", "A raw clouds", "B raw clouds, refined")}, "A", interval(100 * (X["e06"] - X["A raw clouds"])[m], np.array(C)[m])[0].round(2))
g = defaultdict(list)
for i, c in enumerate(C):
    g[c].append(i)
top = sorted(g, key=lambda c: -len(g[c]))[:8]
print("cluster sizes", [len(g[c]) for c in top], "median", np.median([len(v) for v in g.values()]))
for c in top:
    i = g[c]
    print(c, len(i), {q: round(100 * X[q][i].mean(), 1) for q in ("e06", "A raw clouds", "B raw clouds, refined")})
(R / "recheck_raw.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
