"""Exploration on used data only: other scores over the stored evidence of the same candidate poses. Confirms nothing.

Out of space: the weights of every pair come from all other physical spaces, dev + V1 + V2 + used test scenes with FPFH, low overlap.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent / "candidate_selection"
sys.path[:0] = [str(HERE / "scripts"), str(BASE / "scripts")]
from make_split import space
from score_design import fit

D = []
for name, folder, b, e, o in (("dev", BASE / "results/weight_selection/pairs", "main_bij", "main_e", "main_ok1"), ("V1", BASE / "results/v1/pairs", "main_bij", "main_e", "main_ok1"), ("V2", HERE / "results/v2/pairs", "bij", "e", "ok1"), ("test4", HERE / "results/final/used_fpfh", "bij", "e", "ok1")):
    for p in sorted(folder.glob("*.npz")):
        with np.load(p) as z:
            if str(z["dataset"]) in ("lo", "dev_lo"):
                line = z["ctl_ok1"][4] if "ctl_ok1" in z.files else z["native_refined"][5]
                D.append((name, space(str(z["scene"])), z[b].astype(float), z[e].astype(float), z[o].astype(bool), bool(line)))
src, sp = np.array([d[0] for d in D]), np.array([d[1] for d in D])


def base(b, e):
    return [np.log(np.maximum(b, 0.3)), np.log(e[:, 1] + 0.02) + np.log(e[:, 6] + 0.02), e[:, 2] + e[:, 7]]


def more(b, e):
    f = e[:, [2, 7]]
    return base(b, e) + [np.log(f.sum(1) + 0.003), np.log(f.max(1) + 0.003)]


def every(b, e):
    return more(b, e) + [np.log(e[:, i] + 0.02) for i in (0, 5, 3, 8, 4, 9)] + [np.log(e[:, 2] / (e[:, 2] + e[:, 3] + 0.02) + 0.01) + np.log(e[:, 7] / (e[:, 7] + e[:, 8] + 0.02) + 0.01)]


def ratio(b, e):
    """Support and overlap relative to the conflict they have to excuse."""
    return base(b, e) + [np.log(e[:, 2] / (e[:, 2] + e[:, 1] + 0.02) + 0.01) + np.log(e[:, 7] / (e[:, 7] + e[:, 6] + 0.02) + 0.01)]


ok = [d[4] for d in D]
out, hit = {}, {}
for name, f in {"three terms": base, "plus log conflict": more, "plus conflict ratio": ratio, "all evidence": every}.items():
    X = [np.stack(f(d[2], d[3]), 1) for d in D]
    h = np.zeros(len(D))
    for s in np.unique(sp):
        tr = np.flatnonzero(sp != s)
        w = fit([X[i] for i in tr], [ok[i] for i in tr])
        for i in np.flatnonzero(sp == s):
            h[i] = ok[i][(X[i] @ w).argmax()]
    hit[name] = h
hit["pool"], hit["line"] = np.array([o.any() for o in ok], float), np.array([d[5] for d in D], float)
for name, h in hit.items():
    out[name] = {g: round(100 * float(h[src == g].mean()), 2) for g in ("dev", "V1", "V2", "test4")} | {"all": round(100 * float(h.mean()), 2)}
    print(f"{name:22s}", out[name])
(HERE / "results/v2/select_probe.json").write_text(json.dumps(out, indent=1))
