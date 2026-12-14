"""Exploratory look at the failures of the V2 run, after its judgement. Nothing here confirms anything. Usage: python scripts/v2_why.py"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from reliable_score import trust

rule = json.loads((HERE / "results/v2/freeze.json").read_text(encoding="utf-8"))["rules"]["main"]
R = [dict(np.load(p)) for p in sorted((HERE / "results/v2/pairs").glob("*.npz"))]
R = [r for r in R if str(r["dataset"]) == "lo"]


def kind(r):
    G, P = r["truth"], r["pose"].astype(float)
    a, t = np.degrees(Rotation.from_matrix(P[:3, :3].T @ G[:3, :3]).magnitude()), np.linalg.norm(P[:3, 3] - G[:3, 3])
    return "shift, under 10 deg" if a < 10 else "near 90 deg" if 80 <= a <= 100 else "near 180 deg" if a >= 170 else "other"


def terms(r, i):
    e = r["e"][i]
    return np.array([np.log(max(r["bij"][i], 0.3)), np.log(e[1] + 0.02) + np.log(e[6] + 0.02), e[2] + e[7]])


count = lambda v: {k: v.count(k) for k in sorted(set(v))}
bad = [r for r in R if not r["ok"]]
taken = [r for r in bad if trust({k: float(r[k]) for k in rule["inputs"]}, rule) >= rule["threshold"]]
res = {"wrong": len(bad), "wrong_kinds": count([kind(r) for r in bad]), "accepted_wrong": len(taken), "accepted_wrong_kinds": count([kind(r) for r in taken]), "accepted_wrong_with_full_agreement": sum(float(r["agree"]) == 1 for r in taken)}
W, D = np.array([3.1604667810032825, 1.1939708182289401, -78.9339154923647]), []
for r in bad:
    g = np.flatnonzero(r["ok1"])
    if len(g):
        j = g[np.argmax([W @ terms(r, i) for i in g])]
        D.append(terms(r, int(r["best"])) - terms(r, j))
D = np.array(D)
res |= {"pool_had_a_right_pose": len(D), "of_these_support_favoured_the_wrong_one": int((D[:, 0] > 0).sum()), "overlap_favoured_the_wrong_one": int((D[:, 1] > 0).sum()), "conflict_favoured_the_right_one": int((D[:, 2] > 0).sum())}
(HERE / "results/v2/why.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
