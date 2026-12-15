"""Round 2: fixed feature group and pool size, weights refitted leave-one-scene-out. Rules: results/pool_selection/plan.md.

Usage: python scripts/pool_selection.py [--partial]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_design import fit

NAMES, K, CONTROL = ("lbij", "lov10", "free"), 72, 4  # chosen in round 1; control 4 is line_fine


def feats(b, e, names):
    S = {"lbij": np.log(np.maximum(b, 0.3)), "lov10": np.log(e[:, 1] + 0.02) + np.log(e[:, 6] + 0.02), "ov10": e[:, 1] + e[:, 6], "ov5": e[:, 0] + e[:, 5],
         "free": e[:, 2] + e[:, 7], "agree": e[:, 3] + e[:, 8], "back": e[:, 4] + e[:, 9]}
    S["lbij"] = S["lbij"] - S["lbij"].max()
    return np.stack([S[n] for n in names], 1)


def load(name):
    R = []
    for p in sorted((ROOT / f"results/{name}/pairs").glob("*.npz")):
        try:
            z = np.load(p)
            R.append({k: z[k] for k in z.files} | {"id": p.stem})
        except Exception:
            pass
    for r in R:
        r["scene"], r["dataset"] = str(r["scene"]), str(r["dataset"])
    return R


def loso(R, var, names, k=96):
    """Predictions for every pair with weights fitted on the dev_lo pairs of the other scenes."""
    X = [feats(r[var + "_bij"][:k], r[var + "_e"][:k], names) for r in R]
    ok = [r[var + "_ok1"][:k] for r in R]
    sc, lo = np.array([r["scene"] for r in R]), np.array([r["dataset"] == "dev_lo" for r in R])
    hit = np.zeros(len(R))
    for s in np.unique(sc):
        tr = np.flatnonzero((sc != s) & lo)
        w = fit([X[i] for i in tr], [ok[i] for i in tr])
        for i in np.flatnonzero(sc == s):
            hit[i] = ok[i][(X[i] @ w).argmax()]
    w = fit([X[i] for i in np.flatnonzero(lo)], [ok[i] for i in np.flatnonzero(lo)])
    return hit, w


def compare(x, y, scene):
    e = 100 * (x - y)
    b = e[np.random.default_rng(2026).integers(0, len(e), (10000, len(e)))].mean(1)
    g, G = np.random.default_rng(2027), [e[scene == v] for v in np.unique(scene)]
    bs = [np.concatenate([G[u] for u in g.integers(0, len(G), len(G))]).mean() for _ in range(5000)]
    q = lambda v: [round(float(z), 2) for z in np.quantile(v, [0.025, 0.975])]
    return {"delta_pp": round(float(e.mean()), 2), "ci95": q(b), "ci95_scene": q(bs), "without_heads": round(float(e[scene != "7-scenes-heads"].mean()), 2), "rescued": int((e > 0).sum()), "broken": int((e < 0).sum())}


def main():
    R, C = load("pool_selection"), {r["id"]: r for r in load("weight_selection")}
    sc, lo = np.array([r["scene"] for r in R]), np.array([r["dataset"] == "dev_lo" for r in R])
    ctl = np.array([C[r["id"]]["ctl_ok1"][CONTROL] for r in R], float)
    turbo, turbo_raw = (np.array([C[r["id"]][k][0] for r in R], float) for k in ("ctl_ok1", "ctl_ok0"))
    rr = lambda h: {"dev_lo": round(100 * float(h[lo].mean()), 2), "dev_hi": round(100 * float(h[~lo].mean()), 2)}
    cmp = lambda x, y: {"dev_lo": compare(x[lo], y[lo], sc[lo]), "dev_hi": compare(x[~lo], y[~lo], sc[~lo])}
    h, w = loso(R, "main", NAMES, K)
    hard = np.array([r["main_ok1"][np.where(r["main_svc"], r["main_bij"], r["main_bij"] - (1e6 if r["main_svc"].any() else 0)).argmax()] for r in R], float)
    V = {"eval_1024_points": loso(R, "coarse_eval", NAMES, K)[0], "A_truncate_first": loso(R, "trunc", NAMES, K)[0], "B_hard_svc_same_pool": hard, "C_refine_after_choice": loso(R, "after", NAMES, K)[0],
         "no_overlap": loso(R, "main", ("lbij", "free"), K)[0], "no_free_space": loso(R, "main", ("lbij", "lov10"), K)[0], "support_only": np.array([r["main_ok1"][r["main_bij"].argmax()] for r in R], float)}
    res = {"n": {"dev_lo": int(lo.sum()), "dev_hi": int((~lo).sum())}, "method": rr(h), "weights_all_dev_lo": dict(zip(NAMES, map(float, w))), "control": rr(ctl), "turbo_raw": rr(turbo_raw), "turbo_refined": rr(turbo),
           "pool": rr(np.array([r["main_ok1"].any() for r in R], float)), "method_minus_control": cmp(h, ctl), "method_minus_turbo_raw": cmp(h, turbo_raw), "method_minus_turbo_refined": cmp(h, turbo),
           "variants": {k: rr(v) | {"method_minus": cmp(h, v)["dev_lo"]} for k, v in V.items()},
           "by_scene_dev_lo": {s: [int((lo & (sc == s)).sum()), round(100 * float(h[lo & (sc == s)].mean()), 1), round(100 * float(ctl[lo & (sc == s)].mean()), 1)] for s in np.unique(sc[lo])}}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if "--partial" not in sys.argv:
        assert len(R) == 1331
        (ROOT / "results/pool_selection/result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
