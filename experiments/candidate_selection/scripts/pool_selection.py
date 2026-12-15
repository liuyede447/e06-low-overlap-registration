"""Round 2: fixed feature group and pool size, weights refitted leave-one-scene-out. Rules: results/pool_selection/plan.md and results/development/plan.md.

Usage: python scripts/pool_selection.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_design import fit

RUN = "development"  # final code on the whole development split
NAMES, K = ("lbij", "lov10", "free"), 72  # chosen in round 1
CONTROLS = ("turbo", "svc72", "line72", "svc_fine", "line_fine")  # order of ctl_ok0 / ctl_ok1


def feats(b, e, names):
    S = {"lbij": np.log(np.maximum(b, 0.3)), "lov10": np.log(e[:, 1] + 0.02) + np.log(e[:, 6] + 0.02), "ov10": e[:, 1] + e[:, 6], "ov5": e[:, 0] + e[:, 5],
         "free": e[:, 2] + e[:, 7], "agree": e[:, 3] + e[:, 8], "back": e[:, 4] + e[:, 9]}
    S["lbij"] = S["lbij"] - S["lbij"].max()
    return np.stack([S[n] for n in names], 1)


def load(run):
    """Every pair of a finished run; an unreadable file is an error."""
    R = []
    for p in sorted((ROOT / f"results/{run}/pairs").glob("*.npz")):
        with np.load(p) as z:
            R.append({k: z[k] for k in z.files} | {"id": p.stem})
    for r in R:
        r["scene"], r["dataset"] = str(r["scene"]), str(r["dataset"])
    return R


def candidates(r, var, names, svc=None, k=K):
    """Features and correctness of the candidates; with svc, only those that pass the hard visibility rule (all if none does)."""
    X, ok = feats(r[var + "_bij"][:k], r[var + "_e"][:k], names), r[var + "_ok1"][:k]
    m = r[svc][:k] if svc is not None and r[svc][:k].any() else np.ones(len(ok), bool)
    return X[m], ok[m]


def loso(R, var, names, svc=None):
    """Predictions for every pair with weights fitted on the dev_lo pairs of the other scenes."""
    C = [candidates(r, var, names, svc) for r in R]
    sc, lo = np.array([r["scene"] for r in R]), np.array([r["dataset"] == "dev_lo" for r in R])
    hit = np.zeros(len(R))
    for s in np.unique(sc):
        w = fit(*zip(*[C[i] for i in np.flatnonzero((sc != s) & lo)]))
        for i in np.flatnonzero(sc == s):
            hit[i] = C[i][1][(C[i][0] @ w).argmax()]
    return hit, fit(*zip(*[C[i] for i in np.flatnonzero(lo)]))


VARIANTS = {"eval_1024_points": ("coarse_eval", NAMES), "A_truncate_first": ("trunc", NAMES), "C_refine_after_choice": ("after", NAMES),
            "B_hard_svc_support": ("main", ("lbij",), "main_svc1"), "B_hard_svc_support_overlap": ("main", ("lbij", "lov10"), "main_svc1"),
            "no_overlap": ("main", ("lbij", "free")), "no_free_space": ("main", ("lbij", "lov10")), "support_only": ("main", ("lbij",))}


def compare(x, y, scene, digits=2):
    e = 100 * (x - y)
    b = e[np.random.default_rng(2026).integers(0, len(e), (10000, len(e)))].mean(1)
    g, G = np.random.default_rng(2027), [e[scene == v] for v in np.unique(scene)]
    bs = [np.concatenate([G[u] for u in g.integers(0, len(G), len(G))]).mean() for _ in range(5000)]
    q = lambda v: [round(float(z), digits) for z in np.quantile(v, [0.025, 0.975])]
    return {"delta_pp": round(float(e.mean()), 2), "ci95": q(b), "ci95_scene": q(bs), "without_heads": round(float(e[scene != "7-scenes-heads"].mean()), 2), "rescued": int((e > 0).sum()), "broken": int((e < 0).sum())}


def main():
    R = load(RUN)
    assert len(R) == 1331 and len({r["id"] for r in R}) == 1331
    sc, lo = np.array([r["scene"] for r in R]), np.array([r["dataset"] == "dev_lo" for r in R])
    ctl = {f"{n}_{t}": np.array([r["ctl_ok" + k][i] for r in R], float) for i, n in enumerate(CONTROLS) for k, t in (("0", "raw"), ("1", "refined"))}
    rr = lambda h: {"dev_lo": round(100 * float(h[lo].mean()), 2), "dev_hi": round(100 * float(h[~lo].mean()), 2)}
    cmp = lambda x, y: {"dev_lo": compare(x[lo], y[lo], sc[lo]), "dev_hi": compare(x[~lo], y[~lo], sc[~lo])}
    h, w = loso(R, "main", NAMES)
    V = {k: loso(R, *v)[0] for k, v in VARIANTS.items()}
    line = ctl["line_fine_refined"]
    res = {"n": {"dev_lo": int(lo.sum()), "dev_hi": int((~lo).sum())}, "method": rr(h), "weights_all_dev_lo": dict(zip(NAMES, map(float, w))), "controls": {k: rr(x) for k, x in ctl.items()},
           "pool": rr(np.array([r["main_ok1"].any() for r in R], float)), **{f"method_minus_{k}": cmp(h, ctl[k]) for k in ("line_fine_refined", "line72_refined", "svc_fine_refined", "turbo_raw", "turbo_refined")},
           "variants": {k: rr(v) | {"method_minus": cmp(h, v)["dev_lo"]} for k, v in V.items()},
           "by_scene_dev_lo": {s: [int((lo & (sc == s)).sum()), round(100 * float(h[lo & (sc == s)].mean()), 1), round(100 * float(line[lo & (sc == s)].mean()), 1)] for s in np.unique(sc[lo])}}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (ROOT / f"results/{RUN}/result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
