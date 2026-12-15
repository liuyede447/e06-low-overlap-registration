"""Fit the scoring weights leave-one-scene-out on results/weight_selection and compare with the controls. Rules: results/weight_selection/plan.md.

Usage: python scripts/weight_selection.py [--partial]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_design import fit

GROUPS = [("lbij", "free"), ("lbij", "lov10", "free"), ("lbij", "ov10", "free"), ("lbij", "lov10", "free", "agree"), ("lbij", "ov10", "ov5", "free", "agree", "back")]
CTL = ("turbo", "svc72", "line72", "svc_fine", "line_fine")


def feats(b, e, names):
    S = {"lbij": np.log(np.maximum(b, 0.3)), "lov10": np.log(e[:, 1] + 0.02) + np.log(e[:, 6] + 0.02), "ov10": e[:, 1] + e[:, 6], "ov5": e[:, 0] + e[:, 5],
         "free": e[:, 2] + e[:, 7], "agree": e[:, 3] + e[:, 8], "back": e[:, 4] + e[:, 9]}
    S["lbij"] = S["lbij"] - S["lbij"].max()
    return np.stack([S[n] for n in names], 1)


def load():
    R = []
    for p in sorted((ROOT / "results/weight_selection/pairs").glob("*.npz")):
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
    R = load()
    sc, lo = np.array([r["scene"] for r in R]), np.array([r["dataset"] == "dev_lo" for r in R])
    rr = lambda h: {"dev_lo": round(100 * float(h[lo].mean()), 2), "dev_hi": round(100 * float(h[~lo].mean()), 2)}
    ctl = {f"{n}_{t}": np.array([r["ctl_ok" + v][i] for r in R], float) for i, n in enumerate(CTL) for v, t in (("0", "raw"), ("1", "refined"))}
    res = {"n": {"dev_lo": int(lo.sum()), "dev_hi": int((~lo).sum())}, "controls": {k: rr(v) for k, v in ctl.items()},
           "pool_contains_correct": {k: rr(np.array([r[k].any() for r in R], float)) for k in ("pool72_ok", "fine72_ok", "main_ok0", "main_ok1", "trunc_ok1")}}
    H = {}
    for g in GROUPS:
        H[g], w = loso(R, "main", g)
        res.setdefault("groups", {})["+".join(g)] = rr(H[g]) | {"weights": [round(float(x), 3) for x in w]}
    top = max(H[g][lo].mean() for g in GROUPS)
    best = sorted([g for g in GROUPS if H[g][lo].mean() >= top - 0.01], key=lambda g: (len(g), -H[g][lo].mean()))[0]
    ks = {k: loso(R, "main", best, k)[0] for k in (24, 48, 72, 96)}
    res["k_scan"] = {k: rr(v) for k, v in ks.items()}
    kt = max(v[lo].mean() for v in ks.values())
    k = min(k for k, v in ks.items() if v[lo].mean() >= kt - 0.01)
    h, w = loso(R, "main", best, k)
    res["chosen"] = {"features": best, "k": k, "weights_all_dev_lo": [float(x) for x in w]} | rr(h)
    line = max((n for n in ctl if n.endswith("refined")), key=lambda n: ctl[n][lo].mean())
    res["control_line"] = line
    cmp = lambda x, y: {"dev_lo": compare(x[lo], y[lo], sc[lo]), "dev_hi": compare(x[~lo], y[~lo], sc[~lo])}
    res["chosen_minus"] = {n: cmp(h, v) for n, v in ctl.items() if n.endswith("refined")}
    svc = np.array([r["main_ok1"][np.where(r["main_svc"], r["main_bij"], r["main_bij"] - (1e6 if r["main_svc"].any() else 0))[:k].argmax()] for r in R], float)
    ab = {"A_truncate_first": loso(R, "trunc", best, k)[0], "B_hard_svc_same_pool": svc, "C_refine_after_choice": loso(R, "after", best, k)[0]}
    if any("ov" in n for n in best):
        ab["no_overlap"] = loso(R, "main", tuple(n for n in best if "ov" not in n), k)[0]
    ab["no_free_space"] = loso(R, "main", tuple(n for n in best if n != "free"), k)[0]
    ab["support_only"] = np.array([r["main_ok1"][:k][r["main_bij"][:k].argmax()] for r in R], float)
    res["ablation"] = {n: rr(v) | {"chosen_minus": cmp(h, v)["dev_lo"]} for n, v in ab.items()}
    res["by_scene_dev_lo"] = {s: [int((lo & (sc == s)).sum()), round(100 * float(h[lo & (sc == s)].mean()), 1), round(100 * float(ctl[line][lo & (sc == s)].mean()), 1)] for s in np.unique(sc[lo])}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if "--partial" not in sys.argv:
        assert len(R) == 1331
        (ROOT / "results/weight_selection/result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        (ROOT / "results/weight_selection/predictions.json").write_text(json.dumps([{"id": r["id"], "scene": r["scene"], "dataset": r["dataset"], "chosen": float(a), "control": float(b)} for r, a, b in zip(R, h, ctl[line])]), encoding="utf-8")


if __name__ == "__main__":
    main()
