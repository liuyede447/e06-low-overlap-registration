"""Extra ablations requested by the reviews of the V1 result. Rules: results/supplement/plan.md. Usage: python scripts/supplement.py"""
import json

import numpy as np

from make_split import space
from pool_selection import K, NAMES, ROOT, RUN, candidates, compare, feats, fit, load

GRID = (0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12)


def arrays(r):
    b, e = r["main_bij"][:K], r["main_e"][:K]
    return {"X": feats(b, e, NAMES), "conflict": e[:, 2] + e[:, 7], "overlap": e[:, 1] + e[:, 6], "ok": r["main_ok1"][:K]}


def masked(a, th):
    m = a["conflict"] <= th
    m = m if m.any() else np.ones(len(m), bool)
    return a["X"][m][:, :2], a["ok"][m]


def train_hard(A):
    """Threshold with the best training recall (ties: the smaller) and its weights."""
    best = (-1, None, None)
    for th in GRID:
        C = [masked(a, th) for a in A]
        w = fit(*zip(*C))
        h = np.mean([ok[(X @ w).argmax()] for X, ok in C])
        if h > best[0] + 1e-12:
            best = (h, th, w)
    return best[1:]


def train_dense(A):
    return fit([a["X"][:, 1:] for a in A], [a["ok"] for a in A])


def main():
    D, V = [r for r in load(RUN) if r["dataset"] == "dev_lo"], [r for r in load("v1") if r["dataset"] == "lo"]
    w0 = np.array([json.loads((ROOT / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"][n] for n in NAMES])
    AD, AV = [arrays(r) for r in D], [arrays(r) for r in V]
    sd, sv = np.array([r["scene"] for r in D]), np.array([r["scene"] for r in V])
    dense = lambda a, w: a["ok"][(a["X"][:, 1:] @ w).argmax()]
    hard = lambda a, p: (lambda X, ok: ok[(X @ p[1]).argmax()])(*masked(a, p[0]))
    minus = lambda a: a["ok"][(a["overlap"] - a["conflict"]).argmax()]
    full = lambda a, w: a["ok"][(a["X"] @ w).argmax()]
    P = {k: np.zeros(len(D)) for k in ("full", "no_support", "hard_same_visibility")}
    th = {}
    for s in np.unique(sd):
        tr, te = [AD[i] for i in np.flatnonzero(sd != s)], np.flatnonzero(sd == s)
        w, wd, ph = fit([a["X"] for a in tr], [a["ok"] for a in tr]), train_dense(tr), train_hard(tr)
        th[s] = ph[0]
        for i in te:
            P["full"][i], P["no_support"][i], P["hard_same_visibility"][i] = full(AD[i], w), dense(AD[i], wd), hard(AD[i], ph)
    P["overlap_minus_conflict"] = np.array([minus(a) for a in AD], float)
    wd, ph = train_dense(AD), train_hard(AD)
    Q = {"full": np.array([full(a, w0) for a in AV], float), "no_support": np.array([dense(a, wd) for a in AV], float),
         "hard_same_visibility": np.array([hard(a, ph) for a in AV], float), "overlap_minus_conflict": np.array([minus(a) for a in AV], float)}
    assert abs(100 * P["full"].mean() - 77.79) < 0.01 and abs(100 * Q["full"].mean() - 83.15) < 0.01
    res = {"dev_lo_loso": {}, "v1_lo_post_hoc": {}, "thresholds_loso": th, "threshold_all_dev": ph[0]}
    spv = np.array([space(s) for s in sv])
    for k in P:
        res["dev_lo_loso"][k] = {"recall": round(100 * P[k].mean(), 2), "full_minus": compare(P["full"], P[k], sd)}
        c = compare(Q["full"], Q[k], sv)
        c.pop("without_heads")
        res["v1_lo_post_hoc"][k] = {"recall": round(100 * Q[k].mean(), 2), "full_minus": c | {"ci95_space": compare(Q["full"], Q[k], spv)["ci95_scene"]}}
    res["weight_sensitivity"] = {f"{n} x{m}": {"dev_lo": round(100 * np.mean([full(a, w0 * np.where(np.arange(3) == i, m, 1)) for a in AD]), 2), "v1_lo": round(100 * np.mean([full(a, w0 * np.where(np.arange(3) == i, m, 1)) for a in AV]), 2)}
                                 for i, n in enumerate(NAMES) for m in (0.5, 2.0)} | {"frozen": {"dev_lo": round(100 * np.mean([full(a, w0) for a in AD]), 2), "v1_lo": round(100 * Q["full"].mean(), 2)}}
    (ROOT / "results/supplement/result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in res.items():
        if isinstance(v, dict):
            print(k, *(f"\n   {a}: {b}" for a, b in v.items()))
        else:
            print(k, v)


if __name__ == "__main__":
    main()
