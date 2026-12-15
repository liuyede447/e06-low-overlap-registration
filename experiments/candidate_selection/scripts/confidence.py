"""Does the score tell correct from wrong registrations? Rules: results/confidence/plan.md. Usage: python scripts/confidence.py"""
import json

import numpy as np

from make_split import space
from pool_selection import K, NAMES, ROOT, RUN, load

W = json.loads((ROOT / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]


def table(R):
    """Correctness and the confidence values of the pose chosen by the frozen weights."""
    out = []
    for r in R:
        b, e = r["main_bij"][:K], r["main_e"][:K]
        l, o, f = np.log(np.maximum(b, 0.3)), np.log(e[:, 1] + 0.02) + np.log(e[:, 6] + 0.02), e[:, 2] + e[:, 7]
        s = W["lbij"] * l + W["lov10"] * o + W["free"] * f
        j = int(s.argmax())
        out.append([r["main_ok1"][j], b[j], s[j], -f[j], o[j]])
    return np.array(out, float)


def aurc(ok, c):
    o = np.argsort(-c, kind="stable")
    return 100 * float((np.cumsum(1 - ok[o]) / np.arange(1, len(o) + 1)).mean())


def threshold(ok, c, risk=0.05):
    o = np.argsort(-c, kind="stable")
    good = np.flatnonzero(np.cumsum(1 - ok[o]) / np.arange(1, len(o) + 1) <= risk)
    return float(c[o][good[-1]]) if len(good) else np.inf


def main():
    D, V = [r for r in load(RUN) if r["dataset"] == "dev_lo"], [r for r in load("v1") if r["dataset"] == "lo"]
    TD, TV, sp = table(D), table(V), np.array([space(r["scene"]) for r in V])
    names, res = ("support", "score", "neg_conflict", "overlap"), {}
    groups = [np.flatnonzero(sp == s) for s in np.unique(sp)]
    for i, n in enumerate(names, 1):
        th = threshold(TD[:, 0], TD[:, i])
        a, d = TV[:, i] >= th, TD[:, i] >= th
        rng, b = np.random.default_rng(2026), []
        for _ in range(5000):
            u = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
            if a[u].any():
                b.append(100 * (1 - TV[u, 0][a[u]].mean()))
        res[n] = {"aurc_dev": round(aurc(TD[:, 0], TD[:, i]), 2), "aurc_v1": round(aurc(TV[:, 0], TV[:, i]), 2), "dev_accept": [round(100 * d.mean(), 1), round(100 * (1 - TD[d, 0].mean()), 2) if d.any() else None],
                  "v1_accept": [round(100 * a.mean(), 1), round(100 * (1 - TV[a, 0].mean()), 2) if a.any() else None], "v1_risk_ci95_space": [round(float(x), 2) for x in np.quantile(b, [0.025, 0.975])] if b else None}
    for key, T in (("dev", TD), ("v1", TV)):
        rng = np.random.default_rng(2026)
        b = [aurc(T[u, 0], T[u, 2]) - aurc(T[u, 0], T[u, 1]) for u in rng.integers(0, len(T), (10000, len(T)))]
        res[f"aurc_score_minus_support_{key}"] = {"delta": round(aurc(T[:, 0], T[:, 2]) - aurc(T[:, 0], T[:, 1]), 2), "ci95": [round(float(x), 2) for x in np.quantile(b, [0.025, 0.975])]}
    (ROOT / "results/confidence/result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
