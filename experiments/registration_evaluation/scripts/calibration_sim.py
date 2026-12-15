"""Leave-one-space-out rehearsal of the calibrated rejection rule on the development split and V1 (exploratory).

For every held-out physical space: fit the signal on the other spaces, choose the threshold on their out-of-space scores, apply it.
Population: every pair of a split, or its low-overlap list; never a bin of the true overlap.
Usage: python scripts/calibration_sim.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from signals_report import NEW, OLD, OUT, fit, load

MODELS = {"main": OLD + NEW, "without_agree": ("lbij", "lov10", "free", "lead", "back", "lcells"), "lead_refit": ("lead",), "refit": OLD}


def threshold(c, ok, sp, risk, rule, delta=0.1):
    """Lowest accepted score such that the estimated risk of everything above it stays within the target for all stricter thresholds too."""
    o = np.argsort(-c, kind="stable")
    c, bad, sp = c[o], 1 - ok[o], sp[o]
    n, e = np.arange(1, len(c) + 1), np.cumsum(bad)
    if rule == "plain":
        u = e / n
    elif rule == "pairs":  # Clopper-Pearson, pairs treated as independent
        u = beta.ppf(1 - delta, e + 1, n - e)
        u = np.where(e == n, 1, u)
    else:  # one-sided Student bound of the ratio estimate over physical spaces
        from scipy.stats import t
        S = np.unique(sp)
        E, N = (np.stack([np.cumsum(x * (sp == s)) for s in S]) for x in (bad, np.ones(len(bad))))
        r, k = e / n, (N > 0).sum(0)
        v = ((E - r * N) ** 2).sum(0) * k / np.maximum(k - 1, 1)
        u = np.where(k >= 5, r + t.ppf(1 - delta, np.maximum(k - 1, 1)) * np.sqrt(v) / n, 1.0)
        u = np.maximum(u, beta.ppf(1 - delta, e + 1, np.maximum(n - e, 1e-9)))
    # fixed-sequence testing on preset accepted shares, from the strictest (30%) to all pairs in steps of 2.5%
    last = None
    for share in np.arange(0.30, 1.0001, 0.025):
        i = int(round(share * len(c))) - 1
        if u[i] > risk:
            break
        last = i
    return np.inf if last is None else c[last]


def rehearse(D, risk, rule):
    res = {}
    for name in list(MODELS) + ["score"]:
        S, A, bad, skipped = np.unique(D["space"]), np.zeros(len(D["ok"]), bool), {}, 0
        for s in S:
            tr, te = D["space"] != s, D["space"] == s
            if name == "score":
                c, q = D["score"][tr], D["score"][te]
            else:
                X = np.stack([D[k] for k in MODELS[name]], 1)
                c = np.zeros(tr.sum())
                for v in np.unique(D["space"][tr]):  # scores of the calibration pairs come from models that never saw their space
                    i = D["space"][tr] == v
                    c[i] = fit(X[tr][~i], D["ok"][tr][~i])(X[tr][i])
                q = fit(X[tr], D["ok"][tr])(X[te])
            A[te] = q >= threshold(c, D["ok"][tr], D["space"][tr], risk, rule)
            if A[te].any():
                bad[str(s)] = (int(A[te].sum()), int((1 - D["ok"][te][A[te]]).sum()))
        over = {s: v for s, v in bad.items() if v[1] / v[0] > risk}
        low = (D["overlap"] > 0.1) & (D["overlap"] <= 0.2)
        rate = lambda m: (100 * A[m].mean(), 100 * (1 - D["ok"][m & A]).mean() if (m & A).any() else 0.0)
        res[name] = {"accepted": rate(np.ones(len(A), bool))[0], "error": rate(np.ones(len(A), bool))[1], "low_accepted": rate(low)[0], "low_error": rate(low)[1], "spaces_over": len(over), "spaces": len(S), "over": over, "coverage_of_correct": 100 * A[D["ok"] == 1].mean()}
    return res


if __name__ == "__main__":
    a, b = load("dev"), load("V1")
    D = {k: np.concatenate([a[k], b[k]]) for k in ("ok", "space", "overlap", "score", "dataset") + OLD + NEW}
    low_list = np.isin(D["dataset"], ["dev_lo", "lo"])
    out = {}
    for pop, m in (("low-overlap list", low_list), ("all pairs", np.ones(len(low_list), bool))):
        E = {k: v[m] for k, v in D.items()}
        print(f"\n##### {pop}: {len(E['ok'])} pairs, {int((1 - E['ok']).sum())} wrong ({100 * (1 - E['ok']).mean():.1f}%), {len(np.unique(E['space']))} spaces")
        for risk in (0.05, 0.075, 0.10) if pop == "low-overlap list" else (0.02, 0.03, 0.05):
            for rule in ("plain", "pairs", "spaces"):
                r = out[f"{pop}|{risk}|{rule}"] = rehearse(E, risk, rule)
                print(f"== target {risk:.0%}, bound: {rule}")
                for k, v in r.items():
                    print(f"   {k:14s} accepted {v['accepted']:5.1f}% error {v['error']:5.2f}% | 0.1-0.2: {v['low_accepted']:5.1f}% {v['low_error']:5.2f}% | keeps {v['coverage_of_correct']:.1f}% of correct | spaces over target {v['spaces_over']}/{v['spaces']}, worst {max((b / a for a, b in v['over'].values()), default=0):.0%}")
    (OUT / "calibration_sim.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
