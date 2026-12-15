"""What V2 (15 new spaces, about 640 low-overlap pairs) is likely to show, from the held-out predictions of the rehearsal."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_sim import MODELS, threshold
from signals_report import NEW, OLD, area, excess, fit, load

a, b = load("dev"), load("V1")
D = {k: np.concatenate([a[k], b[k]]) for k in ("ok", "space", "score", "dataset") + OLD + NEW}
m = np.isin(D["dataset"], ["dev_lo", "lo"])
D = {k: v[m] for k, v in D.items()}
S, P, A = np.unique(D["space"]), {}, {}
for name in ("main", "refit", "lead_refit", "score"):
    P[name], A[name] = np.zeros(len(D["ok"])), np.zeros(len(D["ok"]), bool)
    for s in S:
        tr = D["space"] != s
        if name == "score":
            c, q = D["score"][tr], D["score"][~tr]
        else:
            X, sp = np.stack([D[k] for k in MODELS[name]], 1), D["space"][tr]
            c = np.zeros(tr.sum())
            for v in np.unique(sp):
                c[sp == v] = fit(X[tr][sp != v], D["ok"][tr][sp != v])(X[tr][sp == v])
            q = fit(X[tr], D["ok"][tr])(X[~tr])
        P[name][~tr], A[name][~tr] = q, q >= threshold(c, D["ok"][tr], sp if name != "score" else D["space"][tr], 0.05, "spaces")
g, ix = np.random.default_rng(1), [np.flatnonzero(D["space"] == s) for s in S]
Z = []
for _ in range(2000):
    u = np.concatenate([ix[j] for j in g.choice(len(ix), 15)])
    ok = D["ok"][u]
    x = {k: (100 * A[k][u].mean(), 100 * (1 - ok[A[k][u]]).mean() if A[k][u].any() else 0, excess(ok, P[k][u]), area(ok, P[k][u])) for k in P}
    Z.append([x["main"][0], x["main"][1], x["refit"][0], x["refit"][1], x["score"][0], x["score"][1], x["lead_refit"][0], x["lead_refit"][1]] + [1 - x["main"][2] / x[k][2] for k in ("score", "refit", "lead_refit")] + [x["main"][0] - x[k][0] for k in ("score", "refit", "lead_refit")])
Z = np.array(Z)
N = ["main accepted", "main error", "refit accepted", "refit error", "score accepted", "score error", "lead accepted", "lead error", "excess smaller than score", "than refit", "than lead", "accepts more than score", "than refit", "than lead"]
for n, c in zip(N, Z.T):
    print(f"{n:28s} 5% {np.quantile(c, .05):6.2f}  median {np.median(c):6.2f}  95% {np.quantile(c, .95):6.2f}")
print("P(error <= 5%)", (Z[:, 1] <= 5).mean(), "P(error <= 6%)", (Z[:, 1] <= 6).mean(), "P(accepted >= 60)", (Z[:, 0] >= 60).mean(), "P(excess 25% smaller than score and refit)", ((Z[:, 8] >= .25) & (Z[:, 9] >= .25)).mean(), "P(accepts 10 more than refit and score)", ((Z[:, 11] >= 10) & (Z[:, 12] >= 10)).mean(), "all", ((Z[:, 1] <= 5) & (Z[:, 0] >= 60) & (Z[:, 8] >= .25) & (Z[:, 9] >= .25) & (Z[:, 11] >= 10) & (Z[:, 12] >= 10)).mean())
