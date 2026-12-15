"""How strict must the internal target be for the 5% acceptance line to hold on new spaces? Rehearsal on the 40 used spaces, 120 draws of 25 + 15 spaces."""
import json
import numpy as np
from trust_model import FORMS, HERE, K, out_of_space, threshold, train, used_pairs

D = used_pairs()
S, (q, names, lam), T, g = np.unique(D["space"]), FORMS["hinge"], {}, np.random.default_rng(2)
for _ in range(120):
    cal = np.isin(D["space"], g.choice(S, 25, replace=False))
    c, f = out_of_space(D, "hinge", cal), train(D["X"][cal], D["ok"][cal], q, lam)(D["X"][~cal])
    for target in (0.05, 0.04, 0.035, 0.03, 0.025):
        a = f >= threshold(c, D["ok"][cal], D["space"][cal], target, "spaces")
        T.setdefault(target, []).append((100 * a.mean(), 100 * (1 - D["ok"][~cal][a]).mean() if a.any() else 0))
res = {}
for t, v in T.items():
    v = np.array(v)
    res[t] = {"accepted_mean": round(v[:, 0].mean(), 1), "accepts_nothing": int((v[:, 0] == 0).sum()), "error_mean": round(v[:, 1].mean(), 2), "error_high10": round(float(np.quantile(v[:, 1], .9)), 2), "at_most_5": round(float((v[:, 1] <= 5).mean()), 2), "and_accepts_60": round(float(((v[:, 1] <= 5) & (v[:, 0] >= 60)).mean()), 2), "and_accepts_50": round(float(((v[:, 1] <= 5) & (v[:, 0] >= 50)).mean()), 2)}
    print(t, res[t])
(HERE / "results/margin.json").write_text(json.dumps(res, indent=1, default=float))
