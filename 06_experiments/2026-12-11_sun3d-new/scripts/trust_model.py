"""The second version of the trust score and its rehearsal on the 40 physical spaces already used. Numpy and scipy only.

score = logistic model on the seven signals, each with hinges at fixed quantiles (form "hinge"), or linear as in the first version.
Usage: python scripts/trust_model.py   -> results/rehearsal.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
OLD = HERE.parent / "2026-12-11_registration-accept"
sys.path[:0] = [str(OLD / "scripts"), str(HERE.parent / "2026-12-10_candidate-funnel/scripts")]
from calibration_sim import threshold
from make_split import space
from signals_report import excess
from signals_report import fit as ridge_logistic

K = ("lbij", "lov10", "free", "lead", "agree", "back", "lcells")
QUANTILES = (0.2, 0.4, 0.6, 0.8)
FORMS = {"linear": (None, K, 1.0), "hinge": (QUANTILES, K, 10.0), "hinge, lead only": (QUANTILES, ("lead",), 10.0), "hinge, three evidence terms": (QUANTILES, K[:3], 10.0)}  # knots, inputs, ridge


def basis(X, knots):
    return np.concatenate([X] + [np.maximum(X[:, [j]] - k, 0) for j, q in enumerate(knots) for k in q], 1)


def train(X, y, q, lam):
    knots = [sorted(set(np.quantile(X[:, j], q))) if q else [] for j in range(X.shape[1])]
    f = ridge_logistic(basis(X, knots), y, lam)
    return lambda Z: f(basis(Z, knots))


def used_pairs():
    """Low-overlap FPFH pairs of every indoor set that has been looked at: signals, label, physical space."""
    R = []
    for name, folder in (("dev", "signal/dev"), ("V1", "signal/v1"), ("V2", "v2/pairs"), ("test4", "final/used_fpfh")):
        for p in sorted((OLD / "results" / folder).glob("*.npz")):
            with np.load(p) as z:
                if str(z["dataset"]) in ("lo", "dev_lo"):
                    R.append((name, space(str(z["scene"])), bool(z["ok"]), float(z["score"]), [float(np.log1p(z["cells"]) if k == "lcells" else z[k]) for k in K]))
    return {"set": np.array([r[0] for r in R]), "space": np.array([r[1] for r in R]), "ok": np.array([r[2] for r in R], float), "score": np.array([r[3] for r in R]), "X": np.array([r[4] for r in R])}


def out_of_space(D, form, m):
    """Scores of the pairs in m from models that never saw their space; m selects the calibration spaces."""
    q, names, lam = FORMS[form]
    X, y, s, c = D["X"][m][:, [K.index(k) for k in names]], D["ok"][m], D["space"][m], np.zeros(int(m.sum()))
    for v in np.unique(s):
        i = s == v
        c[i] = train(X[~i], y[~i], q, lam)(X[i])
    return c


def main():
    D = used_pairs()
    S, all_, res = np.unique(D["space"]), np.ones(len(D["ok"]), bool), {}
    print(len(D["ok"]), "pairs,", int((1 - D["ok"]).sum()), "wrong,", len(S), "spaces")
    for form in FORMS:
        c = out_of_space(D, form, all_)
        r = {"excess": {g: round(excess(D["ok"][m], c[m]), 2) for g, m in [("all", all_)] + [(g, D["set"] == g) for g in np.unique(D["set"])]}}
        g, q, names, lam = np.random.default_rng(1), *FORMS[form]
        j, T = [K.index(k) for k in names], []
        for _ in range(60):  # calibrate on 25 spaces, apply to the 15 others
            cal = np.isin(D["space"], g.choice(S, 25, replace=False))
            t = threshold(out_of_space(D, form, cal), D["ok"][cal], D["space"][cal], 0.05, "spaces")
            a = train(D["X"][cal][:, j], D["ok"][cal], q, lam)(D["X"][~cal][:, j]) >= t
            T.append((100 * a.mean(), 100 * (1 - D["ok"][~cal][a]).mean() if a.any() else np.nan))
        T = np.array(T)
        r |= {"accepted_mean": round(T[:, 0].mean(), 1), "accepted_low10": round(float(np.quantile(T[:, 0], .1)), 1), "error_mean": round(float(np.nanmean(T[:, 1])), 2), "error_high10": round(float(np.nanquantile(T[:, 1], .9)), 2), "share_error_at_most_5": round(float(np.mean(T[:, 1] <= 5)), 2), "share_also_accepting_60": round(float(np.mean((T[:, 1] <= 5) & (T[:, 0] >= 60))), 2)}
        res[form] = r
        print(form, r, flush=True)
    (HERE / "results/rehearsal.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
