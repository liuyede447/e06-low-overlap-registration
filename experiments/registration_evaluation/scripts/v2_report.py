"""Judgement of the V2 run. Rules: results/v2/plan.md. Usage: python scripts/v2_report.py [--try used_fpfh]

--try runs the same code on the rehearsal pairs of the used test scenes, with the rules of --rules FILE; it judges nothing.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent / "candidate_selection"
sys.path[:0] = [str(HERE / "scripts"), str(BASE / "scripts")]
from make_split import space
from pool_selection import NAMES, RUN, feats, load
from signals_report import accept, area, errors_in_top, excess
from supplement import arrays, masked, train_dense, train_hard

OUT, NATIVE, MODELS = HERE / "results/v2", ("turbo_IN", "turbo_MAE", "turbo_MSE", "sc2pcr", "hypergct", "line"), ("main", "refit", "lead", "score")
ROOT = BASE.parents[1] / "04_data/processed/holdout_v2"
LAST = -1e9


def read(name):
    R = []
    for p in sorted((OUT / "pairs" if name is None else HERE / "results/final" / name).glob("*.npz")):
        with np.load(p) as z:
            r = {k: z[k] for k in z.files}
        if name is None:
            with np.load(ROOT / p.name) as z:
                r["overlap"] = float(z["overlap"])
        R.append({"overlap": 0.2} | r)
    assert name or len(R) == 1263, len(R)
    return R


def main(name, rules):
    R = read(name)
    rule = json.loads(Path(rules).read_text(encoding="utf-8"))["rules"]
    from reliable_score import trust
    missing = {}
    for r in R:  # recomputed from the stored inputs; must equal what was written during the run
        g = np.clip(float(r["reg"][int(r["best"])]), 1e-7, 1 - 1e-7)
        r["reg_of_frozen"] = np.log(g / (1 - g))
        for k in ("main", "refit", "lead", "with_regscorer"):
            v = trust(r, rule[k])
            assert f"trust_{k}" not in r or abs(v - float(r[f"trust_{k}"])) < 1e-6 or not np.isfinite(v)
            r[f"trust_{k}"] = v
        valid = np.isfinite(r["pose"]).all()
        if not valid:
            r["ok"] = False
        for k in ("score", "reg_of_frozen", "trust_main", "trust_refit", "trust_lead", "trust_with_regscorer"):
            if not (valid and np.isfinite(float(r[k]))):  # no pose, or this score has no value: ranked last and rejected
                missing[k] = missing.get(k, 0) + 1
                r[k] = LAST
        missing["pose"] = missing.get("pose", 0) + int(not valid)
    sp, lo, ov = np.array([space(str(r["scene"])) for r in R]), np.array([str(r["dataset"]) == "lo" for r in R]), np.array([r["overlap"] for r in R])
    AD = [arrays(r) for r in load(RUN) if r["dataset"] == "dev_lo"]
    wd, (th, wh) = train_dense(AD), train_hard(AD)
    H = []
    for r in R:
        x, ok = feats(r["bij"], r["e"], NAMES), r["ok1"]
        m, okm = masked({"X": x, "conflict": r["e"][:, 2] + r["e"][:, 7], "ok": ok}, th)
        H.append({"frozen": r["ok"], "hard": okm[(m @ wh).argmax()], "support": ok[r["bij"].argmax()], "no_support": ok[(x[:, 1:] @ wd).argmax()], "pool72": ok.any(), "regscorer_same_pool": ok[r["reg"].argmax()]} | {f"{n}_{v}": r[f"native_{v}"][i] for i, n in enumerate(NATIVE) for v in ("raw", "refined")})
    H = {k: np.array([h[k] for h in H], float) for k in H[0]}
    ok = H["frozen"]
    c = {k: np.array([float(r["score" if k == "score" else f"trust_{k}"]) for r in R]) for k in MODELS}
    A = {k: v >= rule[k]["threshold"] for k, v in c.items()}
    S, g = np.unique(sp), np.random.default_rng(2026)
    draws = [g.integers(0, len(S), len(S)) for _ in range(10000)]

    def ci(f, m):
        ix = [np.flatnonzero(m & (sp == s)) for s in S]
        return np.quantile([f(np.concatenate([ix[j] for j in u])) for u in draws], [0.025, 0.975]).tolist()

    def versus(x, y, m):
        return {"delta_pp": 100 * float((x - y)[m].mean()), "ci95_space": ci(lambda u: 100 * (x - y)[u].mean(), m), "better": int(((x - y)[m] > 0).sum()), "worse": int(((x - y)[m] < 0).sum())}

    N = [f"{n}_{v}" for n in NATIVE for v in ("raw", "refined")]
    def one_sided(k):
        """Upper 95% bound of the error among the accepted pairs: the larger of a bootstrap over spaces and Clopper-Pearson over pairs."""
        ix = [np.flatnonzero(lo & A[k] & (sp == s)) for s in S]
        q = [np.concatenate([ix[j] for j in u]) for u in draws]
        n, e = int((lo & A[k]).sum()), int((1 - ok)[lo & A[k]].sum())
        return float(max(np.quantile([100 * (1 - ok[u]).mean() for u in q if len(u)], 0.95), 100 * beta.ppf(0.95, e + 1, n - e))) if n else None

    def fewer_wrong(k):
        """Wrong pairs let in by `k` minus those let in by the method when both accept as many pairs as the method does, in % of that number."""
        def f(u):
            n = max(int(A["main"][u].sum()), 1)
            if (c[k][u] > LAST).sum() < n:
                return np.nan
            return 100 * (errors_in_top(ok[u], c[k][u], n) - errors_in_top(ok[u], c["main"][u], n)) / n
        return {"difference_pp": f(np.flatnonzero(lo)), "ci95_space": ci(f, lo)}

    res = {"n": [int(lo.sum()), int((~lo).sum())], "spaces": len(S), "recall": {k: [100 * v[lo].mean(), 100 * v[~lo].mean()] for k, v in H.items()}}
    res["low_frozen_minus"] = {k: versus(ok, H[k], lo) for k in N + ["hard", "support", "no_support", "regscorer_same_pool"]}
    res["high_frozen_minus"] = {k: versus(ok, H[k], ~lo) for k in N + ["hard", "support", "no_support", "regscorer_same_pool"]}
    bad = 1 - ok
    part = lambda m, k: {"n": int(m.sum()), "wrong": int(bad[m].sum()), "accepted_pct": 100 * float(A[k][m].mean()), "accepted": int(A[k][m].sum()), "accepted_wrong": int(bad[m & A[k]].sum()), "error_pct": 100 * float(bad[m & A[k]].mean()) if (m & A[k]).any() else float("nan"), "keeps_correct_pct": 100 * float(A[k][m & (ok == 1)].mean()), "area": area(ok[m], c[k][m]), "excess": excess(ok[m], c[k][m]), "best_possible_at_5pct": accept(ok[m], c[k][m], 0.05)}
    res["trust"] = {g: {k: part(m, k) for k in MODELS} for g, m in (("low list", lo), ("high list", ~lo), ("overlap 0.1-0.2", ov <= 0.2), ("overlap 0.2-0.3", (ov > 0.2) & (ov <= 0.3)), ("all", np.ones(len(ok), bool))) if m.any()}
    for k in MODELS:
        res["trust"]["low list"][k] |= {"error_ci95_space": ci(lambda u: 100 * bad[u][A[k][u]].mean() if A[k][u].any() else 0.0, lo), "accepted_ci95_space": ci(lambda u: 100 * A[k][u].mean(), lo)}
    T = res["trust"]["low list"]
    res["main_against"] = {k: {"excess_smaller_pct": 100 * (1 - T["main"]["excess"] / T[k]["excess"]), "area_difference": T["main"]["area"] - T[k]["area"], "area_ci95_space": ci(lambda u: area(ok[u], c["main"][u]) - area(ok[u], c[k][u]), lo), "accepts_more_pp": T["main"]["accepted_pct"] - T[k]["accepted_pct"], "accepts_more_ci95_space": ci(lambda u: 100 * (A["main"][u].astype(float) - A[k][u]).mean(), lo)} for k in MODELS[1:]}
    top = int(A["main"][lo].sum())
    res["wrong_at_the_coverage_of_main"] = {k: errors_in_top(ok[lo], c[k][lo], top) for k in MODELS}
    res["more_wrong_at_equal_coverage"] = {k: fewer_wrong(k) for k in MODELS[1:]}
    res["missing_values"] = missing
    Q = {"regscorer alone": np.array([float(r["reg_of_frozen"]) for r in R]), "method with regscorer": np.array([float(r["trust_with_regscorer"]) for r in R])}
    res["regscorer_checks_the_frozen_pose"] = {k: {"excess_low": excess(ok[lo], v[lo]), "best_possible_at_5pct": accept(ok[lo], v[lo], 0.05)} for k, v in Q.items()}
    res["error_upper95_space"] = {k: one_sided(k) for k in MODELS}
    res["by_space"] = {str(s): part(lo & (sp == s), "main") | {"frozen": 100 * float(ok[lo & (sp == s)].mean())} for s in S if (lo & (sp == s)).any()}
    p = 1 / (1 + np.exp(-c["main"][lo]))
    res["calibration"] = [{"n": len(b), "predicted": float(p[b].mean()), "observed": float(ok[lo][b].mean())} for b in np.array_split(np.argsort(p), 8)]
    L, V = res["low_frozen_minus"], res["main_against"]
    res["A"] = {"1": all(L[k]["delta_pp"] >= 2 and L[k]["ci95_space"][0] > 0 for k in N), "2": all(res["high_frozen_minus"][k]["ci95_space"][0] > -1 for k in N)}
    res["B"] = {"1": bool(T["main"]["error_pct"] <= 5), "2": T["main"]["accepted_pct"] >= 60, "3": all(V[k]["excess_smaller_pct"] >= 25 and V[k]["area_ci95_space"][1] < 0 for k in ("score", "refit")), "4": all(V[k]["accepts_more_pp"] >= 10 and V[k]["accepts_more_ci95_space"][0] > 0 for k in ("score", "refit"))}
    res["passed"] = {"A": all(res["A"].values()), "B": all(res["B"].values())}
    more, fewer = V["lead"]["accepts_more_ci95_space"][0] > 0 and res["B"]["1"], res["more_wrong_at_equal_coverage"]["lead"]["ci95_space"][0] > 0
    res["wording_several_signals"] = "better than the lead alone" if more and fewer else "accepts more under the same calibration" if more else "gain over the lead alone not confirmed"
    (OUT / "result.json" if name is None else HERE / f"results/final/try_{name}.json").write_text(json.dumps(res, indent=1, default=lambda v: v.item()), encoding="utf-8")
    show = lambda v: {k: show(x) for k, x in v.items()} if isinstance(v, dict) else [show(x) for x in v] if isinstance(v, list) else round(float(v), 2) if isinstance(v, (float, np.floating)) else v
    for k, v in show(res).items():
        print(f"== {k}", *(f"\n   {a}: {b}" for a, b in v.items()) if isinstance(v, dict) else [v])


if __name__ == "__main__":
    arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    main(arg("--try"), arg("--rules", OUT / "freeze.json"))
