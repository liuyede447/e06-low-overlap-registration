"""Judgement of V3. Rules: results/plan.md. Usage: python -W ignore scripts/v3_report.py [--try]

--try runs the code on the stored V2 pairs (exploratory, judges nothing) and writes results/try.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]
OLD, FUNNEL = H.parent / "2026-12-11_registration-accept", H.parent / "2026-12-10_candidate-funnel"
sys.path[:0] = [str(H / "scripts"), str(OLD / "scripts"), str(FUNNEL / "scripts")]
NATIVE, MODELS, LAST = ("turbo_IN", "turbo_MAE", "turbo_MSE", "sc2pcr", "hypergct", "line"), ("main", "refit", "lead", "score"), -1e9


def trust(v, rule):
    """Log-odds that the pose is right: logistic model on the inputs and their hinges (no knots: linear)."""
    x = [np.asarray(v[k], float) for k in rule["inputs"]]
    B = x + [np.maximum(a - k, 0) for a, q in zip(x, rule.get("knots", [])) for k in q]
    return sum(w * (b - m) / s for b, m, s, w in zip(B, rule["mean"], rule["std"], rule["weights"])) + rule["intercept"]


def read(trying):
    R = []
    for p in sorted((OLD / "results/v2/pairs" if trying else H / "results/pairs").glob("*.npz")):
        with np.load(p) as z:
            r = {k: z[k] for k in z.files}
        if trying:
            from make_split import space
            r |= {"scene": space(str(r["scene"])), "building": str(r["scene"]).split("-")[1][:8], "overlap": 0.2, "suspect": False}
        R.append(r)
    return R


def main(trying):
    from round2 import NAMES, RUN, feats, load
    from signals_report import accept, area, errors_in_top, excess
    from supplement import arrays, masked, train_dense, train_hard
    from v3 import rules
    R = read(trying)
    frozen = None if trying else json.loads((H / "results/freeze.json").read_text(encoding="utf-8"))
    assert trying or len(R) == frozen["pairs"]
    rule, first = rules() if trying else frozen["rules"], json.loads((OLD / "results/v2/freeze.json").read_text(encoding="utf-8"))["rules"]
    sp, house, lo = (np.array([f(r) for r in R]) for f in (lambda r: str(r["scene"]), lambda r: str(r["building"]), lambda r: str(r["dataset"]) == "lo"))
    ov, suspect = np.array([float(r["overlap"]) for r in R]), np.array([bool(r["suspect"]) for r in R])
    valid = np.array([np.isfinite(r["pose"]).all() for r in R])
    AD = [arrays(r) for r in load(RUN) if r["dataset"] == "dev_lo"]
    wd, (th, wh), L = train_dense(AD), train_hard(AD), []
    for r, v in zip(R, valid):
        x, ok = feats(r["bij"], r["e"], NAMES), r["ok1"]
        m, okm = masked({"X": x, "conflict": r["e"][:, 2] + r["e"][:, 7], "ok": ok}, th)
        L.append({"frozen": bool(r["ok"]) and v, "hard": okm[(m @ wh).argmax()], "support": ok[r["bij"].argmax()], "no_support": ok[(x[:, 1:] @ wd).argmax()], "pool72": ok.any(), "regscorer_same_pool": ok[r["reg"].argmax()]} | {f"{n}_{w}": r[f"native_{w}"][i] for i, n in enumerate(NATIVE) for w in ("raw", "refined")})
    rec = {k: np.array([h[k] for h in L], float) for k in L[0]}
    ok = rec["frozen"]
    V = {k: np.array([float(r[k]) for r in R]) for k in rule["main"]["inputs"]}
    score = np.array([float(r["score"]) for r in R])
    rate = np.clip(np.array([float(r["reg"][int(r["best"])]) for r in R]), 1e-7, 1 - 1e-7)
    raw = {k: score if k == "score" else trust(V, rule[k]) for k in MODELS} | {"v2 model": trust(V, first["main"]), "regscorer": np.log(rate / (1 - rate))}
    missing = {"pose": int((~valid).sum())} | {k: int((~np.isfinite(v)).sum()) for k, v in raw.items()}
    c = {k: np.where(valid & np.isfinite(v), v, LAST) for k, v in raw.items()}
    A = {k: c[k] >= rule[k]["threshold"] for k in MODELS} | {"v2 model": c["v2 model"] >= first["main"]["threshold"]}
    bad, every = 1 - ok, np.ones(len(ok), bool)

    def ci(f, m, unit=house):  # the plan resamples buildings
        U, g = np.unique(unit[m]), np.random.default_rng(2026)
        ix = [np.flatnonzero(m & (unit == u)) for u in U]
        q = np.array([f(np.concatenate([ix[j] for j in g.integers(0, len(U), len(U))])) for _ in range(10000)])
        return np.nanquantile(q, [0.025, 0.975]).tolist()

    def versus(k, m, unit=house):
        d = 100 * (ok - rec[k])
        return {"delta_pp": float(d[m].mean()), "ci95": ci(lambda u: d[u].mean(), m, unit), "better": int((d[m] > 0).sum()), "worse": int((d[m] < 0).sum())}

    def part(k, m):
        a = m & A[k]
        return {"n": int(m.sum()), "wrong": int(bad[m].sum()), "accepted": int(a.sum()), "accepted_pct": 100 * float(a.sum() / m.sum()), "accepted_wrong": int(bad[a].sum()), "error_pct": 100 * float(bad[a].mean()) if a.any() else float("nan"), "excess": excess(ok[m], c[k][m]), "best_possible_at_5pct": accept(ok[m], c[k][m], 0.05)}

    def wrong(k, m, unit=house):
        return ci(lambda u: 100 * bad[u][A[k][u]].mean() if A[k][u].any() else np.nan, m, unit)

    def upper(k, m):
        U, g = np.unique(house[m]), np.random.default_rng(2026)
        ix = [np.flatnonzero(m & A[k] & (house == u)) for u in U]
        q = [np.concatenate([ix[j] for j in g.integers(0, len(U), len(U))]) for _ in range(10000)]
        n, e = int((m & A[k]).sum()), int(bad[m & A[k]].sum())
        return float(max(np.quantile([100 * bad[u].mean() for u in q if len(u)], 0.95), 100 * beta.ppf(0.95, e + 1, n - e))) if n else None

    N = [f"{n}_{v}" for n in NATIVE for v in ("raw", "refined")]
    res = {"pairs": [int(lo.sum()), int((~lo).sum())], "spaces": len(np.unique(sp)), "buildings": len(np.unique(house)), "missing": missing,
           "recall low/high": {k: [100 * v[lo].mean(), 100 * v[~lo].mean()] for k, v in rec.items()},
           "low: frozen minus": {k: versus(k, lo) for k in N + ["regscorer_same_pool", "hard", "support", "no_support"]},
           "high: frozen minus": {k: versus(k, ~lo) for k in N + ["regscorer_same_pool"]} if (~lo).any() else {},
           "trust, low": {k: part(k, lo) | {"error_ci95": wrong(k, lo), "error_upper95": upper(k, lo)} for k in A},
           "trust, high": {k: part(k, ~lo) for k in A} if (~lo).any() else {}}
    T, gain = res["trust, low"], lambda k, u: 100 * (A["main"][u].astype(float) - A[k][u]).mean()
    res["main against"] = {k: {"excess_smaller_pct": 100 * (1 - T["main"]["excess"] / T[k]["excess"]) if T[k]["excess"] > 0 else 0.0, "area_ci95": ci(lambda u: area(ok[u], c["main"][u]) - area(ok[u], c[k][u]), lo), "accepts_more_pp": gain(k, lo), "accepts_more_ci95": ci(lambda u: gain(k, u), lo)} for k in MODELS[1:]}
    top = int(A["main"][lo].sum())
    res["wrong at the coverage of main"] = {k: errors_in_top(ok[lo], v[lo], top) for k, v in c.items()}
    def more_wrong(k, u):
        n = int(A["main"][u].sum())
        return 100 * (errors_in_top(ok[u], c[k][u], n) - errors_in_top(ok[u], c["main"][u], n)) / n if 0 < n <= (c[k][u] > LAST).sum() else np.nan

    res["more wrong at the coverage of main"] = {k: {"pp": more_wrong(k, np.flatnonzero(lo)), "ci95": ci(lambda u: more_wrong(k, u), lo)} for k in MODELS[1:]}
    res["regscorer checks the frozen pose"] = {"excess": excess(ok[lo], c["regscorer"][lo]), "best_possible_at_5pct": accept(ok[lo], c["regscorer"][lo], 0.05), "area main minus regscorer ci95": ci(lambda u: area(ok[u], c["main"][u]) - area(ok[u], c["regscorer"][u]), lo)}
    res["by space (low), reported only"] = {k: versus(k, lo, sp)["ci95"] for k in N} | {"error of main": wrong("main", lo, sp)}
    drop = [lo & (house != u) for u in np.unique(house[lo])]
    res["one building left out (low)"] = {"frozen minus line_refined, min and max": [f([100 * (ok - rec["line_refined"])[m].mean() for m in drop]) for f in (min, max)], "error of main, min and max": [f([part("main", m)["error_pct"] for m in drop]) for f in (min, max)]}
    clean = lo & ~suspect
    res["without suspect truth (low)"] = {"pairs": int(clean.sum()), "recall": {k: 100 * rec[k][clean].mean() for k in ["frozen"] + N}, "against the line": versus("line_refined", clean), "main": part("main", clean)}
    res["overlap"] = {g: {"frozen": 100 * ok[m].mean(), "line_refined": 100 * rec["line_refined"][m].mean(), "main": part("main", m)} for g, m in (("0.1-0.2", lo & (ov <= 0.2)), ("0.2-0.3", lo & (ov > 0.2))) if m.any()}
    res["each space (low)"] = {str(s): {"frozen": 100 * ok[lo & (sp == s)].mean(), "line_refined": 100 * rec["line_refined"][lo & (sp == s)].mean()} | {k: v for k, v in part("main", lo & (sp == s)).items() if k in ("n", "accepted", "accepted_wrong")} for s in np.unique(sp[lo])}
    Lw, Hi, M = res["low: frozen minus"], res["high: frozen minus"], res["main against"]
    word = lambda q, better, worse: better if q[0] > 0 else worse if q[1] < 0 else "no difference confirmed"
    res["wording, regscorer"] = {"choosing": word(Lw["regscorer_same_pool"]["ci95"], "ours is more accurate", "the learned score is more accurate"), "finding errors": word(res["regscorer checks the frozen pose"]["area main minus regscorer ci95"], "the learned score is better", "ours is better")}
    more, fewer = M["lead"]["accepts_more_ci95"][0] > 0 and T["main"]["error_pct"] <= 5, res["more wrong at the coverage of main"]["lead"]["ci95"][0] > 0
    res["wording, several signals"] = "better than the lead alone" if more and fewer else "accepts more under the same calibration" if more else "gain over the lead alone not confirmed"
    res["A"] = {"1": all(Lw[k]["delta_pp"] >= 2 and Lw[k]["ci95"][0] > 0 for k in N), "2": bool(Hi) and all(Hi[k]["ci95"][0] > -1 for k in N)}  # no high-overlap pair: not passed
    res["B"] = {"1": bool(T["main"]["error_pct"] <= 5), "2": bool(T["main"]["accepted_pct"] >= 60), "3": all(M[k]["excess_smaller_pct"] >= 25 and M[k]["area_ci95"][1] < 0 for k in ("score", "refit")), "4": all(M[k]["accepts_more_pp"] >= 10 and M[k]["accepts_more_ci95"][0] > 0 for k in ("score", "refit"))}
    res["passed"] = {"A": all(res["A"].values()), "B": all(res["B"].values())}
    if not trying:
        import hashlib
        res["freeze"] = hashlib.sha256((H / "results/freeze.json").read_bytes()).hexdigest()
        assert all(str(r["freeze"]) == res["freeze"] for r in R), "a pair was run under another freeze"
    dst, text = H / f"results/{'try' if trying else 'result'}.json", json.dumps(res, indent=1, default=lambda v: v.item())
    if trying or not dst.exists():
        dst.write_text(text, encoding="utf-8")
    else:  # the formal result is written once; judging again may only confirm it
        same = json.dumps(json.loads(text)) == json.dumps(json.loads(dst.read_text(encoding="utf-8")))  # as text, so that a missing value equals itself
        assert same, "judging again gives another result"
        print("equal to the stored result.json, which is left untouched")
    show = lambda v: {k: show(x) for k, x in v.items()} if isinstance(v, dict) else [show(x) for x in v] if isinstance(v, (list, tuple)) else round(float(v), 2) if isinstance(v, (float, np.floating)) else v
    for k, v in show(res).items():
        print(f"== {k}", *(f"\n   {a}: {b}" for a, b in v.items()) if isinstance(v, dict) else [v])


if __name__ == "__main__":
    main("--try" in sys.argv)
