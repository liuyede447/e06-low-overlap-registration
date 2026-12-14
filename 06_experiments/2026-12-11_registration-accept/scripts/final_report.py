"""Judgement of the final test. Rules: results/v2/plan.md, section on the final test.

Usage: python scripts/final_report.py --part locked | used
locked: judged on the four locked scenes, plus the totals over all eight. used: the same code on the rehearsal scenes; judges nothing.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from reliable_score import trust
from signals_report import accept, errors_in_top, excess

F, NATIVE, KINDS, LAST = HERE / "results/final", ("turbo_IN", "turbo_MAE", "turbo_MSE", "sc2pcr", "hypergct", "line"), ("fpfh", "fcgf", "predator"), -1e9
ROWS = [f"{n}_{v}" for n in NATIVE for v in ("raw", "refined")]
RULES = json.loads((HERE / "results/v2/freeze.json").read_text(encoding="utf-8"))["rules"]
COUNT = {"used": (876, 845), "locked": (905, 778)}  # pairs of 3DLoMatch and 3DMatch in the archive


def read(part, kind):
    R = []
    for p in sorted((F / f"{part}_{kind}").glob("*.npz")):
        with np.load(p) as z:
            g = np.clip(float(z["reg"][int(z["best"])]), 1e-7, 1 - 1e-7)
            v = {k: float(z[k]) for k in RULES["main"]["inputs"]} | {"reg_of_frozen": float(np.log(g / (1 - g)))}
            valid = bool(np.isfinite(z["pose"]).all())
            r = {"scene": str(z["scene"]), "low": str(z["dataset"]) == "lo", "key": f"{z['dataset']}/{z['scene']}/{'+'.join(map(str, z['pair']))}", "frozen": bool(z["ok"]) and valid, "regscorer": bool(z["ok1"][z["reg"].argmax()]), "pool72": bool(z["ok1"].any())}
            r |= {f"{n}_{w}": bool(z[f"native_{w}"][i]) for i, n in enumerate(NATIVE) for w in ("raw", "refined")}
            s = {"score": float(z["score"]), "regscorer_score": v["reg_of_frozen"]} | {k: trust(v, RULES[k]) for k in ("main", "refit", "lead", "with_regscorer")}
            R.append(r | {f"c_{k}": x if valid and np.isfinite(x) else LAST for k, x in s.items()})
    return {k: np.array([r[k] for r in R]) for k in R[0]} if R else None


def recalls(D, m):
    return {k: round(100 * float(D[k][m].mean()), 2) for k in ("frozen", "regscorer", "pool72", *ROWS)}


def judge(D, expect):
    low, S = D["low"], np.unique(D["scene"])
    assert (int(low.sum()), int((~low).sum())) == expect and len(S) == 4, (int(low.sum()), int((~low).sum()), len(S))
    f = D["frozen"].astype(float)
    by = {s: {k: 100 * float((f - D[k])[low & (D["scene"] == s)].mean()) for k in (*ROWS, "regscorer")} for s in S}
    lo, hi = ({k: 100 * float((f - D[k])[m].mean()) for k in (*ROWS, "regscorer")} for m in (low, ~low))
    g, ix = np.random.default_rng(2026), {}
    for i in np.flatnonzero(low):  # fragments: pairs that share their first cloud, within-scene spread only
        ix.setdefault(D["key"][i].rsplit("+", 1)[0], []).append(i)
    ix = [np.array(v) for v in ix.values()]
    B = [np.concatenate([ix[j] for j in g.integers(0, len(ix), len(ix))]) for _ in range(5000)]
    res = {"recall_low": recalls(D, low), "recall_high": recalls(D, ~low), "low_minus": lo, "high_minus": hi, "by_scene_low_minus": by, "recall_by_scene_low": {s: recalls(D, low & (D["scene"] == s)) for s in S},
           "ci95_fragments_low": {k: np.quantile([100 * (f - D[k])[u].mean() for u in B], [0.025, 0.975]).tolist() for k in (*ROWS, "regscorer")}}
    res["A"] = {"low at least 2.0 above every row": all(lo[k] >= 2 for k in ROWS), "no scene below any row": all(by[s][k] >= 0 for s in S for k in ROWS), "high at least -0.5": all(hi[k] >= -0.5 for k in ROWS)}
    res["A_holds"] = all(res["A"].values())
    return res


def trusted(D, m):
    ok, out = D["frozen"][m].astype(float), {}
    n = int((D["c_main"][m] >= RULES["main"]["threshold"]).sum())
    for k in ("main", "refit", "lead", "score", "regscorer_score", "with_regscorer"):
        c, r = D[f"c_{k}"][m], {}
        if k in RULES and "threshold" in RULES[k]:
            a = c >= RULES[k]["threshold"]
            r = {"accepted_pct": 100 * float(a.mean()), "accepted": int(a.sum()), "accepted_wrong": int((1 - ok[a]).sum()), "error_pct": 100 * float(1 - ok[a].mean()) if a.any() else None}
        out[k] = r | {"excess": excess(ok, c), "best_possible_at_5pct": accept(ok, c, 0.05), "wrong_when_accepting_as_many_as_main": errors_in_top(ok, c, n) if (c > LAST).sum() >= n else None}
    return out


def main(part):
    res, E, other = {}, {k: read(part, k) for k in KINDS}, {k: read("used", k) for k in KINDS} if part == "locked" else {}
    for k, D in E.items():
        if D is None or part == "used" and len(D["low"]) < sum(COUNT[part]):  # a rehearsal may still be running
            continue
        res[k] = judge(D, COUNT[part]) | {"trust_low": trusted(D, D["low"]), "trust_high": trusted(D, ~D["low"]), "trust_low_by_scene": {s: trusted(D, D["low"] & (D["scene"] == s))["main"] for s in np.unique(D["scene"])}}
        if other.get(k) is not None:
            U = {q: np.concatenate([D[q], other[k][q]]) for q in D}
            assert (int(U["low"].sum()), int((~U["low"]).sum())) == (1781, 1623)
            res[k]["all_eight_scenes"] = {"recall_low": recalls(U, U["low"]), "recall_high": recalls(U, ~U["low"]), "trust_low": trusted(U, U["low"]), "trust_high": trusted(U, ~U["low"])}
    t = res["fpfh"]["trust_low"]["main"]
    v = {"A": {k: res[k]["A_holds"] for k in res}, "B": {"error at most 5.0": bool(t["accepted"] and t["error_pct"] <= 5), "accepts at least 50": t["accepted_pct"] >= 50}}
    two = [res[k] for k in ("fpfh", "fcgf") if k in res]
    d = [r["low_minus"]["regscorer"] for r in two]
    each = all(sum(x["regscorer"] >= 0 for x in r["by_scene_low_minus"].values()) >= 3 for r in two)
    v["regscorer"] = "higher on these scenes" if len(d) == 2 and min(d) > 0 and each else "learned scoring higher" if len(d) == 2 and max(d) < 0 else "difference not confirmed"
    res["verdict"] = v
    out = F / ("result.json" if part == "locked" else "rehearsal.json")
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k in KINDS:
        if k in res:
            r = res[k]
            print(f"== {k}\n  low  {r['recall_low']}\n  high {r['recall_high']}\n  A {r['A']}")
            print("  by scene, smallest margin:", {s[:22]: round(min(x[q] for q in ROWS), 2) for s, x in r["by_scene_low_minus"].items()}, " RegScorer:", {s[:22]: round(x["regscorer"], 2) for s, x in r["by_scene_low_minus"].items()})
            for q, x in r["trust_low"].items():
                print("  trust", q, {a: None if b is None else round(b, 2) for a, b in x.items()})
    print("verdict", v)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--part") + 1])
