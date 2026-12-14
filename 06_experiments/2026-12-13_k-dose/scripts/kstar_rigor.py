"""k* rigour (rules: ../plan_kstar.md, written before this run). Natural pools (dev and V1, pairs whose frozen 72 pool
holds a correct candidate) and the injected development pool (refined truth, support at the nearest rotation).
Seven frozen-weight rules; logistic k*, space-cluster bootstrap, leave-one-space-out, weak-band McNemar, Shapley split.
Usage: python -I scripts/kstar_rigor.py"""
import csv, itertools, json, math, sys, warnings
from pathlib import Path
import numpy as np
import statsmodels.api as sm
from scipy.stats import binomtest

warnings.simplefilter("ignore")
H = Path(__file__).resolve().parents[1]; E = H.parent; F = E / "2026-12-10_candidate-funnel"
W0 = json.loads((F / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]; w0 = np.array([W0["lbij"], W0["lov10"], W0["free"]])
TERMS = ("support", "overlap", "conflict")
RULES = {"support": (1, 0, 0), "overlap": (0, 1, 0), "conflict": (0, 0, 1), "support+overlap": (1, 1, 0), "support+conflict": (1, 0, 1),
         "overlap+conflict": (0, 1, 1), "full": (1, 1, 1)}
SEED, NB, BAND = 20261213, 2000, (20, 70)
meta = {(r["set"], r["id"]): r for r in csv.DictReader(open(H / "results/pairs_k.csv", encoding="utf-8"))}
fixd = {r["id"]: r for r in csv.DictReader(open(E / "2026-12-13_truth-support-fix/results/stages_fix_pairs.csv", encoding="utf-8"))}


def X(b, e):
    return np.stack([np.log(np.maximum(b, .3)), np.log(e[:, 1] + .02) + np.log(e[:, 6] + .02), e[:, 2] + e[:, 7]], 1) * w0


def picks(b, e, ok):
    x = X(b, e); return {n: bool(ok[int((x @ np.array(m, float)).argmax())]) for n, m in RULES.items()} | {"random": float(ok.mean())}


pools = {"dev_natural": [], "V1_natural": [], "dev_injected": []}
for run, ds, tag in (("round2b", "dev_lo", "dev"), ("v1", "lo", "V1")):
    for p in sorted((F / f"results/{run}/pairs").glob("*.npz")):
        with np.load(p) as z:
            if str(z["dataset"]) != ds: continue
            b, e, ok = z["main_bij"][:72].astype(float), z["main_e"][:72].astype(float), z["main_ok1"][:72].astype(bool)
        m = meta[(tag, p.stem)]
        if ok.any():
            pools[f"{tag}_natural"].append({"id": p.stem, "k": int(m["k"]), "space": m["space"], **picks(b, e, ok)})
        if tag == "dev":
            with np.load(F / "results/stages/inject" / p.name) as q:
                b, e, ok = q["bij"].astype(float), q["e"].astype(float), q["ok"].astype(bool).copy()
                s = int(b.argmin()); b[s] = float(fixd[p.stem]["truth_support_polar"]); e[s] = q["inj_e"][1]; ok[s] = bool(q["inj_ok"][1])
            pools["dev_injected"].append({"id": p.stem, "k": int(m["k"]), "space": m["space"], **picks(b, e, ok)})


def kstar_of(rows):
    k = np.log1p([r["k"] for r in rows]); out = {}
    for n in RULES:
        y = np.array([float(r[n]) for r in rows])
        if y.min() == y.max(): out[n] = math.inf; continue
        try:
            a, b = sm.Logit(y, sm.add_constant(k)).fit(disp=0, maxiter=200).params
            out[n] = float(np.expm1((math.log(9) - a) / b)) if b > 0 else math.inf
        except Exception:
            out[n] = math.nan
    return out


def shapley(rows):
    acc = {frozenset(t for t, on in zip(TERMS, m) if on): np.mean([r[n] for r in rows]) for n, m in RULES.items()}
    acc[frozenset()] = np.mean([r["random"] for r in rows])
    val = {t: 0.0 for t in TERMS}
    for order in itertools.permutations(TERMS):
        cur = frozenset()
        for t in order:
            val[t] += (acc[cur | {t}] - acc[cur]) / 6; cur = cur | {t}
    return {"accuracy_%": {(" + ".join(sorted(k)) or "random"): round(100 * v, 1) for k, v in acc.items()}, "shapley_pp": {t: round(100 * v, 1) for t, v in val.items()}}


def mcnemar(rows, a="full", b="support"):
    x = sum(r[a] and not r[b] for r in rows); y = sum(r[b] and not r[a] for r in rows)
    return {"pairs": len(rows), f"{a}_only": x, f"{b}_only": y, "acc_%": [round(100 * np.mean([r[a] for r in rows]), 1), round(100 * np.mean([r[b] for r in rows]), 1)],
            "exact_p": round(binomtest(x, x + y).pvalue, 5) if x + y else None}


res = {}
for name, rows in pools.items():
    spaces = sorted({r["space"] for r in rows}); by = {s: [r for r in rows if r["space"] == s] for s in spaces}
    est = kstar_of(rows); rng = np.random.default_rng(SEED); boot = {n: [] for n in RULES}
    for _ in range(NB):
        rr = [r for i in rng.choice(len(spaces), len(spaces)) for r in by[spaces[i]]]
        for n, v in kstar_of(rr).items(): boot[n].append(v)
    loso = {s: kstar_of([r for r in rows if r["space"] != s]) for s in spaces}
    band = [r for r in rows if BAND[0] <= r["k"] < BAND[1]]
    R = {"pairs": len(rows), "spaces": len(spaces), "k_star": {}}
    for n in RULES:
        v = np.array(boot[n]); fin = v[np.isfinite(v)]
        R["k_star"][n] = {"est": round(est[n], 1) if math.isfinite(est[n]) else "none", "boot_95": np.round(np.quantile(fin, [.025, .975]), 1).tolist() if len(fin) > 50 else None,
                          "boot_draws_without_k_star": int((~np.isfinite(v)).sum()),
                          "loso_range": [round(min(x[n] for x in loso.values()), 1), round(max(x[n] for x in loso.values()), 1)]}
    R["loso_full_below_support_in_every_fold"] = all(x["full"] < x["support"] for x in loso.values())
    R["boot_full_upper_below_support_lower"] = bool(R["k_star"]["full"]["boot_95"] and R["k_star"]["support"]["boot_95"] and R["k_star"]["full"]["boot_95"][1] < R["k_star"]["support"]["boot_95"][0])
    R["weak_band_20_69"] = {"mcnemar_full_vs_support": mcnemar(band), **shapley(band)}
    R["all_pairs"] = {"mcnemar_full_vs_support": mcnemar(rows), **shapley(rows)}
    R["by_bin_accuracy_%"] = {lab: {n: round(100 * np.mean([r[n] for r in rows if lo <= r["k"] < hi]), 1) for n in ("support", "overlap", "conflict", "full")} | {"pairs": sum(lo <= r["k"] < hi for r in rows)}
                              for lo, hi, lab in ((0, 20, "k<20"), (20, 35, "20-34"), (35, 70, "35-69"), (70, 10**9, ">=70")) if any(lo <= r["k"] < hi for r in rows)}
    res[name] = R

v1, dv = res["V1_natural"], res["dev_natural"]
c1 = v1["weak_band_20_69"]["mcnemar_full_vs_support"]
crit = {"1_V1_weak_band_full_beats_support_p<0.05": bool(c1["exact_p"] is not None and c1["exact_p"] < .05 and c1["full_only"] > c1["support_only"]),
        "2_V1_kstar_full_below_support_CI_separated": bool(v1["boot_full_upper_below_support_lower"]),
        "3_loso_full_below_support_dev_and_V1": bool(v1["loso_full_below_support_in_every_fold"] and dv["loso_full_below_support_in_every_fold"]),
        "4_dev_V1_same_sign_weak_band": bool(np.sign(dv["weak_band_20_69"]["mcnemar_full_vs_support"]["full_only"] - dv["weak_band_20_69"]["mcnemar_full_vs_support"]["support_only"])
                                             == np.sign(c1["full_only"] - c1["support_only"]))}
crit["verdict"] = "pass" if all(crit.values()) else ("fail" if not (crit["1_V1_weak_band_full_beats_support_p<0.05"] and crit["2_V1_kstar_full_below_support_CI_separated"]) else "partial")
res["criteria"] = crit
(H / "results/kstar_rigor.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v)), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
