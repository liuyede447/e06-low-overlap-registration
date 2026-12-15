"""True-match count k and failure, on the 1306 historical low-overlap pairs (rules: ../plan.md, written before this run).
A: per-bin table; B: logistic regression with space fixed effects and the matched comparison; C: truth support minus
best wrong support versus k on the development pairs, with k* for 90 % truth wins. Reads stored archives only.
Usage (single thread): python -I scripts/k_dose.py"""
import csv, json, sys, warnings
from pathlib import Path
import numpy as np
import statsmodels.api as sm
from scipy.stats import wilcoxon

H = Path(__file__).resolve().parents[1]; E = H.parent; R = E.parent; F = E / "candidate_selection"
sys.path[:0] = [str(F / "scripts")]
from make_split import space

W0 = json.loads((F / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]
w0 = np.array([W0["lbij"], W0["lov10"], W0["free"]]); K = 72
BINS = [(0, 10, "k<10"), (10, 20, "10-19"), (20, 35, "20-34"), (35, 70, "35-69"), (70, 10**9, ">=70")]
DEVFAIL = ["not_generated", "lost_at_nms384", "lost_at_irls384", "lost_at_nms72", "lost_at_dense72"]
SEED, NB = 20261213, 2000


def sub(n, i, k=5000):
    return np.arange(n) if n <= k else np.sort(np.random.default_rng(1000 + i).choice(n, size=k, replace=False))


def support(T, s, d, tau=.1):
    U, inv = np.unique(d, axis=0, return_inverse=True); inv = inv.ravel()
    r = np.linalg.norm(s @ T[:3, :3].T + T[:3, 3] - d, axis=1); w = np.clip((tau - r) / tau, 0, None) ** 2
    b = np.zeros(len(U)); np.maximum.at(b, inv, w); return float(b.sum())


def polar(G):
    """Nearest proper rotation for the stored 3x3 block (some development trans_gt rotations are not orthonormal)."""
    U, _, Vt = np.linalg.svd(G[:3, :3]); T = G.copy(); T[:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt; return T


def flat(P):
    if len(P) < 5:
        return np.nan
    v = np.linalg.eigvalsh(np.cov(P.T)); return float(v[0] / v.sum())


def score(b, e):
    lb = np.log(np.maximum(b, .3))
    return np.stack([lb, np.log(e[:, 1] + .02) + np.log(e[:, 6] + .02), e[:, 2] + e[:, 7]], 1) @ w0


def kbin(k):
    return next(n for lo, hi, n in BINS if lo <= k < hi)


# ---------------------------------------------------------------- per-pair table
rows = {(r["set"], r["id"]): r for r in csv.DictReader(open(E / "2026-12-12_evidence-ablation/results/pairs_1306.csv", encoding="utf-8"))}
P, mismatch = [], {"inject_ok_vs_development": 0, "inject_bij_vs_development": 0, "truth_support_recomputed_max_abs": 0.0}
for run, ds, tag, meta in (("development", "dev_lo", "dev", "dev_fpfh"), ("v1", "lo", "V1", "holdout_v1")):
    for p in sorted((F / f"results/{run}/pairs").glob("*.npz")):
        with np.load(p) as z:
            if str(z["dataset"]) != ds:
                continue
            b, e, ok = z["main_bij"][:K].astype(float), z["main_e"][:K].astype(float), z["main_ok1"][:K].astype(bool)
        c = rows[(tag, p.stem)]
        with np.load(R / "04_data/processed" / meta / f"{p.stem}.npz") as m:
            S, D, G = m["kpts_src"], m["kpts_dst"], m["trans_gt"].astype(float)
        j = sub(len(S), int(p.stem)); s, d = S[j].astype(float), D[j].astype(float)
        inl = np.linalg.norm(s @ G[:3, :3].T + G[:3, 3] - d, axis=1) < .1
        k = int(inl.sum()); assert k == int(c["inliers"]), (tag, p.stem, k, c["inliers"])
        r = {"set": tag, "id": p.stem, "space": c["space"], "overlap": float(c["overlap"]), "k": k, "bin": kbin(k),
             "success": c["full"] == "True", "class": c["class"], "stage_hits": c["stage_hits"],
             "flat_fragment": flat(s), "flat_inliers": flat(s[inl]) if k >= 5 else np.nan,
             "best_wrong_support": float(b[~ok].max()) if (~ok).any() else np.nan, "truth_support": support(polar(G), s, d),
             "gt_orthonormal_dev": float(np.abs(G[:3, :3].T @ G[:3, :3] - np.eye(3)).max())}
        if tag == "dev":
            with np.load(F / "results/stages/inject" / f"{p.stem}.npz") as q:
                qb, qe, qok, ib, ie, iok = q["bij"].astype(float), q["e"].astype(float), q["ok"], q["inj_bij"].astype(float), q["inj_e"].astype(float), q["inj_ok"]
            mismatch["inject_ok_vs_development"] += int(not np.array_equal(qok, ok))
            mismatch["inject_bij_vs_development"] += int(not np.allclose(qb, b, atol=1e-3))
            mismatch["truth_support_recomputed_max_abs"] = max(mismatch["truth_support_recomputed_max_abs"], abs(ib[0] - r["truth_support"]))
            slot = int(qb.argmin())
            # amendment 1 (plan.md): the archived inj_bij[0:2] used the expanded residual formula on a non-orthonormal
            # stored rotation; main analysis replaces it by the direct support at the nearest rotation, archived kept as sensitivity
            for a, name in ((1, "inject_refined"), (0, "inject_raw")):
                for corr, suffix in ((True, ""), (False, "_archived")):
                    bb, ee, oo = qb.copy(), qe.copy(), qok.copy()
                    bb[slot], ee[slot], oo[slot] = (r["truth_support"] if corr else ib[a]), ie[a], iok[a]
                    r[name + suffix] = bool(oo[int(score(bb, ee).argmax())])
            r["truth_support_archived"] = float(ib[0])
            r["best_wrong_support_inject_pool"] = float(qb[~qok].max()) if (~qok).any() else np.nan
        r["dsupport"] = r["truth_support"] - r["best_wrong_support"]
        P.append(r)
assert sum(r["set"] == "dev" for r in P) == 653 and sum(r["set"] == "V1" for r in P) == 653
res = {"n_pairs": len(P), "archive_checks": mismatch}

# ---------------------------------------------------------------- A
def failtype(r):
    if r["success"]:
        return "success"
    return "misselected" if r["class"] == "in_pool_misselect" else r["class"]

A = {}
for tag in ("dev", "V1"):
    for _, _, b in BINS:
        g = [r for r in P if r["set"] == tag and r["bin"] == b]; f = [r for r in g if not r["success"]]
        t = {"pairs": len(g), "success": sum(r["success"] for r in g), "success_rate": round(100 * np.mean([r["success"] for r in g]), 1) if g else None}
        for ft in (DEVFAIL if tag == "dev" else ["no_correct_in_pool"]) + ["misselected"]:
            t[ft] = sum(failtype(r) == ft for r in g)
        if tag == "dev":
            for nm in ("inject_refined", "inject_raw", "inject_refined_archived"):
                t[nm + "_win_all_%"] = round(100 * np.mean([r[nm] for r in g]), 1) if g else None
                t[nm + "_win_failed_%"] = round(100 * np.mean([r[nm] for r in f]), 1) if f else None
                t[nm + "_win_failed_n"] = f"{sum(r[nm] for r in f)}/{len(f)}"
        A[f"{tag} {b}"] = t
res["A"] = A
ok_mono, share = {}, {}
for tag in ("dev", "V1", "all"):
    g = [r for r in P if tag == "all" or r["set"] == tag]; f = [r for r in g if not r["success"]]
    share[tag] = {"failures": len(f), "k<20": sum(r["k"] < 20 for r in f), "share_%": round(100 * np.mean([r["k"] < 20 for r in f]), 1)}
    if tag != "all":
        rates = [np.mean([r["success"] for r in g if r["bin"] == b]) for _, _, b in BINS]
        ok_mono[tag] = {"rates_%": [round(100 * x, 1) for x in rates], "non_decreasing": bool(all(x <= y for x, y in zip(rates, rates[1:])))}
crit1a = all(share[t]["share_%"] >= 80 for t in share); crit1b = all(v["non_decreasing"] for v in ok_mono.values())
res["criterion_1"] = {"failure_share_k<20": share, "monotone": ok_mono, "1a_pass": crit1a, "1b_pass": crit1b, "pass": crit1a and crit1b}

# ---------------------------------------------------------------- B: logistic regression
def design(rows, flatkey):
    sp = sorted({r["space"] for r in rows})
    X = np.column_stack([np.log1p([r["k"] for r in rows]), [r["overlap"] for r in rows], [r[flatkey] for r in rows]]
                        + [[r["space"] == s for r in rows] for s in sp[1:]]).astype(float)
    return sm.add_constant(X, has_constant="add"), np.array([r["success"] for r in rows], float), np.array([r["space"] for r in rows])

def logit_or(rows, flatkey, sd):
    sp = {}
    for r in rows: sp.setdefault(r["space"], []).append(r["success"])
    sep = sorted(s for s, v in sp.items() if all(v) or not any(v))
    use = [r for r in rows if r["space"] not in sep and np.isfinite(r[flatkey])]
    for r in use: r["_ov"], r["_fl"] = r["overlap"] / sd[0], r[flatkey] / sd[1]
    X, y, g = design([{**r, "overlap": r["_ov"], flatkey: r["_fl"]} for r in use], flatkey)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.Logit(y, X).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": np.unique(g, return_inverse=True)[1]})
    out = {"pairs_used": len(use), "spaces_used": len(sp) - len(sep), "separated_spaces_dropped": sep,
           "pairs_dropped_separation": sum(r["space"] in sep for r in rows), "pairs_dropped_missing": sum(r["space"] not in sep and not np.isfinite(r[flatkey]) for r in rows)}
    names = ["log(k+1)", "overlap_per_SD", "flatness_per_SD"]
    ci = fit.conf_int()
    rng, boot, fails, spaces = np.random.default_rng(SEED), [], 0, sorted({r["space"] for r in use})
    by = {s: [r for r in use if r["space"] == s] for s in spaces}
    for _ in range(NB):
        pick = rng.choice(len(spaces), len(spaces)); rr = []
        for n, i in enumerate(pick): rr += [{**r, "space": f"{spaces[i]}#{n}", "overlap": r["_ov"], flatkey: r["_fl"]} for r in by[spaces[i]]]
        Xb, yb, _ = design(rr, flatkey)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fb = sm.Logit(yb, Xb).fit(disp=0, maxiter=200)
            if not fb.mle_retvals.get("converged", True) or not np.all(np.isfinite(fb.params[1:4])) or np.abs(fb.params[1:4]).max() > 20:
                raise ValueError
            boot.append(fb.params[1:4])
        except Exception:
            fails += 1
    boot = np.array(boot); q = np.quantile(boot, [.025, .975], axis=0)
    for a, nm in enumerate(names):
        rob = np.exp(ci[a + 1]); bs = np.exp(q[:, a]); wide = rob if (rob[1] - rob[0]) >= (bs[1] - bs[0]) else bs
        out[nm] = {"OR": round(float(np.exp(fit.params[a + 1])), 3), "cluster_robust_95": np.round(rob, 3).tolist(),
                   "cluster_bootstrap_95": np.round(bs, 3).tolist(), "wider_95": np.round(wide, 3).tolist(), "contains_1": bool(wide[0] <= 1 <= wide[1])}
    out["bootstrap_failed_fits"] = fails
    return out

sd = (float(np.std([r["overlap"] for r in P])), float(np.nanstd([r["flat_fragment"] for r in P])))
sd_in = (sd[0], float(np.nanstd([r["flat_inliers"] for r in P])))
B = {"note": "OR for overlap and flatness per one SD over all 1306 pairs; flatness = smallest eigenvalue / sum (smaller = flatter)",
     "SD": {"overlap": round(sd[0], 4), "flat_fragment": round(sd[1], 5), "flat_inliers": round(sd_in[1], 5)},
     "main_fragment_flatness": logit_or(P, "flat_fragment", sd), "sensitivity_inlier_flatness_k>=5": logit_or(P, "flat_inliers", sd_in)}
m = B["main_fragment_flatness"]
res["B"] = B
res["criterion_2"] = {"overlap_contains_1": m["overlap_per_SD"]["contains_1"], "flatness_contains_1": m["flatness_per_SD"]["contains_1"],
                      "pass": m["overlap_per_SD"]["contains_1"] and m["flatness_per_SD"]["contains_1"]}

# matched comparison
mis = sorted([r for r in P if r["class"] == "in_pool_misselect"], key=lambda r: (r["k"], r["set"], r["id"]))
pool = {(r["set"], r["id"]): r for r in P if r["success"]}
pairs, unmatched = [], []
for r in mis:
    c = [s for s in pool.values() if s["set"] == r["set"] and s["space"] == r["space"] and abs(s["k"] - r["k"]) <= .2 * r["k"]]
    if not c:
        unmatched.append(f'{r["set"]}:{r["id"]}(k={r["k"]})'); continue
    s = min(c, key=lambda s: (abs(s["k"] - r["k"]), abs(s["overlap"] - r["overlap"]), s["id"]))
    del pool[(s["set"], s["id"])]; pairs.append((r, s))
def cmp(key):
    a = np.array([[r[key], s[key]] for r, s in pairs if np.isfinite(r[key]) and np.isfinite(s[key])])
    d = a[:, 0] - a[:, 1]
    p = float(wilcoxon(a[:, 0], a[:, 1]).pvalue) if np.any(d != 0) else None
    return {"pairs": len(a), "median_misselected": round(float(np.median(a[:, 0])), 4), "median_success": round(float(np.median(a[:, 1])), 4),
            "misselected_higher": int((d > 0).sum()), "misselected_lower": int((d < 0).sum()), "wilcoxon_p": None if p is None else round(p, 4)}
res["B_matched"] = {"misselected": len(mis), "matched": len(pairs), "unmatched": unmatched,
                    **{k: cmp(k) for k in ("k", "overlap", "flat_fragment", "flat_inliers", "best_wrong_support", "truth_support")}}
with open(H / "results/matched_pairs.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["set", "space", "misselected_id", "k_mis", "success_id", "k_succ"])
    for r, s in pairs: w.writerow([r["set"], r["space"], r["id"], r["k"], s["id"], s["k"]])

# ---------------------------------------------------------------- C
def kstar(rows, key):
    rows = [r for r in rows if r[key] is not None and not (isinstance(r[key], float) and np.isnan(r[key]))]
    def solve(rr):
        x = np.log1p([r["k"] for r in rr]); y = np.array([float(r[key] > 0) if key.startswith("dsupport") else float(r[key]) for r in rr])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = sm.Logit(y, sm.add_constant(x)).fit(disp=0, maxiter=200)
        a, b = f.params
        return float(np.expm1((np.log(9) - a) / b)) if b > 0 else np.inf
    est = solve(rows); spaces = sorted({r["space"] for r in rows}); rng = np.random.default_rng(SEED); bs = []
    by = {s: [r for r in rows if r["space"] == s] for s in spaces}
    for _ in range(NB):
        rr = [r for i in rng.choice(len(spaces), len(spaces)) for r in by[spaces[i]]]
        try: bs.append(solve(rr))
        except Exception: pass
    bs = np.array(bs); fin = bs[np.isfinite(bs)]
    return {"pairs": len(rows), "k_star": round(est, 1), "space_bootstrap_95": np.round(np.quantile(fin, [.025, .975]), 1).tolist() if len(fin) else None,
            "bootstrap_draws": len(bs), "draws_without_finite_k_star": int((~np.isfinite(bs)).sum())}

C = {}
for tag in ("dev", "V1"):
    g = [r for r in P if r["set"] == tag]; h = [r for r in g if np.isfinite(r["dsupport"])]
    C[tag] = {"pairs_without_wrong_candidate": len(g) - len(h),
              "by_bin": {b: {"pairs": len([r for r in h if r["bin"] == b]),
                             "truth_support_median": round(float(np.median([r["truth_support"] for r in h if r["bin"] == b])), 2),
                             "best_wrong_support_median": round(float(np.median([r["best_wrong_support"] for r in h if r["bin"] == b])), 2),
                             "dsupport_median": round(float(np.median([r["dsupport"] for r in h if r["bin"] == b])), 2),
                             "truth_support_wins_%": round(100 * np.mean([r["dsupport"] > 0 for r in h if r["bin"] == b]), 1)} for _, _, b in BINS},
              "k_star_support": kstar(h, "dsupport")}
C["dev"]["k_star_injected_truth_refined"] = kstar([r for r in P if r["set"] == "dev"], "inject_refined")
C["dev"]["k_star_injected_truth_raw"] = kstar([r for r in P if r["set"] == "dev"], "inject_raw")
C["dev"]["k_star_injected_truth_refined_archived_support"] = kstar([r for r in P if r["set"] == "dev"], "inject_refined_archived")
for r in P:
    if r["set"] == "dev": r["dsupport_archived"] = r["truth_support_archived"] - r["best_wrong_support"]
C["dev"]["k_star_support_archived_truth_support"] = kstar([r for r in P if r["set"] == "dev"], "dsupport_archived")
res["gt_rotation_check"] = {t: {"pairs_|RtR-I|>1e-4": sum(r["gt_orthonormal_dev"] > 1e-4 for r in P if r["set"] == t), "max": round(max(r["gt_orthonormal_dev"] for r in P if r["set"] == t), 6)} for t in ("dev", "V1")}
res["C"] = C

keep = ["set", "id", "space", "overlap", "k", "bin", "success", "class", "flat_fragment", "flat_inliers", "truth_support", "best_wrong_support", "dsupport", "inject_refined", "inject_raw", "truth_support_archived", "inject_refined_archived", "gt_orthonormal_dev"]
with open(H / "results/pairs_k.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keep); w.writeheader()
    for r in P: w.writerow({k: r.get(k, "") for k in keep})
(H / "results/k_dose.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v)), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
