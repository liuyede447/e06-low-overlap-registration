"""k* of the strengthened hard-threshold control on the same pools as kstar_rigor.py (user request 2026-12-13).
Rule = candidate-funnel supplement.py `hard_same_visibility`, as used for V2's same-pool "hard": candidates whose
two-way free-space conflict <= th (all if none), then argmax of fitted weights on log support and log overlap;
th and weights by train_hard on the development low-overlap pools (in-sample for dev, out-of-sample for V1).
Same inputs as the frozen method (full clouds, sensor origin). line_fine's own selection (SVC, normal/Fisher terms,
own 72 pool) is not stored per candidate and cannot be evaluated on these pools without the GPU.
Usage: python -I scripts/kstar_hard.py"""
import csv, json, math, sys, warnings
from pathlib import Path
import numpy as np
import statsmodels.api as sm

warnings.simplefilter("ignore")
H = Path(__file__).resolve().parents[1]; E = H.parent; F = E / "candidate_selection"
sys.path.insert(0, str(F / "scripts"))
from supplement import arrays, masked, train_hard  # noqa: E402
from pool_selection import load, feats, NAMES  # noqa: E402

SEED, NB = 20261213, 2000
meta = {(r["set"], r["id"]): r for r in csv.DictReader(open(H / "results/pairs_k.csv", encoding="utf-8"))}
fixd = {r["id"]: r for r in csv.DictReader(open(E / "2026-12-13_truth-support-fix/results/stages_fix_pairs.csv", encoding="utf-8"))}
W0 = json.loads((F / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]; w0 = np.array([W0[n] for n in NAMES])
D = [r for r in load("development") if r["dataset"] == "dev_lo"]; V = [r for r in load("v1") if r["dataset"] == "lo"]
th, wh = train_hard([arrays(r) for r in D])


def pick(b, e, ok):
    a = {"X": feats(b, e, NAMES), "conflict": e[:, 2] + e[:, 7], "ok": ok}
    X, okm = masked(a, th)
    return {"hard": bool(okm[int((X @ wh).argmax())]), "full": bool(ok[int((a["X"] @ w0).argmax())]), "support": bool(ok[int(b.argmax())])}


pools = {"dev_natural": [], "V1_natural": [], "dev_injected": []}
for tag, R in (("dev", D), ("V1", V)):
    for r in R:
        b, e, ok = r["main_bij"][:72].astype(float), r["main_e"][:72].astype(float), r["main_ok1"][:72].astype(bool)
        m = meta[(tag, r["id"])]
        if ok.any():
            pools[f"{tag}_natural"].append({"id": r["id"], "k": int(m["k"]), "space": m["space"], **pick(b, e, ok)})
        if tag == "dev":
            with np.load(F / "results/stages/inject" / f"{r['id']}.npz") as q:
                b, e, ok = q["bij"].astype(float), q["e"].astype(float), q["ok"].astype(bool).copy()
                s = int(b.argmin()); b[s] = float(fixd[r["id"]]["truth_support_polar"]); e[s] = q["inj_e"][1]; ok[s] = bool(q["inj_ok"][1])
            pools["dev_injected"].append({"id": r["id"], "k": int(m["k"]), "space": m["space"], **pick(b, e, ok)})


def kstar(rows, n):
    y = np.array([float(r[n]) for r in rows]); k = np.log1p([r["k"] for r in rows])
    if y.min() == y.max(): return math.inf
    try:
        a, b = sm.Logit(y, sm.add_constant(k)).fit(disp=0, maxiter=200).params
        return float(np.expm1((math.log(9) - a) / b)) if b > 0 else math.inf
    except Exception:
        return math.nan


res = {"hard_rule": {"threshold": th, "weights_log_support_log_overlap": [round(float(x), 4) for x in wh], "trained_on": "dev_lo 653 pools (development)"}}
for name, rows in pools.items():
    spaces = sorted({r["space"] for r in rows}); by = {s: [r for r in rows if r["space"] == s] for s in spaces}
    rng = np.random.default_rng(SEED); boot = {n: [] for n in ("support", "hard", "full")}
    for _ in range(NB):
        rr = [r for i in rng.choice(len(spaces), len(spaces)) for r in by[spaces[i]]]
        for n in boot: boot[n].append(kstar(rr, n))
    R = {"pairs": len(rows), "accuracy_%": {n: round(100 * np.mean([r[n] for r in rows]), 1) for n in boot}}
    for n in boot:
        v = np.array(boot[n]); fin = v[np.isfinite(v)]
        loso = [kstar([r for r in rows if r["space"] != s], n) for s in spaces]
        R[n] = {"k_star": round(kstar(rows, n), 1), "boot_95": np.round(np.quantile(fin, [.025, .975]), 1).tolist(), "loso_range": [round(min(loso), 1), round(max(loso), 1)]}
    lo_h, hi_h = R["hard"]["boot_95"]; lo_f, hi_f = R["full"]["boot_95"]
    R["hard_full_intervals_overlap"] = bool(lo_h <= hi_f and lo_f <= hi_h)
    R["hard_vs_full_pairs"] = {"full_only": sum(r["full"] and not r["hard"] for r in rows), "hard_only": sum(r["hard"] and not r["full"] for r in rows)}
    band = [r for r in rows if 20 <= r["k"] < 70]
    R["weak_band_20_69_accuracy_%"] = {n: round(100 * np.mean([r[n] for r in band]), 1) for n in boot} | {"pairs": len(band)}
    res[name] = R
(H / "results/kstar_hard.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
