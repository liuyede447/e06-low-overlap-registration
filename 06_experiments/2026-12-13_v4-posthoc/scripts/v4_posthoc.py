"""Post-hoc, descriptive only: V4 same-pool hard threshold flips, the 4 counter-examples, accepted errors,
and the V1/dev/V2 comparison. Scope and rules: ../分析范围.md (written before this run). Reads stored outputs only.
Usage (single thread): OMP_NUM_THREADS=1 python -I scripts/v4_posthoc.py"""
import csv, json, sys
from collections import Counter
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parents[1]; E = H.parent
V4 = E / "2026-12-12_scenefun3d-validation/results"; F = E / "2026-12-10_candidate-funnel"; PE = E / "2026-12-13_positive-evidence"
sys.path.insert(0, str(F / "scripts"))
from round2 import feats, NAMES  # noqa: E402  (frozen feature definition: lbij, lov10, free)

W = json.loads((F / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]; w0 = np.array([W[n] for n in NAMES])
R = json.loads((V4 / "result.json").read_text(encoding="utf-8"))
FZ = json.loads((V4 / "freeze.json").read_text(encoding="utf-8"))
SP = R["same pool"]; th = float(SP["threshold"]); wh = np.array(SP["hard_weights"], float)
KT = R["key test: frozen vs same-pool SVC-style hard threshold (protocol 11.9)"]; KB = KT["k by pair"]
ACC = R["accepted by pair"]["main"]
files = sorted((V4 / "pairs").glob("*.npz")); assert len(files) == 1124 == len(SP["indices"]) == len(KB) == len(ACC)


def trust(v, rule):  # copied from v4_report.trust (frozen), so that this script does not import the report
    x = [np.asarray(v[k], float) for k in rule["inputs"]]
    B = x + [np.maximum(a - k, 0) for a, q in zip(x, rule.get("knots", [])) for k in q]
    return sum(w * (b - m) / s for b, m, s, w in zip(B, rule["mean"], rule["std"], rule["weights"])) + rule["intercept"]


def err(P, G):
    U, _, Vt = np.linalg.svd(G[:3, :3]); Rg = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    c = np.clip((np.trace(P[:3, :3].T @ Rg) - 1) / 2, -1, 1)
    return round(float(np.degrees(np.arccos(c))), 2), round(float(np.linalg.norm(P[:3, 3] - G[:3, 3])), 3)


def classify(f, h, conf, d, fb):  # positive-evidence/plan.md rule b, E06 right / hard wrong
    if fb: return "全部未通过阈值"
    if conf[f] > th: return "截断（边界附近）" if conf[f] <= 2 * th else "截断"
    if d[2] > 0 and d[0] + d[1] <= 0: return "阈值内软冲突"
    return "支持/重叠权重差异"


def classify_rev(f, h, conf, d, fb):  # hard right / E06 wrong
    if fb: return "全部未通过阈值"
    if conf[f] > th: return "完整打分选了超阈值候选" + ("（边界附近）" if conf[f] <= 2 * th else "")
    if d[2] < 0 and d[0] + d[1] > 0: return "支持/重叠压过阈值内冲突"
    return "支持/重叠权重差异"


rows, check = [], Counter()
main_rule = FZ["rules"]["main"]
for i, p in enumerate(files):
    with np.load(p) as z:
        r = {k: z[k] for k in z.files}
    b, e, ok = r["bij"].astype(float), r["e"].astype(float), r["ok1"].astype(bool)
    X = feats(b, e, NAMES); conf = e[:, 2] + e[:, 7]
    f = int(r["best"]); check["best_is_argmax"] += int((X @ w0).argmax() == f)
    m = conf <= th; fb = not m.any(); m = m if m.any() else np.ones(len(m), bool)
    idx = np.flatnonzero(m); h_re = int(idx[(X[m][:, :2] @ wh).argmax()]); h = int(SP["indices"][i][0])
    check["hard_matches_archive"] += int(h_re == h)
    e06 = bool(r["ok"]); hard = bool(ok[h])
    G = r["truth"].astype(float); T1 = r["T1"].astype(float)
    d = (X[f] - X[h]) * w0
    v = {k: float(r[k]) for k in main_rule["inputs"]}
    row = dict(i=i, file=p.name, band=str(r["dataset"]), visit=str(r["scene"]), k=int(KB[i]), overlap=round(float(r["overlap"]), 3),
               motion_m=round(float(r["motion_m"]), 2), both_checkable=bool(r["both_checkable"]), suspect=bool(r["suspect"]),
               pool_ok=bool(ok.any()), n_ok=int(ok.sum()), e06_ok=e06, hard_ok=hard, e06_idx=f, hard_idx=h, fallback=fb,
               conf_e06=round(float(conf[f]), 4), conf_hard=round(float(conf[h]), 4),
               d_support=round(float(d[0]), 3), d_overlap=round(float(d[1]), 3), d_conflict=round(float(d[2]), 3),
               err_e06=err(T1[f], G), err_hard=err(T1[h], G), err_pose=err(r["pose"].astype(float), G),
               accepted=bool(ACC[i]), trust_minus_threshold=round(float(trust(v, main_rule) - main_rule["threshold"]), 3),
               lead=round(float(r["lead"]), 3), free=round(float(r["free"]), 4))
    row["reason"] = (classify(f, h, conf, d, fb) if e06 and not hard else classify_rev(f, h, conf, d, fb) if hard and not e06 else "")
    rows.append(row)

n = len(rows)
assert check["best_is_argmax"] == n, check
assert check["hard_matches_archive"] == n, check


def flips(sel):
    S = [x for x in rows if sel(x)]
    a = [x for x in S if x["e06_ok"] and not x["hard_ok"]]; c = [x for x in S if x["hard_ok"] and not x["e06_ok"]]
    net = Counter(); [net.update({x["visit"]: 1}) for x in a]; [net.update({x["visit"]: -1}) for x in c]
    tot = len(a) - len(c); lo = [tot - v for v in net.values()]
    return dict(pairs=len(S), e06_only=len(a), hard_only=len(c), both_ok=sum(x["e06_ok"] and x["hard_ok"] for x in S),
                pool_ok=sum(x["pool_ok"] for x in S),
                reasons_e06_only=dict(Counter(x["reason"] for x in a)), reasons_hard_only=dict(Counter(x["reason"] for x in c)),
                visits_with_flips=len(net), net_by_visit=dict(sorted(net.items(), key=lambda kv: -kv[1])),
                leave_one_visit_net_range=[min(lo), max(lo)] if lo else None,
                max_single_visit_share=round(max(net.values()) / tot, 3) if tot > 0 else None,
                k_e06_only=sorted(x["k"] for x in a), k_hard_only=sorted(x["k"] for x in c),
                hard_wrong_err_median=[float(np.median([x["err_hard"][0] for x in a])) if a else None, float(np.median([x["err_hard"][1] for x in a])) if a else None],
                conf_e06_in_e06_only=[x["conf_e06"] for x in a])


out = {"checks": dict(check, pairs=n), "threshold": th, "hard_weights": wh.tolist(),
       "low": flips(lambda x: x["band"] == "lo"), "high": flips(lambda x: x["band"] == "hi"),
       "weak_20_70": flips(lambda x: x["band"] == "lo" and 20 <= x["k"] < 70)}
for key, ref in (("low", KT["low overlap (primary line)"]), ("weak_20_70", KT["weak-evidence stratum 20 <= k < 70 (secondary)"])):
    assert (out[key]["e06_only"], out[key]["hard_only"]) == (ref["better"], ref["worse"]), (key, out[key]["e06_only"], ref)
assert out["weak_20_70"]["pairs"] == KT["weak-evidence stratum 20 <= k < 70 (secondary)"]["pairs"]
hf = R["high: frozen minus"]["hard"]; assert (out["high"]["e06_only"], out["high"]["hard_only"]) == (hf["better"], hf["worse"])

# k bands on low overlap: flips per band
bands = [(0, 10), (10, 20), (20, 35), (35, 70), (70, 10 ** 9)]
out["low_by_k"] = {f"{a}-{b if b < 10**9 else 'inf'}": flips(lambda x, a=a, b=b: x["band"] == "lo" and a <= x["k"] < b) for a, b in bands}
for v in out["low_by_k"].values():
    for key in ("net_by_visit", "conf_e06_in_e06_only", "k_e06_only", "k_hard_only"): v.pop(key)

# counter-examples and accepted errors
out["counter_examples_low"] = [x for x in rows if x["band"] == "lo" and x["hard_ok"] and not x["e06_ok"]]
acc_err = [x for x in rows if x["band"] == "lo" and x["accepted"] and not x["e06_ok"]]
out["accepted_errors_low"] = acc_err
out["accepted_errors_summary"] = dict(n=len(acc_err), accepted=sum(x["accepted"] for x in rows if x["band"] == "lo"),
                                      visits=dict(Counter(x["visit"] for x in acc_err)), pool_ok=sum(x["pool_ok"] for x in acc_err),
                                      hard_ok=sum(x["hard_ok"] for x in acc_err), both_checkable=sum(x["both_checkable"] for x in acc_err),
                                      suspect=sum(x["suspect"] for x in acc_err), trust_margin=[x["trust_minus_threshold"] for x in acc_err],
                                      k=[x["k"] for x in acc_err], overlap=[x["overlap"] for x in acc_err], err=[x["err_pose"] for x in acc_err])
acc_ok = [x for x in rows if x["band"] == "lo" and x["accepted"] and x["e06_ok"]]
out["accepted_correct_reference"] = dict(n=len(acc_ok), trust_margin_median=float(np.median([x["trust_minus_threshold"] for x in acc_ok])),
                                         k_median=float(np.median([x["k"] for x in acc_ok])), overlap_median=float(np.median([x["overlap"] for x in acc_ok])))

# solvable denominator on low overlap (descriptive)
lo = [x for x in rows if x["band"] == "lo"]; sol = [x for x in lo if x["pool_ok"]]
out["solvable_low"] = dict(pairs=len(sol), e06=sum(x["e06_ok"] for x in sol), hard=sum(x["hard_ok"] for x in sol),
                           e06_pct=round(100 * sum(x["e06_ok"] for x in sol) / len(sol), 2), hard_pct=round(100 * sum(x["hard_ok"] for x in sol) / len(sol), 2))

# V1 / dev from positive-evidence, V2 from p02 (success flags only)
pe = json.loads((PE / "results/p01_flip.json").read_text(encoding="utf-8"))
out["V1_dev_reference"] = {t: {k: pe[t][k] for k in ("pairs", "full_only", "hard_only", "delta_pp", "ci95_space", "reasons", "loso_net_range", "max_single_space_share")} for t in ("V1", "dev_loso", "dev_insample")}
v2 = [r for r in csv.DictReader(open(PE / "results/p02_pairs.csv", encoding="utf-8")) if r["set"] == "V2"]
fo = [r for r in v2 if r["full"] == "True" and r["hard"] == "False"]; ho = [r for r in v2 if r["hard"] == "True" and r["full"] == "False"]
out["V2_reference"] = dict(pairs=len(v2), full_only=len(fo), hard_only=len(ho), k_full_only=sorted(int(r["k"]) for r in fo), k_hard_only=sorted(int(r["k"]) for r in ho),
                           weak_20_70=[sum(20 <= int(r["k"]) < 70 for r in fo), sum(20 <= int(r["k"]) < 70 for r in ho)])

(H / "results").mkdir(exist_ok=True)
(H / "results/v4_posthoc.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
keys = list(rows[0])
with open(H / "results/v4_pairs_flips.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, keys); w.writeheader()
    [w.writerow(x) for x in rows if x["e06_ok"] != x["hard_ok"] or (x["accepted"] and not x["e06_ok"])]
print(json.dumps({k: out[k] for k in ("checks", "solvable_low", "accepted_errors_summary", "V2_reference")}, ensure_ascii=False))
for k in ("low", "high", "weak_20_70"):
    print(k, {kk: out[k][kk] for kk in ("pairs", "e06_only", "hard_only", "pool_ok", "reasons_e06_only", "reasons_hard_only", "visits_with_flips", "leave_one_visit_net_range", "max_single_visit_share", "hard_wrong_err_median")})
print("by k", json.dumps(out["low_by_k"], ensure_ascii=False))
