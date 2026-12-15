"""P0-1: full (frozen) vs strengthened hard threshold on the same pools, V1 and development low overlap.
Rules: ../plan.md (written before this run). Usage: python -I scripts/p01_flip.py"""
import csv, json, sys
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parents[1]; E = H.parent; R = E.parent; F = E / "candidate_selection"
sys.path.insert(0, str(F / "scripts"))
from supplement import arrays, masked, train_hard  # noqa: E402
from pool_selection import load, feats, NAMES  # noqa: E402

W0 = json.loads((F / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]; w0 = np.array([W0[n] for n in NAMES])
meta = {(r["set"], r["id"]): r for r in csv.DictReader(open(E / "match_thresholds/results/pairs_k.csv", encoding="utf-8"))}
SP = E / "2026-12-12_false-consensus/results/splits"; DEV = R / "04_data/processed/dev_fpfh"
D = [r for r in load("development") if r["dataset"] == "dev_lo"]; V = [r for r in load("v1") if r["dataset"] == "lo"]
assert len(D) == 653 and len(V) == 653
AD, AV = [arrays(r) for r in D], [arrays(r) for r in V]
th_all, wh_all = train_hard(AD)
sd = np.array([r["scene"] for r in D]); loso = {}
for s in np.unique(sd):
    loso[s] = train_hard([AD[i] for i in np.flatnonzero(sd != s)])


def err(P, G):
    U, _, Vt = np.linalg.svd(G[:3, :3]); Rg = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    c = np.clip((np.trace(P[:3, :3].T @ Rg) - 1) / 2, -1, 1)
    return round(float(np.degrees(np.arccos(c))), 2), round(float(np.linalg.norm(P[:3, 3] - G[:3, 3])), 3)


def decide(r, a, th, wh):
    b, e = r["main_bij"][:72].astype(float), r["main_e"][:72].astype(float)
    X = feats(b, e, NAMES); conf = e[:, 2] + e[:, 7]; ok = a["ok"].astype(bool)
    f = int((X @ w0).argmax())
    m = conf <= th; fallback = not m.any(); m = m if m.any() else np.ones(len(m), bool)
    idx = np.flatnonzero(m); h = int(idx[(X[m][:, :2] @ wh).argmax()])
    d = (X[f] - X[h]) * w0  # frozen-weight term differences f - h: support, overlap, conflict
    return f, h, ok, conf, X, d, fallback


def classify(f, h, conf, X, d, th, wh, fallback):
    if fallback:
        return "全部未通过阈值"
    if conf[f] > th:
        return "截断（边界附近）" if conf[f] <= 2 * th else "截断"
    if conf[h] > th:  # cannot happen for the hard winner, kept for completeness
        return "其他"
    if d[2] > 0 and d[0] + d[1] <= 0:
        return "阈值内软冲突"
    return "支持/重叠权重差异"


def classify_rev(f, h, conf, X, d, th, wh, fallback):
    """hard right, full wrong: why the frozen score preferred f."""
    if fallback:
        return "全部未通过阈值"
    if conf[f] > th:
        return "完整打分选了超阈值候选" + ("（边界附近）" if conf[f] <= 2 * th else "")
    if d[2] < 0 and d[0] + d[1] > 0:
        return "支持/重叠压过阈值内冲突"
    return "支持/重叠权重差异"


out, rows = {}, []
for tag, Rs, As in (("V1", V, AV), ("dev_loso", D, AD), ("dev_insample", D, AD)):
    diff, sp = [], []
    for r, a in zip(Rs, As):
        th, wh = (loso[r["scene"]] if tag == "dev_loso" else (th_all, wh_all))
        f, h, ok, conf, X, d, fb = decide(r, a, th, wh)
        m = meta[("V1" if tag == "V1" else "dev", r["id"])]
        diff.append(int(ok[f]) - int(ok[h])); sp.append(m["space"])
        if ok[f] != ok[h]:
            row = {"set": tag, "id": r["id"], "space": m["space"], "k": int(m["k"]), "overlap": round(float(m["overlap"]), 3),
                   "winner": "full" if ok[f] else "hard", "full_idx": f, "hard_idx": h, "full_ok": bool(ok[f]), "hard_ok": bool(ok[h]),
                   "d_support": round(float(d[0]), 3), "d_overlap": round(float(d[1]), 3), "d_conflict": round(float(d[2]), 3),
                   "conf_full": round(float(conf[f]), 4), "conf_hard": round(float(conf[h]), 4), "threshold": th, "mask_fallback": fb,
                   "reason": classify(f, h, conf, X, d, th, wh, fb) if ok[f] else classify_rev(f, h, conf, X, d, th, wh, fb)}
            if tag != "V1":
                with np.load(SP / f"{r['id']}.npz") as z:
                    T1 = z["g0_refined"].astype(float)
                G = np.load(DEV / f"{r['id']}.npz")["trans_gt"].astype(float)
                row["err_full_deg_m"], row["err_hard_deg_m"] = err(T1[f], G), err(T1[h], G)
            rows.append(row)
    diff, sp = np.array(diff), np.array(sp)
    spaces = np.unique(sp); rng = np.random.default_rng(2027); G_ = [diff[sp == s] for s in spaces]
    bs = [np.concatenate([G_[u] for u in rng.integers(0, len(G_), len(G_))]).mean() * 100 for _ in range(5000)]
    net = {s: int(diff[sp == s].sum()) for s in spaces}; tot = int(diff.sum())
    lo = {s: tot - net[s] for s in spaces}
    res = {"pairs": len(diff), "full_only": int((diff > 0).sum()), "hard_only": int((diff < 0).sum()), "net": tot,
           "delta_pp": round(100 * diff.mean(), 2), "ci95_space": [round(float(x), 2) for x in np.quantile(bs, [.025, .975])],
           "net_by_space": net, "loso_net_range": [min(lo.values()), max(lo.values())],
           "max_single_space_share": round(max(net.values()) / tot, 3) if tot > 0 else None}
    if tag == "V1":
        res["criteria"] = {"ci_lower_gt_0": res["ci95_space"][0] > 0, "loso_all_positive": min(lo.values()) > 0,
                           "max_share_le_half": res["max_single_space_share"] is not None and res["max_single_space_share"] <= .5}
        res["verdict"] = "同信息下评分设计有额外价值（探索性）" if all(res["criteria"].values()) else "趋势，未获稳定支持"
    cats = {}
    for x in rows:
        if x["set"] == tag:
            cats.setdefault(x["winner"], {}).setdefault(x["reason"], 0); cats[x["winner"]][x["reason"]] += 1
    res["reasons"] = cats
    out[tag] = res
# a: identity with the supplement archive
sup = json.loads((F / "results/supplement/result.json").read_text(encoding="utf-8"))["v1_lo_post_hoc"]["hard_same_visibility"]["full_minus"]
out["identity_with_supplement_v1"] = {"supplement": [sup["rescued"], sup["broken"], sup["delta_pp"]], "here": [out["V1"]["full_only"], out["V1"]["hard_only"], out["V1"]["delta_pp"]],
                                      "same": [sup["rescued"], sup["broken"]] == [out["V1"]["full_only"], out["V1"]["hard_only"]]}
supd = json.loads((F / "results/supplement/result.json").read_text(encoding="utf-8"))["dev_lo_loso"]["hard_same_visibility"]["full_minus"]
out["identity_with_supplement_dev_loso"] = {"supplement": [supd["rescued"], supd["broken"]], "here": [out["dev_loso"]["full_only"], out["dev_loso"]["hard_only"]]}
# f: mechanism H, pooled full-only flips of V1 and dev (leave-one-scene-out)
pool = [x for x in rows if x["set"] in ("V1", "dev_loso") and x["winner"] == "full"]
c = {}
for x in pool:
    c[x["reason"]] = c.get(x["reason"], 0) + 1
soft = c.get("阈值内软冲突", 0)
top = max(c, key=c.get)
out["mechanism_H"] = {"full_only_pooled": len(pool), "by_reason": c, "soft_share": round(soft / len(pool), 3),
                      "verdict": "H 成立（阈值内软冲突过半）" if soft / len(pool) > .5 else (f"H 否定，占多数的是：{top}" if c[top] / len(pool) > .5 else "H 否定，机制混合，未定")}
out["hard_rule"] = {"threshold_all_dev": th_all, "weights_all_dev": [round(float(x), 4) for x in wh_all], "loso_thresholds": {k: v[0] for k, v in loso.items()}}
(H / "results").mkdir(exist_ok=True)
(H / "results/p01_flip.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v)), encoding="utf-8")
keys = sorted({k for x in rows for k in x}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
with open(H / "results/p01_flip_pairs.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(json.dumps({k: (v if not isinstance(v, dict) or "net_by_space" not in v else {q: v[q] for q in v if q != "net_by_space"}) for k, v in out.items()}, indent=1, ensure_ascii=False, default=str))
