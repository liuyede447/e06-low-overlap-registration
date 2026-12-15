"""P0-2 (revised goal): the four same-information comparisons side by side, space-cluster intervals for each.
Injected pool recomputed as kstar_hard.py (refined truth, support at the nearest rotation). Usage: python -I scripts/p03_four.py"""
import csv, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[1]; E = H.parent; F = E / "candidate_selection"
sys.path.insert(0, str(F / "scripts"))
from supplement import arrays, masked, train_hard  # noqa: E402
from pool_selection import load, feats, NAMES  # noqa: E402
W0 = json.loads((F / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]; w0 = np.array([W0[n] for n in NAMES])
meta = {r["id"]: r for r in csv.DictReader(open(E / "match_thresholds/results/pairs_k.csv", encoding="utf-8")) if r["set"] == "dev"}
fixd = {r["id"]: r for r in csv.DictReader(open(E / "2026-12-13_truth-support-fix/results/stages_fix_pairs.csv", encoding="utf-8"))}
D = [r for r in load("development") if r["dataset"] == "dev_lo"]; th, wh = train_hard([arrays(r) for r in D])
diff, sp = [], []
for r in D:
    with np.load(F / "results/stages/inject" / f"{r['id']}.npz") as q:
        b, e, ok = q["bij"].astype(float), q["e"].astype(float), q["ok"].astype(bool).copy()
        s = int(b.argmin()); b[s] = float(fixd[r["id"]]["truth_support_polar"]); e[s] = q["inj_e"][1]; ok[s] = bool(q["inj_ok"][1])
    X = feats(b, e, NAMES); f = bool(ok[int((X @ w0).argmax())])
    Xm, okm = masked({"X": X, "conflict": e[:, 2] + e[:, 7], "ok": ok}, th); h = bool(okm[(Xm[:, :2] @ wh).argmax()])
    diff.append(int(f) - int(h)); sp.append(meta[r["id"]]["space"])
diff, sp = np.array(diff), np.array(sp); spaces = np.unique(sp); G_ = [diff[sp == s] for s in spaces]; rng = np.random.default_rng(2027)
bs = [np.concatenate([G_[u] for u in rng.integers(0, len(G_), len(G_))]).mean() * 100 for _ in range(5000)]
net = {s: int(diff[sp == s].sum()) for s in spaces}; tot = int(diff.sum())
inj = {"pairs": 653, "full_only": int((diff > 0).sum()), "hard_only": int((diff < 0).sum()), "net": tot, "delta_pp": round(100 * diff.mean(), 2),
       "ci95_space": [round(float(x), 2) for x in np.quantile(bs, [.025, .975])], "net_by_space": net, "loso_net_range": [tot - max(net.values()), tot - min(net.values())]}
p1 = json.loads((H / "results/p01_flip.json").read_text(encoding="utf-8")); p2 = json.loads((H / "results/p02_v1v2.json").read_text(encoding="utf-8"))
v2 = p2["V2"]["full_minus_hard"]
four = {"V1_natural_all_653": {k: p1["V1"][k] for k in ("pairs", "full_only", "hard_only", "net", "delta_pp", "ci95_space", "loso_net_range", "max_single_space_share")},
        "dev_insample_653": {k: p1["dev_insample"][k] for k in ("pairs", "full_only", "hard_only", "net", "delta_pp", "ci95_space", "loso_net_range", "max_single_space_share")},
        "dev_loso_653": {k: p1["dev_loso"][k] for k in ("pairs", "full_only", "hard_only", "net", "delta_pp", "ci95_space", "loso_net_range", "max_single_space_share")},
        "dev_injected_653": inj,
        "V2_same_pool_640": {"pairs": 640, "full_only": v2["better"], "hard_only": v2["worse"], "net": v2["better"] - v2["worse"], "delta_pp": v2["delta_pp"], "ci95_space": v2["ci95_space"],
                             "official_v2_report": "+1.09 (-1.61 to 3.23)"}}
v1 = four["V1_natural_all_653"]
c = {"V1_ci_lower_gt_0": v1["ci95_space"][0] > 0, "V1_loso_all_positive": v1["loso_net_range"][0] > 0, "V1_max_share_le_half": v1["max_single_space_share"] <= .5,
     "dev_net_positive": four["dev_insample_653"]["net"] > 0 and four["dev_loso_653"]["net"] > 0, "injected_net_positive": inj["net"] > 0}
v1ok = c["V1_ci_lower_gt_0"] and c["V1_loso_all_positive"] and c["V1_max_share_le_half"]
four["criteria"] = c
four["verdict"] = ("同信息下评分设计有额外价值（探索性趋势，只在已用数据上）" if v1ok and c["dev_net_positive"] and c["injected_net_positive"]
                   else "仅在 V1 出现，开发集、注入池和 V2 未复现" if v1ok else "未获支持")
(H / "results/p03_four.json").write_text(json.dumps(four, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(four, indent=1, ensure_ascii=False))
