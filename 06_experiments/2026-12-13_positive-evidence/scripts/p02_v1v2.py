"""P0-2: why V1 confirmed and V2 did not (full vs line_fine raw/refined and vs hard). Rules: ../plan.md.
Only stored per-pair archives; k recomputed for V2 with the k-dose definition. Usage: python -I scripts/p02_v1v2.py"""
import csv, json, pickle, sys
from math import erf, sqrt
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parents[1]; E = H.parent; R = E.parent; F = E / "2026-12-10_candidate-funnel"; A = E / "2026-12-11_registration-accept"
sys.path.insert(0, str(F / "scripts"))
from supplement import arrays, masked, train_hard  # noqa: E402
from round2 import load, feats, NAMES  # noqa: E402
from make_split import space  # noqa: E402
sys.path.insert(0, str(E / "2026-12-13_k-dose/scripts"))
from k_dose_lib import sub  # noqa: E402

W0 = json.loads((F / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]; w0 = np.array([W0[n] for n in NAMES])
D = [r for r in load("round2b") if r["dataset"] == "dev_lo"]
th, wh = train_hard([arrays(r) for r in D])
SPL = {n: {s.split("/")[1] for s in pickle.load(open(R / f"04_data/external/predator/{n}_info.pkl", "rb"))["src"]} for n in ("train", "val")}; train = SPL["train"] | SPL["val"]
meta = {r["id"]: r for r in csv.DictReader(open(E / "2026-12-13_k-dose/results/pairs_k.csv", encoding="utf-8")) if r["set"] == "V1"}


def polar(G):
    U, _, Vt = np.linalg.svd(G[:3, :3]); T = np.array(G, float); T[:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt; return T


def hard_ok(b, e, ok):
    X = feats(b, e, NAMES); Xm, okm = masked({"X": X, "conflict": e[:, 2] + e[:, 7], "ok": ok}, th)
    return bool(okm[(Xm[:, :2] @ wh).argmax()])


rows = []
for r in load("v1"):
    if r["dataset"] != "lo": continue
    b, e, ok = r["main_bij"][:72].astype(float), r["main_e"][:72].astype(float), r["main_ok1"][:72].astype(bool)
    m = meta[r["id"]]
    rows.append({"set": "V1", "id": r["id"], "scene": r["scene"], "space": space(r["scene"]), "k": int(m["k"]), "overlap": float(m["overlap"]),
                 "full": bool(ok[int((feats(b, e, NAMES) @ w0).argmax())]), "line_raw": bool(r["ctl_ok0"][4]), "line_refined": bool(r["ctl_ok1"][4]),
                 "hard": hard_ok(b, e, ok), "pool": bool(ok.any()), "regscorer": None})
for p in sorted((A / "results/v2/pairs").glob("*.npz")):
    with np.load(p) as z:
        if str(z["dataset"]) != "lo": continue
        r = {k: z[k] for k in z.files}
    with np.load(R / "04_data/processed/holdout_v2" / p.name) as q:
        S, Dd, G, ov = q["kpts_src"], q["kpts_dst"], q["trans_gt"].astype(float), float(q["overlap"])
    j = sub(len(S), int(p.stem)); s, d = S[j].astype(float), Dd[j].astype(float); Gp = polar(G)
    k = int((np.linalg.norm(s @ Gp[:3, :3].T + Gp[:3, 3] - d, axis=1) < .1).sum())
    b, e, ok = r["bij"].astype(float), r["e"].astype(float), r["ok1"].astype(bool)
    rows.append({"set": "V2", "id": p.stem, "scene": str(r["scene"]), "space": space(str(r["scene"])), "k": k, "overlap": ov,
                 "full": bool(r["ok"]), "line_raw": bool(r["native_raw"][5]), "line_refined": bool(r["native_refined"][5]),
                 "hard": hard_ok(b, e, ok), "pool": bool(ok.any()), "regscorer": bool(ok[int(r["reg"].argmax())])})
assert sum(x["set"] == "V1" for x in rows) == 653 and sum(x["set"] == "V2" for x in rows) == 640


def cluster(diff, sp, seed=2027, n=5000):
    spaces = np.unique(sp); G_ = [diff[sp == s] for s in spaces]; rng = np.random.default_rng(seed)
    return np.array([np.concatenate([G_[u] for u in rng.integers(0, len(G_), len(G_))]).mean() * 100 for _ in range(n)])


BANDS = ((0, 20, "k<20"), (20, 70, "20-69"), (70, 10**9, ">=70"))
res = {}
for S_ in ("V1", "V2"):
    L = [x for x in rows if x["set"] == S_]; k = np.array([x["k"] for x in L]); ov = np.array([x["overlap"] for x in L]); sp = np.array([x["space"] for x in L])
    src = {}
    for x in L:
        key = x["scene"].split("-")[0] if not x["scene"].startswith("analysis") else "analysis-by-synthesis"
        key = "rgbd-scenes-v2" if x["scene"].startswith("rgbd") else key
        src[key] = src.get(key, 0) + 1
    res[S_] = {"pairs": len(L), "spaces": len(set(sp)), "scenes": len({x["scene"] for x in L}),
               "scenes_in_3dmatch_train": sum(s in train for s in {x["scene"] for x in L}),
               "k_median": float(np.median(k)), "k<20_%": round(100 * (k < 20).mean(), 1), "weak_band_20_69_pairs": int(((k >= 20) & (k < 70)).sum()),
               "k_quartiles": np.percentile(k, [25, 50, 75]).tolist(), "overlap_median": round(float(np.median(ov)), 3),
               "overlap_0.1-0.2_%": round(100 * (ov <= .2).mean(), 1), "source_pairs": src,
               "accuracy_%": {c: round(100 * np.mean([x[c] for x in L]), 2) for c in ("full", "line_raw", "line_refined", "hard", "pool")}}
    for c in ("line_refined", "line_raw", "hard"):
        diff = np.array([int(x["full"]) - int(x[c]) for x in L]); bs = cluster(diff, sp)
        band = {}
        for lo, hi, lab in BANDS:
            msk = (k >= lo) & (k < hi); band[lab] = {"pairs": int(msk.sum()), "delta_pp": round(100 * diff[msk].mean(), 2) if msk.any() else None}
        res[S_][f"full_minus_{c}"] = {"delta_pp": round(100 * diff.mean(), 2), "better": int((diff > 0).sum()), "worse": int((diff < 0).sum()),
                                       "ci95_space": [round(float(q), 2) for q in np.quantile(bs, [.025, .975])], "by_k_band": band,
                                       "by_space": {s: [int((sp == s).sum()), int(diff[sp == s].sum())] for s in np.unique(sp)}}
        res[S_].setdefault("_boot", {})[c] = bs
    if S_ == "V2":
        ins = np.array([x["scene"] in train for x in L]); diff = np.array([int(x["full"]) - int(x["regscorer"]) for x in L])
        res[S_]["full_minus_regscorer_same_pool"] = {"all": round(100 * diff.mean(), 2),
                                                     "scenes_in_train": [int(ins.sum()), round(100 * diff[ins].mean(), 2) if ins.any() else None],
                                                     "scenes_not_in_train": [int((~ins).sum()), round(100 * diff[~ins].mean(), 2) if (~ins).any() else None]}
judge = {}
for c in ("line_refined", "line_raw", "hard"):
    a, b = res["V1"][f"full_minus_{c}"], res["V2"][f"full_minus_{c}"]
    dd = res["V1"]["_boot"][c] - res["V2"]["_boot"][c]; ci = [round(float(q), 2) for q in np.quantile(dd, [.025, .975])]
    # 2: V2 standardised to the V1 k-band mix
    w1 = {lab: v["pairs"] / 653 for lab, v in a["by_k_band"].items()}
    std = sum(w1[lab] * (b["by_k_band"][lab]["delta_pp"] or 0) for lab in w1)
    se2 = (b["ci95_space"][1] - b["ci95_space"][0]) / 3.92; z = a["delta_pp"] / se2
    Phi = lambda x: .5 * (1 + erf(x / sqrt(2)))
    power = Phi(z - 1.96) + Phi(-z - 1.96)
    judge[c] = {"V1_minus_V2_delta_pp": round(a["delta_pp"] - b["delta_pp"], 2), "ci95": ci,
                "1_effect": ("与 V2 功效不足一致，不支持效应消失" if ci[0] <= 0 <= ci[1] and b["delta_pp"] > 0 else "效应在 V2 减弱或消失"),
                "2_V2_standardised_to_V1_k_mix": round(std, 2), "V1_ci": a["ci95_space"],
                "2_composition": "k 构成能解释差异" if a["ci95_space"][0] <= std <= a["ci95_space"][1] else "k 构成不能解释",
                "3_power_V2_to_detect_V1_effect": round(power, 3), "3_power": "V2 功效不足以检出 V1 大小的效应" if power < .8 else "V2 功效足够"}
res["judgement"] = judge
for S_ in ("V1", "V2"):
    res[S_].pop("_boot")
(H / "results/p02_v1v2.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
with open(H / "results/p02_pairs.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(json.dumps(res, indent=1, ensure_ascii=False)[:9000])
