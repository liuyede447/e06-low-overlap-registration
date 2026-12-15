"""Stage 3: descriptive report of E06 behind GeoTransformer matches on the four used scenes. Rules: plan.md. Judges nothing.

Usage (WSL, plain venv python): python scripts/gt_report.py
Rows follow final_report.py (natives, RegScorer, pool) and v4_report.py (same-pool hard threshold trained on the development
funnel results, support only). Adds GeoTransformer's own LGR output and, for literature context, GeoTransformer's own RMSE
recall on non-consecutive pairs (official gt.log / gt.info, threshold 0.2 m).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
EXP = HERE.parent
FUNNEL, RA = EXP / "2026-12-10_candidate-funnel", EXP / "2026-12-11_registration-accept"
sys.path.insert(0, str(FUNNEL / "scripts"))
from round2 import NAMES, RUN, feats  # noqa: E402
from supplement import arrays, masked, train_hard  # noqa: E402

BENCH = Path(__file__).resolve().parents[3] / "05_code/third_party/GeoTransformer/data/3DMatch/metadata/benchmarks"
NATIVE = ("turbo_IN", "turbo_MAE", "turbo_MSE", "sc2pcr", "hypergct", "line")
ROWS = [f"{n}_{v}" for n in NATIVE for v in ("raw", "refined")]
SAME_POOL = ("regscorer", "hard", "support")


def hard_rule():
    AD = []
    for p in sorted((FUNNEL / f"results/{RUN}/pairs").glob("*.npz")):
        with np.load(p) as z:
            if str(z["dataset"]) == "dev_lo":
                AD.append(arrays(z))
    return train_hard(AD)


def read(folder, th, wh, extra=True):
    R = []
    for p in sorted(folder.glob("*.npz")):
        with np.load(p) as z:
            ok1, valid = z["ok1"].astype(bool), bool(np.isfinite(z["pose"]).all())
            r = {"scene": str(z["scene"]), "low": str(z["dataset"]) == "lo", "pair": tuple(int(x) for x in z["pair"]),
                 "frozen": bool(z["ok"]) and valid, "pool72": bool(ok1.any()), "regscorer": bool(ok1[z["reg"].argmax()]), "support": bool(ok1[z["bij"].argmax()])}
            x = feats(z["bij"], z["e"], NAMES)
            m, okm = masked({"X": x, "conflict": z["e"][:, 2] + z["e"][:, 7], "ok": ok1}, th)
            r["hard"] = bool(okm[(m @ wh).argmax()])
            r |= {f"{n}_{w}": bool(z[f"native_{w}"][i]) for i, n in enumerate(NATIVE) for w in ("raw", "refined")}
            if extra:
                r |= {"geotr": bool(z["geotr_ok"]), "geotr_n": int(z["geotr_n"]), "pose": z["pose"].astype(float), "geotr_pose": z["geotr_pose"].astype(float)}
            R.append(r)
    return R


def boot(R, rows, low, seed=2026, n=5000):
    """95% fragment bootstrap of frozen minus row (pairs sharing their first cloud resampled together), as final_report.py."""
    idx = [i for i, r in enumerate(R) if r["low"] == low]
    groups = {}
    for i in idx:
        groups.setdefault((R[i]["scene"], R[i]["pair"][0]), []).append(i)
    groups = [np.array(v) for v in groups.values()]
    f = np.array([r["frozen"] for r in R], float)
    out, g = {}, np.random.default_rng(seed)
    B = [np.concatenate([groups[j] for j in g.integers(0, len(groups), len(groups))]) for _ in range(n)]
    for k in rows:
        v = np.array([r[k] for r in R], float)
        out[k] = {"delta_pp": round(100 * float((f - v)[idx].mean()), 2), "ci95": [round(float(q), 2) for q in np.quantile([100 * (f - v)[u].mean() for u in B], [0.025, 0.975])],
                  "frozen_only": int(((f == 1) & (v == 0))[idx].sum()), "row_only": int(((f == 0) & (v == 1))[idx].sum())}
    return out


def recall(R, key, mask):
    v = [r[key] for r, m in zip(R, mask) if m]
    return round(100 * float(np.mean(v)), 2)


def gt_logs(bench, scene):
    """Official gt.log (transform maps frag_id1 -> frag_id0) and gt.info covariance, keyed by (frag_id0, frag_id1)."""
    L = (BENCH / bench / scene / "gt.log").read_text().split("\n")
    I = (BENCH / bench / scene / "gt.info").read_text().split("\n")
    logs, infos = {}, {}
    for k in range(0, len([x for x in L if x.strip()]), 5):
        a, b = (int(x) for x in L[k].split()[:2])
        logs[a, b] = np.array([[float(x) for x in L[k + j].split()] for j in range(1, 5)])
    for k in range(0, len([x for x in I if x.strip()]), 7):
        a, b = (int(x) for x in I[k].split()[:2])
        infos[a, b] = np.array([[float(x) for x in I[k + j].split()] for j in range(1, 7)])
    return logs, infos


def rmse2(T_gt, cov, T_est):
    """GeoTransformer compute_transform_error, with the nibabel quaternion (w >= 0) taken from scipy."""
    rel = np.linalg.inv(T_gt) @ T_est
    x, y, z, w = Rotation.from_matrix(rel[:3, :3]).as_quat()
    q = np.array([w, x, y, z]) * (1 if w >= 0 else -1)
    er = np.concatenate([rel[:3, 3], q[1:]])
    return float(er @ cov @ er / cov[0, 0])


def literature(R, bench, low):
    """Share of non-consecutive pairs with RMSE < 0.2 m (GeoTransformer's own registration recall definition)."""
    hits = {"geotr": [], "frozen": []}
    cache = {}
    for r in R:
        if r["low"] != low:
            continue
        logs, infos = cache.setdefault(r["scene"], gt_logs(bench, r["scene"]))
        a, b = r["pair"]
        f0, f1 = min(a, b), max(a, b)
        if (f0, f1) not in logs or f1 <= f0 + 1:
            continue
        for k, P in (("geotr", r["geotr_pose"]), ("frozen", r["pose"])):  # P maps first -> second of the archive key
            T = np.linalg.inv(P) if a == f0 else P  # want frag_id1 -> frag_id0
            hits[k].append(bool(np.isfinite(T).all()) and rmse2(logs[f0, f1], infos[f0, f1], T) < 0.2 ** 2)
    return {k: {"pairs": len(v), "recall_pct": round(100 * float(np.mean(v)), 2)} for k, v in hits.items()}


def main():
    th, wh = hard_rule()
    R = read(HERE / "results/used_geotr", th, wh)
    assert len(R) == 876 + 845, len(R)
    lo = np.array([r["low"] for r in R])
    keys = ["frozen", "geotr", *ROWS, *SAME_POOL, "pool72"]
    res = {"pairs": {"3DLoMatch": int(lo.sum()), "3DMatch": int((~lo).sum())}, "hard_rule": {"threshold": th, "weights": [float(w) for w in wh]},
           "matches_per_pair_median": {"3DLoMatch": float(np.median([r["geotr_n"] for r in R if r["low"]])), "3DMatch": float(np.median([r["geotr_n"] for r in R if not r["low"]]))}}
    for name, m in (("3DLoMatch", lo), ("3DMatch", ~lo)):
        res[name] = {"recall": {k: recall(R, k, m) for k in keys}, "frozen_minus": boot(R, ["geotr", *ROWS, *SAME_POOL], low=name == "3DLoMatch"),
                     "recall_by_scene": {s: {k: recall(R, k, m & np.array([r["scene"] == s for r in R])) for k in ("frozen", "geotr", "hypergct_refined", "pool72")} for s in sorted({r["scene"] for r in R})},
                     "literature_rmse_0.2_nonconsecutive": literature(R, name, name == "3DLoMatch")}
    # E06 with the other front ends on the same pairs (stored rehearsal results of the final test), for context
    ctx = {}
    for kind in ("fpfh", "fcgf", "predator"):
        D = read(RA / f"results/final/used_{kind}", th, wh, extra=False)
        if len(D) != 876 + 845:
            continue
        l2 = np.array([r["low"] for r in D])
        ctx[kind] = {"3DLoMatch": {k: recall(D, k, l2) for k in ("frozen", "hypergct_refined", "pool72")},
                     "3DMatch": {k: recall(D, k, ~l2) for k in ("frozen", "hypergct_refined", "pool72")}}
    res["same_pairs_other_front_ends"] = ctx
    res["note"] = "Descriptive only (plan.md). These four scenes were used during E06 development; GeoTransformer sees them blind. Predator 3DMatch rows on the three SUN3D scenes use a mismatched archive (predator_layout.md) and are not meaningful."
    (HERE / "results/report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("pairs", "matches_per_pair_median")}, indent=1))
    for name in ("3DLoMatch", "3DMatch"):
        print(name, json.dumps(res[name]["recall"]), json.dumps(res[name]["literature_rmse_0.2_nonconsecutive"]))
        print("  frozen minus", json.dumps({k: (v["delta_pp"], v["ci95"], v["frozen_only"], v["row_only"]) for k, v in res[name]["frozen_minus"].items()}))
    print("context", json.dumps(ctx))


if __name__ == "__main__":
    main()
