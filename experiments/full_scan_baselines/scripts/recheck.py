"""Independent recomputation of results/result.json. Imports neither report.py nor inputs.good; every label is recomputed from the stored poses.
References come from other files than the main run used: V4 pair files, the SCVC authors' gt.log (3DLoMatch), gtmat.txt in the KITTI archive.
Intervals: own resampling code, another seed, 20,000 draws. Usage: recheck.py"""
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

B = Path(__file__).resolve().parents[1]
E, D, R = B.parent, B.parents[1] / "04_data", B / "results"
load = lambda p: dict(np.load(p))
A = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])  # method axes = A @ lidar axes / 6
W = json.loads((E / "candidate_selection/results/freeze.json").read_text())["config"]["weights"]
STORE = {"v4": E / "scenefun3d/results/pairs", **{f"lo_{k}": E / f"registration_evaluation/results/final/locked_{k}" for k in ("fpfh", "fcgf", "predator")},
         "lo_geotr": E / "geotransformer/results/locked_geotr", "kitti": E / "registration_evaluation/results/kitti/check"}


def error(T, G):
    """Rotation (deg) and translation error of each pose; inf for a non-finite pose."""
    out = []
    for P in np.asarray(T, float).reshape(-1, 4, 4):
        if not np.isfinite(P).all():
            out.append((np.inf, np.inf))
            continue
        U, _, V = np.linalg.svd(P[:3, :3] @ G[:3, :3].T)
        out.append((np.degrees(Rotation.from_matrix(U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V).magnitude()), np.linalg.norm(P[:3, 3] - G[:3, 3])))
    return np.array(out)


def gtlogs():
    out = {}
    for p in (D / "external/scvc/benchmarks/benchmarks/3DLoMatch").glob("*/gt.log"):
        L = [l.split() for l in p.read_text().splitlines() if l.strip()]
        for i in range(0, len(L), 5):
            out[p.parent.name, int(L[i][1]), int(L[i][0])] = np.array(L[i + 1:i + 5], float)
    return out


def pairs(name):
    """id, stored record with the refined pool, reference pose, cluster, labelling function."""
    indoor = lambda G: lambda T: (lambda e: (e[:, 0] <= 15) & (e[:, 1] <= 0.3))(error(T, G))
    if name == "v4":
        for p in sorted(STORE[name].glob("*.npz")):
            z = load(p)
            if str(z["dataset"]) == "lo":
                yield p.stem, z, str(z["scene"]), indoor(load(D / f"processed/scenefun3d_v4/pairs/{p.name}")["trans_gt"].astype(float))
    elif name == "kitti":
        Z = zipfile.ZipFile(D / "external/MAC++/kitti_1tok.zip")
        for sub, folder, num, group in json.loads((E / "registration_evaluation/results/kitti/split.json").read_text())["check"]:
            if sub == "lc0":
                continue
            G = np.loadtxt(io.BytesIO(Z.read(f"{folder}/{num}/fpfh@gtmat.txt")))
            lim = {"lc1": 1.2, "lc2": 1.8}[sub]

            def label(T, G=G, lim=lim):
                T = np.asarray(T, float).reshape(-1, 4, 4).copy()
                T[:, :3, 3] = 6 * T[:, :3, 3] @ A           # rows: A^T t
                T[:, :3, :3] = A.T @ T[:, :3, :3] @ A
                e = error(T, G)
                return (e[:, 0] <= 5) & (e[:, 1] <= lim)
            k = f"{sub}_{num}"
            z = load(STORE[name] / f"{k}.npz")
            z["T1"] = load(R / f"kitti_pool/{k}.npz")["T1"]
            yield k, z, str(group), label
    else:
        L = gtlogs()
        for p in sorted(STORE[name].glob("3DLoMatch_*.npz")):
            z = load(p)
            a, b = map(int, p.stem.split("_")[-2:])
            yield p.stem, z, f"{z['scene']}/{a}", indoor(L[str(z["scene"]), a, b])


def interval(d, c, seed=77, n=20000):
    total = defaultdict(lambda: [0.0, 0])
    for v, k in zip(d, c):
        total[k][0] += v
        total[k][1] += 1
    S = np.array(list(total.values()))
    g = np.random.default_rng(seed)
    q = []
    for _ in range(n):
        t = S[g.integers(0, len(S), len(S))].sum(0)
        q.append(t[0] / t[1])
    return np.percentile(q, [2.5, 97.5]), len(S)


def group(name):
    svc, ref, X, C, bad = R / f"svc/{name}", R / f"refined/{name}", defaultdict(list), [], defaultdict(int)
    has = (R / f"scvc/{name}").exists()
    for k, z, c, label in pairs(name):
        s, f = load(svc / f"{k}.npz"), load(ref / f"{k}.npz")
        pool = label(z["T1"])
        bad["pool labels"] += int((pool != (z["ok1"] if "ok1" in z else pool)).sum())
        so = W["lbij"] * np.log(np.maximum(z["bij"], 0.3)) + W["lov10"] * (np.log(z["e"][:, 1] + 0.02) + np.log(z["e"][:, 6] + 0.02))
        order = sorted(range(len(so)), key=lambda j: (-so[j], j))
        if int(s["a_rank"]):
            bad["rank position"] += order[int(s["a_rank"]) - 1] != int(s["a_win"])
        else:
            bad["rank position"] += order[0] != int(s["a_win"])
        row = {"e06": pool[int(z["best"])], "support_overlap": pool[order[0]], "support_overlap_svc": pool[int(s["a_win"])], "inliers_svc": pool[int(s["ic_win"])], "support_svc": pool[int(s["ded_win"])],
               "svc_raw": label(s["b_pose"])[0], "svc_refined": label(f["b_pose"])[0], "pool": pool.any()}
        old = {"e06": s["e06"], "support_overlap": s["a_first_ok"], "support_overlap_svc": s["a_ok"], "inliers_svc": s["ic_ok"], "support_svc": s["ded_ok"], "svc_raw": s["b_ok"], "svc_refined": f["b_ok"], "pool": s["pool"]}
        if has:
            v = load(R / f"scvc/{name}/{k}.npz")
            a, b = label(v["pose"]), label(f["s_pose"])
            for i in range(3):
                row |= {f"scvc_raw_{i + 1}": a[i], f"scvc_refined_{i + 1}": b[i]}
                old |= {f"scvc_raw_{i + 1}": v["ok"][i], f"scvc_refined_{i + 1}": f["s_ok"][i]}
            row["scvc_scoring"], old["scvc_scoring"] = pool[int(v["win"])], v["win_ok"]
        for q in row:
            X[q].append(bool(row[q]))
            bad[q] += bool(row[q]) != bool(old[q])
        C.append(c)
    return {q: np.array(v) for q, v in X.items()}, C, {q: n for q, n in bad.items() if n}


if __name__ == "__main__":
    res, out, wide = json.loads((R / "result.json").read_text(encoding="utf-8")), {}, 0.0
    for name in STORE:
        X, C, bad = group(name)
        rec = {q: round(100 * v.mean(), 2) for q, v in X.items()}
        diff = {q: (rec[q], res["recall"][name][q]) for q in rec if q in res["recall"][name] and abs(rec[q] - res["recall"][name][q]) > 0.0051}
        print(f"\n{name}: {len(C)} pairs; pairs whose label differs from the stored one: {bad or 'none'}; recalls that differ from result.json: {diff or 'none'}")
        rows = {f"main {q}": res["main"][q][name] for q in "ABC" if name in res["main"][q]} | {q: v for q, v in res["other"][name].items() if isinstance(v, dict) and "delta" in v}
        for q, v in rows.items():
            key = v.get("version", q)
            d = 100.0 * (X["e06"].astype(float) - X[key])
            (lo, hi), u = interval(d, C)
            case = "lead" if lo > 0 else "behind" if hi < 0 else "zero"
            same = abs(d.mean() - v["delta"]) < 0.0051 and (d > 0).sum() == v["rescued"] and (d < 0).sum() == v["lost"] and len(d) == v["n"] and u == v["clusters"] and case == v["case"]
            wide = max(wide, abs(lo - v["lo"]), abs(hi - v["hi"]))
            out[f"{name} {q}"] = dict(version=key, delta=round(d.mean(), 2), lo=round(lo, 2), hi=round(hi, 2), reported=[v["delta"], v["lo"], v["hi"]], case=case, agrees=bool(same))
            print(f"  {q:18s} {key:22s} {d.mean():+6.2f} [{lo:6.2f}, {hi:6.2f}]  reported {v['delta']:+6.2f} [{v['lo']:6.2f}, {v['hi']:6.2f}]  {case:6s} {'agrees' if same else 'DIFFERS'}")
    print("\nrows", len(out), "agree", sum(v["agrees"] for v in out.values()), "largest change of an interval end", round(wide, 2))
    (R / "recheck.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
