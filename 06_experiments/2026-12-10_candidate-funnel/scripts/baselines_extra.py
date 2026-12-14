"""Additional correspondence-only baselines. Plan: results/baselines/plan.md.

Usage (WSL): python scripts/baselines_extra.py --split dev|V1 [--limit N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from collect import DATA, DEV, B, good, iter_dev_fpfh, load_pth
from dense import Surface, refine
from method import Config, normals

reg = o3d.pipelines.registration


def cloud(x):
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(x.cpu().numpy().astype(np.float64))
    return p


def ransac(s, d, i):
    o3d.utility.random.seed(i)
    c = o3d.utility.Vector2iVector(np.repeat(np.arange(len(s))[:, None], 2, 1))
    return reg.registration_ransac_based_on_correspondence(
        cloud(s), cloud(d), c, 0.1, reg.TransformationEstimationPointToPoint(False), 3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(0.1)], reg.RANSACConvergenceCriteria(100000, 0.999)).transformation


def fgr(s, d, i):
    o3d.utility.random.seed(i)
    c = o3d.utility.Vector2iVector(np.repeat(np.arange(len(s))[:, None], 2, 1))
    return reg.registration_fgr_based_on_correspondence(cloud(s), cloud(d), c, reg.FastGlobalRegistrationOption(maximum_correspondence_distance=0.1)).transformation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "V1"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cfg = Config()
    tk = dict(max_N=7000, tau_length_consis=0.012, num_pivot=2000, radiu_nms=0.15, tau_inlier=0.1)
    turbo = {m: B.TurboRegOfficialOrTorch(metric_str=m, **tk) for m in ("IN", "MAE", "MSE")}
    assert all(t.using_cpp for t in turbo.values())
    sc2 = B.SC2PCREstimator()
    methods = {"ransac_o3d": ransac, "fgr_o3d": fgr, "sc2pcr_own": lambda s, d, i: sc2(s, d)} | {f"turbo_{m}": (lambda s, d, i, t=t: t(s, d)) for m, t in turbo.items()}

    def dev():
        for i, q in enumerate(iter_dev_fpfh("all", 5000, a.limit)):
            k = q["pair_id"].split("/")[1]
            with np.load(DATA / f"processed/dev_fpfh/{k}.npz") as z:
                X, Y = (torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[v])), device=DEV) for v in ("src", "tgt"))
            yield k, q, X, Y, {"scene": q["scene"], "dataset": q["dataset"]}, i

    def holdout():
        from holdout import read_pair, release
        assert (HERE / "results/v1/result.json").exists(), "the V1 judgement comes first"
        for p in release("V1")[1][:a.limit]:
            q, X, Y, meta = read_pair(p)
            yield p.stem, q, X, Y, meta, int(p.stem)

    rows = []
    for k, q, X, Y, meta, i in (dev() if a.split == "dev" else holdout()):
        s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
        G, T, ms = torch.tensor(q["trans_gt"], dtype=torch.float64, device=DEV), [], []
        for f in methods.values():
            torch.cuda.synchronize()
            t = time.perf_counter()
            T.append(torch.tensor(np.array(f(s, d, i)), dtype=torch.float32, device=DEV))
            ms.append(1e3 * (time.perf_counter() - t))
        T = torch.stack(T)
        g = torch.Generator().manual_seed(i)
        SA, SB = (Surface(x, normals, n_max=cfg.n_surface, gen=g) for x in (X, Y))
        R = refine(T, SA.S[:cfg.n_probe], SA.N[:cfg.n_probe], SB, steps=cfg.dense_steps)
        rows.append({"id": k, **meta, "raw": good(T, G).astype(int).tolist(), "refined": good(R, G).astype(int).tolist(), "ms": [round(x, 2) for x in ms]})
        if len(rows) % 200 == 0:
            print(len(rows), flush=True)
    out = HERE / f"results/baselines/{a.split.lower()}"
    bins = sorted({r["dataset"] for r in rows})
    res = {"n": {b: sum(r["dataset"] == b for r in rows) for b in bins}, "methods": {}}
    for j, m in enumerate(methods):
        res["methods"][m] = {f"{v}_{b}": round(100 * float(np.mean([r[v][j] for r in rows if r["dataset"] == b])), 2) for b in bins for v in ("raw", "refined")} | {"mean_ms": round(float(np.mean([r["ms"][j] for r in rows[20:] or rows])), 1)}
    if a.limit is None:
        out.mkdir(exist_ok=True)
        (out / "rows.json").write_text(json.dumps({"methods": list(methods), "rows": rows}), encoding="utf-8")
        (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
