"""The eight KITTI 10 m pairs that the official SC2-PCR pipeline still loses with the archive's 5,000 matches: matches of the archive, and FPFH recomputed on the same 0.3 m points
(radii 0.6 m and 1.5 m, up to 8,000 nodes, the official matcher), then all other pairs until the time limit. Usage: kitti10_matches.py <seconds>"""
import sys
import time

import numpy as np
import open3d as o3d
import torch

from inputs import OUT, good, read
from baselines_official import official
from kitti10 import Ten

net, g, FAIL, t0, R = official("SC2-PCR", "config_KITTI.json"), Ten(), "37 161 177 241 244 274 310 331".split(), time.time(), []


def feature(X):
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X.astype(float) * 6))
    p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.6, max_nn=30))
    f = np.asarray(o3d.pipelines.registration.compute_fpfh_feature(p, o3d.geometry.KDTreeSearchParamHybrid(radius=1.5, max_nn=100)).data).T
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-6)


with torch.no_grad():
    for k in FAIL + [k for k in g.ids() if k not in FAIL]:
        if time.time() - t0 > float(sys.argv[1]):
            break
        v, o = g.get(k), []
        e = np.linalg.norm(v["s"] @ v["G"][:3, :3].T + v["G"][:3, 3] - v["d"], axis=1)
        c = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device="cuda")[None]
        for seed in range(3 if k in FAIL else 1):
            np.random.seed(seed)
            T = net.estimator(c(v["X"] * 6), c(v["Y"] * 6), c(feature(v["X"])), c(feature(v["Y"])))[0][0].cpu().numpy().astype(float)
            T[:3, 3] /= 6
            o.append(bool(good(T[None], v["G"], "10m")[0]))
        R.append((k, o[0]))
        if k in FAIL:
            print("FAIL", k, "archive matches", len(e), "inliers at 0.6 m", int((e < 0.1).sum()), "recomputed FPFH succeeds", o, flush=True)
print("DONE pairs", len(R), "recall", round(100 * np.mean([x[1] for x in R]), 2), "failures", [x[0] for x in R if not x[1]], flush=True)
