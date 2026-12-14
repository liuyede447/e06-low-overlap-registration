"""RegScorer (ISPRS J. 2026, released weights) as a scorer of candidate poses source -> target.

The network code and weights are the official ones. Its two C++ helpers (voxel means, sorted radius neighbours) are rewritten
below with the same definitions, because the released binary is for another Python version.
"""
import importlib
import importlib.util
import random
import sys
import types
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

CODE, SITE = Path(__file__).resolve().parents[3] / "05_code/third_party/RegScorer", Path.home() / "build/regscorer/site"
LIMITS = [41, 36, 34, 15]


def grid_subsampling(points, lengths, voxel):
    """Mean of the points in every voxel; the grid starts at the floor of the smallest corner."""
    out = []
    for p in points.split(lengths.tolist()):
        p = p.double()
        o = torch.floor(p.min(0).values / voxel) * voxel
        _, j, n = torch.unique(torch.floor((p - o) / voxel).long(), dim=0, return_inverse=True, return_counts=True)
        out.append((torch.zeros(len(n), 3, dtype=torch.float64).index_add_(0, j, p) / n[:, None]).float())
    return torch.cat(out), torch.tensor([len(x) for x in out])


def radius_neighbors(q, s, nq, ns, radius, k=max(LIMITS)):
    """Indices of the support points within the radius, nearest first, filled with the number of support points."""
    rows, start = [], 0
    for a, b in zip(q.split(nq.tolist()), s.split(ns.tolist())):
        e, i = cKDTree(b.numpy()).query(a.numpy(), k=k, distance_upper_bound=radius, workers=4)
        rows.append(np.where(np.isfinite(e), i + start, len(s)))
        start += len(b)
    I = np.concatenate(rows)
    return torch.from_numpy(I[:, :max(1, int((I < len(s)).sum(1).max()))]).long()


def _official():
    """Import the official modules without leaving its generic names (utils, config) behind for other repositories."""
    mine = lambda m: m.split(".")[0] in ("utils", "config", "regscorer")
    kept = {m: sys.modules.pop(m) for m in list(sys.modules) if mine(m)}
    paths = sys.path[:]  # its folders have no __init__.py, so any regular package called utils elsewhere would win
    sys.path[:] = [str(CODE), str(SITE)] + [p for p in paths if not any((Path(p) / f).exists() for f in ("utils/__init__.py", "utils.py", "config.py", "config/__init__.py"))]
    absent = {"IPython": types.SimpleNamespace(embed=None), "matplotlib": types.ModuleType("matplotlib"), "matplotlib.pyplot": types.ModuleType("pyplot")}  # used for debugging only
    absent = {m: v for m, v in absent.items() if importlib.util.find_spec(m.split(".")[0]) is None}
    sys.modules.update(absent)
    try:
        package = importlib.import_module("regscorer")
        package.ext = sys.modules["regscorer.ext"] = types.SimpleNamespace(grid_subsampling=grid_subsampling, radius_neighbors=radius_neighbors)
        data, model, config = (importlib.import_module(m) for m in ("utils.data", "regscorer.model", "config"))
    finally:
        sys.path[:] = paths
        for m in [m for m in sys.modules if mine(m) or m in absent]:
            del sys.modules[m]
        sys.modules.update(kept)
    return data, model, config.make_cfg()


class RegScorer:
    def __init__(self, device="cuda"):
        self.data, model, cfg = _official()
        w = torch.load(CODE / "weights/epoch-2.pth.tar", map_location="cpu", weights_only=True)["model"]
        self.geo, self.head = model.create_geo_model(cfg), model.create_score_model(cfg)
        self.geo.load_state_dict({k: v for k, v in w.items() if k.startswith(("backbone.", "transformer."))}, strict=True)
        self.head.load_state_dict({k: v for k, v in w.items() if k.startswith("cls_head.")}, strict=True)
        self.geo, self.head, self.device = self.geo.to(device).eval(), self.head.to(device).eval(), device

    @torch.no_grad()
    def __call__(self, X, Y, T, seed=0):
        """Scores in (0, 1) of the poses T (n, 4, 4) that map the source cloud X onto the target cloud Y."""
        random.seed(seed)
        np.random.seed(seed)
        P = []
        for x in (Y, X):  # the official order is reference, then source
            c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x.cpu().numpy().astype(float)))
            p = np.asarray(c.voxel_down_sample(0.025).points).astype(np.float32)
            P.append(torch.from_numpy(p if len(p) <= 30000 else p[np.random.permutation(len(p))[:30000]]))
        n = torch.tensor([len(p) for p in P])
        D = self.data.precompute_data_stack_mode(torch.cat(P), n, num_stages=4, voxel_size=0.025, radius=0.0625, neighbor_limits=LIMITS, point_num=128)
        D = {k: [v.to(self.device) for v in V] for k, V in D.items()}
        D |= {"features": torch.ones(int(n.sum()), 1, device=self.device), "trans": T.float().to(self.device)}
        return torch.sigmoid(self.head(D, *self.geo(D)).squeeze(-1))
