"""Stage 1: GeoTransformer (official code, config and released 3DMatch weights) on the four used test scenes.
Saves, per pair, all fine-level correspondences and GeoTransformer's own LGR estimate. Rules: plan.md.

Usage (WSL, via scripts/env.sh):
  python scripts/gt_match.py smoke     12 spread pairs; prints direction / inlier / on-fragment checks only, no registration result
  python scripts/gt_match.py run       every pair, resumable
"""
import io
import json
import pickle
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

import gtx  # noqa: F401  (official C++ extension)
from config import make_cfg
from model import create_model
from geotransformer.datasets.registration.threedmatch.dataset import ThreeDMatchPairDataset
from geotransformer.utils.data import calibrate_neighbors_stack_mode, registration_collate_fn_stack_mode
from geotransformer.utils.torch import release_cuda, to_cuda

HERE = Path(__file__).resolve().parents[1]
RES = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RES / "06_experiments/2026-12-10_candidate-funnel/scripts"))
import usedhalf  # noqa: E402  (refuses the locked scenes)

G = RES / "05_code/third_party/GeoTransformer"
WEIGHTS = G / "weights/geotransformer-3dmatch.pth.tar"
ZIP = RES / "04_data/external/predator/data.zip"
OUT = HERE / "results/geotr_used"


class ZipPairs(ThreeDMatchPairDataset):
    """The official dataset class; only the file access goes through the Predator archive instead of an extracted folder."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.zip = zipfile.ZipFile(ZIP)

    def _load_point_cloud(self, file_name):
        points = torch.load(io.BytesIO(self.zip.read("data/indoor/" + file_name)), weights_only=False)
        if self.point_limit is not None and points.shape[0] > self.point_limit:
            indices = np.random.permutation(points.shape[0])[: self.point_limit]
            points = points[indices]
        return points


def neighbor_limits(cfg):
    p = HERE / "results/neighbor_limits.json"
    if p.exists():
        return json.loads(p.read_text())["limits"]
    np.random.seed(0)
    train = ZipPairs(str(G / "data/3DMatch"), "train", point_limit=cfg.train.point_limit, use_augmentation=cfg.train.use_augmentation,
                     augmentation_noise=cfg.train.augmentation_noise, augmentation_rotation=cfg.train.augmentation_rotation)
    lim = calibrate_neighbors_stack_mode(train, registration_collate_fn_stack_mode, cfg.backbone.num_stages, cfg.backbone.init_voxel_size, cfg.backbone.init_radius)
    lim = [int(x) for x in lim]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"limits": lim, "how": "official calibrate_neighbors_stack_mode on the official train dataset, np.random.seed(0)"}))
    return lim


def load_model(cfg):
    m = create_model(cfg).cuda().eval()
    m.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=False)["model"])
    return m


def official_order():
    """(benchmark, scene, frag pair) -> (ref frag, src frag) as in GeoTransformer's own test metadata (ref = frag_id0)."""
    out = {}
    for bench in ("3DLoMatch", "3DMatch"):
        with open(G / f"data/3DMatch/metadata/{bench}.pkl", "rb") as f:
            for m in pickle.load(f):
                out[bench, m["scene_name"], frozenset((m["frag_id0"], m["frag_id1"]))] = (m["frag_id0"], m["frag_id1"])
    return out


def pair_dict(half, key, order):
    """ref/src exactly as GeoTransformer's official evaluation orders the pair. No reference pose enters the model."""
    bench, s, a, b = key
    r, q = order[bench, s, frozenset((a, b))]
    ref, src = (half.cloud(s, v).numpy().astype(np.float32) for v in (r, q))
    return {"scene_name": s, "ref_frame": r, "src_frame": q, "overlap": 0.0, "ref_points": ref, "src_points": src,
            "ref_feats": np.ones((len(ref), 1), np.float32), "src_feats": np.ones((len(src), 1), np.float32), "transform": np.eye(4, dtype=np.float32)}


def archive_direction(key, d, r):
    """Archive convention: s on the first cloud of the key, d on the second, pose first -> second."""
    if d["ref_frame"] == key[2]:  # ref is the first cloud: estimate maps second -> first
        return r["ref_corr"], r["src_corr"], np.linalg.inv(r["est_src_to_ref"].astype(np.float64))
    return r["src_corr"], r["ref_corr"], r["est_src_to_ref"].astype(np.float64)  # src is the first cloud: estimate maps first -> second


@torch.no_grad()
def infer(model, cfg, lim, d):
    batch = registration_collate_fn_stack_mode([d], cfg.backbone.num_stages, cfg.backbone.init_voxel_size, cfg.backbone.init_radius, lim)
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = model(to_cuda(batch))
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    out = release_cuda(out)
    return {"ref_corr": out["ref_corr_points"], "src_corr": out["src_corr_points"], "corr_scores": out["corr_scores"], "est_src_to_ref": out["estimated_transform"], "infer_s": dt}


def name(key):
    return f"{key[0]}_{key[1]}_{key[2]}_{key[3]}.npz"


def main(mode):
    cfg = make_cfg()
    lim = neighbor_limits(cfg)
    print("neighbor limits", lim, flush=True)
    half = usedhalf.Half()
    keys = half.keys()
    assert len(keys) == 876 + 845, len(keys)
    model = load_model(cfg)
    order = official_order()
    if mode == "smoke":
        from scipy.spatial import cKDTree
        fwd = lambda P, Q, T: np.linalg.norm(P @ T[:3, :3].T + T[:3, 3] - Q, axis=1)
        pick = [keys[i] for i in np.linspace(0, len(keys) - 1, 12).astype(int)]
        for i, key in zip([keys.index(k) for k in pick], pick):
            d = pair_dict(half, key, order)
            r = infer(model, cfg, lim, d)
            s, dd, own = archive_direction(key, d, r)
            s0, d0, Gm, _ = half.matches(key, "fpfh", i, cap=None)
            X, Y = (half.cloud(key[1], v).numpy() for v in key[2:])
            on = [float(np.median(cKDTree(C).query(P)[0])) for C, P in ((X, s), (Y, dd))]
            print(key[0], key[1][:22], key[2:], "ref", d["ref_frame"], "n", len(s),
                  "| archive FPFH inliers", round(float((fwd(s0, d0, Gm) < 0.1).mean()), 3),
                  "| GeoTr s->d under Gm", round(float((fwd(s, dd, Gm) < 0.1).mean()), 3), "reverse", round(float((fwd(dd, s, Gm) < 0.1).mean()), 3),
                  "| median dist to fragment (m)", [round(x, 4) for x in on], "| own pose vs Gm max abs", round(float(np.abs(own - Gm).max()), 3), round(r["infer_s"], 3), flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, key in enumerate(keys):
        p = OUT / name(key)
        if p.exists():
            continue
        d = pair_dict(half, key, order)
        r = infer(model, cfg, lim, d)
        s, dd, own = archive_direction(key, d, r)
        np.savez_compressed(p, bench=key[0], scene=key[1], pair=np.array(key[2:]), index=i, ref_frame=d["ref_frame"], s=s, d=dd, own_first_to_second=own, **r)
        if i % 100 == 0:
            print(i, round(time.time() - t0), flush=True)
        torch.cuda.empty_cache()
    print("DONE", len(keys), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
