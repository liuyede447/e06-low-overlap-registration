"""KITTI stage 1: GeoTransformer (official code, KITTI config, released KITTI weights) on pairs from sequences it never trained on.
Rules: plan_kitti.md.

Pairs: (a) the judged KITTI-LC check split restricted to sequence 08 (GeoTransformer trains on 00-05, validates on 06-07);
       (b) the standard KITTI-10m test pairs (sequences 08-10), to check that GeoTransformer runs at its published level.
Input: the archive's raw Velodyne scans, voxel-downsampled at 0.3 m with open3d as GeoTransformer's data/Kitti/downsample_pcd.py.
ref = archive target cloud, src = archive source cloud, so GeoTransformer's estimate maps source -> target like the archive pose.
Neighbour limits: the official calibration, run on archive scan pairs from training sequences 00/02/05 (the official KITTI train
files are not available here), with the official train augmentation and seeds 0.

Usage (WSL, scripts/env_kitti.sh): python scripts/gt_kitti.py smoke | run
"""
import io
import json
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

import gtx  # noqa: F401
from config import make_cfg
from model import create_model
from geotransformer.datasets.registration.kitti.dataset import OdometryKittiPairDataset
from geotransformer.utils.data import calibrate_neighbors_stack_mode, registration_collate_fn_stack_mode
from geotransformer.utils.torch import release_cuda, to_cuda

HERE = Path(__file__).resolve().parents[1]
RES = Path(__file__).resolve().parents[3]
G = RES / "05_code/third_party/GeoTransformer"
LISTS = RES / "05_code/third_party/HyperGCT/misc/kitti_lc"
ZIP = RES / "04_data/external/MAC++/kitti_1tok.zip"
SPLIT = RES / "06_experiments/2026-12-11_registration-accept/results/kitti/split.json"
WEIGHTS = G / "weights/geotransformer-kitti.pth.tar"
OUT = HERE / "results/geotr_kitti"
BAND = {"kitti_lc_test_0_10": "test_0_10", "kitti_lc_test_10_20": "test_10_20", "kitti_lc_test_20_30": "test_20_30", "kitti_10m_fpfh": "test_10m"}
Z = zipfile.ZipFile(ZIP)


def rows(folder):
    return [l.split() for l in (LISTS / f"{BAND[folder]}.txt").read_text().splitlines()[1:] if l.strip()]


def pcd(b):
    head, body = b.split(b"DATA binary\n", 1)
    h = dict(x.split(" ", 1) for x in head.decode().splitlines() if x and x[0] != "#")
    return np.frombuffer(body, np.float32, 3 * int(h["POINTS"])).reshape(-1, 3)


def scan(folder, num, side):
    """Raw scan of the archive pair, 0.3 m voxel grid as in the official preprocessing."""
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(pcd(Z.read(f"{folder}/{num}/raw_{side}.pcd")).astype(np.float64))
    return np.asarray(p.voxel_down_sample(0.3).points).astype(np.float32)


def gtmat(folder, num):
    return np.loadtxt(io.BytesIO(Z.read(f"{folder}/{num}/fpfh@gtmat.txt")))


class ArchivePairs(OdometryKittiPairDataset):
    """The official KITTI pair dataset (augmentation, point limit) over archive scans instead of the extracted odometry files."""

    def __init__(self, pairs, **k):
        torch.utils.data.Dataset.__init__(self)
        self.dataset_root, self.subset, self.return_corr_indices, self.matching_radius = "", "train", False, None  # osp.join("", name) == name
        self.point_limit = k["point_limit"]
        self.use_augmentation = k["use_augmentation"]
        self.augmentation_noise, self.augmentation_min_scale = k["augmentation_noise"], k["augmentation_min_scale"]
        self.augmentation_max_scale, self.augmentation_shift = k["augmentation_max_scale"], k["augmentation_shift"]
        self.augmentation_rotation = k["augmentation_rotation"]
        self.metadata = [{"seq_id": s, "frame0": 0, "frame1": 0, "pcd0": f"{f}|{n}|tgt", "pcd1": f"{f}|{n}|src", "transform": gtmat(f, n)} for f, n, s in pairs]

    def _load_point_cloud(self, file_name):
        points = scan(*file_name.split("|"))
        if self.point_limit is not None and points.shape[0] > self.point_limit:
            points = points[np.random.permutation(points.shape[0])[: self.point_limit]]
        return points


def train_seq_pairs():
    """Archive pairs (in the KITTI-LC tune split) whose sequence is a GeoTransformer training sequence (00, 02, 05)."""
    out = []
    for sub, folder, num, group in json.loads(SPLIT.read_text())["tune"]:
        s = int(rows(folder)[int(num)][0])
        if s in (0, 2, 5):
            out.append((folder, num, s))
    return out


def neighbor_limits(cfg):
    p = HERE / "results/neighbor_limits_kitti.json"
    if p.exists():
        return json.loads(p.read_text())["limits"]
    np.random.seed(0)
    random.seed(0)
    pairs = train_seq_pairs()
    ds = ArchivePairs(pairs, point_limit=cfg.train.point_limit, use_augmentation=cfg.train.use_augmentation, augmentation_noise=cfg.train.augmentation_noise,
                      augmentation_min_scale=cfg.train.augmentation_min_scale, augmentation_max_scale=cfg.train.augmentation_max_scale,
                      augmentation_shift=cfg.train.augmentation_shift, augmentation_rotation=cfg.train.augmentation_rotation)
    lim = [int(x) for x in calibrate_neighbors_stack_mode(ds, registration_collate_fn_stack_mode, cfg.backbone.num_stages, cfg.backbone.init_voxel_size, cfg.backbone.init_radius)]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"limits": lim, "pairs_available": len(pairs), "how": "official calibrate_neighbors_stack_mode, official train augmentation, archive pairs from training sequences 00/02/05, seeds 0"}))
    return lim


def test_pairs():
    """(sub, folder, num, seq): judged check split restricted to sequence 08, then every KITTI-10m pair (sequences 08-10)."""
    lc = [(sub, f, n, int(rows(f)[int(n)][0])) for sub, f, n, _ in json.loads(SPLIT.read_text())["check"]]
    lc = [x for x in lc if x[3] == 8]
    ten = rows("kitti_10m_fpfh")
    ids = sorted({int(x.split("/")[1]) for x in Z.namelist() if x.startswith("kitti_10m_fpfh/") and x.count("/") >= 2 and x.split("/")[1]})
    return lc + [("10m", "kitti_10m_fpfh", str(i), int(ten[i][0])) for i in ids]


@torch.no_grad()
def infer(model, cfg, lim, folder, num):
    ref, src = scan(folder, num, "tgt"), scan(folder, num, "src")
    d = {"seq_id": 0, "ref_frame": 0, "src_frame": 0, "ref_points": ref, "src_points": src, "ref_feats": np.ones((len(ref), 1), np.float32),
         "src_feats": np.ones((len(src), 1), np.float32), "transform": np.eye(4, dtype=np.float32)}  # no reference pose enters the model
    batch = registration_collate_fn_stack_mode([d], cfg.backbone.num_stages, cfg.backbone.init_voxel_size, cfg.backbone.init_radius, lim)
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = release_cuda(model(to_cuda(batch)))
    torch.cuda.synchronize()
    return {"s": out["src_corr_points"], "d": out["ref_corr_points"], "own_src_to_tgt": out["estimated_transform"].astype(np.float64), "infer_s": time.perf_counter() - t,
            "n_src": len(src), "n_ref": len(ref)}


def main(mode):
    cfg = make_cfg()
    lim = neighbor_limits(cfg)
    print("neighbor limits", lim, flush=True)
    P = test_pairs()
    print("pairs", len(P), {k: sum(1 for p in P if p[0] == k) for k in sorted({p[0] for p in P})}, flush=True)
    model = create_model(cfg).cuda().eval()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=False)["model"])
    if mode == "smoke":
        for sub, f, n, seq in [P[i] for i in np.linspace(0, len(P) - 1, 10).astype(int)]:
            r, Gm = infer(model, cfg, lim, f, n), gtmat(f, n)
            res = np.linalg.norm(r["s"] @ Gm[:3, :3].T + Gm[:3, 3] - r["d"], axis=1)
            rev = np.linalg.norm(r["d"] @ Gm[:3, :3].T + Gm[:3, 3] - r["s"], axis=1)
            print(sub, n, "seq", seq, "points", r["n_src"], r["n_ref"], "matches", len(r["s"]), "inliers<0.6 m", round(float((res < 0.6).mean()), 3), "reverse", round(float((rev < 0.6).mean()), 3),
                  "own vs G max abs", round(float(np.abs(r["own_src_to_tgt"] - Gm).max()), 3), round(r["infer_s"], 3), flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, (sub, f, n, seq) in enumerate(P):
        p = OUT / f"{sub}_{n}.npz"
        if p.exists():
            continue
        r = infer(model, cfg, lim, f, n)
        np.savez_compressed(p, sub=sub, folder=f, num=n, seq=seq, **r)
        torch.cuda.empty_cache()
        if i % 100 == 0:
            print(i, round(time.time() - t0), flush=True)
    print("DONE", len(P), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
