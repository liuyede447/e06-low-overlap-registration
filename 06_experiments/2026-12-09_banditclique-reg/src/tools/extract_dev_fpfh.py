"""Build FPFH correspondences for the development split (3DMatch val scenes).

Input : Predator preprocessed fragments (.pth, numpy arrays) + configs/indoor/val_info.pkl
Output: one .npz per pair with src/dst correspondence coordinates, GT 4x4 (src -> dst),
        overlap and scene, plus manifest.json with the extraction parameters and stats.

Pickle-based inputs are read with allowlists only (no arbitrary code execution).
"""

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

PARAMS = {
    "voxel_size": 0.025,          # Predator fragments are already ~2.5 cm downsampled
    "normal_radius": 0.10, "normal_max_nn": 30,
    "fpfh_radius": 0.25, "fpfh_max_nn": 100,
    "matching": "nearest neighbour in FPFH space, src -> dst, one-way (as upstream demo)",
    "inlier_radius_for_stats": 0.10,
}

_ALLOWED_PKL = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
                ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
                ("numpy._core.multiarray", "scalar")}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED_PKL:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_pkl(path):
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


def load_pth(path):
    from numpy._core import multiarray as _ma
    allowed = [(_ma._reconstruct, "numpy.core.multiarray._reconstruct"),
               (np.ndarray, "numpy.ndarray"), (np.dtype, "numpy.dtype")]
    for name in ("Float64DType", "Float32DType"):
        allowed.append((getattr(np.dtypes, name), "numpy.dtypes." + name))
    with torch.serialization.safe_globals(allowed):
        return np.asarray(torch.load(path, weights_only=True), dtype=np.float64)


def fpfh(points):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd = pcd.voxel_down_sample(PARAMS["voxel_size"])
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=PARAMS["normal_radius"], max_nn=PARAMS["normal_max_nn"]))
    feat = o3d.pipelines.registration.compute_fpfh_feature(
        pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=PARAMS["fpfh_radius"], max_nn=PARAMS["fpfh_max_nn"]))
    return np.asarray(pcd.points), np.asarray(feat.data).T.astype(np.float32)


def process(job):
    idx, root, src_rel, tgt_rel, rot, trans, overlap, out_dir = job
    from sklearn.neighbors import NearestNeighbors
    src_pts, src_f = fpfh(load_pth(Path(root) / src_rel))
    dst_pts, dst_f = fpfh(load_pth(Path(root) / tgt_rel))
    nn = NearestNeighbors(n_neighbors=1).fit(dst_f)
    _, ind = nn.kneighbors(src_f)
    kpts_src = src_pts.astype(np.float32)
    kpts_dst = dst_pts[ind[:, 0]].astype(np.float32)
    gt = np.eye(4)
    gt[:3, :3] = rot
    gt[:3, 3] = np.asarray(trans).reshape(3)
    warped = kpts_src @ gt[:3, :3].T + gt[:3, 3]
    inlier_ratio = float(np.mean(np.linalg.norm(warped - kpts_dst, axis=1) < PARAMS["inlier_radius_for_stats"]))
    scene = src_rel.split("/")[1]
    np.savez_compressed(Path(out_dir) / f"{idx:05d}.npz", kpts_src=kpts_src, kpts_dst=kpts_dst,
                        trans_gt=gt, overlap=np.float64(overlap), scene=scene,
                        src=src_rel, tgt=tgt_rel)
    return {"idx": idx, "scene": scene, "n_corr": int(len(kpts_src)), "overlap": float(overlap),
            "inlier_ratio": inlier_ratio}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predator_root", default="./research/04_data/external/predator/data/indoor")
    ap.add_argument("--val_info", default="./research/04_data/external/predator/val_info.pkl")
    ap.add_argument("--out", default="./research/04_data/processed/dev_fpfh")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    info = load_pkl(args.val_info)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    jobs = [(i, args.predator_root, info["src"][i], info["tgt"][i], info["rot"][i], info["trans"][i],
             info["overlap"][i], str(out)) for i in range(len(info["src"]))]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        stats = sorted(ex.map(process, jobs, chunksize=8), key=lambda r: r["idx"])
    ir = np.array([s["inlier_ratio"] for s in stats])
    ov = np.array([s["overlap"] for s in stats])
    summary = {
        "params": PARAMS, "n_pairs": len(stats), "seconds": round(time.time() - t0, 1),
        "n_low_overlap_0.1_0.3": int(((ov > 0.1) & (ov <= 0.3)).sum()),
        "n_high_overlap_gt_0.3": int((ov > 0.3).sum()),
        "median_n_corr": float(np.median([s["n_corr"] for s in stats])),
        "median_inlier_ratio_low": float(np.median(ir[(ov > 0.1) & (ov <= 0.3)])),
        "median_inlier_ratio_high": float(np.median(ir[ov > 0.3])),
        "pairs": stats,
    }
    (out / "manifest.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "pairs"}, indent=1))


if __name__ == "__main__":
    main()
