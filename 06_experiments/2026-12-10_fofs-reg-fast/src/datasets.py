"""Zero-leakage streaming dataset loaders and controlled stress-test perturbations.

Automatically resolves `./...` on Windows and `./...` inside WSL2.
Never loads an entire dataset into memory: yields one pair dict at a time to keep RSS < 1 GB.
"""

from __future__ import annotations
import hashlib
import io
import os
from pathlib import Path
import re
import zipfile
import numpy as np
import torch

CONF_SCENES = [
    "7-scenes-redkitchen",
    "sun3d-home_md-home_md_scan9_2012_sep_30",
    "sun3d-hotel_umd-maryland_hotel3",
    "sun3d-mit_lab_hj-lab_hj_tea_nov_2_2012_scan1_erika",
]

FINAL_SCENES = [
    "sun3d-home_at-home_at_scan1_2013_jan_1",
    "sun3d-hotel_uc-scan3",
    "sun3d-hotel_umd-maryland_hotel1",
    "sun3d-mit_76_studyroom-76-1studyroom2",
]

ALL_3DMATCH_SCENES = sorted(CONF_SCENES + FINAL_SCENES)


FINAL_UNLOCK_ENV = "FOFS_UNLOCK_FINAL"


def require_final_unlocked(scenes) -> None:
    """Refuse to read the final test scenes, which are reserved for one registered run approved by the user."""
    locked = sorted(set(scenes) & set(FINAL_SCENES))
    if locked and os.environ.get(FINAL_UNLOCK_ENV) != "approved-by-user":
        raise PermissionError(
            f"Final test scenes are locked: {locked}. They may be read once, after the user approves the final "
            "protocol. Use split_group='conf' or the development split instead; do not unlock this yourself."
        )


def resolve_data_root() -> Path:
    if os.name == "nt":
        return Path("./research/04_data")
    return Path("./research/04_data")


def subsample_indices(n: int, seed_idx: int, max_k: int, mode: str = "first") -> np.ndarray:
    if n <= max_k:
        return np.arange(n)
    if mode == "first":
        return np.arange(max_k)
    if mode == "random_seeded":
        rng = np.random.default_rng(1000 + seed_idx)
        return np.sort(rng.choice(n, size=max_k, replace=False))
    raise ValueError(f"Unknown subsample mode: {mode}")


def iter_dev_fpfh(subset: str = "all", max_N: int = 5000, limit: int | None = None):
    """Stream development FPFH pairs (1,331 total: 653 dev_lo, 678 dev_hi)."""
    root = resolve_data_root() / "processed" / "dev_fpfh"
    files = sorted(root.glob("*.npz"))
    if limit is not None:
        files = files[:limit]
    for f in files:
        idx = int(f.stem)
        with np.load(f, allow_pickle=False) as z:
            overlap = float(z["overlap"])
            is_lo = 0.1 < overlap <= 0.3
            ds = "dev_lo" if is_lo else "dev_hi"
            if subset == "lo" and not is_lo:
                continue
            if subset == "hi" and is_lo:
                continue
            src, dst = z["kpts_src"], z["kpts_dst"]
            sel = subsample_indices(len(src), idx, max_N, mode="random_seeded")
            yield {
                "pair_id": f"dev/{idx:05d}",
                "dataset": ds,
                "scene": str(z["scene"]),
                "overlap": overlap,
                "kpts_src": src[sel].astype(np.float32),
                "kpts_dst": dst[sel].astype(np.float32),
                "trans_gt": z["trans_gt"].astype(np.float64),
            }


def iter_mac_fpfh(bench: str = "3DLoMatch", split_group: str = "all", max_N: int = 7000):
    """Stream MAC++ FPFH pairs for 3DMatch (1,623) or 3DLoMatch (1,781)."""
    if bench not in ("3DMatch", "3DLoMatch"):
        raise ValueError(f"Unknown bench: {bench}")
    suffix = "_3dlomatch" if bench == "3DLoMatch" else ""
    if split_group == "conf":
        scenes = sorted(CONF_SCENES)
    elif split_group == "final":
        scenes = sorted(FINAL_SCENES)
    elif split_group == "all":
        scenes = ALL_3DMATCH_SCENES
    else:
        raise ValueError(f"Unknown split_group: {split_group}")
    require_final_unlocked(scenes)

    root = resolve_data_root() / "external" / "mac_pp" / bench / "all_fpfh"
    for scene in scenes:
        scene_dir = root / (scene + suffix)
        files = sorted(scene_dir.glob("*@corr.txt"))
        for corr_p in files:
            base = corr_p.name.split("@")[0]
            gt = np.loadtxt(scene_dir / f"{base}@GTmat.txt", delimiter=" ", dtype=np.float64)
            c = np.loadtxt(corr_p, delimiter=" ", dtype=np.float32, ndmin=2)
            sel = subsample_indices(len(c), 0, max_N, mode="first")
            yield {
                "pair_id": f"{bench}/{scene}/{base}",
                "dataset": bench,
                "scene": scene,
                "group": "conf" if scene in CONF_SCENES else "final",
                "kpts_src": c[sel, :3],
                "kpts_dst": c[sel, 3:6],
                "trans_gt": gt,
            }


def iter_mac_zip_descriptor(descriptor: str, bench: str = "3DLoMatch", max_N: int = 6000):
    """Stream FCGF or Predator correspondences directly from verified MAC++ zip archives."""
    data_root = resolve_data_root() / "external" / "MAC++"
    if descriptor == "fcgf":
        zip_path = data_root / "1tok_fcgf_fpfh.zip"
        pattern = rf"{bench}/all_fcgf/([^/]+)/([^/]+)@corr_fcgf\.txt"
        gt_rep = ("@corr_fcgf.txt", "@GTmat_fcgf.txt")
    elif descriptor == "predator":
        zip_path = data_root / "1" / "1tok_predator.zip"
        pattern = rf"{bench}/all_predator/([^/]+)/([^/]+)@corr\.txt"
        gt_rep = ("@corr.txt", "@GTmat.txt")
    else:
        raise ValueError(f"Unsupported zip descriptor: {descriptor}")

    suffix = "_3dlomatch" if bench == "3DLoMatch" else ""
    with zipfile.ZipFile(zip_path, "r") as zf:
        corr_entries = []
        for n in zf.namelist():
            m = re.fullmatch(pattern, n)
            if m:
                corr_entries.append((n, m.group(1), m.group(2)))
        corr_entries.sort(key=lambda x: x[0])
        require_final_unlocked(e[1][: -len(suffix)] if (suffix and e[1].endswith(suffix)) else e[1] for e in corr_entries)

        for entry_name, raw_scene, base in corr_entries:
            scene = raw_scene[: -len(suffix)] if (suffix and raw_scene.endswith(suffix)) else raw_scene
            c = np.loadtxt(io.BytesIO(zf.read(entry_name)), dtype=np.float32, ndmin=2)
            gt_name = entry_name.replace(gt_rep[0], gt_rep[1])
            gt = np.loadtxt(io.BytesIO(zf.read(gt_name)), dtype=np.float64)
            sel = subsample_indices(len(c), 0, max_N, mode="first")
            yield {
                "pair_id": f"{bench}_{descriptor}/{scene}/{base}",
                "dataset": f"{bench}_{descriptor}",
                "scene": scene,
                "group": "conf" if scene in CONF_SCENES else "final",
                "kpts_src": c[sel, :3],
                "kpts_dst": c[sel, 3:6],
                "trans_gt": gt,
            }


def _estimate_cloud_resolution(pts: np.ndarray, sample_k: int = 1024) -> float:
    """Compute median nearest-neighbor resolution `pr` of a 3D point cloud (in native units, e.g. mm)."""
    u = np.unique(pts, axis=0)
    if len(u) < 4:
        return 1.0
    if len(u) > sample_k:
        rng = np.random.default_rng(42)
        sub = u[rng.choice(len(u), size=sample_k, replace=False)]
    else:
        sub = u
    t = torch.tensor(sub, dtype=torch.float32)
    d = torch.cdist(t, t)
    d.fill_diagonal_(1e9)
    nn = d.min(dim=1).values.numpy()
    return float(np.median(nn))


def iter_u3m(max_N: int = 5000):
    """Stream U3M object-level millimeter benchmark (496 pairs) directly from U3M.zip."""
    zip_path = resolve_data_root() / "external" / "MAC++" / "U3M.zip"
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        xyz_cache: dict[str, tuple[np.ndarray, float]] = {}
        pair_dirs = sorted({n.split("/")[0] for n in names if "/" in n and "+" in n.split("/")[0]})

        for dname in pair_dirs:
            s_file, t_file = dname.split("+")
            for xf in (s_file, t_file):
                if xf not in xyz_cache:
                    pts = np.loadtxt(io.BytesIO(zf.read(xf)), skiprows=1, dtype=np.float32)
                    pr = _estimate_cloud_resolution(pts)
                    xyz_cache[xf] = (pts, pr)
            pts_s, pr_s = xyz_cache[s_file]
            pts_t, pr_t = xyz_cache[t_file]
            pr = 0.5 * (pr_s + pr_t)

            corr_idx = np.loadtxt(io.BytesIO(zf.read(f"{dname}/corr.txt")), dtype=np.int64, ndmin=2)
            gt = np.loadtxt(io.BytesIO(zf.read(f"{dname}/GTmat.txt")), dtype=np.float64)
            sel = subsample_indices(len(corr_idx), 0, max_N, mode="first")
            c_sub = corr_idx[sel]
            yield {
                "pair_id": f"U3M/{dname}",
                "dataset": "U3M",
                "scene": s_file.split("_")[0],
                "pr": pr,
                "kpts_src": pts_s[c_sub[:, 0]].astype(np.float32),
                "kpts_dst": pts_t[c_sub[:, 1]].astype(np.float32),
                "trans_gt": gt,
            }


def inject_repetitive_outliers(
    kpts_src: np.ndarray, kpts_dst: np.ndarray, ratio: float, seed: int = 2026
) -> tuple[np.ndarray, np.ndarray]:
    """Inject a coherent rigid false-clique outlier mode of size `int(N * ratio)` to simulate repetitive structures.

    Selects a spatially localized patch in `kpts_src`, applies a large false rigid motion (55 deg rotation + 1.1m shift),
    and snaps/synthesizes matching target points near an existing dense region of `kpts_dst` so every injected pair is
    mutually pairwise length-consistent (forming an adversarial SC2 clique!).
    """
    if ratio <= 0.0:
        return kpts_src, kpts_dst
    N = len(kpts_src)
    m = max(4, int(round(N * ratio)))
    if m >= N:
        return kpts_src, kpts_dst

    rng = np.random.default_rng(seed)
    # Pick a random anchor in src and its m nearest source points (a coherent local structure)
    anchor_s = kpts_src[rng.integers(0, N)]
    d_s = np.linalg.norm(kpts_src - anchor_s[None, :], axis=1)
    patch_idx = np.argsort(d_s)[:m]
    P_patch = kpts_src[patch_idx].copy()

    # Construct a false rigid transformation far from identity (55 deg around axis [1, -1, 0.5])
    axis = np.array([1.0, -1.0, 0.5], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    theta = np.radians(55.0)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
    R_false = np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)

    anchor_d = kpts_dst[rng.integers(0, N)].astype(np.float64)
    P_centered = P_patch.astype(np.float64) - P_patch.mean(axis=0, keepdims=True)
    Q_false = (P_centered @ R_false.T + anchor_d[None, :] + rng.normal(0.0, 0.003, size=P_patch.shape)).astype(np.float32)

    # Replace m random correspondence slots so total correspondence count N stays constant!
    replace_slots = rng.choice(N, size=m, replace=False)
    src_out = kpts_src.copy()
    dst_out = kpts_dst.copy()
    src_out[replace_slots] = P_patch
    dst_out[replace_slots] = Q_false
    return src_out, dst_out


def mean_center_pair(
    kpts_src: np.ndarray, kpts_dst: np.ndarray, trans_gt: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shift both point clouds to zero centroid (destroying sensor viewpoint origin (0,0,0)) and adjust GT pose."""
    cs = kpts_src.mean(axis=0, keepdims=True).astype(np.float64)
    cd = kpts_dst.mean(axis=0, keepdims=True).astype(np.float64)
    src_c = (kpts_src.astype(np.float64) - cs).astype(np.float32)
    dst_c = (kpts_dst.astype(np.float64) - cd).astype(np.float32)
    gt_c = np.asarray(trans_gt, dtype=np.float64).copy()
    gt_c[:3, 3] = gt_c[:3, :3] @ cs.reshape(3) + gt_c[:3, 3] - cd.reshape(3)
    return src_c, dst_c, gt_c
