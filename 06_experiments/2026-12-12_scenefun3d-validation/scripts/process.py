"""V4 data preparation for one SceneFun3D visit (results/plan_draft.md, sections 参考位姿和片段 and 场景合格的条件).
Looks at the reference poses and the laser scan only; no registration method and no feature matching runs here.

WSL:  python process.py <raw_visit_dir> <video_id> <out_json> <fragment_dir>
Writes <out_json> (always, atomically) and, for a qualifying scene, the fragments used by its drawn pairs as
<fragment_dir>/cloud_bin_<k>.npy (float32, metres, each in the camera frame of its first depth frame).

Conventions (SceneFun3D utils/data_parser.py, commit e37c166): .traj lines are world->camera (timestamp, axis-angle,
translation) and are inverted; <video>_refined_transform.npy maps Faro to ARKit coordinates; the laser scan and
hires_poses.traj (COLMAP) are in the Faro frame. COLMAP poses belong to the hi-res camera, which differs from the
low-res depth camera by a multiple of 90 degrees about the optical axis; the multiple is fixed per video from the
ARKit poses (as in ../2026-12-11_arkitscenes-pilot/protocol_scenefun3d.md, 实现修正).
ARKitScenes lowres depth: uint16 millimetres, one .pincam (w h fx fy cx cy) per frame.
PLY parsing, laser downsampling, ICP and the pair error are copied from ../2026-12-11_arkitscenes-pilot/scripts/
laser_check.py (that module imports PIL, which the WSL environment lacks).
"""
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

SEED = 20261212
MATCH_S = 0.010                                  # depth frame <-> COLMAP pose
MAX_AXIS_RESIDUAL_DEG = 20.0  # only guards an unambiguous choice of the multiple of 90 degrees: lowres_wide and hires_wide
                              # are the same camera, so the residual measures ARKit-vs-COLMAP disagreement, not the
                              # reference; the laser check below tests the reference (was 3.0 until 01:02, see 决策记录)
PER, MIN_POINTS = 50, 1000                       # frames per fragment, smallest fragment kept
TSDF_VOXEL, TSDF_TRUNC, DEPTH_MAX = 0.01, 0.04, 3.5
VOXEL, OVERLAP_R = 0.025, 0.02                   # fragment grid; overlap radius (V3 definition)
LOW, CAP, MIN_LOW = (0.1, 0.3), 20, 3            # low-overlap band, pairs drawn per band, fewest low pairs
LASER_VOXEL, ICP_DIST, ICP_ITERS, MIN_FITNESS = 0.02, 0.05, 50, 0.5
BAD_DEG, BAD_M, MIN_CHECKABLE_SHARE = 5.0, 0.10, 0.6
MIN_CHECKED_LOW = 3       # drawn low-overlap pairs with both ends checkable (2026-12-12 review, M1)


def read_traj(path):
    rows = np.array([list(map(float, l.split())) for l in Path(path).read_text().splitlines() if l.strip()])
    P = np.tile(np.eye(4), (len(rows), 1, 1))
    P[:, :3, :3] = Rotation.from_rotvec(rows[:, 1:4]).as_matrix()
    P[:, :3, 3] = rows[:, 4:7]
    return rows[:, 0], np.linalg.inv(P)


def stamp(name):  # 42444789_1234.567.png -> 1234.567
    return float(name.rsplit("_", 1)[1].rsplit(".", 1)[0])


def read_header(path):
    with open(path, "rb") as f:
        lines = []
        while True:
            lines.append(f.readline().decode("ascii").strip())
            if lines[-1] == "end_header":
                return lines, f.tell()


def ply_dtype(lines):
    types = {"double": "<f8", "float": "<f4", "uchar": "u1", "int": "<i4", "uint": "<u4"}
    assert "format binary_little_endian 1.0" in lines
    fields, n, in_vertex = [], None, False
    for line in lines:
        tok = line.split()
        if tok[:2] == ["element", "vertex"]:
            n, in_vertex = int(tok[2]), True
        elif tok[:1] == ["element"]:
            in_vertex = False
        elif tok[:1] == ["property"] and in_vertex:
            fields.append((tok[2], types[tok[1]]))
    return np.dtype(fields), n


def downsample(p, voxel):
    _, first, inv = np.unique(np.floor(p / voxel).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    out = np.zeros((len(first), 3))
    np.add.at(out, inv.ravel(), p)
    return out / np.bincount(inv.ravel())[:, None]


def apply(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


def icp(src, dst, tree, nrm):
    T, cur = np.eye(4), src.copy()
    x, rank, sv, it = None, 0, np.zeros(0), -1
    for it in range(ICP_ITERS):
        d, j = tree.query(cur, distance_upper_bound=ICP_DIST)
        m = np.isfinite(d)
        if m.sum() < 6:
            break
        p, q, n = cur[m], dst[j[m]], nrm[j[m]]
        A = np.hstack([np.cross(p, n), n])
        x, _, rank, sv = np.linalg.lstsq(A, ((q - p) * n).sum(1), rcond=None)
        step = np.eye(4)
        step[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
        step[:3, 3] = x[3:]
        cur, T = apply(step, cur), step @ T
        if np.linalg.norm(x) < 1e-6:
            break
    d, _ = tree.query(cur, distance_upper_bound=ICP_DIST)
    m = np.isfinite(d)
    diag = {"iterations": it + 1, "converged": x is not None and bool(np.linalg.norm(x) < 1e-6),
            "rank": int(rank), "cond": float(sv[0] / sv[-1]) if len(sv) == 6 and sv[-1] > 0 else None,
            "residual_median_m": float(np.median(d[m])) if m.any() else None}
    return T, float(m.mean()), diag


def rel_error(Ci, Cj, center):
    E = np.linalg.inv(Ci) @ Cj
    ang = float(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))
    return ang, float(np.linalg.norm(apply(E, center[None])[0] - center))


def normals_chunk(p, tree, s, k=16):
    _, idx = tree.query(p[s:s + 200_000], k=k)
    nb = p[idx] - p[idx].mean(1, keepdims=True)
    return np.linalg.svd(nb, full_matrices=False)[2][:, -1, :]


def overlap(a, b, T):
    a = apply(T, a)
    return float(min((cKDTree(b).query(a, distance_upper_bound=OVERLAP_R)[0] <= OVERLAP_R).mean(),
                     (cKDTree(a).query(b, distance_upper_bound=OVERLAP_R)[0] <= OVERLAP_R).mean()))


EMPTY_FRAMES = []


def depth_image(dz, name):
    tmp = f"/dev/shm/v4_{os.getpid()}.png"
    with open(tmp, "wb") as h:
        h.write(dz.read(name))
    d = o3d.io.read_image(tmp)
    os.remove(tmp)
    assert np.asarray(d).dtype == np.uint16, np.asarray(d).dtype
    return d


def fragment(chunk, dz, iz):
    """TSDF fusion of the chunk's depth frames in the camera frame of its first frame (Open3D tensor VoxelBlockGrid as
    in ../2026-12-11_sun3d-new/scripts/fragments.py; the legacy ScalableTSDFVolume returned no points in this
    environment), weight threshold 3, then a 2.5 cm grid."""
    import open3d.core as oc
    g = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight"), (oc.float32, oc.float32), ((1), (1)), TSDF_VOXEL, 16, 4000, oc.Device("CPU:0"))
    T0inv = np.linalg.inv(chunk[0][1])
    mult = TSDF_TRUNC / TSDF_VOXEL
    for _, c2w, dname, iname in chunk:
        L = depth_image(dz, dname)
        a = np.asarray(L)
        if not ((a > 0) & (a <= DEPTH_MAX * 1000)).any():  # nothing within 3.5 m: Open3D aborts on such a frame, and it adds nothing
            EMPTY_FRAMES.append(dname)
            continue
        D = o3d.t.geometry.Image.from_legacy(L)
        w, h, fx, fy, cx, cy = map(float, iz.read(iname).split())
        assert tuple(D.as_tensor().shape[:2]) == (int(h), int(w))
        K = oc.Tensor(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]))
        E = oc.Tensor(np.linalg.inv(T0inv @ c2w))
        c = g.compute_unique_block_coordinates(D, K, E, 1000.0, DEPTH_MAX, mult)
        g.integrate(c, D, K, E, 1000.0, DEPTH_MAX, mult)
    p = g.extract_point_cloud(3.0).to_legacy()
    return np.asarray(p.voxel_down_sample(VOXEL).points) if len(p.points) else np.zeros((0, 3))


def main():
    vdir_visit, video, out, fdir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    visit, t0 = vdir_visit.name, time.time()
    vdir = vdir_visit / video
    r = {"visit": visit, "video": video, "script": "process.py"}

    def done(reason):
        r.update({"qualifies": not reason, "reason": reason, "seconds": round(time.time() - t0, 1)})
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(r, indent=1))
        tmp.replace(out)
        print(visit, "ok" if not reason else "OUT " + reason, {k: r.get(k) for k in ("fragments", "low", "high")}, flush=True)

    need = [vdir_visit / f"{visit}_laser_scan.ply", vdir_visit / f"{visit}_crop_mask.npy", vdir / "hires_poses.traj",
            vdir / f"{video}_refined_transform.npy", vdir / "lowres_wide.traj", vdir / "lowres_depth.zip", vdir / "lowres_wide_intrinsics.zip"]
    if missing := [p.name for p in need if not p.exists()]:
        return done("unreadable: missing " + ",".join(missing))
    try:
        T = np.load(vdir / f"{video}_refined_transform.npy", allow_pickle=False)
        ts_c, P_c = read_traj(vdir / "hires_poses.traj")
        ts_a, P_a = read_traj(vdir / "lowres_wide.traj")
        dz, iz = zipfile.ZipFile(vdir / "lowres_depth.zip"), zipfile.ZipFile(vdir / "lowres_wide_intrinsics.zip")
    except (ValueError, IndexError, KeyError, zipfile.BadZipFile) as e:  # malformed files only; MemoryError and I/O errors exit non-zero and are retried
        return done("unreadable: " + repr(e)[:150])
    P_a = np.einsum("ij,njk->nik", np.linalg.inv(T), P_a)          # ARKit poses in the Faro frame

    # fixed multiple of 90 degrees about the optical axis, from COLMAP vs ARKit at common timestamps
    rel = []
    for t, A in zip(ts_c, P_c):
        j = int(np.argmin(np.abs(ts_a - t)))
        if abs(ts_a[j] - t) <= MATCH_S:
            rel.append(A[:3, :3].T @ P_a[j][:3, :3])
    if len(rel) < 10:
        return done("unreadable: fewer than 10 COLMAP poses with an ARKit pose within 10 ms")
    med = Rotation.from_matrix(np.array(rel)).mean().as_matrix()
    cands = [Rotation.from_euler("z", k * 90, degrees=True).as_matrix() for k in range(4)]
    k = int(np.argmin([np.linalg.norm(med - c) for c in cands]))
    resid = float(np.degrees(np.linalg.norm(Rotation.from_matrix(cands[k].T @ med).as_rotvec())))
    r["axis_fix"] = {"k_times_90deg": k, "frames": len(rel), "residual_deg": resid}
    if resid > MAX_AXIS_RESIDUAL_DEG:
        return done("axis residual above 20 degrees")
    per = np.degrees(np.linalg.norm(Rotation.from_matrix(np.einsum("ji,njk->nik", cands[k], np.array(rel))).as_rotvec(), axis=1))
    r["axis_fix"] |= {"per_frame_deg_median_p95_max": [float(np.median(per)), float(np.quantile(per, 0.95)), float(per.max())],
                      "frames_nearest_to_chosen": float(np.mean([int(np.argmin([np.linalg.norm(R_ - c) for c in cands])) == k for R_ in rel]))}
    M = np.eye(4)
    M[:3, :3] = cands[k]
    P_c = P_c @ M

    dnames = {stamp(n): n for n in dz.namelist() if n.endswith(".png")}
    inames = {stamp(n): n for n in iz.namelist() if n.endswith(".pincam")}
    dkeys = np.array(sorted(dnames))
    frames = []
    for t, c2w in zip(ts_c, P_c):
        j = int(np.argmin(np.abs(dkeys - t)))
        if abs(dkeys[j] - t) <= MATCH_S and dkeys[j] in inames:
            frames.append((t, c2w, dnames[dkeys[j]], inames[dkeys[j]]))
    used_depth = [f[2] for f in frames]
    r["time_checks"] = {"colmap_increasing": bool(np.all(np.diff(ts_c) > 0)), "depth_frames_unique": len(set(used_depth)) == len(used_depth),
                        "colmap_without_depth": len(ts_c) - len(frames)}
    F = {}
    for i in range(len(frames) // PER):
        chunk = frames[i * PER:(i + 1) * PER]
        p = fragment(chunk, dz, iz)
        if len(p) >= MIN_POINTS:
            F[i] = (p, chunk[0][1], chunk[-1][0] - chunk[0][0])
    r |= {"colmap_poses": len(ts_c), "posed_depth_frames": len(frames), "fragments": len(F), "frames_without_depth_within_3_5m": len(EMPTY_FRAMES),
          "median_points": int(np.median([len(f[0]) for f in F.values()])) if F else 0}

    O = []
    for a in F:
        for b in F:
            if a < b:
                o = overlap(F[a][0], F[b][0], np.linalg.inv(F[b][1]) @ F[a][1])
                if o > LOW[0]:
                    O.append((a, b, o))
    g, chosen = np.random.default_rng([SEED, int(visit)]), []
    for low in (True, False):
        c = [x for x in O if (x[2] <= LOW[1]) == low]
        r["low" if low else "high"] = len(c)
        chosen += [c[i] for i in sorted(g.permutation(len(c))[:CAP])]
    if r["low"] < MIN_LOW:
        return done("fewer than 3 low-overlap pairs")

    # laser check of the fragments in the drawn pairs
    ply = vdir_visit / f"{visit}_laser_scan.ply"
    lines, offset = read_header(ply)
    dt, n = ply_dtype(lines)
    raw = np.memmap(ply, dtype=dt, mode="r", offset=offset, shape=(n,))
    mask = np.load(vdir_visit / f"{visit}_crop_mask.npy", allow_pickle=False)
    if mask.shape != (n,):
        return done("unreadable: crop mask length differs from the laser scan")
    idx = np.flatnonzero(mask)
    laser = np.concatenate([downsample(np.stack([raw["x"][idx[s:s + 2_000_000]], raw["y"][idx[s:s + 2_000_000]],
                                                 raw["z"][idx[s:s + 2_000_000]]], 1).astype(np.float64), LASER_VOXEL)
                            for s in range(0, len(idx), 2_000_000)])
    laser = downsample(laser, LASER_VOXEL)
    del raw, mask, idx
    tree = cKDTree(laser)
    nrm = np.concatenate([normals_chunk(laser, tree, s) for s in range(0, len(laser), 200_000)])
    used = sorted({i for a, b, _ in chosen for i in (a, b)})
    chk = {}
    for i in used:
        W = apply(F[i][1], F[i][0])
        C, fit, diag = icp(W, laser, tree, nrm)
        chk[i] = {"fitness": fit, "checkable": fit >= MIN_FITNESS, "C": C, "center": W.mean(0), "diag": diag}
    r["laser_points_voxel"] = len(laser)
    r["checkable_fragments"], r["checked_fragments"] = sum(c["checkable"] for c in chk.values()), len(chk)
    r["pairs"] = []
    for a, b, o in chosen:
        p = {"src": a, "tgt": b, "overlap": o, "truth": (np.linalg.inv(F[b][1]) @ F[a][1]).tolist(),
             "both_checkable": chk[a]["checkable"] and chk[b]["checkable"]}
        if p["both_checkable"]:
            p["laser_deg"], p["laser_m"] = rel_error(chk[a]["C"], chk[b]["C"], chk[b]["center"])
        r["pairs"].append(p)
    r["fragment_check"] = {str(i): {"fitness": c["fitness"], "checkable": c["checkable"], "seconds_span": F[i][2],
                                    "corr_deg": rel_error(np.eye(4), c["C"], c["center"])[0], "corr_m": float(np.linalg.norm(c["C"][:3, 3])),
                                    **c["diag"]} for i, c in chk.items()}
    r["low_both_checkable"] = sum(p["both_checkable"] for p in r["pairs"] if p["overlap"] <= LOW[1])
    if r["checkable_fragments"] < MIN_CHECKABLE_SHARE * len(chk):
        return done("laser check: fewer than 60% of fragments checkable")
    if any(p["both_checkable"] and (p["laser_deg"] > BAD_DEG or p["laser_m"] > BAD_M) for p in r["pairs"]):
        return done("laser check: a pair off by more than 5 degrees or 0.10 m")
    if r["low_both_checkable"] < MIN_CHECKED_LOW:
        return done("laser check: fewer than 3 drawn low-overlap pairs with both ends checkable")
    fdir.mkdir(parents=True, exist_ok=True)
    for i in used:
        np.save(fdir / f"cloud_bin_{i}.npy", F[i][0].astype(np.float32))
    done("")


if __name__ == "__main__":
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    main()
