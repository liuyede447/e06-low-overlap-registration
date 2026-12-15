"""Descriptive only: how far the camera moves within a fragment (50 posed frames) of each qualifying scene.
The frozen method orients normals and tests free space from the fragment origin (first camera); 3DMatch fragments span
about 1.7 s. Reads only COLMAP trajectories.  python -I scripts/camera_motion.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

H = Path(__file__).resolve().parents[1]
RAW = H.parents[1] / "04_data/external/scenefun3d_v4/raw"
out = []
for f in sorted((H / "results/scenes").glob("*.json")):
    r = json.loads(f.read_text())
    if not r["qualifies"]:
        continue
    rows = np.array([list(map(float, l.split())) for l in (RAW / r["visit"] / r["video"] / "hires_poses.traj").read_text().splitlines() if l.strip()])
    P = np.tile(np.eye(4), (len(rows), 1, 1))
    P[:, :3, :3] = Rotation.from_rotvec(rows[:, 1:4]).as_matrix()
    P[:, :3, 3] = rows[:, 4:7]
    C = np.linalg.inv(P)[:, :3, 3]  # camera centres
    for k in range(len(C) // 50):
        c = C[50 * k:50 * (k + 1)]
        out.append(float(np.linalg.norm(c - c[0], axis=1).max()))
a = np.array(out)
res = {"fragments": len(a), "max_camera_offset_from_first_m": {"median": float(np.median(a)), "p90": float(np.quantile(a, 0.9)), "max": float(a.max()), "share_above_1m": float((a > 1).mean())}}
(H / "results/camera_motion.json").write_text(json.dumps(res, indent=1))
print(res)
