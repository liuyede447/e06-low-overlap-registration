"""Per-fragment and per-pair camera motion for the V4 stratified report (protocol_candidate.md, section 3). Report only.

Replays the frame selection of process.py (COLMAP pose with a depth frame and intrinsics within 10 ms, chunks of 50)
from the trajectories and the zip file lists; reads no depth image, no point coordinates, no matches, no method output.
Fragment i = frames[50 i : 50 i + 50]; its motion is the largest distance of a camera centre from the first one.
A pair's motion is the larger of its two fragments. The fixed 90-degree axis multiple rotates about the optical axis
and does not move the camera centre, so it is not needed here.

python -I scripts/pair_motion.py   -> results/pair_motion.json
"""
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

H = Path(__file__).resolve().parents[1]
RAW = H.parents[1] / "04_data/external/scenefun3d_v4/raw"
MATCH_S, PER = 0.010, 50  # as in process.py


def centres(path):
    rows = np.array([list(map(float, l.split())) for l in Path(path).read_text().splitlines() if l.strip()])
    P = np.tile(np.eye(4), (len(rows), 1, 1))
    P[:, :3, :3] = Rotation.from_rotvec(rows[:, 1:4]).as_matrix()
    P[:, :3, 3] = rows[:, 4:7]
    return rows[:, 0], np.linalg.inv(P)[:, :3, 3]


def stamp(name):
    return float(name.rsplit("_", 1)[1].rsplit(".", 1)[0])


def main():
    out, frag_all = {}, []
    for f in sorted((H / "results/scenes").glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if not r["qualifies"]:
            continue
        vdir = RAW / r["visit"] / r["video"]
        ts, C = centres(vdir / "hires_poses.traj")
        with zipfile.ZipFile(vdir / "lowres_depth.zip") as dz, zipfile.ZipFile(vdir / "lowres_wide_intrinsics.zip") as iz:
            dkeys = np.array(sorted(stamp(n) for n in dz.namelist() if n.endswith(".png")))
            ikeys = {stamp(n) for n in iz.namelist() if n.endswith(".pincam")}
        keep = []
        for t, c in zip(ts, C):
            j = int(np.argmin(np.abs(dkeys - t)))
            if abs(dkeys[j] - t) <= MATCH_S and dkeys[j] in ikeys:
                keep.append(c)
        keep = np.array(keep)
        assert len(keep) == r["posed_depth_frames"], (r["visit"], len(keep), r["posed_depth_frames"])
        motion = {i: float(np.linalg.norm(keep[PER * i:PER * (i + 1)] - keep[PER * i], axis=1).max()) for i in range(len(keep) // PER)}
        used = sorted({k for p in r["pairs"] for k in (p["src"], p["tgt"])})
        frag_all += [motion[k] for k in used]
        out[r["visit"]] = {"fragments": {str(k): motion[k] for k in used},
                           "pairs": [{"src": p["src"], "tgt": p["tgt"], "low": 0.1 < p["overlap"] <= 0.3, "motion_m": max(motion[p["src"]], motion[p["tgt"]])} for p in r["pairs"]]}
    P = [p for v in out.values() for p in v["pairs"]]
    a = np.array(frag_all)
    summary = {"fragments_used_by_pairs": len(a), "fragment_motion_median_p90_max": [float(np.median(a)), float(np.quantile(a, 0.9)), float(a.max())],
               "low_pairs": sum(p["low"] for p in P), "low_pairs_motion_above_1m": sum(p["low"] and p["motion_m"] > 1 for p in P),
               "high_pairs": sum(not p["low"] for p in P), "high_pairs_motion_above_1m": sum((not p["low"]) and p["motion_m"] > 1 for p in P)}
    (H / "results/pair_motion.json").write_text(json.dumps({"summary": summary, "visits": out}, indent=1), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
