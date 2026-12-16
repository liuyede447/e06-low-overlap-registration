"""Checks 4 and 5 of plan.md on finished gate runs. Writes results/gates.json."""
import json

import numpy as np

from gtlog import log
from inputs import OUT, Group, read

res = {}
for kind in ("fpfh", "fcgf"):
    g, same, own, sec = Group(f"used_{kind}"), 0, [], []
    for p in sorted((OUT / f"gate/used_{kind}").glob("*.npz")):
        key, z = g.items[p.stem][1], read(p)
        L = log(key[1])[key[3], key[2]]
        for P, ok in zip(z["pose"], z["ok"]):  # P = the returned pose inverted = est_pose of the authors' loop
            d = (np.trace(P[:3, :3] @ L[:3, :3].T) - 1) / 2
            theirs = bool(np.degrees(np.arccos(np.clip(d, -1, 1))) <= 15 and np.linalg.norm(L[:3, 3] - P[:3, 3]) <= 0.3)
            same += theirs == bool(ok)
            own.append(bool(ok))
        sec.append(float(z["total_s"]))
    res[f"used_{kind}"] = dict(pairs=len(sec), poses=len(own), labels_equal=same, recall=round(100 * np.mean(own), 1), median_pair_seconds=round(float(np.median(sec)), 2))
Z = [read(p) for p in sorted((OUT / "gate/v4hi").glob("*.npz"))]
res["v4hi"] = dict(pairs=len(Z), recall=(100 * np.mean([z["ok"] for z in Z], 0)).round(1).tolist(), median_pair_seconds=round(float(np.median([z["total_s"] for z in Z])), 2))
Z = [read(p) for p in sorted((OUT / "gate/kitti10").glob("*.npz"))]
from inputs import DATA  # noqa: E402
from kitti import SCALE, Kitti  # noqa: E402
K, ok2 = Kitti(), []
for p, z in zip(sorted((OUT / "gate/kitti10").glob("*.npz")), Z):
    G, P = K.load(("kitti_10m_fpfh", p.stem.split("_")[1]))[4], z["pose"][0]
    ok2.append(bool(np.isfinite(P).all() and (np.trace(P[:3, :3] @ G[:3, :3].T) - 1) / 2 >= np.cos(np.radians(5)) and SCALE * np.linalg.norm(P[:3, 3] - G[:3, 3]) < 2))
res["kitti10"] = dict(pairs=len(Z), recall_5deg_2m=round(100 * np.mean(ok2), 2), recall_5deg_06m=round(100 * np.mean([z["ok"][0] for z in Z]), 2), median_pair_seconds=round(float(np.median([z["total_s"] for z in Z])), 2))
res["passed"] = bool(all(res[f"used_{k}"]["labels_equal"] == res[f"used_{k}"]["poses"] for k in ("fpfh", "fcgf")) and res["kitti10"]["recall_5deg_2m"] >= 98 and len(Z) == 554 and res["v4hi"]["recall"][0] > 50)
(OUT / "gates.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
