"""Five-step refinement of the poses of comparison B from svc_raw.py kitti; surfaces and seeds as in refine_out.py."""
import sys

import numpy as np
import torch

from inputs import GT, OUT, Group, good, read, save
sys.path.insert(0, str(GT / "scripts"))
from gt_refine import refined
from signals import DEV

g, same, n = Group("kitti"), [], 0
with torch.no_grad():
    for k in g.ids():
        p, r = OUT / f"svc_raw/refined/{k}.npz", read(OUT / f"svc_raw/kitti/{k}.npz")
        if p.exists():
            continue
        v, old = g.get(k), read(OUT / f"svc/kitti/{k}.npz")
        X, Y = (torch.tensor(v[q], device=DEV) for q in ("X", "Y"))
        R = refined(np.stack([r["b_pose"], old["b_pose"]]), X, Y, v["seed"])
        check = float(np.abs(R[1] - read(OUT / f"refined/kitti/{k}.npz")["b_pose"]).max())  # the grid version must come out as stored
        save(p, b_pose=R[0], b_ok=good(R[:1], v["G"], v["sub"])[0], check=check)
        torch.cuda.empty_cache()
R = [read(OUT / f"svc_raw/refined/{k}.npz") for k in g.ids()]
print("DONE refined", len(R), "largest difference from the stored refinement", max(float(r["check"]) for r in R))
