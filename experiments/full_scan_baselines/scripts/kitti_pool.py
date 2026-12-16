"""Rebuilds E06's refined pool on the 1,968 KITTI pairs (the first run stored errors and evidence but no poses) and compares it with the stored arrays."""
import sys
import time

import numpy as np
import torch

from inputs import OUT, Group, good, read, save
from signals import C, DEV
from method import features, register

g = Group("kitti")
k = g.ids()[:: int(sys.argv[1]) if len(sys.argv) > 1 else 1]
t0 = time.time()
with torch.no_grad():
    for i, n in enumerate(k):
        p = OUT / f"kitti_pool/{n}.npz"
        if p.exists():
            continue
        v = g.get(n, pool=False)
        s, d, X, Y = (torch.tensor(v[q], device=DEV) for q in ("s", "d", "X", "Y"))
        T, f = register(s, d, X, Y, C, seed=v["seed"], full=True)
        T1, z = f["T1"].cpu().numpy(), v["z"]
        same = len(T1) == len(z["bij"])
        save(p, T1=T1, best=int(f["best"]), ok=bool(good(T1[int(f["best"])], v["G"], v["sub"])[0]), stored=bool(z["ok"]), same_size=same,
             bij=float(np.abs(f["bij"].cpu().numpy() - z["bij"]).max()) if same else np.inf, e=float(np.abs(f["e"].cpu().numpy() - z["e"]).max()) if same else np.inf,
             labels=bool(same and np.array_equal(good(T1, v["G"], v["sub"]), z["ok1"])), best_same=int(f["best"]) == int(z["best"]))
        torch.cuda.empty_cache()
        if i % 100 == 0:
            print(i, round(time.time() - t0), flush=True)
R = [read(OUT / f"kitti_pool/{n}.npz") for n in k]
c = lambda q: int(sum(bool(r[q]) for r in R))
print("pairs", len(R), "same size", c("same_size"), "same winner", c("best_same"), "all pool labels", c("labels"), "E06 label differs", sum(bool(r["ok"]) != bool(r["stored"]) for r in R),
      "largest difference: support", max(float(r["bij"]) for r in R), "evidence", max(float(r["e"]) for r in R), "recall", np.mean([r["ok"] for r in R]), np.mean([r["stored"] for r in R]), "seconds", round(time.time() - t0))
