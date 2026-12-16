"""Second implementation of the SVC check (svc_fast.py of 2026-12-10, torch, written separately) on a sample of every group: the pose reported as the first to pass must pass,
every pose ranked before it must fail. Usage: svc_cross.py [pairs per group]"""
import sys

import numpy as np
import torch

from inputs import GROUPS, OUT, W, Group, read
from svc_fast import View, both_ways

n, total = int(sys.argv[1]) if len(sys.argv) > 1 else 40, [0, 0]
for name in GROUPS:
    g = Group(name)
    ids, wrong, poses = g.ids(), 0, 0
    for k in ids[:: len(ids) // n]:
        v, r = g.get(k), read(OUT / f"svc/{name}/{k}.npz")
        z, b, e = v["z"], v["z"]["bij"], v["z"]["e"]
        o = np.argsort(-(W["lbij"] * np.log(b.clip(0.3)) + W["lov10"] * np.log(e[:, [1, 6]] + 0.02).sum(1)), kind="stable")
        rank = int(r["a_rank"])
        o = o[:rank] if rank else o
        X, Y, T = (torch.tensor(np.asarray(q, np.float32), device="cuda") for q in (v["X"], v["Y"], z["T1"][o]))
        with torch.no_grad():
            ok = both_ways(X, Y, View(X), View(Y), T, chunk=1).cpu().numpy()
        want = np.zeros(len(o), bool)
        if rank:
            want[-1] = True
        wrong, poses = wrong + int((ok != want).sum()), poses + len(o)
        torch.cuda.empty_cache()
    print(name, "poses checked", poses, "decisions that differ", wrong, flush=True)
