"""svc_cross.py on the raw KITTI clouds: the reported first passing pose must pass in the second implementation, all before it must fail; also the truth flag. Usage: svc_cross_raw.py [pairs]"""
import sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
sys.argv = [sys.argv[0], "kitti"]
import numpy as np
import torch

from inputs import OUT, W, Group, read
from svc_fast import View, both_ways

g = Group("kitti")
ids, wrong, poses, tw, skipped, where = g.ids(), 0, 0, 0, 0, []
ids = ids[:: len(ids) // N]


def raw(k):
    X, Y = g.K.load(g.items[k][1:3], True)[2:4]
    return [x[np.isfinite(x).all(1) & (np.linalg.norm(x, axis=1) > 1e-6)] for x in (X, Y)]


for k in ids:
    v, r = g.get(k), read(OUT / f"svc_raw/kitti/{k}.npz")
    z, b, e = v["z"], v["z"]["bij"], v["z"]["e"]
    o = np.argsort(-(W["lbij"] * np.log(b.clip(0.3)) + W["lov10"] * np.log(e[:, [1, 6]] + 0.02).sum(1)), kind="stable")
    rank = int(r["a_rank"])
    o = o[:rank] if rank else o
    T = np.concatenate([np.asarray(v["G"])[None], z["T1"][o]])
    t = lambda q: torch.tensor(np.asarray(q, np.float32), device="cuda")
    try:
        with torch.no_grad():
            X, Y = map(t, raw(k))
            ok = both_ways(X, Y, View(X), View(Y), t(T), chunk=1).cpu().numpy()
    except torch.OutOfMemoryError:
        skipped += 1
        torch.cuda.empty_cache()
        continue
    want = np.zeros(len(o), bool)
    if rank:
        want[-1] = True
    d = int((ok[1:] != want).sum())
    tw += bool(ok[0]) != bool(r["truth_passes"])
    wrong, poses = wrong + d, poses + len(o)
    if d:
        where.append((k, d))
    torch.cuda.empty_cache()
print("pairs", len(ids) - skipped, "skipped for memory", skipped, "poses", poses, "decisions that differ", wrong, where, "truth flags that differ", tw)
