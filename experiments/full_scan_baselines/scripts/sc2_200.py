"""200 seed-wise SC2-PCR hypotheses per pair (the published SVC setting), official code. Usage: sc2_200.py <group>
Indoor groups use config_3DMatch.json; KITTI uses config_KITTI.json in metres, as the stored KITTI baseline. Fewer than 200 matches: one hypothesis per match."""
import sys
import time

import numpy as np
import torch

from inputs import OUT, Group, save
from baselines_official import official

name = sys.argv[1]
kitti = name == "kitti"
net, unit = official("SC2-PCR", "config_KITTI.json" if kitti else "config_3DMatch.json"), 6.0 if kitti else 1.0
scope, calls = type(net).cal_seed_trans.__globals__, []
inner = scope["rigid_transform_3d"]


def record(*a, **k):
    calls.append(inner(*a, **k))
    return calls[-1]


scope["rigid_transform_3d"] = record
g, t0 = Group(name), time.time()
with torch.no_grad():
    for i, k in enumerate(g.ids()):
        p = OUT / f"sc2_200/{name}/{k}.npz"
        if p.exists():
            continue
        v = g.get(k, pool=False) if kitti else g.get(k)
        s, d = (torch.tensor(v[q] * np.float32(unit), device="cuda") for q in ("s", "d"))
        K = min(200, len(s))
        net.ratio = (K + 0.01) / len(s)
        calls.clear()
        T, err = np.zeros((0, 4, 4), np.float32), ""
        try:
            net.SC2_PCR(s[None], d[None])
            T = calls[0].reshape(-1, 4, 4).cpu().numpy()
            T[:, :3, 3] /= unit
        except Exception as x:  # counted as a failed registration
            err = repr(x)[:200]
        save(p, T=T, n=len(s), error=err)
        if i % 200 == 0:
            print(name, i, len(T), round(time.time() - t0), err, flush=True)
print("DONE", name, len(g.ids()), round(time.time() - t0), flush=True)
