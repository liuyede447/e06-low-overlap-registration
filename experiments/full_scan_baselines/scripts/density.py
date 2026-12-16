"""Share of 3DLoMatch pairs whose reference pose passes the SVC check: 2.5 cm grid (the run) against the original fragments. 120 evenly spaced locked pairs."""
import io
import os
from multiprocessing import get_context

os.environ["OMP_NUM_THREADS"] = "1"
import sys
sys.argv = [sys.argv[0], "lo_fpfh"]
import svc_run as S
import numpy as np


def one(k):
    import open3d as o3d
    import tempfile
    v, key = S.G.get(k), S.G.items[k][1]
    C = []
    for i in key[2:]:
        with tempfile.NamedTemporaryFile(suffix=".ply") as f:
            f.write(S.G.half.m.read(f"3DLoMatch/all_fpfh/{key[1]}_3dlomatch/cloud_bin_{i}.ply"))
            f.flush()
            C.append(np.asarray(o3d.io.read_point_cloud(f.name).points))
    r = []
    for X, Y in ((v["X"].astype(float), v["Y"].astype(float)), C):
        r.append((bool(S.test(X, Y, S.view(X), S.view(Y), v["G"])), len(X)))
    return r


if __name__ == "__main__":
    ids = S.G.ids()
    with get_context("spawn").Pool(3) as pool:
        R = np.array(pool.map(one, [ids[int(i)] for i in np.linspace(0, len(ids) - 1, 120)]), float)
    print("DONE density: grid passes", R[:, 0, 0].sum(), "original passes", R[:, 1, 0].sum(), "of", len(R), "median points", np.median(R[:, :, 1], 0), "only grid", int((R[:, 0, 0] > R[:, 1, 0]).sum()), "only original", int((R[:, 1, 0] > R[:, 0, 0]).sum()))
