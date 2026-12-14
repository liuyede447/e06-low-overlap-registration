"""HyperGCT (ICCV 2025, released 3DMatch weights) on the four test scenes that were already used, on the same matches as the frozen method.

Differences from the official test script: the matches are those of the MAC++ archive (at most 5000), and normals come from the
full cloud with the official radius (0.2 m, 30 neighbours) instead of from the key points. The pose is scored as returned and
after the same dense refinement that every other method gets.
Usage (WSL): python scripts/hypergct.py [--limit N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
BASE, CODE = HERE.parent / "2026-12-10_candidate-funnel", HERE.parents[1] / "05_code/third_party/HyperGCT"
sys.path[:0] = [str(BASE / "scripts"), str(BASE / "src")]
import transfer as t
from dense import Surface, refine
from method import normals
from usedhalf import Half

sys.path.insert(0, str(CODE))
from types import SimpleNamespace
from models.mymodel import MethodName

C = t.FROZEN


def network(data, **setting):
    """The released network as a function (matched points in metres, their normals, seed) -> pose; not a number when it fails."""
    folder = CODE / f"snapshot/HyperGCT_{data}_release"
    c = SimpleNamespace(**json.loads((folder / "config.json").read_text()) | setting | {"mode": "test"})
    m = MethodName(c)
    m.load_state_dict(torch.load(folder / "models/model_best.pkl", map_location="cpu"), strict=True)
    m = m.to(t.DEV).eval()

    def run(s, d, ns, nd, seed):
        c = torch.cat([s, d], 1)
        torch.manual_seed(seed)
        try:
            return m({"corr_pos": (c - c.mean(0))[None], "src_keypts": s[None], "tgt_keypts": d[None], "src_normal": ns[None], "tgt_normal": nd[None], "testing": True})["final_trans"][0].float()
        except (RuntimeError, AssertionError) as e:  # too few matches for its neighbourhoods
            if "out of memory" in str(e):
                raise
            return torch.full((4, 4), float("nan"), device=s.device)

    return run


def oriented(X, p, radius=0.2, voxel=0.05):
    """Official normal setting (30 neighbours, turned towards the sensor), read at the points p of the cloud X."""
    c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X.cpu().numpy().astype(float)))
    c = c.voxel_down_sample(voxel) if voxel else c
    c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    c.orient_normals_towards_camera_location(np.zeros(3))
    V, N = (torch.tensor(np.asarray(a), dtype=torch.float32, device=t.DEV) for a in (c.points, c.normals))
    return N[torch.cdist(p, V).argmin(1)]


@torch.no_grad()
def main(limit):
    out = HERE / "results/hypergct" / ("smoke.jsonl" if limit else "rows.jsonl")
    done = {json.loads(x)["i"] for x in out.read_text().splitlines()} if out.exists() and not limit else set()
    half, net, t0 = Half(), network("3DMatch", inlier_threshold=0.1), time.time()
    keys = half.keys()
    with open(out, "w" if limit else "a") as h:
        for i, key in enumerate(keys):
            if i in done or (limit and i % (len(keys) // limit)):
                continue
            X, Y = (half.cloud(key[1], v).to(t.DEV) for v in key[2:])
            g = torch.Generator().manual_seed(i)
            A, B = (Surface(x, normals, n_max=C.n_surface, gen=g) for x in (X, Y))
            r = {"i": i, "bench": key[0], "scene": key[1]}
            for kind in ("fpfh", "fcgf"):
                s, d, gt, _ = half.matches(key, kind, i)
                s, d, G = torch.tensor(s, device=t.DEV), torch.tensor(d, device=t.DEV), torch.tensor(gt, dtype=torch.float64, device=t.DEV)
                torch.cuda.synchronize()
                a = time.perf_counter()
                P = net(s, d, oriented(X, s), oriented(Y, d), i)[None]
                ok = bool(torch.isfinite(P).all())
                torch.cuda.synchronize()
                P = P if ok else torch.eye(4, device=t.DEV)[None]
                R = refine(P, A.S[:C.n_probe], A.N[:C.n_probe], B, steps=C.dense_steps)
                r |= {kind + "_n": len(s), kind + "_ms": 1e3 * (time.perf_counter() - a), kind + "_found": ok, kind + "_raw": bool(ok and t.good(P, G)[0]), kind + "_refined": bool(ok and t.good(R, G)[0])}
            h.write(json.dumps(r) + "\n")
            h.flush()
            torch.cuda.empty_cache()
            if limit:
                print(r, "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
            elif i % 100 == 0:
                print(i, round(time.time() - t0), flush=True)
    R = [json.loads(x) for x in out.read_text().splitlines()]
    for b in ("3DLoMatch", "3DMatch"):
        Q = [r for r in R if r["bench"] == b]
        print(b, len(Q), {k: round(100 * float(np.mean([r[k] for r in Q])), 2) for k in ("fpfh_raw", "fpfh_refined", "fcgf_raw", "fcgf_refined")}, "failed", sum(not r[k + "_found"] for r in Q for k in ("fpfh", "fcgf")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    main(ap.parse_args().limit)
