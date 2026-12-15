"""GeoTransformer's own pose after the five-step dense refinement every other baseline receives (v2.Everything, kitti_test.collect). Rules: plan_locked.md.

Usage (WSL, plain venv python, cwd = 2026-12-11_registration-accept):
  python .../gt_refine.py check     no GeoTransformer pose is touched: refining the stored baseline poses must reproduce the stored refined baseline poses (used scenes)
  python .../gt_refine.py used      the 1,721 used-scene pairs
  python .../gt_refine.py kitti     the 423 sequence-08 and 554 KITTI-10m pairs
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
RA = HERE.parent / "2026-12-11_registration-accept"
sys.path[:0] = [str(RA / "scripts"), str(HERE / "scripts")]
from v2 import C, DEV, save  # noqa: E402
import transfer as t  # noqa: E402
from dense import Surface, evidence, inverse, refine  # noqa: E402
from method import normals  # noqa: E402


@torch.no_grad()
def refined(P, X, Y, seed):
    """Dense refinement on the surfaces of reliable.answer / kitti_test.collect: same points, same generator seed. Non-finite poses stay non-finite."""
    P = np.asarray(P, np.float64)
    ok = np.isfinite(P).all((1, 2))
    g = torch.Generator().manual_seed(seed)
    A, B = (Surface(x, normals, n_max=C.n_surface, gen=g) for x in (X, Y))
    Q = torch.tensor(np.where(ok[:, None, None], P, np.eye(4)), dtype=torch.float32, device=DEV)
    R = refine(Q, A.S[:C.n_probe], A.N[:C.n_probe], B, steps=C.dense_steps).cpu().numpy().astype(np.float64)
    R[~ok] = np.nan
    return R


def used(check):
    import usedhalf
    half = usedhalf.Half()
    keys, worst, flips = half.keys(), [], 0
    out = HERE / "results/used_geotr_refined"
    out.mkdir(parents=True, exist_ok=True)
    for i, key in enumerate(keys):
        if check and i % 40:
            continue
        stem = f"{key[0]}_{re.sub('[^A-Za-z0-9-]', '_', key[1])}_{key[2]}_{key[3]}.npz"
        with np.load(HERE / "results/used_geotr" / stem) as z:
            own, G, P, R0, l0, found = z["geotr_pose"], z["truth"], z["native_pose"], z["native_refined_pose"], z["native_refined"], z["native_found"]
        X, Y = (half.cloud(key[1], v).to(DEV) for v in key[2:])
        Gt = torch.tensor(G, dtype=torch.float64, device=DEV)
        good = lambda M: t.good(torch.tensor(np.nan_to_num(M, nan=1e3), dtype=torch.float64, device=DEV), Gt)
        if check:
            R = refined(P, X, Y, i)
            worst.append(float(np.abs(R - R0).max()))
            flips += int(((good(R) & found) != l0).sum())
        elif not (out / stem).exists():
            R = refined(own[None], X, Y, i)
            save(out / stem, scene=key[1], dataset="lo" if key[0] == "3DLoMatch" else "hi", pair=np.array(key[2:]), pose=R[0], ok=bool(np.isfinite(R).all() and good(R)[0]))
        torch.cuda.empty_cache()
    if check:
        print("checked", len(worst), "pairs; largest entry difference median / max", np.median(worst), np.max(worst), "label flips", flips, flush=True)
    else:
        print("DONE used", len(list(out.glob("*.npz"))), flush=True)


def kitti():
    import kitti as kk
    K, E06 = kk.Kitti(), HERE / "results/kitti_e06/geotr"
    out = HERE / "results/kitti_geotr_refined"
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted((HERE / "results/geotr_kitti").glob("*.npz")):
        if (out / p.name).exists():
            continue
        with np.load(p) as g:
            T, key = g["own_src_to_tgt"], (str(g["folder"]), str(g["num"]))
        with np.load(E06 / p.name) as z:
            truth_e = z["truth_e"]
        _, _, X, Y, G, _ = K.load(key)
        H = np.eye(4)  # metres and lidar axes -> method units, as Kitti.load does for the reference pose
        H[:3, :3], H[:3, 3] = kk.AXES @ T[:3, :3] @ kk.AXES.T, kk.AXES @ T[:3, 3] / kk.SCALE
        R = refined(H[None], *(torch.tensor(v, device=DEV) for v in (X, Y)), int(key[1]))
        g = torch.Generator().manual_seed(int(key[1]))  # the surfaces must reproduce the evidence kitti_test.collect stored for the reference pose
        A, B = (Surface(torch.tensor(v, device=DEV), normals, n_max=C.n_surface, gen=g) for v in (X, Y))
        Gf = torch.tensor(G, dtype=torch.float64, device=DEV).float()[None]
        E = torch.cat([evidence(Q, U.S[:C.n_eval], U.N[:C.n_eval], V) for Q, U, V in ((Gf, A, B), (inverse(Gf), B, A))], 1).cpu().numpy()[0]
        from signals import apart
        e = lambda M: np.array([float(x[0]) for x in apart(torch.tensor(M, dtype=torch.float64, device=DEV).reshape(1, 4, 4), torch.tensor(G, dtype=torch.float64, device=DEV))]) if np.isfinite(M).all() else np.array([1e9, 1e9])
        save(out / p.name, raw_err=e(H), refined_err=e(R[0]), pose=R[0], surface_check=float(np.abs(E - truth_e).max()))
        torch.cuda.empty_cache()
    print("DONE kitti", len(list(out.glob("*.npz"))), flush=True)


if __name__ == "__main__":
    from locked_common import gate
    mode = sys.argv[1]
    if mode != "check":
        gate()
    kitti() if mode == "kitti" else used(mode == "check")
