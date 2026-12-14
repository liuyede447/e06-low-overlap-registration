"""Store candidate poses with correspondence and dense evidence for offline score design (development split only).

Usage (WSL): python scripts/evidence.py --out results/evidence [--limit N]
Design: results/evidence/plan.md.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent / "2026-12-10_fofs-reg-fast"
sys.path[:0] = [str(BASE), str(BASE / "scripts"), str(HERE / "src")]
from compare_svc import F, fast_residual_norm, iter_dev_fpfh, precompute_corr_gemm_features
from compare_svc_cloud import DATA, load_pth
from dense import Surface, evidence, inverse, refine
from svc_fast import View, both_ways

DEV = "cuda"


def errors(T, G):
    T = T.double()
    cos = 0.5 * (torch.einsum("bij,ij->b", T[:, :3, :3], G[:3, :3]) - 1)
    return torch.stack([torch.rad2deg(torch.arccos(cos.clamp(-1, 1))), (T[:, :3, 3] - G[:3, 3]).norm(dim=1)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = Path(a.out) / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    c = json.loads((BASE / "configs/default.json").read_text(encoding="utf-8"))
    p = c["descriptor_protocols"]["dev_fpfh"]
    kw = {"max_N": 7000} | {k: p[k] for k in ("tau_length_consis", "num_pivot", "radiu_nms", "tau_inlier")} | c["fofs_params"]
    f, cap, irls, nms = F.FOFSReg(**kw | {"use_surface": False}), {}, F.fast_batched_irls, F.pose_nms_se3

    def h_irls(T0, *x, **k):
        cap["cand"] = T0
        return irls(T0, *x, **k)

    def h_nms(T, s, **k):
        cap["raw"], cap["kept"] = T, nms(T, s, **k)
        return cap["kept"]

    F.fast_batched_irls, F.pose_nms_se3 = h_irls, h_nms
    t0 = time.time()
    for i, q in enumerate(iter_dev_fpfh("all", 5000, a.limit)):
        dst = out / (q["pair_id"].split("/")[1] + ".npz")
        if dst.exists():
            continue
        s, d = (torch.tensor(q[k], device=DEV) for k in ("kpts_src", "kpts_dst"))
        cap.clear()
        f(s, d)
        Phi, pq = precompute_corr_gemm_features(s, d)
        G = torch.tensor(q["trans_gt"], dtype=torch.float64, device=DEV)
        C = torch.cat([cap["raw"], cap["cand"][len(cap["kept"]):]])
        T = torch.cat([irls(x, s, d, Phi, pq, tau_in=0.1, steps=15) for x in C.split(1000)] + [G[None].float()])
        r = torch.cat([fast_residual_norm(x, Phi) for x in T.split(1000)])
        w = ((0.1 - r).clamp_min(0) / 0.1) ** 2
        U, inv = torch.unique(d, dim=0, return_inverse=True)
        bij = torch.zeros((len(T), len(U)), device=DEV).scatter_reduce_(1, inv.expand(len(T), -1), w, "amax", include_self=False).sum(1)
        ic, mse = (r < 0.1).sum(1).float(), w.sum(1)
        keep = nms(T[:-1], bij[:-1], max_keep=512, rot_thresh_deg=10.0, trans_thresh=0.2, pre_topk=len(T) - 1)
        keep = torch.cat([keep, torch.tensor([len(T) - 1], device=DEV)])
        T, corr = T[keep], torch.stack([ic, mse, bij], 1)[keep]
        del r, w
        with np.load(DATA / f"processed/dev_fpfh/{q['pair_id'].split('/')[1]}.npz") as z:
            X, Y = (torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[k])), device=DEV) for k in ("src", "tgt"))
        g = torch.Generator().manual_seed(i)
        nf = lambda S: F.estimate_surface_normals(S, r_norm=0.15, sigma_norm=0.05, orient_to_origin=True)
        A, B = Surface(X, nf, gen=g), Surface(Y, nf, gen=g)
        P, nP, Q, nQ = A.S[:2048], A.N[:2048], B.S[:2048], B.N[:2048]
        both = lambda M: torch.cat([torch.cat([evidence(t, P, nP, B), evidence(inverse(t), Q, nQ, A)], 1) for t in M.split(64)])
        e0 = both(T)
        T2 = torch.cat([refine(t, P, nP, B) for t in T.split(64)])
        e1 = both(T2)
        svc = both_ways(X, Y, View(X), View(Y), T[:128])
        cpu = lambda x: x.cpu().numpy()
        np.savez_compressed(dst, T0=cpu(T).astype(np.float32), T1=cpu(T2).astype(np.float32), corr=cpu(corr), e0=cpu(e0), e1=cpu(e1), err0=cpu(errors(T, G)), err1=cpu(errors(T2, G)), svc128=cpu(svc),
                            n_corr=len(s), n_uniq=len(U), scene=q["scene"], dataset=q["dataset"], n_pts=np.array([len(X), len(Y)]))
        torch.cuda.empty_cache()
        if (i + 1) % 50 == 0:
            print(i + 1, round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
