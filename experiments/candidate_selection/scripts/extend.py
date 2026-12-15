"""Upper-bound test: grow candidates along the weakly constrained directions of the best poses. Rules: results/extend/plan.md.

Usage (WSL): python scripts/extend.py [--limit N]
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from collect import DATA, DEV, good, iter_dev_fpfh, load_pth
from dense import Surface, evidence, inverse, move, refine
from method import Config, Residuals, features, normals, register, support
from pool_selection import compare

N_BEST, N_DIR, N_NEW, MAX_T, MAX_R = 8, 3, 32, 1.0, np.radians(30)


def weak_directions(T, P, nP, B):
    """Per pose: eigenvectors of the point-to-plane Hessian in ascending order, about the matched centre c, rotation in units of the radius."""
    X = move(T, P)
    j, d = B.nearest(X)
    n = B.N[j]
    w = ((d < 0.2) & ((nP @ T[:, :3, :3].transpose(1, 2) * n).sum(2) > 0.5)).float()
    ws = w.sum(1).clamp_min(1)
    c = (X * w[..., None]).sum(1) / ws[:, None]
    Z = X - c[:, None]
    L = ((Z.pow(2).sum(2) * w).sum(1) / ws).sqrt().clamp_min(0.1)
    J = torch.cat([torch.cross(Z, n, dim=2) / L[:, None, None], n], 2)
    H = torch.einsum("bn,bni,bnj->bij", w, J, J).double() / ws[:, None, None].double()
    return torch.linalg.eigh(H)[1].float(), c, L


def perturb(T, V, c, L, g):
    """N_NEW poses per input pose: random combinations of the columns of V (b, 6, N_DIR), bounded by MAX_T and MAX_R per direction."""
    om, t = V[:, :3] / L[:, None, None], V[:, 3:]
    size = torch.maximum(t.norm(dim=1) / MAX_T, om.norm(dim=1) / MAX_R).clamp_min(1e-6)  # (b, N_DIR)
    a = (2 * torch.rand(len(T), N_NEW, V.shape[2], device=T.device, generator=g) - 1) / size[:, None]
    om, t = a @ om.transpose(1, 2), a @ t.transpose(1, 2)
    K = torch.zeros(len(T), N_NEW, 3, 3, device=T.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -om[..., 2], om[..., 1], -om[..., 0]
    R = torch.linalg.matrix_exp(K - K.transpose(2, 3))
    out = torch.eye(4, device=T.device).repeat(len(T), N_NEW, 1, 1)
    out[..., :3, :3] = R @ T[:, None, :3, :3]
    out[..., :3, 3] = (R @ (T[:, None, :3, 3] - c[:, None])[..., None]).squeeze(3) + c[:, None] + t
    return out.view(-1, 4, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cfg = Config(**json.loads((HERE / "results/freeze.json").read_text(encoding="utf-8"))["config"])
    total = lambda bij, e: sum(w * features(bij, e)[n] for n, w in cfg.weights.items())
    rows, t0 = [], time.time()
    for i, q in enumerate(iter_dev_fpfh("all", 5000, None)):
        if q["dataset"] != "dev_lo":
            continue
        if a.limit and len(rows) >= a.limit:
            break
        k = q["pair_id"].split("/")[1]
        with np.load(DATA / f"processed/dev_fpfh/{k}.npz") as z:
            X, Y = (torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[v])), device=DEV) for v in ("src", "tgt"))
        s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
        G = torch.tensor(q["trans_gt"], dtype=torch.float64, device=DEV)
        _, f = register(s, d, X, Y, cfg, seed=i, full=True)
        ok, sc = good(f["T1"], G), total(f["bij"], f["e"])
        row = {"id": k, "scene": q["scene"], "base_pool": bool(ok.any()), "base": bool(ok[int(sc.argmax())])}
        g0 = torch.Generator().manual_seed(i)
        A, B = (Surface(x, normals, n_max=cfg.n_surface, gen=g0) for x in (X, Y))
        P, nP = A.S[:cfg.n_probe], A.N[:cfg.n_probe]
        res, (U, inv) = Residuals(s, d), torch.unique(d, dim=0, return_inverse=True)
        top = f["T1"][torch.topk(sc, min(N_BEST, len(sc))).indices]
        torch.cuda.synchronize()
        b0 = time.perf_counter()
        V, c, L = weak_directions(top, P, nP, B)
        for name in ("weak", "random"):
            g = torch.Generator(DEV).manual_seed(i)
            if name == "weak":
                D = V[:, :, :N_DIR]
            else:
                D = torch.linalg.qr(torch.randn(len(top), 6, N_DIR, device=DEV, generator=torch.Generator(DEV).manual_seed(10000 + i)))[0]
            N = refine(perturb(top, D, c, L, g), P, nP, B, steps=cfg.dense_steps)
            bij = support(res(N), cfg.tau, inv, len(U))
            e = torch.cat([torch.cat([evidence(x, A.S, A.N, B), evidence(inverse(x), B.S, B.N, A)], 1) for x in N.split(64)])
            sn, on = total(bij, e), good(N, G)
            if name == "weak":
                torch.cuda.synchronize()
                row["extra_ms"] = 1e3 * (time.perf_counter() - b0)
            row[name + "_pool"] = bool(ok.any() or on.any())
            row[name] = bool(on[int(sn.argmax())]) if float(sn.max()) > float(sc.max()) else row["base"]
        _, f = register(s, d, X, Y, replace(cfg, n_distinct=768, n_dense=328), seed=i, full=True)
        om = good(f["T1"], G)
        row["more_pool"], row["more"], row["more_n"] = bool(om.any()), bool(om[f["best"]]), len(om)
        rows.append(row)
        if len(rows) % 100 == 0:
            print(len(rows), round(time.time() - t0), flush=True)
    H = {k: np.array([r[k] for r in rows], float) for k in ("base", "base_pool", "weak", "weak_pool", "random", "random_pool", "more", "more_pool")}
    sc = np.array([r["scene"] for r in rows])
    cmp = lambda x, y: compare(H[x], H[y], sc)
    out = {"n": len(rows), "recall": {k: round(100 * float(v.mean()), 2) for k, v in H.items()}, "more_candidates_median": float(np.median([r["more_n"] for r in rows])), "extra_ms_mean": round(float(np.mean([r["extra_ms"] for r in rows[20:] or rows])), 1),
           "pool": {f"weak - {k}": cmp("weak_pool", k + "_pool") for k in ("base", "random", "more")}, "final": {f"weak - {k}": cmp("weak", k) for k in ("base", "random", "more")},
           "final_more_minus_base": cmp("more", "base")}
    print(json.dumps(out, indent=1))
    if not a.limit:
        (HERE / "results/extend/rows.json").write_text(json.dumps(rows), encoding="utf-8")
        (HERE / "results/extend/result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
