"""Second and last test of growing candidates along weak directions. Rules: results/extend2/plan.md. Usage (WSL): python scripts/extend2.py [--limit N]"""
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
from dense import Surface, evidence, inverse, refine
from extend import weak_directions
from method import Config, Residuals, features, normals, register, support
from pool_selection import compare

MAX_T, MAX_R, N_BEST = 1.5, np.radians(30), 8
BUDGET = {"capped": (1, 9, 768, 216), "large": (2, 15, 1104, 552)}  # directions, steps per side, coarse and dense size of the "more" control


def sweep(T, V, c, L, steps):
    """Poses at equal steps on both sides along each column of V; ordered pose, direction, step."""
    om, t = V[:, :3] / L[:, None, None], V[:, 3:]
    size = torch.maximum(t.norm(dim=1) / MAX_T, om.norm(dim=1) / MAX_R).clamp_min(1e-6)
    a = torch.arange(1, steps + 1, device=T.device) / steps
    a = torch.cat([-a, a])[None, None] / size[..., None]  # (b, dirs, 2 steps)
    om, t = om.transpose(1, 2)[:, :, None] * a[..., None], t.transpose(1, 2)[:, :, None] * a[..., None]
    K = torch.zeros(*om.shape[:3], 3, 3, device=T.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -om[..., 2], om[..., 1], -om[..., 0]
    R = torch.linalg.matrix_exp(K - K.transpose(3, 4))
    out = torch.eye(4, device=T.device).repeat(*om.shape[:3], 1, 1)
    out[..., :3, :3] = R @ T[:, None, None, :3, :3]
    out[..., :3, 3] = (R @ (T[:, :3, 3] - c)[:, None, None, :, None]).squeeze(-1) + c[:, None, None] + t
    return out.view(-1, 4, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = HERE / "results/extend2"
    assert a.limit or not (out / "result.json").exists(), "this test is run once"
    cfg = Config(**json.loads((HERE / "results/freeze.json").read_text(encoding="utf-8"))["config"])
    parts = lambda bij, e: {n: w * features(bij, e)[n] for n, w in cfg.weights.items()}
    total = lambda bij, e: sum(parts(bij, e).values())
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
        res, (U, inv) = Residuals(s, d), torch.unique(d, dim=0, return_inverse=True)
        sup = lambda T: support(res(T), cfg.tau, inv, len(U))
        _, f = register(s, d, X, Y, cfg, seed=i, full=True)
        T1, e1, ok = f["T1"], f["e"], good(f["T1"], G)
        s_frozen, s_fine = total(f["bij"], e1), total(sup(T1), e1)
        row = {"id": k, "scene": q["scene"], "n0": len(T1), "base_pool": bool(ok.any()), "base": bool(ok[int(s_frozen.argmax())]), "base_fine": bool(ok[int(s_fine.argmax())])}
        g0 = torch.Generator().manual_seed(i)
        A, B = (Surface(x, normals, n_max=cfg.n_surface, gen=g0) for x in (X, Y))
        P, nP = A.S[:cfg.n_probe], A.N[:cfg.n_probe]
        top = T1[torch.topk(s_frozen, min(N_BEST, len(T1))).indices]
        V, c, L = weak_directions(top, P, nP, B)
        rnd = torch.linalg.qr(torch.randn(len(top), 6, 2, device=DEV, generator=torch.Generator(DEV).manual_seed(10000 + i)))[0]
        for b, (n_dir, steps, n_coarse, n_dense) in BUDGET.items():
            for name, D in (("weak", V[:, :, :n_dir]), ("random", rnd[:, :, :n_dir])):
                torch.cuda.synchronize()
                tic = time.perf_counter()
                N = sweep(top, D, c, L, steps)
                N = refine(N[:2 * len(T1)] if b == "capped" else N, P, nP, B, steps=cfg.dense_steps)
                bij, e = sup(N), torch.cat([torch.cat([evidence(x, A.S, A.N, B), evidence(inverse(x), B.S, B.N, A)], 1) for x in N.split(64)])
                sn, on = total(bij, e), good(N, G)
                torch.cuda.synchronize()
                key = f"{b}_{name}"
                row |= {key + "_ms": 1e3 * (time.perf_counter() - tic), key + "_n": len(N), key + "_pool": bool(ok.any() or on.any())}
                for tag, s0, o0 in (("", s_fine, "base_fine"), ("_second", s_frozen, "base")):
                    row[key + tag] = bool(on[int(sn.argmax())]) if float(sn.max()) > float(s0.max()) else row[o0]
                if name == "weak" and on.any() and not ok.any():  # why is a rescued pose not chosen
                    j = int(np.flatnonzero(on)[int(sn[torch.tensor(np.flatnonzero(on), device=DEV)].argmax())])
                    M = N[j].double()
                    allp = {n: torch.cat([v, parts(bij, e)[n]]) for n, v in parts(sup(T1), e1).items()}
                    w = int(sum(allp.values()).argmax())
                    row[key + "_why"] = {"rot_deg": float(torch.rad2deg(torch.arccos((0.5 * ((M[:3, :3] * G[:3, :3]).sum() - 1)).clamp(-1, 1)))), "trans_m": float((M[:3, 3] - G[:3, 3]).norm()),
                                         "gap": {n: float(v[len(T1) + j] - v[w]) for n, v in allp.items()}, "chosen": row[key]}
            _, f2 = register(s, d, X, Y, replace(cfg, n_distinct=n_coarse, n_dense=n_dense), seed=i, full=True)
            o2 = good(f2["T1"], G)
            row |= {f"{b}_more_n": len(o2), f"{b}_more_pool": bool(o2.any()), f"{b}_more": bool(o2[int(total(sup(f2["T1"]), f2["e"]).argmax())]), f"{b}_more_second": bool(o2[f2["best"]])}
        rows.append(row)
        if len(rows) % 50 == 0:
            print(len(rows), round(time.time() - t0), flush=True)
    sc, H = np.array([r["scene"] for r in rows]), lambda k: np.array([r[k] for r in rows], float)
    cmp = lambda x, y: compare(H(x), H(y), sc)
    R = {"n": len(rows), "base": {k: round(100 * float(H(k).mean()), 2) for k in ("base", "base_fine", "base_pool")}}
    for b in BUDGET:
        R[b] = {"recall": {k: round(100 * float(H(f"{b}_{k}").mean()), 2) for m in ("weak", "random", "more") for k in (m + "_pool", m, m + "_second")},
                "new_or_total_candidates_median": {m: float(np.median(H(f"{b}_{m}_n"))) for m in ("weak", "random", "more")}, "extra_ms": round(float(H(f"{b}_weak_ms")[20:].mean()), 1) if len(rows) > 20 else None,
                "first_hits": {m: int(((H(f"{b}_{m}_pool") > 0) & (H("base_pool") == 0)).sum()) for m in ("weak", "random", "more")},
                "pool_weak_minus_random": cmp(f"{b}_weak_pool", f"{b}_random_pool"), "pool_weak_minus_more": cmp(f"{b}_weak_pool", f"{b}_more_pool"),
                "final_weak_minus_more": cmp(f"{b}_weak", f"{b}_more"), "final_weak_minus_frozen": cmp(f"{b}_weak", "base"), "final_weak_minus_random": cmp(f"{b}_weak", f"{b}_random"), "final_more_minus_frozen": cmp(f"{b}_more", "base")}
        W = [r[f"{b}_weak_why"] for r in rows if f"{b}_weak_why" in r]
        if W:
            lost = [w for w in W if not w["chosen"]]
            R[b]["why"] = {"n": len(W), "chosen": len(W) - len(lost), "median_rot_deg": round(float(np.median([w["rot_deg"] for w in W])), 1), "median_trans_m": round(float(np.median([w["trans_m"] for w in W])), 3),
                           "lost_median_gap": {n: round(float(np.median([w["gap"][n] for w in lost])), 2) for n in cfg.weights} if lost else None}
    c = R["capped"]
    R["pass"] = {"1_first_hits": c["first_hits"]["weak"] - c["first_hits"]["random"] >= 20 and c["pool_weak_minus_random"]["ci95"][0] > 0, "2_final": c["final_weak_minus_more"]["ci95"][0] > 0 and c["final_weak_minus_frozen"]["ci95"][0] > 0}
    print(json.dumps(R, indent=1))
    if not a.limit:
        (out / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
        (out / "result.json").write_text(json.dumps(R, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
