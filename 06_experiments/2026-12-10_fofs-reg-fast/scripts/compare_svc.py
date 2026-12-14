"""Compare FOFS-Reg scoring with the SVC rejection rule on one shared candidate pool, development split only.

Usage (WSL): python scripts/compare_svc.py --out results/dev_svc [--limit N]
Design and decision rule: results/dev_svc/plan.md. SVC is re-implemented from arXiv:2409.05065, Algorithms 1 and 2.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.fofs_reg as F
from src.datasets import iter_dev_fpfh
from src.geometry import fast_residual_norm, precompute_corr_gemm_features
from src.metrics_stats import is_success, pose_errors

SEEDS = [0, 1, 2, 3, 4]
SVC = {"svc_paper": ("ic", 0.99997), "svc_bij": ("bij", 0.99997), "svc_wide": ("bij", 0.9990)}


def svc_pass(P, Q, T, t_dot, tau=0.1, eta2=0.02):
    """Algorithm 2: may the non-overlapping part of T(P) block the line of sight from the origin of Q to Q?"""
    Pt = P @ T[:3, :3].T + T[:3, 3]
    non = Pt[torch.cdist(Pt, Q).min(1).values > tau]
    if len(non) == 0:
        return True
    rq, rp = Q.norm(dim=1), non.norm(dim=1)
    dot, j = ((Q / rq[:, None].clamp_min(1e-9)) @ (non / rp[:, None].clamp_min(1e-9)).T).max(1)
    blocked = (dot > t_dot) & (rq - rp[j] > tau)
    return int(blocked.sum()) < eta2 * len(Q)


def inverse(T):
    R = T[:3, :3].T
    out = torch.eye(4, device=T.device, dtype=T.dtype)
    out[:3, :3], out[:3, 3] = R, -R @ T[:3, 3]
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--limit", type=int)
    a = a.parse_args()
    c = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
    p = c["descriptor_protocols"]["dev_fpfh"]
    kw = {"max_N": 7000} | {k: p[k] for k in ("tau_length_consis", "num_pivot", "radiu_nms", "tau_inlier")} | c["fofs_params"]
    fofs = {"fofs": F.FOFSReg(**kw), "fofs_no_ray": F.FOFSReg(**kw | {"use_free_space": False}),
            "fofs_ray_only": F.FOFSReg(**kw | {"lambda_F": 0.0, "lambda_S": 0.0})}
    ctrl = F.FOFSReg(**kw | {"use_surface": False})
    pool, irls = {}, F.fast_batched_irls

    def capture(*x, **k):
        pool["T"] = irls(*x, **k)
        return pool["T"]

    F.fast_batched_irls = capture
    rows = []
    for i, q in enumerate(iter_dev_fpfh("all", 5000, a.limit)):
        s, d = (torch.tensor(q[k], device="cuda") for k in ("kpts_src", "kpts_dst"))
        out = {"corr": ctrl(s, d)}
        T, (Phi, _) = pool["T"], precompute_corr_gemm_features(s, d)
        r = fast_residual_norm(T, Phi)
        w = ((0.1 - r).clamp_min(0) / 0.1) ** 2
        Q, inv = torch.unique(d, dim=0, return_inverse=True)
        P = torch.unique(s, dim=0)
        bij = torch.zeros((len(T), len(Q)), device="cuda").scatter_reduce_(1, inv.expand(len(T), -1), w, "amax", include_self=False).sum(1)
        score = {"ic": (r < 0.1).sum(1), "bij": bij}
        assert np.array_equal(T[bij.argmax()].cpu().numpy().astype(np.float64), out["corr"])
        npass = {}
        for name, (key, t_dot) in SVC.items():
            order = torch.argsort(score[key], descending=True, stable=True).tolist()
            hit = next((k for k, j in enumerate(order) if svc_pass(P, Q, T[j], t_dot) and svc_pass(Q, P, inverse(T[j]), t_dot)), None)
            npass[name] = hit  # rank of the accepted pose, None when every pose is rejected
            out[name] = T[order[hit or 0]].cpu().numpy().astype(np.float64)
        ok = {m: [bool(is_success(*pose_errors(q["trans_gt"], x)))] for m, x in out.items()}
        for m, f in fofs.items():
            ok[m] = [bool(is_success(*pose_errors(q["trans_gt"], f(s, d, seed=k)))) for k in SEEDS]
        oracle = any(is_success(*pose_errors(q["trans_gt"], x)) for x in T.cpu().numpy().astype(np.float64))
        rows.append({"pair_id": q["pair_id"], "dataset": q["dataset"], "scene": q["scene"], "ok": ok, "oracle": bool(oracle), "svc_rank": npass})
        if (i + 1) % 200 == 0:
            print(i + 1, flush=True)
    res = {}
    for ds in ("dev_lo", "dev_hi"):
        R = [r for r in rows if r["dataset"] == ds]
        if not R:
            continue
        ok = {m: np.array([r["ok"][m] for r in R], dtype=bool).T for m in R[0]["ok"]}
        best = max(SVC, key=lambda m: ok[m].mean())

        def delta(x, y):
            """Paired bootstrap over pairs for mean-over-seeds recall differences."""
            v = 100.0 * (ok[x].mean(0) - ok[y].mean(0))
            b = v[np.random.default_rng(2026).integers(0, len(v), (10000, len(v)))].mean(1)
            return {"delta_pp": round(float(v.mean()), 2), "ci95": [round(float(z), 2) for z in np.quantile(b, [0.025, 0.975])]}

        res[ds] = {"n": len(R), "rr": {m: round(100 * float(v.mean()), 2) for m, v in ok.items()},
                   "oracle_rr": round(100 * float(np.mean([r["oracle"] for r in R])), 2), "best_svc": best,
                   "svc_all_rejected": {m: sum(r["svc_rank"][m] is None for r in R) for m in SVC},
                   "fofs_minus": {m: delta("fofs", m) for m in ok if m != "fofs"},
                   "svc_minus_corr": {m: delta(m, "corr") for m in SVC},
                   "fofs_minus_best_svc_by_scene": {sc: [int(sum(r["scene"] == sc for r in R)), round(float(100 * np.mean([np.mean(r["ok"]["fofs"]) - r["ok"][best][0] for r in R if r["scene"] == sc])), 2)] for sc in sorted({r["scene"] for r in R})}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
