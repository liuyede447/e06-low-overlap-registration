"""SVC rejection rule with the full fragment clouds (see the amendment in results/dev_svc/plan.md). Development split only.

Usage (WSL): python scripts/compare_svc_cloud.py --out results/dev_svc [--limit N]
Run after compare_svc.py; it reads that script's predictions.json for the paired comparison.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare_svc import F, ROOT, fast_residual_norm, inverse, is_success, iter_dev_fpfh, pose_errors, precompute_corr_gemm_features

DATA = ROOT.parents[1] / "04_data"


def load_pth(path):
    """Load a downloaded fragment without allowing arbitrary pickle code."""
    from numpy._core import multiarray as _ma

    allowed = [(_ma._reconstruct, "numpy.core.multiarray._reconstruct"), (np.ndarray, "numpy.ndarray"), (np.dtype, "numpy.dtype")]
    allowed += [(getattr(np.dtypes, n), "numpy.dtypes." + n) for n in ("Float64DType", "Float32DType")]
    with torch.serialization.safe_globals(allowed):
        return np.asarray(torch.load(path, weights_only=True), dtype=np.float32)


def nearest(A, B, chunk=2048):
    """Largest dot product of every row of A with the rows of B, and its index."""
    out = [(x @ B.T).max(1) for x in A.split(chunk)]
    return torch.cat([o.values for o in out]), torch.cat([o.indices for o in out])


def min_dist(A, B, chunk=2048):
    return torch.cat([torch.cdist(x, B).min(1).values for x in A.split(chunk)])


def svc_pass(P, Q, T, t_dot=0.99997, tau=0.1, eta2=0.02):
    Pt = P @ T[:3, :3].T + T[:3, 3]
    non = Pt[min_dist(Pt, Q) > tau]
    if len(non) == 0:
        return True
    rq, rp = Q.norm(dim=1), non.norm(dim=1)
    dot, j = nearest(Q / rq[:, None].clamp_min(1e-9), non / rp[:, None].clamp_min(1e-9))
    return int(((dot > t_dot) & (rq - rp[j] > tau)).sum()) < eta2 * len(Q)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--limit", type=int)
    a = a.parse_args()
    out = Path(a.out)
    main_rows = {r["pair_id"]: r for r in json.loads((out / "predictions.json").read_text(encoding="utf-8"))}
    c = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
    p = c["descriptor_protocols"]["dev_fpfh"]
    kw = {"max_N": 7000} | {k: p[k] for k in ("tau_length_consis", "num_pivot", "radiu_nms", "tau_inlier")} | c["fofs_params"]
    ctrl, pool, irls = F.FOFSReg(**kw | {"use_surface": False}), {}, F.fast_batched_irls

    def capture(*x, **k):
        pool["T"] = irls(*x, **k)
        return pool["T"]

    F.fast_batched_irls = capture
    rows = []
    for i, q in enumerate(iter_dev_fpfh("all", 5000, a.limit)):
        s, d = (torch.tensor(q[k], device="cuda") for k in ("kpts_src", "kpts_dst"))
        corr = ctrl(s, d)
        assert is_success(*pose_errors(q["trans_gt"], corr)) == main_rows[q["pair_id"]]["ok"]["corr"][0]
        with np.load(DATA / f"processed/dev_fpfh/{q['pair_id'].split('/')[1]}.npz") as z:
            P, Q = (torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[k])), device="cuda") for k in ("src", "tgt"))
        assert min_dist(s, P).max() < 0.05 and min_dist(d, Q).max() < 0.05, q["pair_id"]
        T, (Phi, _) = pool["T"], precompute_corr_gemm_features(s, d)
        r = fast_residual_norm(T, Phi)
        w = ((0.1 - r).clamp_min(0) / 0.1) ** 2
        Uq, inv = torch.unique(d, dim=0, return_inverse=True)
        bij = torch.zeros((len(T), len(Uq)), device="cuda").scatter_reduce_(1, inv.expand(len(T), -1), w, "amax", include_self=False).sum(1)
        memo, rec = {}, {"pair_id": q["pair_id"], "dataset": q["dataset"], "ok": {}, "rank": {}}

        def ok_pose(j):
            if j not in memo:
                memo[j] = svc_pass(P, Q, T[j]) and svc_pass(Q, P, inverse(T[j]))
            return memo[j]

        for name, sc in (("svc_cloud_ic", (r < 0.1).sum(1)), ("svc_cloud_bij", bij)):
            order = torch.argsort(sc, descending=True, stable=True).tolist()
            hit = next((k for k, j in enumerate(order) if ok_pose(j)), None)
            rec["rank"][name] = hit
            rec["ok"][name] = bool(is_success(*pose_errors(q["trans_gt"], T[order[hit or 0]].cpu().numpy().astype(np.float64))))
        gt = torch.tensor(q["trans_gt"], dtype=torch.float32, device="cuda")
        rec["gt_passes"] = svc_pass(P, Q, gt) and svc_pass(Q, P, inverse(gt))
        rows.append(rec)
        if (i + 1) % 200 == 0:
            print(i + 1, flush=True)
    res = {}
    for ds in ("dev_lo", "dev_hi"):
        R = [r for r in rows if r["dataset"] == ds]
        if not R:
            continue
        fofs = np.array([np.mean(main_rows[r["pair_id"]]["ok"]["fofs"]) for r in R])
        corr = np.array([main_rows[r["pair_id"]]["ok"]["corr"][0] for r in R], dtype=float)
        res[ds] = {"n": len(R), "fofs_rr": round(100 * float(fofs.mean()), 2), "gt_pass_rate": round(float(np.mean([r["gt_passes"] for r in R])), 3)}
        for m in ("svc_cloud_ic", "svc_cloud_bij"):
            x = np.array([r["ok"][m] for r in R], dtype=float)
            ent = {"rr": round(100 * float(x.mean()), 2), "all_rejected": sum(r["rank"][m] is None for r in R)}
            for n, v in (("fofs_minus", 100 * (fofs - x)), ("minus_corr", 100 * (x - corr))):
                b = v[np.random.default_rng(2026).integers(0, len(v), (10000, len(v)))].mean(1)
                ent[n] = {"delta_pp": round(float(v.mean()), 2), "ci95": [round(float(z), 2) for z in np.quantile(b, [0.025, 0.975])]}
            res[ds][m] = ent
    (out / "predictions_cloud.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "result_cloud.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
