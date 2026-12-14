"""Separate the ranking score from the rejection rule on one shared candidate pool (development split, low overlap).

Usage (WSL): python scripts/mechanism.py --out results/dev_mechanism [--limit N]
Design: results/dev_mechanism/plan.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare_svc import F, ROOT, fast_residual_norm, inverse, is_success, iter_dev_fpfh, pose_errors, precompute_corr_gemm_features
from compare_svc_cloud import DATA, load_pth, svc_pass

SEEDS = [0, 1, 2, 3, 4]
GATES = ("none", "svc_points", "svc_cloud")
PLAIN, GEO = ("ic", "mse", "bij"), ("bij_surf", "bij_trace", "bij_det")


def surface_terms(f, T, P, Q, seed):
    """o_surf and o_fisher of the frozen scoring for every pose in T."""
    c, tau = f.cfg, f.cfg.tau_inlier
    Ps, Qs = f._subsample_surface_points(P, c.max_surface_pts, seed, 1), f._subsample_surface_points(Q, c.max_surface_pts, seed, 2)
    ok, _ = F.certify_viewpoint_origin(Ps, Qs, r_clear=c.r_clear_mult * tau, tau_occ=c.tau_occ_mult * tau, cos_cone=c.ray_cos_cone, max_self_occ=c.max_self_occ_rate)
    nP, nQ = (F.estimate_surface_normals(x, r_norm=c.r_norm_mult * tau, sigma_norm=c.sigma_norm_mult * tau, orient_to_origin=ok) for x in (Ps, Qs))
    ts, S, D = c.tau_surf_mult * tau, [], []
    for t in T.split(24):
        R = t[:, :3, :3]
        dist = torch.cdist(torch.einsum("bnm,km->bkn", R, Ps) + t[:, None, :3, 3], Qs.expand(len(t), -1, -1))
        m, i = dist.min(2)
        mutual = (dist.argmin(1).gather(1, i) == torch.arange(len(Ps), device=T.device)) & (m < ts)
        n = nQ[i]
        dot = (torch.einsum("bnm,km->bkn", R, nP) * n).sum(-1)
        w = (1 - (m / ts) ** 2).clamp_min(0) * mutual * (dot.clamp_min(0) if ok else dot) ** 2
        S.append(w.sum(1))
        D.append(F.det3x3_psd(torch.einsum("bu,bui,buj->bij", w, n, n)) ** (1 / 3))
    return torch.cat(S), torch.cat(D)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--limit", type=int)
    a = a.parse_args()
    c = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
    p = c["descriptor_protocols"]["dev_fpfh"]
    kw = {"max_N": 7000} | {k: p[k] for k in ("tau_length_consis", "num_pivot", "radiu_nms", "tau_inlier")} | c["fofs_params"]
    f, pool, irls = F.FOFSReg(**kw | {"use_surface": False}), {}, F.fast_batched_irls

    def capture(*x, **k):
        pool["T"] = irls(*x, **k)
        return pool["T"]

    F.fast_batched_irls = capture
    lF, lS, ratio = f.cfg.lambda_F, f.cfg.lambda_S, f.cfg.bij_support_gate_ratio
    rows = []
    for i, q in enumerate(iter_dev_fpfh("lo", 5000, a.limit)):
        s, d = (torch.tensor(q[k], device="cuda") for k in ("kpts_src", "kpts_dst"))
        f(s, d)
        T, (Phi, _) = pool["T"], precompute_corr_gemm_features(s, d)
        r = fast_residual_norm(T, Phi)
        w = ((0.1 - r).clamp_min(0) / 0.1) ** 2
        Q, inv = torch.unique(d, dim=0, return_inverse=True)
        P = torch.unique(s, dim=0)
        bij = torch.zeros((len(T), len(Q)), device="cuda").scatter_reduce_(1, inv.expand(len(T), -1), w, "amax", include_self=False).sum(1)
        with np.load(DATA / f"processed/dev_fpfh/{q['pair_id'].split('/')[1]}.npz") as z:
            A, B = (torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[k])), device="cuda") for k in ("src", "tgt"))
        keep = {"none": torch.ones(len(T), dtype=torch.bool, device="cuda")}
        for name, (x, y) in (("svc_points", (P, Q)), ("svc_cloud", (A, B))):
            g = torch.tensor([svc_pass(x, y, t) and svc_pass(y, x, inverse(t)) for t in T], device="cuda")
            keep[name] = g if g.any() else keep["none"]
        good = [bool(is_success(*pose_errors(q["trans_gt"], t))) for t in T.cpu().numpy().astype(np.float64)]
        score = {"ic": (r < 0.1).sum(1).float(), "mse": w.sum(1), "bij": bij}
        terms = [surface_terms(f, T, P, Q, k) for k in SEEDS]
        ok = {}
        for g, m in keep.items():
            for n in PLAIN:
                ok[f"{n}|{g}"] = [good[int(torch.where(m, score[n], -1.0).argmax())]]
            elig = m & (bij >= ratio * bij[m].max())
            for n in GEO:
                ok[f"{n}|{g}"] = []
                for o, det in terms:
                    gain = {"bij_surf": lS * o, "bij_trace": (lF / 3 + lS) * o, "bij_det": lF * det + lS * o}[n]
                    ok[f"{n}|{g}"].append(good[int(torch.where(elig, bij * (1 + gain), -1.0).argmax())])
        gt = torch.tensor(good, device="cuda")
        rows.append({"pair_id": q["pair_id"], "scene": q["scene"], "ok": ok, "oracle": any(good),
                     "good_survives": {g: bool((gt & m).any()) for g, m in keep.items()}})
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.json").write_text(json.dumps(rows), encoding="utf-8")
    v = {k: np.array([np.mean(r["ok"][k]) for r in rows]) * 100 for k in rows[0]["ok"]}
    rest = np.array([r["scene"] != "7-scenes-heads" for r in rows])

    def delta(x, y):
        e = v[x] - v[y]
        b = e[np.random.default_rng(2026).integers(0, len(e), (10000, len(e)))].mean(1)
        return {"delta_pp": round(float(e.mean()), 2), "ci95": [round(float(z), 2) for z in np.quantile(b, [0.025, 0.975])], "without_heads": round(float(e[rest].mean()), 2)}

    pairs = {"1_bij_minus_mse": ("bij", "mse"), "2_mse_minus_ic": ("mse", "ic"), "3_det_minus_trace": ("bij_det", "bij_trace"), "4_det_minus_bij": ("bij_det", "bij")}
    lost = [r for r in rows if r["oracle"] and not r["ok"]["bij|svc_cloud"][0]]
    res = {"n": len(rows), "oracle_rr": round(100 * float(np.mean([r["oracle"] for r in rows])), 2),
           "rr": {g: {n: round(float(v[f"{n}|{g}"].mean()), 2) for n in PLAIN + GEO} for g in GATES},
           "comparisons": {k: {g: delta(f"{x}|{g}", f"{y}|{g}") for g in GATES} for k, (x, y) in pairs.items()},
           "failures_of_bij_svc_cloud": {"n": len(lost), "correct_pose_rejected": sum(not r["good_survives"]["svc_cloud"] for r in lost),
                                          "correct_pose_outranked": sum(r["good_survives"]["svc_cloud"] for r in lost)}}
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
