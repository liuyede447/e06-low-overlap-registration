"""Round 1: run the method variants and the controls on the development split and store candidates with evidence.

Usage (WSL): python scripts/collect.py --out results/weight_selection [--limit N]
Design: results/weight_selection/plan.md. Scoring weights are fitted afterwards by scripts/weight_selection.py.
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
BASE = HERE.parent / "geometric_baselines"
sys.path[:0] = [str(BASE), str(BASE / "scripts"), str(HERE / "src")]
from compare_svc import F, iter_dev_fpfh
from compare_svc_cloud import DATA, load_pth
from dense import Surface, evidence, inverse, refine
from mechanism import surface_terms
from method import Config, normals, register, support, Residuals
from svc_fast import View, both_ways
import src.baselines as B

DEV = "cuda"


def good(T, G):
    T = T.double()
    cos = 0.5 * (torch.einsum("bij,ij->b", T[:, :3, :3], G[:3, :3]) - 1)
    return ((cos >= np.cos(np.radians(15))) & ((T[:, :3, 3] - G[:3, 3]).norm(dim=1) <= 0.3)).cpu().numpy()


class Controls:
    """The existing pipelines: TurboReg, and correspondence score + SVC (+ normal/Fisher terms) on two candidate pools."""

    def __init__(self):
        c = json.loads((BASE / "configs/default.json").read_text(encoding="utf-8"))
        p = c["descriptor_protocols"]["dev_fpfh"]
        tk = {k: p[k] for k in ("tau_length_consis", "num_pivot", "radiu_nms", "tau_inlier")}
        self.f = F.FOFSReg(**{"max_N": 7000} | tk | c["fofs_params"] | {"use_surface": False})
        self.turbo = B.TurboRegOfficialOrTorch(max_N=7000, metric_str="MSE", **tk)
        assert self.turbo.using_cpp, "the official C++ TurboReg is required"
        self.cap, self.irls, self.nms = {}, F.fast_batched_irls, F.pose_nms_se3

        def h_irls(T0, *x, **k):
            self.cap["cand"] = T0
            self.cap["pool"] = self.irls(T0, *x, **k)
            return self.cap["pool"]

        def h_nms(T, s, **k):
            self.cap["raw"], self.cap["kept"] = T, self.nms(T, s, **k)
            return self.cap["kept"]

        F.fast_batched_irls, F.pose_nms_se3 = h_irls, h_nms

    def select(self, T, bij, svc, Us, Uq):
        """bij + SVC, then the normal/Fisher terms on candidates above 30% of the best support."""
        m = svc if svc.any() else torch.ones_like(svc)
        j = int(torch.where(m, bij, -1.0).argmax())
        e = (m & (bij >= 0.3 * bij[m].max())).nonzero().flatten()
        o_s, o_f = surface_terms(self.f, T[e], Us, Uq, 0)
        return j, int(e[(bij[e] * (1 + self.f.cfg.lambda_F * o_f + self.f.cfg.lambda_S * o_s)).argmax()])


def run_pair(ctl, cfg, q, X, Y, i):
    """All variants and controls on one pair; returns arrays only, no score is fitted here."""
    s, d = (torch.tensor(q[k], device=DEV) for k in ("kpts_src", "kpts_dst"))
    G = torch.tensor(q["trans_gt"], dtype=torch.float64, device=DEV)
    rec = {}
    for name, v in (("main", cfg), ("trunc", replace(cfg, truncate_first=True)), ("after", replace(cfg, refine_after=True)), ("coarse_eval", replace(cfg, n_eval=1024))):
        _, f = register(s, d, X, Y, v, seed=i, full=True)
        rec |= {f"{name}_bij": f["bij"], f"{name}_e": f["e"], f"{name}_ok0": good(f["T0"], G), f"{name}_ok1": good(f["T1"], G)}
        if name == "main":
            main_T, main_T1, rec["main_best"] = f["T0"], f["T1"], f["best"]
    rec["after_ok1"] = rec["main_ok1"]  # same candidates; only the winner would be refined
    VX, VY = View(X), View(Y)
    rec["main_svc"], rec["main_svc1"] = both_ways(X, Y, VX, VY, main_T), both_ways(X, Y, VX, VY, main_T1)
    if ctl is None:
        return {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in rec.items()}
    # controls, every chosen pose refined by the same dense step
    ctl.cap.clear()
    ctl.f(s, d)
    Phi, pq = F.precompute_corr_gemm_features(s, d)
    Uq, inv = torch.unique(d, dim=0, return_inverse=True)
    Us, res = torch.unique(s, dim=0), Residuals(s, d)
    raw, star = ctl.cap["raw"], ctl.cap["cand"][len(ctl.cap["kept"]):]
    p72 = ctl.cap["pool"]
    every = torch.cat([ctl.irls(x, s, d, Phi, pq, tau_in=0.1, steps=15) for x in torch.cat([raw, star]).split(1000)])
    b_all = torch.cat([support(res(x), 0.1, inv, len(Uq)) for x in every.split(1000)])
    fine = every[ctl.nms(every, b_all, max_keep=72, rot_thresh_deg=10.0, trans_thresh=0.2, pre_topk=len(every))]
    chosen = [torch.tensor(ctl.turbo(s, d), dtype=torch.float32, device=DEV)]
    for pool in (p72, fine):
        j, k = ctl.select(pool, support(res(pool), 0.1, inv, len(Uq)), both_ways(X, Y, VX, VY, pool), Us, Uq)
        chosen += [pool[j], pool[k]]
    chosen = torch.stack(chosen)
    g = torch.Generator().manual_seed(i)
    SA, SB = (Surface(x, normals, n_max=cfg.n_surface, gen=g) for x in (X, Y))
    rec["ctl_ok0"] = good(chosen, G)
    rec["ctl_ok1"] = good(refine(chosen, SA.S[:cfg.n_probe], SA.N[:cfg.n_probe], SB, steps=cfg.dense_steps), G)
    rec["pool72_ok"], rec["fine72_ok"] = good(p72, G), good(fine, G)
    return {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in rec.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-controls", action="store_true")
    a = ap.parse_args()
    out = Path(a.out) / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    ctl, cfg, t0 = None if a.no_controls else Controls(), Config(), time.time()
    for i, q in enumerate(iter_dev_fpfh("all", 5000, a.limit)):
        dst = out / (q["pair_id"].split("/")[1] + ".npz")
        if dst.exists():
            continue
        with np.load(DATA / f"processed/dev_fpfh/{q['pair_id'].split('/')[1]}.npz") as z:
            X, Y = (torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[k])), device=DEV) for k in ("src", "tgt"))
        rec = run_pair(ctl, cfg, q, X, Y, i)
        np.savez_compressed(dst, scene=q["scene"], dataset=q["dataset"], **rec)
        torch.cuda.empty_cache()
        if (i + 1) % 50 == 0:
            print(i + 1, round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
