"""Locate where correct poses are lost between the raw 3-clique hypotheses and the final choice (dev_lo only).

Usage (WSL): python scripts/funnel.py --out results/funnel [--limit N]
Design: results/funnel/plan.md. The method code is imported read-only from 2026-12-10_fofs-reg-fast.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent / "2026-12-10_fofs-reg-fast"
sys.path[:0] = [str(BASE), str(BASE / "scripts"), str(HERE / "src")]
from compare_svc import F, fast_residual_norm, iter_dev_fpfh, precompute_corr_gemm_features
from compare_svc_cloud import DATA, load_pth
from mechanism import surface_terms
from svc_fast import View, both_ways  # checked identical to compare_svc_cloud.svc_pass
import src.baselines as B

TAU, N_DECOY, KEEP, CAP_MODES = 0.1, 20, (48, 128, 256, 512, 1024), 28
DEV = "cuda"


def within(T, G):
    """(poses, references) -> bool matrix of 15 deg / 0.3 m agreement."""
    T, G = T.double(), G.double()
    cos = 0.5 * (T[:, :3, :3].reshape(-1, 9) @ G[:, :3, :3].reshape(-1, 9).T - 1)
    return (cos >= math.cos(math.radians(15))) & (torch.cdist(T[:, :3, 3], G[:, :3, 3]) <= 0.3)


def axis_angle(ax, ang):
    ax = ax / ax.norm(dim=1, keepdim=True)
    K = torch.zeros(len(ax), 3, 3, dtype=torch.float64)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
    K = K - K.transpose(1, 2)
    s, c = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
    return torch.eye(3, dtype=torch.float64) + s * K + (1 - c) * (K @ K)


def decoys(gt, P, Q, seed):
    """Wrong references whose overlap is closest to that of the true pose: Haar rotations, then rotations about the thinnest axis of Q."""
    g = torch.Generator().manual_seed(seed)
    G = torch.tensor(gt, dtype=torch.float64)
    P, Q = (x[torch.randperm(len(x), generator=g)[:600].to(x.device)].double().cpu() for x in (P, Q))
    overlap = lambda T: (torch.cdist(torch.einsum("bij,kj->bki", T[:, :3, :3], P) + T[:, None, :3, 3], Q.expand(len(T), -1, -1)).min(2).values < 0.15).double().mean(1)
    goal, M = overlap(G[None])[0], 400
    q = torch.randn(3 * M, 4, generator=g, dtype=torch.float64)
    q = q / q.norm(dim=1, keepdim=True)
    ang = 2 * torch.acos(q[:, 0].abs().clamp(max=1))
    m = ang > math.radians(30)
    haar = axis_angle(q[m, 1:] * torch.sign(q[m, :1]), ang[m])[:M]
    ax = torch.linalg.eigh((Q - Q.mean(0)).T @ (Q - Q.mean(0)))[1][:, 0]
    yaw = axis_angle(ax.expand(M, 3).clone(), math.radians(30) + torch.rand(M, generator=g, dtype=torch.float64) * math.radians(300))
    out = []
    for R in (haar, yaw):
        T = torch.eye(4, dtype=torch.float64).repeat(len(R), 1, 1)
        T[:, :3, :3] = R @ G[:3, :3]
        a, b = (x[torch.randint(len(x), (len(R),), generator=g)] for x in (P, Q))
        T[:, :3, 3] = b - torch.einsum("bij,bj->bi", T[:, :3, :3], a)
        out.append(T[torch.argsort((overlap(T) - goal).abs())[:N_DECOY]])
    return torch.cat(out).to(DEV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    c = json.loads((BASE / "configs/default.json").read_text(encoding="utf-8"))
    p = c["descriptor_protocols"]["dev_fpfh"]
    tk = {k: p[k] for k in ("tau_length_consis", "num_pivot", "radiu_nms", "tau_inlier")}
    f = F.FOFSReg(**{"max_N": 7000} | tk | c["fofs_params"] | {"use_surface": False})
    turbo = B.TurboRegTorch(max_N=7000, metric_str="MSE", **tk)
    cap, irls, nms, rig = {}, F.fast_batched_irls, F.pose_nms_se3, F.rigid_transform_3d

    def h_irls(T0, *x, **k):
        cap["cand"] = T0
        return irls(T0, *x, **k)

    def h_nms(T, s, **k):
        cap["raw"], cap["coarse"] = T, s
        cap["kept"] = nms(T, s, **k)
        return cap["kept"]

    def h_rig(A, Bp, *w):
        if "tri" not in cap:  # the first call builds the 3-clique poses
            cap["tri"] = (A, Bp)
        return rig(A, Bp, *w)

    def h_turbo(A, Bp, *w):
        T = rig(A, Bp, *w)
        if "turbo" not in cap:
            cap["turbo_tri"], cap["turbo"] = (A, Bp), T
        return T

    F.fast_batched_irls, F.pose_nms_se3, F.rigid_transform_3d, B.rigid_transform_3d = h_irls, h_nms, h_rig, h_turbo
    rot, tr = f.cfg.pose_nms_rot_deg, f.cfg.pose_nms_trans_mult * TAU
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "pairs.jsonl"  # appended pair by pair, so an interrupted run can resume
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.endswith("}")] if log.exists() else []
    n_done = len(rows)
    for i, q in enumerate(iter_dev_fpfh("lo", 5000, a.limit)):
        if i < n_done:
            assert rows[i]["pair_id"] == q["pair_id"]
            continue
        s, d = (torch.tensor(q[k], device=DEV) for k in ("kpts_src", "kpts_dst"))
        cap.clear()
        f(s, d), turbo(s, d)
        assert {"raw", "coarse", "kept", "cand", "tri", "turbo"} <= cap.keys() and len(cap["tri"][0]) == len(cap["raw"]), q["pair_id"]
        raw, coarse, kept, star = cap["raw"], cap["coarse"], cap["kept"], cap["cand"][len(cap["kept"]):]
        Phi, pq = precompute_corr_gemm_features(s, d)
        refine = lambda T: torch.cat([irls(x, s, d, Phi, pq, tau_in=TAU, steps=f.cfg.irls_steps) for x in T.split(1000)])
        gt = torch.tensor(q["trans_gt"], dtype=torch.float32, device=DEV)
        C = torch.cat([raw, star, cap["turbo"], gt[None], gt[None]])  # coarse poses
        T = refine(C)
        T[-1] = gt  # the last entry stays unrefined
        n, ns = len(raw), len(star)
        idx = torch.arange(len(C), device=DEV)
        iraw, istar, iturbo, igt = idx[:n], idx[n:n + ns], idx[n + ns:-2], int(idx[-2])
        order = torch.topk(coarse, n).indices
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(i)).to(DEV)
        fake = torch.empty(n, device=DEV)
        fake[perm] = torch.arange(n, 0, -1, device=DEV, dtype=torch.float32)
        def genuine(tri):
            """Indices of cliques whose three edges are compatible; the method pads with arbitrary triplets when no third point exists."""
            e = [torch.stack([(x[:, u] - x[:, v]).norm(dim=1) for u, v in ((0, 1), (0, 2), (1, 2))], 1) for x in tri]
            return (((e[0] - e[1]).abs() < tk["tau_length_consis"]) & (e[0] + e[1] > tk["radiu_nms"])).all(1).nonzero().flatten()

        sets = {"A_genuine": genuine(cap["tri"]), "A_turbo_genuine": n + ns + genuine(cap["turbo_tri"]), "A_clique": iraw, "A_star": istar, "A_all": torch.cat([iraw, istar]), "A_turbo": iturbo, "B_top512": torch.topk(coarse, min(512, n)).indices,
                "C_nms48": kept, "C_pool72": torch.cat([kept, istar]), "R1_rand512": perm[:512], "R1_rand48": perm[:48],
                "R2_rand_nms48": nms(raw, fake, max_keep=48, rot_thresh_deg=rot, trans_thresh=tr, pre_topk=n)}
        full = nms(raw, coarse, max_keep=n, rot_thresh_deg=rot, trans_thresh=tr, pre_topk=n)
        sets |= {f"C'_nms{k}": full[:k] for k in KEEP}
        with np.load(DATA / f"processed/dev_fpfh/{q['pair_id'].split('/')[1]}.npz") as z:
            X, Y = (torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[k])), device=DEV) for k in ("src", "tgt"))
        ref = torch.cat([gt[None].double(), decoys(q["trans_gt"], X, Y, 1000 + i)])
        hc, hf = within(C, ref), within(T, ref)
        hits = {k: {"coarse": bool(hc[v, 0].any()), "fine": bool(hf[v, 0].any()),
                    **{f"decoy_{nm}_{st}": float(h[v][:, 1 + o:1 + o + N_DECOY].any(0).float().mean()) for st, h in (("coarse", hc), ("fine", hf)) for nm, o in (("haar", 0), ("axis", N_DECOY))}} for k, v in sets.items()}

        # final choice on larger pools
        r = torch.cat([fast_residual_norm(x, Phi) for x in T.split(1000)])
        w = ((TAU - r).clamp_min(0) / TAU) ** 2
        Uq, inv = torch.unique(d, dim=0, return_inverse=True)
        Us = torch.unique(s, dim=0)
        bij = torch.zeros((len(T), len(Uq)), device=DEV).scatter_reduce_(1, inv.expand(len(T), -1), w, "amax", include_self=False).sum(1)
        memo, capped, VX, VY = {}, [], View(X), View(Y)

        def sees(js):
            new = [j for j in js if j not in memo]
            if new:
                memo.update(zip(new, both_ways(X, Y, VX, VY, T[new]).tolist()))

        def choose(v):
            v = v[nms(T[v], bij[v], max_keep=10 ** 6, rot_thresh_deg=1.5, trans_thresh=0.025, pre_topk=len(v))]  # merge duplicates, sorted by bij
            o = v.tolist()
            passed = []
            for k, j in enumerate(o):
                if k % 24 == 0:
                    sees(o[k:k + 24])
                if passed and (float(bij[j]) < 0.3 * float(bij[passed[0]]) or len(passed) >= CAP_MODES):
                    break
                if memo[j]:
                    passed.append(j)
            out = {"bij": o[0], "bij_svc": passed[0] if passed else o[0]}
            capped.append(len(passed) >= CAP_MODES)
            e = torch.tensor(passed or [j for j in o[:CAP_MODES] if float(bij[j]) >= 0.3 * float(bij[o[0]])], device=DEV)
            o_s, o_f = surface_terms(f, T[e], Us, Uq, 0)
            out["det_svc"] = int(e[(bij[e] * (1 + f.cfg.lambda_F * o_f + f.cfg.lambda_S * o_s)).argmax()])
            return out

        everything = sets["A_all"]
        fine = everything[nms(T[everything], bij[everything], max_keep=256, rot_thresh_deg=rot, trans_thresh=tr, pre_topk=len(everything))]
        pools = {"pool72": sets["C_pool72"], "fine72": fine[:72], "fine256": fine, "all": everything}
        pick = {k: choose(v) for k, v in pools.items()}
        pick |= {k + "+gt": choose(torch.cat([pools[k], idx[-2:]])) for k in ("pool72", "all")}
        good = hf[:, 0]
        rr = {k: {m: bool(good[j]) for m, j in v.items()} for k, v in pick.items()}
        rank = torch.empty(n, dtype=torch.long, device=DEV)
        rank[order] = torch.arange(n, device=DEV)
        ok_raw = good[:n] | hc[:n, 0]
        A, Bp = cap["tri"]
        tri_in = ((torch.einsum("ij,bkj->bki", gt[:3, :3], A) + gt[:3, 3] - Bp).norm(dim=2) < TAU).sum(1)
        wrong = torch.cat([iraw, istar])
        wrong = wrong[~good[wrong]]
        best_wrong = float(bij[wrong].max()) if len(wrong) else 0.0
        torch.cuda.empty_cache()
        sees([igt])
        survive = {k: {"sees": any(memo.get(j, False) for j in v[good[v]].tolist())} for k, v in pools.items()}
        resid = (s @ gt[:3, :3].T + gt[:3, 3] - d).norm(dim=1)
        rows.append({"pair_id": q["pair_id"], "scene": q["scene"], "n_corr": len(s), "gt_inliers": int((resid < TAU).sum()), "n_raw": n, "n_modes": len(full),
                     "hits": hits, "rr": rr, "n_good_raw": int(ok_raw.sum()), "best_rank": int(rank[ok_raw].min()) if ok_raw.any() else None,
                     "max_true_in_clique": int(tri_in[ok_raw].max()) if ok_raw.any() else None, "n_pure_cliques": int((tri_in == 3).sum()),
                     "gt_refined_ok": bool(good[igt]), "gt_bij": float(bij[igt]), "gt_raw_bij": float(bij[igt + 1]), "best_wrong_bij": best_wrong, "capped": dict(zip([*pools, "pool72+gt", "all+gt"], capped)), "good_passes_svc": survive,
                     "gt_picked": {k: {m: j >= igt for m, j in pick[k].items()} for k in ("pool72+gt", "all+gt")}, "n_genuine": len(sets["A_genuine"]), "gt_passes_svc": memo[igt],
                     "gt_coarse_rank": int((coarse > (((TAU - resid).clamp_min(0) / TAU) ** 2).sum()).sum())})
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rows[-1]) + "\n")
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)
    scene = np.array([x["scene"] for x in rows])
    rest = scene != "7-scenes-heads"

    def delta(x, y):
        e = 100 * (np.array(x, float) - np.array(y, float))
        b = e[np.random.default_rng(2026).integers(0, len(e), (10000, len(e)))].mean(1)
        groups = [e[scene == v] for v in np.unique(scene)]
        g = np.random.default_rng(2027)
        bs = [np.concatenate([groups[u] for u in g.integers(0, len(groups), len(groups))]).mean() for _ in range(10000)]
        return {"delta_pp": round(float(e.mean()), 2), "ci95_scene": [round(float(z), 2) for z in np.quantile(bs, [0.025, 0.975])],
                "first200": round(float(e[:200].mean()), 2), "rest": round(float(e[200:].mean()), 2) if len(e) > 200 else None, "ci95": [round(float(z), 2) for z in np.quantile(b, [0.025, 0.975])], "without_heads": round(float(e[rest].mean()), 2),
                "rescued": int((e > 0).sum()), "broken": int((e < 0).sum())}

    m100 = lambda v: round(100 * float(np.mean(v)), 2)
    col = lambda k, m: [x["rr"][k][m] for x in rows]
    res = {"n": len(rows), "hit_rate": {k: {h: m100([x["hits"][k][h] for x in rows]) for h in rows[0]["hits"][k]} for k in rows[0]["hits"]},
           "final_rr": {k: {m: m100(col(k, m)) for m in rows[0]["rr"][k]} for k in rows[0]["rr"]},
           "vs_pool72": {k: {m: delta(col(k, m), col("pool72", m)) for m in ("bij", "bij_svc", "det_svc")} for k in rows[0]["rr"] if k != "pool72"},
           "gt_picked": {k: {m: m100([x["gt_picked"][k][m] for x in rows]) for m in ("bij", "bij_svc", "det_svc")} for k in ("pool72+gt", "all+gt")},
           "capped": {k: m100([x["capped"][k] for x in rows]) for k in rows[0]["capped"]}, "median_genuine": float(np.median([x["n_genuine"] for x in rows])),
           "hit_rate_rest453": {k: m100([x["hits"][k]["fine"] for x in rows[200:]]) for k in rows[0]["hits"]} if len(rows) > 200 else None,
           "gt_refined_ok": m100([x["gt_refined_ok"] for x in rows]), "gt_beats_wrong_bij": m100([x["gt_bij"] > x["best_wrong_bij"] for x in rows]),
           "median_modes": float(np.median([x["n_modes"] for x in rows]))}
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
