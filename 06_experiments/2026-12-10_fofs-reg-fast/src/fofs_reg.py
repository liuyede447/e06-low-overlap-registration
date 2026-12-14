"""FOFS-Reg: Fisher-Observable & Free-Space Physical Consensus for 3D Point Cloud Registration.

Matches all mathematical definitions and ablation switches in `06_final_method.md` and `07_experiment_design.md`.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch

from .geometry import (
    certify_viewpoint_origin,
    det3x3_psd,
    estimate_surface_normals,
    fast_batched_irls,
    fast_residual_norm,
    pose_nms_se3,
    precompute_corr_gemm_features,
    rigid_transform_3d,
    single_threaded_cpu,
)


@dataclass
class FOFSConfig:
    max_N: int = 7000
    tau_length_consis: float = 0.012
    num_pivot: int = 2000
    radiu_nms: float = 0.15
    tau_inlier: float = 0.10

    # Stage 1: Hybrid Mode-Compressed Pool
    num_clique_modes: int = 48
    num_star_seeds: int = 24
    star_knn: int = 18
    irls_steps: int = 15
    pose_nms_rot_deg: float = 10.0
    pose_nms_trans_mult: float = 2.0
    fixed_point_merge_deg: float = 1.5
    fixed_point_merge_trans_mult: float = 0.25
    bij_support_gate_ratio: float = 0.30
    max_surviving_modes: int = 28

    # Stage 3: Dimensionless Surface Fisher & Free-Space Visibility Parameters
    max_surface_pts: int = 1200
    tau_surf_mult: float = 0.75
    tau_occ_mult: float = 1.50
    r_norm_mult: float = 3.00
    sigma_norm_mult: float = 1.00
    r_clear_mult: float = 3.50
    s_occ_mult: float = 2.00
    ray_cos_cone: float = 0.9990
    max_self_occ_rate: float = 0.08
    lambda_F: float = 0.20
    lambda_S: float = 0.04
    alpha_occ: float = 3.00

    # Modular Ablation Switches (for Experiments E3, E5, E6)
    use_symmetric_3clique: bool = True
    use_star_seeds: bool = True
    use_bijective: bool = True
    use_surface: bool = True
    use_fisher_det: bool = True
    use_signed_view: bool = True
    use_free_space: bool = True
    force_view_cert: bool | None = None


class FOFSReg:
    """Zero-training plug-and-play rigid registration estimator (kpts_src, kpts_dst) -> 4x4 SE(3)."""

    def __init__(self, cfg: FOFSConfig | None = None, **overrides):
        base = FOFSConfig() if cfg is None else FOFSConfig(**cfg.__dict__)
        for k, v in overrides.items():
            if not hasattr(base, k):
                raise ValueError(f"Unknown FOFSConfig parameter: {k}")
            setattr(base, k, v)
        self.cfg = base

    def _subsample_surface_points(
        self, uniq_pts: torch.Tensor, max_m: int, seed: int | None, offset: int
    ) -> torch.Tensor:
        if uniq_pts.shape[0] <= max_m:
            return uniq_pts
        if seed is None:
            h = torch.sin(uniq_pts[:, 0] * 12.9898 + uniq_pts[:, 1] * 78.233 + uniq_pts[:, 2] * 37.719)
            return uniq_pts[torch.argsort(h)[:max_m]]
        g = torch.Generator(device=uniq_pts.device)
        g.manual_seed(10007 + int(seed) * 997 + offset)
        perm = torch.randperm(uniq_pts.shape[0], generator=g, device=uniq_pts.device)
        return uniq_pts[perm[:max_m]]

    def run_with_diagnostics(
        self, kpts_src: torch.Tensor, kpts_dst: torch.Tensor, seed: int | None = None
    ) -> tuple[torch.Tensor, dict]:
        with single_threaded_cpu():
            return self._run(kpts_src, kpts_dst, seed)

    def _run(self, kpts_src: torch.Tensor, kpts_dst: torch.Tensor, seed: int | None) -> tuple[torch.Tensor, dict]:
        cfg = self.cfg
        dev = kpts_src.device
        N = min(int(kpts_src.shape[0]), cfg.max_N)
        src = kpts_src[:N]
        dst = kpts_dst[:N]

        if N < 3:
            return torch.eye(4, device=dev, dtype=src.dtype), {"n_corr": N, "status": "too_few_points"}

        tau_len = cfg.tau_length_consis
        r_nms = cfg.radiu_nms
        tau_in = cfg.tau_inlier
        tau_surf = cfg.tau_surf_mult * tau_in
        tau_occ = cfg.tau_occ_mult * tau_in
        r_norm = cfg.r_norm_mult * tau_in
        sigma_norm = cfg.sigma_norm_mult * tau_in
        t_nms = cfg.pose_nms_trans_mult * tau_in
        r_clear = cfg.r_clear_mult * tau_in
        s_occ = cfg.s_occ_mult * tau_in

        Phi_T, pq_outer = precompute_corr_gemm_features(src, dst)

        # 1. Second-order spatial compatibility graph
        d_src = torch.cdist(src, src)
        d_dst = torch.cdist(dst, dst)
        C2_raw = torch.relu(1.0 - (torch.abs(d_src - d_dst) / tau_len) ** 2)
        C2 = C2_raw.clone()
        C2.masked_fill_((d_src + d_dst) <= r_nms, 0.0)
        SC2 = (C2 @ C2) * C2
        SC2_up = torch.triu(SC2, 1)

        k_piv = min(cfg.num_pivot, N * (N - 1) // 2)
        if k_piv < 1:
            return torch.eye(4, device=dev, dtype=src.dtype), {"n_corr": N, "status": "no_pivots"}
        _, idx_topk = torch.topk(SC2_up.flatten(), k_piv)
        piv0, piv1 = idx_topk // N, idx_topk % N

        # 2. Symmetric 3-clique completion + SE(3) Pose-NMS
        search_mat = SC2 if cfg.use_symmetric_3clique else SC2_up
        s0 = search_mat.index_select(0, piv0)
        s1 = search_mat.index_select(0, piv1)
        valid = (s0 > 0) & (s1 > 0)
        if cfg.use_symmetric_3clique:
            ar_p = torch.arange(piv0.shape[0], device=dev)
            valid[ar_p, piv0] = False
            valid[ar_p, piv1] = False
        sc2_c3 = (search_mat[piv0, piv1].unsqueeze(1) + s0 + s1) * valid.to(src.dtype)
        k_third = min(2, N)
        _, tk = torch.topk(sc2_c3, k_third, dim=1)
        cliques = torch.cat(
            [torch.stack([piv0, piv1, tk[:, j]], dim=1) for j in range(k_third)],
            dim=0,
        )

        T_cliq = rigid_transform_3d(
            src[cliques.reshape(-1)].view(-1, 3, 3),
            dst[cliques.reshape(-1)].view(-1, 3, 3),
        )
        r_cliq = fast_residual_norm(T_cliq, Phi_T)
        s_cliq = (((tau_in - r_cliq).clamp_min(0.0) / tau_in) ** 2).sum(dim=-1)
        nms_idx = pose_nms_se3(
            T_cliq,
            s_cliq,
            max_keep=cfg.num_clique_modes,
            rot_thresh_deg=cfg.pose_nms_rot_deg,
            trans_thresh=t_nms,
            pre_topk=512,
        )
        T_candidates = T_cliq[nms_idx]

        # 3. Complementary Non-Minimal SC2 Spectral Star Seeds
        if cfg.use_star_seeds and cfg.num_star_seeds > 0 and N >= 6:
            node_sc2 = SC2.sum(dim=1)
            _, s_ord = torch.topk(node_sc2, k=min(400, N))
            d_s_np = (d_src[s_ord][:, s_ord] < 1.2 * tau_in).cpu().numpy()
            kept_s: list[int] = []
            sup_s = np.zeros(len(s_ord), dtype=bool)
            for i in range(len(s_ord)):
                if not sup_s[i]:
                    kept_s.append(i)
                    if len(kept_s) >= cfg.num_star_seeds:
                        break
                    sup_s |= d_s_np[i]
            seeds = s_ord[torch.tensor(kept_s, device=dev, dtype=torch.long)]
            Ms = seeds.shape[0]
            k_nn = min(cfg.star_knn, N)
            sc2_rows = SC2.index_select(0, seeds)
            sc2_rows[torch.arange(Ms, device=dev), seeds] = sc2_rows.max(dim=1).values + 1.0
            _, knn_idx = torch.topk(sc2_rows, k=k_nn, dim=1)
            ir = knn_idx.unsqueeze(2).expand(-1, -1, k_nn)
            ic = knn_idx.unsqueeze(1).expand(-1, k_nn, -1)
            sub_C = C2_raw[ir, ic]
            sub_S = (sub_C @ sub_C) * sub_C
            v = torch.ones((Ms, k_nn, 1), device=dev, dtype=src.dtype)
            for _ in range(4):
                v = torch.bmm(sub_S, v)
                v = v / (torch.linalg.norm(v, dim=1, keepdim=True) + 1e-6)
            T_star = rigid_transform_3d(
                src[knn_idx.reshape(-1)].view(Ms, k_nn, 3),
                dst[knn_idx.reshape(-1)].view(Ms, k_nn, 3),
                v.squeeze(-1).clamp_min(0.0),
            )
            T_candidates = torch.cat([T_candidates, T_star], dim=0)

        # 4. Theorem 1 SGEMM Batched IRLS Refinement
        T_pool = fast_batched_irls(T_candidates, src, dst, Phi_T, pq_outer, tau_in=tau_in, steps=cfg.irls_steps)

        # 5. Bijective Target-Sink Pooling & Fixed-Point Convergence Deduplication
        uniq_dst_pts, dst_inv = torch.unique(dst, dim=0, return_inverse=True)
        n_uniq_dst = uniq_dst_pts.shape[0]
        B = T_pool.shape[0]
        res_c = fast_residual_norm(T_pool, Phi_T)
        w_mse = ((tau_in - res_c).clamp_min(0.0) / tau_in) ** 2

        if cfg.use_bijective:
            max_per_dst = torch.zeros((B, n_uniq_dst), device=dev, dtype=src.dtype)
            max_per_dst.scatter_reduce_(1, dst_inv.unsqueeze(0).expand(B, N), w_mse, reduce="amax", include_self=False)
            s_corr = max_per_dst.sum(dim=1)
        else:
            s_corr = w_mse.sum(dim=1)

        if not cfg.use_surface:
            best_idx = int(s_corr.argmax().item())
            return T_pool[best_idx], {
                "n_corr": N,
                "n_uniq_dst": n_uniq_dst,
                "n_pool": B,
                "n_surv": 1,
                "view_valid": False,
                "self_occ_rate": 0.0,
            }

        ord_b = torch.argsort(s_corr, descending=True)
        gate_thresh = cfg.bij_support_gate_ratio * s_corr[ord_b[0]]
        ord_b = ord_b[s_corr[ord_b] >= gate_thresh]
        Tb_ord = T_pool[ord_b]
        K_ord = Tb_ord.shape[0]
        if K_ord > 1:
            Rf = Tb_ord[:, :3, :3].reshape(K_ord, 9)
            cos_fp = math.cos(math.radians(cfg.fixed_point_merge_deg))
            dup_mat = (
                ((0.5 * (Rf @ Rf.T - 1.0)) >= cos_fp)
                & (torch.cdist(Tb_ord[:, :3, 3], Tb_ord[:, :3, 3]) <= cfg.fixed_point_merge_trans_mult * tau_in)
            ).cpu().numpy()
            kept_m: list[int] = []
            sup_m = np.zeros(K_ord, dtype=bool)
            for i in range(K_ord):
                if not sup_m[i]:
                    kept_m.append(i)
                    if len(kept_m) >= cfg.max_surviving_modes:
                        break
                    sup_m |= dup_mat[i]
            surv_idx = ord_b[torch.tensor(kept_m, device=dev, dtype=torch.long)]
        else:
            surv_idx = ord_b

        T_surv = T_pool[surv_idx]
        s_corr_surv = s_corr[surv_idx]
        Bs = T_surv.shape[0]

        if Bs == 1:
            return T_surv[0], {
                "n_corr": N,
                "n_uniq_dst": n_uniq_dst,
                "n_pool": B,
                "n_surv": 1,
                "view_valid": None,  # certifier not evaluated: a single mode needs no verification
                "self_occ_rate": None,
            }

        # 6. Intrinsic Viewpoint Certifier + 3D Normal Fisher Volume + Bidirectional Free-Space Survival
        uniq_src_pts = torch.unique(src, dim=0)
        P_s = self._subsample_surface_points(uniq_src_pts, cfg.max_surface_pts, seed, 1)
        Q_s = self._subsample_surface_points(uniq_dst_pts, cfg.max_surface_pts, seed, 2)
        Np, Nq = P_s.shape[0], Q_s.shape[0]

        if cfg.force_view_cert is not None:
            view_valid = bool(cfg.force_view_cert)
            self_occ_rate = 0.0
        elif cfg.use_signed_view or cfg.use_free_space:
            view_valid, self_occ_rate = certify_viewpoint_origin(
                P_s, Q_s, r_clear=r_clear, tau_occ=tau_occ, cos_cone=cfg.ray_cos_cone, max_self_occ=cfg.max_self_occ_rate
            )
        else:
            view_valid, self_occ_rate = False, 0.0

        use_oriented = bool(view_valid and cfg.use_signed_view)
        use_rays = bool(view_valid and cfg.use_free_space)

        nP = estimate_surface_normals(P_s, r_norm=r_norm, sigma_norm=sigma_norm, orient_to_origin=use_oriented)
        nQ = estimate_surface_normals(Q_s, r_norm=r_norm, sigma_norm=sigma_norm, orient_to_origin=use_oriented)

        rho_P = torch.linalg.norm(P_s, dim=1).clamp_min(1e-6)
        rho_Q = torch.linalg.norm(Q_s, dim=1).clamp_min(1e-6)
        u_P = P_s / rho_P.unsqueeze(1)
        u_Q = Q_s / rho_Q.unsqueeze(1)

        Rc = T_surv[:, :3, :3]
        tc = T_surv[:, :3, 3].unsqueeze(1)
        Pw = torch.einsum("bnm,km->bkn", Rc, P_s) + tc
        nPw = torch.einsum("bnm,km->bkn", Rc, nP)

        dPQ = torch.cdist(Pw, Q_s.unsqueeze(0).expand(Bs, -1, -1))
        m_p2q, idx_p2q = dPQ.min(dim=2)
        _, idx_q2p = dPQ.min(dim=1)
        ar_np = torch.arange(Np, device=dev).unsqueeze(0)
        is_mut = (idx_q2p.gather(1, idx_p2q) == ar_np) & (m_p2q < tau_surf)
        w_dist = ((1.0 - (m_p2q / tau_surf) ** 2).clamp_min(0.0)) * is_mut.to(src.dtype)

        nQ_m = nQ[idx_p2q.reshape(-1)].view(Bs, Np, 3)
        dot_n = (nPw * nQ_m).sum(dim=-1)
        cos_w = torch.relu(dot_n).pow(2) if use_oriented else dot_n.pow(2)
        w_sig = w_dist * cos_w
        o_surf = w_sig.sum(dim=1)

        F_mat = torch.einsum("bu,bui,buj->bij", w_sig, nQ_m, nQ_m)
        o_fisher = det3x3_psd(F_mat).pow(1.0 / 3.0)

        if use_rays:
            rho_Pw = torch.linalg.norm(Pw, dim=-1).clamp_min(1e-6)
            u_Pw = Pw / rho_Pw.unsqueeze(-1)
            cos_f = torch.einsum("bpi,qi->bpq", u_Pw, u_Q)
            in_cf = cos_f > cfg.ray_cos_cone
            bg_Q = torch.where(in_cf, rho_Q.view(1, 1, Nq).expand_as(cos_f), torch.zeros_like(cos_f)).max(dim=2).values
            dv_f = torch.relu(bg_Q - rho_Pw - tau_occ) * (rho_Pw > r_clear).to(src.dtype)
            vf = dv_f / (dv_f + s_occ)

            Qw = torch.einsum("bmn,km->bkn", Rc, Q_s) - torch.einsum("bmn,bn->bm", Rc, T_surv[:, :3, 3]).unsqueeze(1)
            rho_Qw = torch.linalg.norm(Qw, dim=-1).clamp_min(1e-6)
            u_Qw = Qw / rho_Qw.unsqueeze(-1)
            cos_r = torch.einsum("bqi,pi->bqp", u_Qw, u_P)
            in_cr = cos_r > cfg.ray_cos_cone
            bg_P = torch.where(in_cr, rho_P.view(1, 1, Np).expand_as(cos_r), torch.zeros_like(cos_r)).max(dim=2).values
            dv_r = torch.relu(bg_P - rho_Qw - tau_occ) * (rho_Qw > r_clear).to(src.dtype)
            vr = dv_r / (dv_r + s_occ)

            tot_v = vf.sum(dim=1) + vr.sum(dim=1)
            tot_fov = (in_cf.any(dim=2).to(src.dtype).sum(1) + in_cr.any(dim=2).to(src.dtype).sum(1)).clamp_min(1.0)
            frac_occ = tot_v / tot_fov
            vis_surv = torch.exp(-cfg.alpha_occ * frac_occ)
        else:
            frac_occ = torch.zeros(Bs, device=dev, dtype=src.dtype)
            vis_surv = torch.ones(Bs, device=dev, dtype=src.dtype)

        if cfg.use_fisher_det:
            geom_gain = 1.0 + cfg.lambda_F * o_fisher + cfg.lambda_S * o_surf
        else:
            # Ablation A3: Replace 3D Fisher determinant volume with scalar trace only (same scale weight)
            geom_gain = 1.0 + (cfg.lambda_F / 3.0 + cfg.lambda_S) * o_surf

        final_score = s_corr_surv * vis_surv * geom_gain
        win_i = int(final_score.argmax().item())

        diag = {
            "n_corr": N,
            "n_uniq_dst": n_uniq_dst,
            "n_pool": B,
            "n_surv": Bs,
            "view_valid": view_valid,
            "self_occ_rate": round(self_occ_rate, 4),
            "winner_bij_score": float(s_corr_surv[win_i].item()),
            "winner_fisher": float(o_fisher[win_i].item()),
            "winner_surf": float(o_surf[win_i].item()),
            "winner_frac_occ": float(frac_occ[win_i].item()),
        }
        return T_surv[win_i], diag

    def __call__(self, kpts_src: torch.Tensor, kpts_dst: torch.Tensor, seed: int | None = None) -> np.ndarray:
        T, _ = self.run_with_diagnostics(kpts_src, kpts_dst, seed=seed)
        return T.detach().cpu().numpy().astype(np.float64)
