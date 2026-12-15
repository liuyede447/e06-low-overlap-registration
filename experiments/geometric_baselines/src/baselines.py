"""Baseline and mainstream training-free 3D registration estimators.

Includes:
- TurboRegOfficialOrTorch: Binds directly to official compiled C++ `turboreg_gpu.TurboRegGPU` when available,
  falling back to exact PyTorch LibTorch replica when run outside WSL.
- TurboRegTorch: Pure PyTorch implementation matching upstream `turboreg.cpp`.
- RANSACEstimator: Batched GPU 3-point RANSAC + Cauchy IRLS refinement.
- SC2PCREstimator: Chen et al. (CVPR 2022) Second-Order Spatial Compatibility + Spectral Seed Expansion.
- SC2PCRPlusPlusEstimator: Chen et al. (TPAMI 2023) SC2-PCR + FS-TCD surface-feature selection.
- FlashRegSparse3CEstimator: Yu et al. (arXiv:2608.21804, 2026) style row-capacity-bounded sparse 2nd-order 3-clique solver.
"""

from __future__ import annotations
import numpy as np
import torch

from .geometry import (
    fast_batched_irls,
    fast_residual_norm,
    precompute_corr_gemm_features,
    rigid_transform_3d,
)

try:
    import turboreg_gpu as _CPP_TURBOREG
    HAS_CPP_TURBOREG = True
except ImportError:
    _CPP_TURBOREG = None
    HAS_CPP_TURBOREG = False


class TurboRegTorch:
    """Pure PyTorch replica of upstream TurboReg (ICCV 2025)."""

    def __init__(
        self,
        max_N: int = 7000,
        tau_length_consis: float = 0.012,
        num_pivot: int = 2000,
        radiu_nms: float = 0.15,
        tau_inlier: float = 0.10,
        metric_str: str = "MSE",
    ):
        self.max_N = max_N
        self.tau_length_consis = tau_length_consis
        self.num_pivot = num_pivot
        self.radiu_nms = radiu_nms
        self.tau_inlier = tau_inlier
        self.metric_str = metric_str

    def run_tensor(self, kpts_src: torch.Tensor, kpts_dst: torch.Tensor) -> torch.Tensor:
        N = min(int(kpts_src.shape[0]), self.max_N)
        src, dst = kpts_src[:N], kpts_dst[:N]
        if N < 3:
            return torch.eye(4, device=src.device, dtype=src.dtype)

        d_src = torch.cdist(src, src)
        d_dst = torch.cdist(dst, dst)
        C2 = torch.relu(1.0 - (torch.abs(d_src - d_dst) / self.tau_length_consis) ** 2)
        C2.masked_fill_((d_src + d_dst) <= self.radiu_nms, 0.0)
        SC2 = (C2 @ C2) * C2
        SC2_up = torch.triu(SC2, 1)

        k_piv = min(self.num_pivot, N * (N - 1) // 2)
        _, idx_topk = torch.topk(SC2_up.flatten(), k_piv)
        piv0, piv1 = idx_topk // N, idx_topk % N

        s0 = SC2_up.index_select(0, piv0)
        s1 = SC2_up.index_select(0, piv1)
        sc2_c3 = (SC2_up[piv0, piv1].unsqueeze(1) + s0 + s1) * ((s0 > 0) & (s1 > 0)).to(src.dtype)
        _, tk = torch.topk(sc2_c3, min(2, N), dim=1)
        cliques = torch.cat([torch.stack([piv0, piv1, tk[:, j]], dim=1) for j in range(tk.shape[1])], dim=0)

        T_cand = rigid_transform_3d(
            src[cliques.reshape(-1)].view(-1, 3, 3),
            dst[cliques.reshape(-1)].view(-1, 3, 3),
        )
        Phi_T, _ = precompute_corr_gemm_features(src, dst)
        res = fast_residual_norm(T_cand, Phi_T)

        if self.metric_str == "IN":
            scores = (res < self.tau_inlier).sum(dim=-1)
        elif self.metric_str == "MAE":
            scores = ((self.tau_inlier - res).clamp_min(0.0) / self.tau_inlier).sum(dim=-1)
        elif self.metric_str == "MSE":
            scores = (((self.tau_inlier - res).clamp_min(0.0) / self.tau_inlier) ** 2).sum(dim=-1)
        else:
            raise ValueError(f"Unknown metric_str: {self.metric_str}")

        T = T_cand[scores.argmax()].clone()
        prev_in = 0
        for _ in range(20):
            d = torch.linalg.norm(src @ T[:3, :3].T + T[:3, 3].unsqueeze(0) - dst, dim=1)
            m = d < self.tau_inlier
            in_num = int(m.sum().item())
            if abs(in_num - prev_in) < 1 or in_num < 3:
                break
            prev_in = in_num
            w = 1.0 / (1.0 + (d[m] / self.tau_inlier) ** 2)
            T = rigid_transform_3d(src[m].unsqueeze(0), dst[m].unsqueeze(0), w.unsqueeze(0)).squeeze(0)
        return T

    def __call__(self, kpts_src: torch.Tensor, kpts_dst: torch.Tensor, seed: int | None = None) -> np.ndarray:
        return self.run_tensor(kpts_src, kpts_dst).detach().cpu().numpy().astype(np.float64)


class TurboRegOfficialOrTorch:
    """Uses official C++ `turboreg_gpu.TurboRegGPU` when available, else `TurboRegTorch`."""

    def __init__(
        self,
        max_N: int = 7000,
        tau_length_consis: float = 0.012,
        num_pivot: int = 2000,
        radiu_nms: float = 0.15,
        tau_inlier: float = 0.10,
        metric_str: str = "MSE",
        prefer_cpp: bool = True,
    ):
        self.params = {
            "max_N": max_N,
            "tau_length_consis": tau_length_consis,
            "num_pivot": num_pivot,
            "radiu_nms": radiu_nms,
            "tau_inlier": tau_inlier,
            "metric_str": metric_str,
        }
        self.using_cpp = bool(prefer_cpp and HAS_CPP_TURBOREG)
        if self.using_cpp:
            self._impl = _CPP_TURBOREG.TurboRegGPU(
                max_N, tau_length_consis, num_pivot, radiu_nms, tau_inlier, metric_str
            )
        else:
            self._impl = TurboRegTorch(
                max_N, tau_length_consis, num_pivot, radiu_nms, tau_inlier, metric_str
            )

    def __call__(self, kpts_src: torch.Tensor, kpts_dst: torch.Tensor, seed: int | None = None) -> np.ndarray:
        if self.using_cpp:
            return self._impl.run_reg(kpts_src, kpts_dst).detach().cpu().numpy().astype(np.float64)
        return self._impl(kpts_src, kpts_dst, seed=seed)


class RANSACEstimator:
    """Vectorized GPU 3-point RANSAC with MSAC/MSE scoring and IRLS post-refinement."""

    def __init__(self, max_N: int = 7000, num_samples: int = 10000, tau_inlier: float = 0.10, batch_chunk: int = 5000):
        self.max_N = max_N
        self.num_samples = num_samples
        self.tau_inlier = tau_inlier
        self.batch_chunk = batch_chunk

    def __call__(self, kpts_src: torch.Tensor, kpts_dst: torch.Tensor, seed: int | None = 0) -> np.ndarray:
        N = min(int(kpts_src.shape[0]), self.max_N)
        src, dst = kpts_src[:N], kpts_dst[:N]
        dev = src.device
        if N < 3:
            return np.eye(4, dtype=np.float64)

        g = torch.Generator(device=dev)
        g.manual_seed(42 if seed is None else int(seed) + 100)
        Phi_T, pq_outer = precompute_corr_gemm_features(src, dst)

        best_score = -1.0
        best_T = torch.eye(4, device=dev, dtype=src.dtype)
        rem = self.num_samples
        while rem > 0:
            b = min(rem, self.batch_chunk)
            rem -= b
            idx = torch.randint(0, N, (b, 3), generator=g, device=dev)
            Tc = rigid_transform_3d(src[idx.reshape(-1)].view(b, 3, 3), dst[idx.reshape(-1)].view(b, 3, 3))
            res = fast_residual_norm(Tc, Phi_T)
            sc = (((self.tau_inlier - res).clamp_min(0.0) / self.tau_inlier) ** 2).sum(dim=-1)
            mx_val, mx_i = sc.max(dim=0)
            if float(mx_val.item()) > best_score:
                best_score = float(mx_val.item())
                best_T = Tc[mx_i]

        T_ref = fast_batched_irls(best_T.unsqueeze(0), src, dst, Phi_T, pq_outer, self.tau_inlier, steps=15).squeeze(0)
        return T_ref.detach().cpu().numpy().astype(np.float64)


class SC2PCREstimator:
    """SC2-PCR (Chen et al., CVPR 2022): 2nd-order compatibility + spectral seed neighborhood consensus."""

    def __init__(
        self,
        max_N: int = 7000,
        tau_length_consis: float = 0.012,
        radiu_nms: float = 0.15,
        tau_inlier: float = 0.10,
        num_seeds: int = 80,
        knn: int = 20,
        metric_str: str = "MSE",
    ):
        self.max_N = max_N
        self.tau_length_consis = tau_length_consis
        self.radiu_nms = radiu_nms
        self.tau_inlier = tau_inlier
        self.num_seeds = num_seeds
        self.knn = knn
        self.metric_str = metric_str

    def generate_seed_poses(self, src: torch.Tensor, dst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N = src.shape[0]
        dev = src.device
        Phi_T, pq_outer = precompute_corr_gemm_features(src, dst)
        d_src = torch.cdist(src, src)
        d_dst = torch.cdist(dst, dst)
        C2_raw = torch.relu(1.0 - (torch.abs(d_src - d_dst) / self.tau_length_consis) ** 2)
        C2 = C2_raw.clone()
        C2.masked_fill_((d_src + d_dst) <= self.radiu_nms, 0.0)
        SC2 = (C2 @ C2) * C2

        node_sc2 = SC2.sum(dim=1)
        _, s_ord = torch.topk(node_sc2, k=min(600, N))
        d_s_np = (d_src[s_ord][:, s_ord] < 0.10).cpu().numpy()
        kept_s: list[int] = []
        sup_s = np.zeros(len(s_ord), dtype=bool)
        for i in range(len(s_ord)):
            if not sup_s[i]:
                kept_s.append(i)
                if len(kept_s) >= self.num_seeds:
                    break
                sup_s |= d_s_np[i]
        seeds = s_ord[torch.tensor(kept_s, device=dev, dtype=torch.long)]
        Ms = seeds.shape[0]
        k_nn = min(self.knn, N)
        sc2_rows = SC2.index_select(0, seeds)
        sc2_rows[torch.arange(Ms, device=dev), seeds] = sc2_rows.max(dim=1).values + 1.0
        _, knn_idx = torch.topk(sc2_rows, k=k_nn, dim=1)
        ir = knn_idx.unsqueeze(2).expand(-1, -1, k_nn)
        ic = knn_idx.unsqueeze(1).expand(-1, k_nn, -1)
        sub_C = C2_raw[ir, ic]
        sub_S = (sub_C @ sub_C) * sub_C
        v = torch.ones((Ms, k_nn, 1), device=dev, dtype=src.dtype)
        for _ in range(5):
            v = torch.bmm(sub_S, v)
            v = v / (torch.linalg.norm(v, dim=1, keepdim=True) + 1e-6)
        T_seeds = rigid_transform_3d(
            src[knn_idx.reshape(-1)].view(Ms, k_nn, 3),
            dst[knn_idx.reshape(-1)].view(Ms, k_nn, 3),
            v.squeeze(-1).clamp_min(0.0),
        )
        T_ref = fast_batched_irls(T_seeds, src, dst, Phi_T, pq_outer, self.tau_inlier, steps=12)
        return T_ref, Phi_T, node_sc2

    def __call__(self, kpts_src: torch.Tensor, kpts_dst: torch.Tensor, seed: int | None = None) -> np.ndarray:
        N = min(int(kpts_src.shape[0]), self.max_N)
        src, dst = kpts_src[:N], kpts_dst[:N]
        if N < 3:
            return np.eye(4, dtype=np.float64)
        T_ref, Phi_T, _ = self.generate_seed_poses(src, dst)
        res = fast_residual_norm(T_ref, Phi_T)
        if self.metric_str == "IN":
            sc = (res < self.tau_inlier).sum(dim=-1)
        else:
            sc = (((self.tau_inlier - res).clamp_min(0.0) / self.tau_inlier) ** 2).sum(dim=-1)
        return T_ref[sc.argmax()].detach().cpu().numpy().astype(np.float64)


class SC2PCRPlusPlusEstimator(SC2PCREstimator):
    """SC2-PCR++ (Chen et al., TPAMI 2023): SC2-PCR generation + FS-TCD feature-spatial Chamfer selection."""

    def __call__(self, kpts_src: torch.Tensor, kpts_dst: torch.Tensor, seed: int | None = None) -> np.ndarray:
        N = min(int(kpts_src.shape[0]), self.max_N)
        src, dst = kpts_src[:N], kpts_dst[:N]
        if N < 3:
            return np.eye(4, dtype=np.float64)
        T_ref, Phi_T, _ = self.generate_seed_poses(src, dst)
        res = fast_residual_norm(T_ref, Phi_T)

        # Anchor feature inliers per hypothesis + dynamic spatial nearest-neighbor consistency (FS-TCD)
        u_src = torch.unique(src, dim=0)
        u_dst = torch.unique(dst, dim=0)
        if u_src.shape[0] > 1024:
            h = torch.sin(u_src[:, 0] * 12.9898 + u_src[:, 1] * 78.233 + u_src[:, 2] * 37.719)
            u_src = u_src[torch.argsort(h)[:1024]]
        if u_dst.shape[0] > 1024:
            h = torch.sin(u_dst[:, 0] * 12.9898 + u_dst[:, 1] * 78.233 + u_dst[:, 2] * 37.719)
            u_dst = u_dst[torch.argsort(h)[:1024]]

        B = T_ref.shape[0]
        tau_cd = 0.75 * self.tau_inlier
        cd_scores = []
        for s0 in range(0, B, 24):
            Tc = T_ref[s0 : min(B, s0 + 24)]
            Pw = torch.einsum("bnm,km->bkn", Tc[:, :3, :3], u_src) + Tc[:, :3, 3].unsqueeze(1)
            dPQ = torch.cdist(Pw, u_dst.unsqueeze(0).expand(Tc.shape[0], -1, -1))
            min_d = dPQ.min(dim=2).values
            cd_scores.append(((tau_cd - min_d).clamp_min(0.0) / tau_cd).sum(dim=1))
        s_cd = torch.cat(cd_scores, dim=0)
        s_feat = (((self.tau_inlier - res).clamp_min(0.0) / self.tau_inlier) ** 2).sum(dim=1)
        gate = (s_feat >= 0.30 * s_feat.max()).to(src.dtype)
        total = gate * (s_feat + 0.10 * s_cd) + (1.0 - gate) * (-1e6)
        return T_ref[total.argmax()].detach().cpu().numpy().astype(np.float64)


class FlashRegSparse3CEstimator:
    """FlashReg-style (Yu et al., arXiv:2608.21804, 2026) row-capacity-bounded sparse 2nd-order 3-clique solver."""

    def __init__(
        self,
        max_N: int = 7000,
        tau_length_consis: float = 0.012,
        num_pivot: int = 2000,
        radiu_nms: float = 0.15,
        tau_inlier: float = 0.10,
        row_cap: int = 64,
        metric_str: str = "MSE",
    ):
        self.max_N = max_N
        self.tau_length_consis = tau_length_consis
        self.num_pivot = num_pivot
        self.radiu_nms = radiu_nms
        self.tau_inlier = tau_inlier
        self.row_cap = row_cap
        self.metric_str = metric_str

    def __call__(self, kpts_src: torch.Tensor, kpts_dst: torch.Tensor, seed: int | None = None) -> np.ndarray:
        N = min(int(kpts_src.shape[0]), self.max_N)
        src, dst = kpts_src[:N], kpts_dst[:N]
        if N < 3:
            return np.eye(4, dtype=np.float64)

        d_src = torch.cdist(src, src)
        d_dst = torch.cdist(dst, dst)
        C1 = ((torch.abs(d_src - d_dst) < self.tau_length_consis) & ((d_src + d_dst) > self.radiu_nms)).to(src.dtype)
        # Capacity-bounded per-row sparse top-L retention before 2nd-order triangle counting
        cap = min(self.row_cap, N)
        vals, idx = torch.topk(C1, k=cap, dim=1)
        C1_sparse = torch.zeros_like(C1)
        C1_sparse.scatter_(1, idx, vals)
        C1_sparse = torch.maximum(C1_sparse, C1_sparse.T)
        SC2_sp = (C1_sparse @ C1_sparse) * C1_sparse
        SC2_up = torch.triu(SC2_sp, 1)

        k_piv = min(self.num_pivot, N * (N - 1) // 2)
        _, idx_topk = torch.topk(SC2_up.flatten(), k_piv)
        piv0, piv1 = idx_topk // N, idx_topk % N
        s0 = SC2_up.index_select(0, piv0)
        s1 = SC2_up.index_select(0, piv1)
        sc2_c3 = (SC2_up[piv0, piv1].unsqueeze(1) + s0 + s1) * ((s0 > 0) & (s1 > 0)).to(src.dtype)
        _, tk = torch.topk(sc2_c3, min(2, N), dim=1)
        cliques = torch.cat([torch.stack([piv0, piv1, tk[:, j]], dim=1) for j in range(tk.shape[1])], dim=0)

        T_cand = rigid_transform_3d(
            src[cliques.reshape(-1)].view(-1, 3, 3),
            dst[cliques.reshape(-1)].view(-1, 3, 3),
        )
        Phi_T, pq_outer = precompute_corr_gemm_features(src, dst)
        res = fast_residual_norm(T_cand, Phi_T)
        if self.metric_str == "IN":
            sc = (res < self.tau_inlier).sum(dim=-1)
        else:
            sc = (((self.tau_inlier - res).clamp_min(0.0) / self.tau_inlier) ** 2).sum(dim=-1)
        T_win = fast_batched_irls(T_cand[sc.argmax()].unsqueeze(0), src, dst, Phi_T, pq_outer, self.tau_inlier, steps=15).squeeze(0)
        return T_win.detach().cpu().numpy().astype(np.float64)
