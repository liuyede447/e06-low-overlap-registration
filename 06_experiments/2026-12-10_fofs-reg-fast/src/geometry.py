"""Core geometric & linear-algebraic GPU tensor primitives for FOFS-Reg.

Every mathematical identity matches `06_final_method.md` 1-to-1:
- Exact SO(3) Kabsch-Umeyama SVD projection (det(R) = +1 guaranteed)
- Theorem 1: 17-dim SGEMM residual norm & outer-product covariance linearization
- SE(3) Pose-Space Geodesic + Euclidean Non-Maximum Suppression
- Fast GPU local weighted-PCA surface normal estimation & closed-form 3x3 Sarrus determinant
- Intrinsic Self-Occlusion Viewpoint Validity Certifier
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import math
import numpy as np
import torch

# Batched 3x3 LAPACK calls are far too small for intra-op threading: the hand-over between OpenMP threads costs more
# than the arithmetic. FOFS-Reg therefore runs its CPU sections single-threaded and splits only large batches over a
# few worker threads. Each matrix is factorised independently, so the results do not depend on the split.
_SVD_WORKERS = 8
_SVD_MIN_CHUNK = 256
_POOL = ThreadPoolExecutor(_SVD_WORKERS, initializer=torch.set_num_threads, initargs=(1,))


@contextmanager
def single_threaded_cpu():
    """Run the enclosed CPU operations on one intra-op thread and restore the caller's setting afterwards."""
    n = torch.get_num_threads()
    if n == 1:
        yield
        return
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)


def _map_batched(fn, M: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Apply a batched CPU factorisation in chunks on the worker threads."""
    n = min(_SVD_WORKERS, M.shape[0] // _SVD_MIN_CHUNK)
    if n <= 1:
        return tuple(fn(M))
    parts = list(_POOL.map(fn, M.chunk(n)))
    return tuple(torch.cat(x) for x in zip(*parts))


def svd_rot_3x3(H: torch.Tensor) -> torch.Tensor:
    """Project batched 3x3 cross-covariance matrices H (B, 3, 3) onto SO(3)."""
    dev = H.device
    H_cpu = H.detach().cpu()
    U, _, Vh = _map_batched(torch.linalg.svd, H_cpu)
    V = Vh.transpose(1, 2)
    Ut = U.transpose(1, 2)
    det = torch.linalg.det(torch.bmm(V, Ut))
    sign_det = torch.where(det >= 0.0, torch.ones_like(det), -torch.ones_like(det))
    eye = torch.eye(3, dtype=H_cpu.dtype).unsqueeze(0).repeat(H_cpu.shape[0], 1, 1)
    eye[:, 2, 2] = sign_det
    R = torch.bmm(torch.bmm(V, eye), Ut)
    return R.to(dev)


def rigid_transform_3d(A: torch.Tensor, B: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """Batched weighted Kabsch-Umeyama solver.

    Args:
        A: (M, K, 3) source points
        B: (M, K, 3) target points
        weights: Optional (M, K) non-negative weights
    Returns:
        T: (M, 4, 4) rigid transformation matrices in SE(3)
    """
    bs = A.shape[0]
    W = torch.ones((bs, A.shape[1]), device=A.device, dtype=A.dtype) if weights is None else weights.clamp_min(0.0)
    w_sum = W.sum(dim=1, keepdim=True).unsqueeze(-1) + 1e-6
    cA = (A * W.unsqueeze(-1)).sum(dim=1, keepdim=True) / w_sum
    cB = (B * W.unsqueeze(-1)).sum(dim=1, keepdim=True) / w_sum
    H = torch.bmm((A - cA).transpose(1, 2), (B - cB) * W.unsqueeze(-1))
    R = svd_rot_3x3(H)
    t = cB.transpose(1, 2) - torch.bmm(R, cA.transpose(1, 2))
    T = torch.eye(4, device=A.device, dtype=A.dtype).unsqueeze(0).repeat(bs, 1, 1)
    T[:, :3, :3] = R
    T[:, :3, 3] = t.squeeze(-1)
    return T


def precompute_corr_gemm_features(src: torch.Tensor, dst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute Theorem 1 17-dim data embedding Phi^T (17, N) and outer products Z_pq (N, 9)."""
    N = src.shape[0]
    qp_outer = (dst.unsqueeze(2) * src.unsqueeze(1)).reshape(N, 9)
    pq_outer = (src.unsqueeze(2) * dst.unsqueeze(1)).reshape(N, 9)
    norm2 = src.pow(2).sum(1, keepdim=True) + dst.pow(2).sum(1, keepdim=True)
    ones = torch.ones((N, 1), device=src.device, dtype=src.dtype)
    Phi_T = torch.cat([norm2, ones, 2.0 * src, -2.0 * dst, -2.0 * qp_outer], dim=1).T.contiguous()
    return Phi_T, pq_outer


def fast_residual_norm(T_batch: torch.Tensor, Phi_T: torch.Tensor) -> torch.Tensor:
    """Compute exact Euclidean residuals ||R_b p_n + t_b - q_n||_2 of shape (B, N) via a single SGEMM."""
    B = T_batch.shape[0]
    R = T_batch[:, :3, :3]
    t = T_batch[:, :3, 3]
    t_norm2 = t.pow(2).sum(1, keepdim=True)
    Rt_t = torch.bmm(R.transpose(1, 2), t.unsqueeze(-1)).squeeze(-1)
    ones = torch.ones((B, 1), device=T_batch.device, dtype=T_batch.dtype)
    psi = torch.cat([ones, t_norm2, Rt_t, t, R.reshape(B, 9)], dim=1)
    d2 = (psi @ Phi_T).clamp_min(0.0)
    return torch.sqrt(d2)


def fast_batched_irls(
    T_init: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    Phi_T: torch.Tensor,
    pq_outer: torch.Tensor,
    tau_in: float = 0.10,
    steps: int = 15,
) -> torch.Tensor:
    """Batched Cauchy-weighted IRLS refinement using Theorem 1 SGEMM covariance accumulation."""
    T = T_init.clone()
    for _ in range(steps):
        dd = fast_residual_norm(T, Phi_T)
        mm = (dd < tau_in).to(src.dtype)
        valid = mm.sum(dim=1) >= 3
        if not bool(valid.any().item()):
            break
        W = mm / (1.0 + (dd / tau_in) ** 2)
        ws = W.sum(dim=1, keepdim=True) + 1e-6
        cA = (W @ src) / ws
        cB = (W @ dst) / ws
        H_flat = (W @ pq_outer) - ws * (cA.unsqueeze(2) * cB.unsqueeze(1)).reshape(-1, 9)
        Rn = svd_rot_3x3(H_flat.view(-1, 3, 3))
        tn = cB.unsqueeze(-1) - torch.bmm(Rn, cA.unsqueeze(-1))
        Tn = T.clone()
        Tn[:, :3, :3] = Rn
        Tn[:, :3, 3] = tn.squeeze(-1)
        T = torch.where(valid.view(-1, 1, 1), Tn, T)
    return T


def pose_nms_se3(
    T_all: torch.Tensor,
    scores: torch.Tensor,
    max_keep: int = 48,
    rot_thresh_deg: float = 10.0,
    trans_thresh: float = 0.20,
    pre_topk: int = 512,
) -> torch.Tensor:
    """Greedy SE(3) Non-Maximum Suppression over candidate poses. Returns selected indices into T_all."""
    top_k = min(pre_topk, scores.shape[0])
    _, order = torch.topk(scores, k=top_k)
    if top_k <= 1:
        return order
    T_sub = T_all[order]
    R_flat = T_sub[:, :3, :3].reshape(top_k, 9)
    cos_thresh = math.cos(math.radians(rot_thresh_deg))
    cos_mat = 0.5 * (R_flat @ R_flat.T - 1.0)
    tdist_mat = torch.cdist(T_sub[:, :3, 3], T_sub[:, :3, 3])
    same_pose = ((cos_mat >= cos_thresh) & (tdist_mat <= trans_thresh)).cpu().numpy()

    kept: list[int] = []
    suppressed = np.zeros(top_k, dtype=bool)
    for i in range(top_k):
        if not suppressed[i]:
            kept.append(i)
            if len(kept) >= max_keep:
                break
            suppressed |= same_pose[i]
    return order[torch.tensor(kept, device=T_all.device, dtype=torch.long)]


def det3x3_psd(F: torch.Tensor) -> torch.Tensor:
    """Closed-form Sarrus determinant of batched 3x3 symmetric PSD matrices F (B, 3, 3), clamped >= 0."""
    f00, f01, f02 = F[:, 0, 0], F[:, 0, 1], F[:, 0, 2]
    f11, f12 = F[:, 1, 1], F[:, 1, 2]
    f22 = F[:, 2, 2]
    det = (
        f00 * (f11 * f22 - f12 * f12)
        - f01 * (f01 * f22 - f12 * f02)
        + f02 * (f01 * f12 - f11 * f02)
    )
    return det.clamp_min(0.0)


def estimate_surface_normals(
    pts: torch.Tensor,
    r_norm: float,
    sigma_norm: float,
    orient_to_origin: bool = True,
    k: int = 16,
) -> torch.Tensor:
    """Estimate local weighted-PCA unit surface normals on unique surface points (M, 3)."""
    M = pts.shape[0]
    dev = pts.device
    ke = min(k, M)
    kd, ki = torch.topk(torch.cdist(pts, pts), k=ke, dim=1, largest=False)
    nb = pts[ki]
    ww = ((kd < r_norm).to(pts.dtype) * torch.exp(-0.5 * (kd / max(sigma_norm, 1e-6)) ** 2)).clamp_min(1e-4)
    ww[:, 0] = 1.0
    ws_n = ww.sum(dim=1, keepdim=True).unsqueeze(-1)
    mn = (nb * ww.unsqueeze(-1)).sum(dim=1, keepdim=True) / ws_n
    df = (nb - mn) * torch.sqrt(ww).unsqueeze(-1)
    cov = torch.bmm(df.transpose(1, 2), df) / ws_n + 1e-7 * torch.eye(3, device=dev, dtype=pts.dtype).unsqueeze(0)
    _, ev = _map_batched(torch.linalg.eigh, cov.detach().cpu())
    nrm = ev[:, :, 0].to(dev)
    nrm = nrm / (torch.linalg.norm(nrm, dim=1, keepdim=True) + 1e-8)
    if orient_to_origin:
        sg = torch.where((nrm * (-pts)).sum(1, keepdim=True) >= 0.0, 1.0, -1.0)
        nrm = nrm * sg
    return nrm


def certify_viewpoint_origin(
    P_s: torch.Tensor,
    Q_s: torch.Tensor,
    r_clear: float,
    tau_occ: float,
    cos_cone: float = 0.9990,
    max_self_occ: float = 0.08,
) -> tuple[bool, float]:
    """Intrinsic self-occlusion certifier checking whether (0,0,0) is a valid physical sensor origin."""
    rho_P = torch.linalg.norm(P_s, dim=1).clamp_min(1e-6)
    rho_Q = torch.linalg.norm(Q_s, dim=1).clamp_min(1e-6)
    if not bool((rho_P.min() > r_clear) and (rho_Q.min() > r_clear)):
        return False, 1.0
    Nq = Q_s.shape[0]
    u_Q = Q_s / rho_Q.unsqueeze(1)
    self_cos_Q = u_Q @ u_Q.T
    self_cone_Q = self_cos_Q > cos_cone
    self_cone_Q.fill_diagonal_(False)
    bg_self_Q = torch.where(self_cone_Q, rho_Q.unsqueeze(0).expand(Nq, Nq), torch.zeros_like(self_cos_Q)).max(dim=1).values
    self_occ_rate = float(((bg_self_Q - rho_Q) > 2.0 * tau_occ).to(torch.float32).mean().item())
    return (self_occ_rate < max_self_occ), self_occ_rate
