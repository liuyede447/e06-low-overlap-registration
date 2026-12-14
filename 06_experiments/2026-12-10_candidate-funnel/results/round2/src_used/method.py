"""Pairwise registration by ranking several hundred distinct hypotheses with joint correspondence and dense evidence.

Input: matched keypoints (src, dst) and the two full fragments, each in its own sensor frame. Output: 4x4 pose src -> dst.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from dense import Surface, evidence, inverse, refine


@dataclass
class Config:
    tau_len: float = 0.012
    num_pivot: int = 2000
    r_min: float = 0.15
    tau: float = 0.1
    n_distinct: int = 384      # distinct coarse hypotheses kept
    n_dense: int = 72          # distinct hypotheses that receive dense evidence
    irls_steps: int = 8
    n_surface: int = 4096
    n_probe: int = 1024        # points used by the dense refinement
    n_eval: int = 4096         # points used by the evidence
    dense_steps: int = 5
    weights: dict = field(default_factory=lambda: {"lbij": 1.0})
    # ablation switches
    truncate_first: bool = False   # keep the 512 best scored hypotheses before merging duplicates
    refine_after: bool = False     # rank with evidence at the unrefined pose, refine only the winner


def top_vector(M, it=12):
    """Dominant eigenvector of symmetric positive semidefinite batches by repeated squaring."""
    for k in range(it):
        M = M @ M
        if k % 3 == 2 or k == it - 1:  # double precision leaves room for three squarings between normalisations
            M = M / M.diagonal(dim1=1, dim2=2).sum(1).clamp_min(1e-300)[:, None, None]
    j = M.diagonal(dim1=1, dim2=2).argmax(1)
    v = M.gather(2, j[:, None, None].expand(-1, M.shape[1], 1)).squeeze(2)
    return v / v.norm(dim=1, keepdim=True).clamp_min(1e-300)


def _linear_maps():
    """H (9) -> Horn's 4x4 matrix (16), and q q^T (16) -> rotation matrix (9)."""
    A, B = torch.zeros(9, 16, dtype=torch.float64), torch.zeros(16, 9, dtype=torch.float64)
    h = lambda i, j: 3 * (i - 1) + j - 1
    for (r, c), terms in {(0, 0): ((1, 1, 1), (2, 2, 1), (3, 3, 1)), (1, 1): ((1, 1, 1), (2, 2, -1), (3, 3, -1)), (2, 2): ((1, 1, -1), (2, 2, 1), (3, 3, -1)),
                          (3, 3): ((1, 1, -1), (2, 2, -1), (3, 3, 1)), (0, 1): ((2, 3, 1), (3, 2, -1)), (0, 2): ((3, 1, 1), (1, 3, -1)), (0, 3): ((1, 2, 1), (2, 1, -1)),
                          (1, 2): ((1, 2, 1), (2, 1, 1)), (1, 3): ((3, 1, 1), (1, 3, 1)), (2, 3): ((2, 3, 1), (3, 2, 1))}.items():
        for i, j, v in terms:
            A[h(i, j), 4 * r + c] = A[h(i, j), 4 * c + r] = v
    for k, terms in enumerate((((0, 0, 1), (1, 1, 1), (2, 2, -1), (3, 3, -1)), ((1, 2, 2), (0, 3, -2)), ((1, 3, 2), (0, 2, 2)),
                               ((1, 2, 2), (0, 3, 2)), ((0, 0, 1), (1, 1, -1), (2, 2, 1), (3, 3, -1)), ((2, 3, 2), (0, 1, -2)),
                               ((1, 3, 2), (0, 2, -2)), ((2, 3, 2), (0, 1, 2)), ((0, 0, 1), (1, 1, -1), (2, 2, -1), (3, 3, 1)))):
        for a, b, v in terms:
            B[4 * a + b, k] += v
    return A, B


_MAPS = {}


def rotation(H):
    """Rotation R maximising trace(R H) for H = sum w p q^T, from the dominant eigenvector of Horn's 4x4 matrix."""
    if H.device not in _MAPS:
        _MAPS[H.device] = tuple(x.to(H.device) for x in _linear_maps()) + (2.0 * torch.eye(4, dtype=torch.float64, device=H.device),)
    A, B, shift = _MAPS[H.device]
    h = H.reshape(-1, 9).double()
    h = h / h.norm(dim=1, keepdim=True).clamp_min(1e-30)
    q = top_vector((h @ A).view(-1, 4, 4) + shift, 16)
    return ((q[:, :, None] * q[:, None]).reshape(-1, 16) @ B).view(-1, 3, 3).float()


def pose(R, t):
    T = torch.eye(4, device=R.device).repeat(len(R), 1, 1)
    T[:, :3, :3], T[:, :3, 3] = R, t
    return T


def normals(S, k=16, sigma=0.05, reach=0.15):
    """Distance-weighted PCA normals oriented towards the sensor."""
    d, j = torch.topk(torch.cdist(S, S), min(k, len(S)), largest=False)
    w = torch.exp(-0.5 * (d / sigma) ** 2) * (d < reach)
    X = S[j]
    X = X - (X * w[..., None]).sum(1, keepdim=True) / w.sum(1)[:, None, None]
    C = torch.einsum("nk,nki,nkj->nij", w, X, X).double()
    C = C / C.diagonal(dim1=1, dim2=2).sum(1).clamp_min(1e-30)[:, None, None]
    n = top_vector(torch.eye(3, dtype=C.dtype, device=C.device) - C).float()
    return torch.where((n * S).sum(1, keepdim=True) > 0, -n, n)


def distinct(T, score, keep, rot_deg=10.0, trans=0.2):
    """Greedy SE(3) non-maximum suppression in descending score order."""
    o = torch.argsort(score, descending=True)
    F, t = T[o, :3, :3].reshape(-1, 9), T[o, :3, 3]
    same = (0.5 * (F @ F.T - 1) >= math.cos(math.radians(rot_deg))) & (torch.cdist(t, t) <= trans)
    n = len(o)
    bits = torch.nn.functional.pad(same, (0, -n % 8)).view(n, -1, 8).to(torch.uint8)
    bits = (bits << torch.arange(7, -1, -1, device=T.device, dtype=torch.uint8)).sum(2, dtype=torch.uint8).cpu().numpy()  # packed rows: 1/8 of the transfer
    dead, out = np.zeros(bits.shape[1], dtype=np.uint8), []
    for i in range(n):
        if not dead[i >> 3] >> (7 - (i & 7)) & 1:
            out.append(i)
            if len(out) >= keep:
                break
            dead |= bits[i]
    return o[torch.tensor(out, device=T.device)]


class Residuals:
    """Residuals of many poses on all correspondences through one matrix product."""

    def __init__(self, s, d):
        self.s, self.d = s, d
        self.pq = (s[:, :, None] * d[:, None]).reshape(-1, 9)
        qp = (d[:, :, None] * s[:, None]).reshape(-1, 9)
        self.Phi = torch.cat([s.pow(2).sum(1, True) + d.pow(2).sum(1, True), torch.ones_like(s[:, :1]), 2 * s, -2 * d, -2 * qp], 1).T.contiguous()

    def __call__(self, T):
        R, t = T[:, :3, :3], T[:, :3, 3]
        return torch.cat([torch.ones_like(t[:, :1]), t.pow(2).sum(1, True), (R.transpose(1, 2) @ t[..., None]).squeeze(2), t, R.reshape(-1, 9)], 1).matmul(self.Phi).clamp_min(0).sqrt()

    def irls(self, T, tau, steps):
        for _ in range(steps):
            r = self(T)
            W = (r < tau) / (1 + (r / tau) ** 2)
            ws = W.sum(1, keepdim=True) + 1e-6
            a, b = W @ self.s / ws, W @ self.d / ws
            H = (W @ self.pq - ws * (a[:, :, None] * b[:, None]).reshape(-1, 9)).view(-1, 3, 3)
            R = rotation(H)
            N = pose(R, b - (R @ a[..., None]).squeeze(2))
            T = torch.where(((r < tau).sum(1) >= 3)[:, None, None], N, T)
        return T


def hypotheses(s, d, c):
    """4000 three-point poses from the second-order compatibility graph (generation step of TurboReg)."""
    ds, dd = torch.cdist(s, s), torch.cdist(d, d)
    C = torch.relu(1 - ((ds - dd).abs() / c.tau_len) ** 2)
    C.masked_fill_(ds + dd <= c.r_min, 0)
    half = C.half()  # the compatibility values lie in [0, 1]; half precision halves the cost of the product
    S = torch.triu((half @ half).float() * C, 1)
    N = len(s)
    v, i = torch.topk(S.flatten(), min(c.num_pivot, N * (N - 1) // 2))
    a, b = i // N, i % N
    sa, sb = S[a], S[b]
    g, k = torch.topk((v[:, None] + sa + sb) * ((sa > 0) & (sb > 0)), min(2, N), 1)
    tri = torch.stack([a[:, None].expand_as(k), b[:, None].expand_as(k), k], 2)[g > 0]
    if len(tri) == 0:
        return torch.eye(4, device=s.device)[None]
    A, B = s[tri], d[tri]
    ca, cb = A.mean(1), B.mean(1)
    R = rotation((A - ca[:, None]).transpose(1, 2) @ (B - cb[:, None]))
    return pose(R, cb - (R @ ca[..., None]).squeeze(2))


def support(r, tau, inv, m):
    """Truncated quadratic support where every target point counts only its best match."""
    w = ((tau - r).clamp_min(0) / tau) ** 2
    return torch.zeros(len(r), m, device=r.device).scatter_reduce_(1, inv.expand(len(r), -1), w, "amax", include_self=False).sum(1)


def features(bij, e):
    """Named evidence terms; e holds (ov5, ov10, free, agree, back) for both directions."""
    return {"lbij": torch.log(bij.clamp_min(0.3)), "lov10": torch.log(e[:, 1] + 0.02) + torch.log(e[:, 6] + 0.02), "lov5": torch.log(e[:, 0] + 0.02) + torch.log(e[:, 5] + 0.02),
            "ov10": e[:, 1] + e[:, 6], "ov5": e[:, 0] + e[:, 5], "free": e[:, 2] + e[:, 7], "agree": e[:, 3] + e[:, 8], "back": e[:, 4] + e[:, 9]}


@torch.no_grad()
def register(s, d, X, Y, c=Config(), seed=0, full=False):
    T = hypotheses(s, d, c)
    res = Residuals(s, d)
    r = torch.cat([res(t) for t in T.split(2000)])
    coarse = (((c.tau - r).clamp_min(0) / c.tau) ** 2).sum(1)
    if c.truncate_first:
        k = torch.topk(coarse, min(512, len(T))).indices
        T, coarse = T[k], coarse[k]
    T = res.irls(T[distinct(T, coarse, c.n_distinct)], c.tau, c.irls_steps)
    U, inv = torch.unique(d, dim=0, return_inverse=True)
    bij = support(res(T), c.tau, inv, len(U))
    k = distinct(T, bij, c.n_dense)
    T, bij = T[k], bij[k]
    g = torch.Generator().manual_seed(seed)
    A, B = (Surface(x, normals, n_max=c.n_surface, gen=g) for x in (X, Y))
    P, nP = A.S[:c.n_probe], A.N[:c.n_probe]
    T1 = T if c.refine_after else refine(T, P, nP, B, steps=c.dense_steps)
    m = c.n_eval
    e = torch.cat([evidence(T1, A.S[:m], A.N[:m], B), evidence(inverse(T1), B.S[:m], B.N[:m], A)], 1)
    f = features(bij, e)
    score = sum(w * f[n] for n, w in c.weights.items())
    best = int(score.argmax())
    out = T1[best]
    if c.refine_after:
        out = refine(T[best:best + 1], P, nP, B, steps=c.dense_steps)[0]
    return (out, {"T0": T, "T1": T1, "bij": bij, "e": e, "best": best}) if full else out
