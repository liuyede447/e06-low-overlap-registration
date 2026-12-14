"""SVC rejection rule (arXiv:2409.05065, Algorithm 2) with spatial hashing. Same decision as compare_svc_cloud.svc_pass, fewer distance evaluations."""
import torch

_OFF = torch.cartesian_prod(*[torch.arange(-1, 2)] * 3)


class Grid:
    """Points hashed into cubic cells of side h, for exact fixed-radius queries with radius <= h."""

    def __init__(self, X, h):
        self.h, self.lo = h, X.min(0).values - 2 * h
        c = ((X - self.lo) / h).floor().long()
        self.dim = c.max(0).values + 3
        key = (c[:, 0] * self.dim[1] + c[:, 1]) * self.dim[2] + c[:, 2]
        self.key, self.order = key.sort()
        self.X = X[self.order]
        self.off = _OFF.to(X.device)

    def pairs(self, A):
        """Index pairs (i in A, j in sorted X) from the 27 neighbouring cells."""
        c = ((A - self.lo) / self.h).floor().long()[:, None] + self.off  # n, 27, 3
        ok = ((c >= 0) & (c < self.dim)).all(2)
        key = torch.where(ok, (c[..., 0] * self.dim[1] + c[..., 1]) * self.dim[2] + c[..., 2], -1).flatten()
        a = torch.searchsorted(self.key, key)
        n = torch.searchsorted(self.key, key, right=True) - a
        i = torch.repeat_interleave(torch.arange(len(key), device=A.device), n)
        j = torch.arange(len(i), device=A.device) - torch.repeat_interleave(n.cumsum(0) - n, n) + a[i]
        return i // 27, j


class View:
    """One fragment seen from its own origin, prepared once per pair."""

    def __init__(self, X, t_dot=0.99997, tau=0.1):
        self.X, self.t_dot, self.tau = X, t_dot, tau
        self.r = X.norm(dim=1)
        self.u = X / self.r[:, None].clamp_min(1e-9)
        self.near = Grid(X, tau * 1.001)
        self.rays = Grid(self.u, (2 - 2 * t_dot) ** 0.5 * 1.02)


def one_way(P, V, T, eta2=0.02):
    """For every pose in T (B, 4, 4): does the non-overlapping part of T(P) leave at least 98% of V visible from V's origin?"""
    B, n, m = len(T), len(P), len(V.X)
    Pt = (P @ T[:, :3, :3].transpose(1, 2) + T[:, None, :3, 3]).reshape(-1, 3)
    i, j = V.near.pairs(Pt)
    over = torch.zeros(B * n, dtype=torch.bool, device=P.device)
    over[i[(Pt[i] - V.near.X[j]).norm(dim=1) <= V.tau]] = True
    non = (~over).nonzero().flatten()
    rn = Pt[non].norm(dim=1)
    un = Pt[non] / rn[:, None].clamp_min(1e-9)
    i, j = V.rays.pairs(un)
    q = V.rays.order[j]
    dot = (un[i] * V.u[q]).sum(1)
    k = dot > V.t_dot
    i, q, dot = i[k], q[k], dot[k]
    slot = non[i] // n * m + q  # (pose, point of V)
    best = torch.zeros(B * m, device=P.device).scatter_reduce_(0, slot, dot, "amax", include_self=False)
    blocked = torch.zeros(B * m, dtype=torch.bool, device=P.device)
    blocked[slot[(dot == best[slot]) & (V.r[q] - rn[i] > V.tau)]] = True
    return blocked.view(B, m).sum(1) < eta2 * m


def both_ways(X, Y, VX, VY, T, chunk=None):
    """Bidirectional check for a batch of poses; the second direction is evaluated only for poses that pass the first."""
    chunk = chunk or max(1, 60000 // max(len(X), len(Y)))  # memory only; the decisions do not depend on it
    ok = torch.cat([one_way(X, VY, t) for t in T.split(chunk)])
    idx = ok.nonzero().flatten()
    if len(idx):
        R = T[idx, :3, :3].transpose(1, 2)
        inv = torch.eye(4, device=T.device, dtype=T.dtype).repeat(len(idx), 1, 1)
        inv[:, :3, :3], inv[:, :3, 3] = R, -(R @ T[idx, :3, 3:]).squeeze(2)
        ok[idx] = torch.cat([one_way(Y, VX, t) for t in inv.split(chunk)])
    return ok
