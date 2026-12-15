"""Batched dense evidence for many candidate poses: nearest-surface lookup, range-image visibility, point-to-plane refinement."""
import math

import torch


class Surface:
    """A fragment prepared once: nearest-point volume, normals and the range image seen from its own origin."""

    def __init__(self, X, normals_fn, n_max=8192, vox=0.05, reach=0.2, cell_deg=1.0, gen=None):
        dev = X.device
        self.S = S = X[torch.randperm(len(X), generator=gen)[:n_max].to(dev)]  # always shuffled: callers use a prefix as a sample
        self.N = normals_fn(S)
        self.vox, self.lo = vox, S.min(0).values - reach - vox
        self.dim = ((S.max(0).values + reach + vox - self.lo) / vox).ceil().long() + 1
        k = math.ceil(reach / vox)
        ax = torch.arange(-k, k + 1, device=dev)
        off = torch.cartesian_prod(ax, ax, ax)
        off = off[off.float().norm(dim=1) * vox <= reach]
        size = int(self.dim.prod())
        best = torch.full((size,), 9.0, device=dev)
        self.idx = torch.full((size,), -1, dtype=torch.long, device=dev)
        base = ((S - self.lo) / vox).floor().long()
        for sub in torch.arange(len(S), device=dev).split(2048):
            c = base[sub][:, None] + off
            d = ((c + 0.5) * vox + self.lo - S[sub][:, None]).norm(dim=2).flatten()
            key = self._key(c).flatten()
            j = sub[:, None].expand(-1, len(off)).flatten()
            best.scatter_reduce_(0, key, d, "amin")
            m = d == best[key]
            self.idx[key[m]] = j[m]
        # range image from the full fragment
        self.cell = math.radians(cell_deg)
        self.W, self.H = int(round(360 / cell_deg)), int(round(180 / cell_deg))
        key, r = self._ray(X)
        near = torch.full((self.W * self.H,), math.inf, device=dev).scatter_reduce_(0, key, r, "amin")
        far = torch.zeros(self.W * self.H, device=dev).scatter_reduce_(0, key, r, "amax")
        self.seen = far > 0
        im = near.view(1, 1, self.H, self.W)
        self.near = -torch.nn.functional.max_pool2d(-im, 3, 1, 1).flatten()
        self.far = torch.nn.functional.max_pool2d(far.view(1, 1, self.H, self.W), 3, 1, 1).flatten()

    def _key(self, c):
        return (c[..., 0] * self.dim[1] + c[..., 1]) * self.dim[2] + c[..., 2]

    def _ray(self, X):
        r = X.norm(dim=-1).clamp_min(1e-6)
        u = ((torch.atan2(X[..., 0], X[..., 2]) + math.pi) / self.cell).floor().long().clamp(0, self.W - 1)
        v = ((torch.asin((X[..., 1] / r).clamp(-1, 1)) + math.pi / 2) / self.cell).floor().long().clamp(0, self.H - 1)
        return v * self.W + u, r

    def nearest(self, X):
        """Index of the (voxel-approximate) nearest surface point and the distance to it; distance is inf out of reach."""
        c = ((X - self.lo) / self.vox).floor().long()
        ok = ((c >= 0) & (c < self.dim)).all(-1)
        j = torch.where(ok, self.idx[torch.where(ok, self._key(c), 0)], -1)
        d = torch.where(j >= 0, (X - self.S[j.clamp_min(0)]).norm(dim=-1), math.inf)
        return j.clamp_min(0), d

    def visibility(self, X, tol=0.1):
        key, r = self._ray(X)
        seen = self.seen[key]
        free = seen & (r < self.near[key] - tol)
        back = seen & (r > self.far[key] + tol)
        return free, seen & ~free & ~back, back


def move(T, X):
    return X @ T[:, :3, :3].transpose(1, 2) + T[:, None, :3, 3]


def inverse(T):
    R = T[:, :3, :3].transpose(1, 2)
    out = torch.eye(4, device=T.device, dtype=T.dtype).repeat(len(T), 1, 1)
    out[:, :3, :3], out[:, :3, 3] = R, -(R @ T[:, :3, 3:]).squeeze(2)
    return out


def refine(T, P, nP, B, steps=8, gate=(0.2, 0.08)):
    """Batched point-to-plane refinement of T against surface B with a shrinking distance gate."""
    T = T.clone()
    eye = torch.eye(6, device=T.device)
    for k in range(steps):
        g = gate[0] + (gate[1] - gate[0]) * k / max(steps - 1, 1)
        X = move(T, P)
        j, d = B.nearest(X)
        n = B.N[j]
        w = (d < g).float() * ((nP @ T[:, :3, :3].transpose(1, 2) * n).sum(2) > 0.5).float()
        w = w * (1 - (d.clamp_max(g) / g) ** 2)
        J = torch.cat([torch.cross(X, n, dim=2), n], 2)
        e = ((B.S[j] - X) * n).sum(2)
        A = torch.einsum("bn,bni,bnj->bij", w, J, J) + (1e-2 * w.sum(1) + 1e-3)[:, None, None] * eye
        x = torch.linalg.solve_ex(A, torch.einsum("bn,bni,bn->bi", w, J, e)[..., None])[0].squeeze(2)
        a = x[:, :3].norm(dim=1, keepdim=True).clamp_min(1e-9)
        ang = a.clamp(max=0.1)
        u = x[:, :3] / a
        K = torch.zeros(len(T), 3, 3, device=T.device)
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -u[:, 2], u[:, 1], -u[:, 0]
        K = K - K.transpose(1, 2)
        R = torch.eye(3, device=T.device) + torch.sin(ang)[..., None] * K + (1 - torch.cos(ang))[..., None] * (K @ K)
        T[:, :3, :3] = R @ T[:, :3, :3]
        T[:, :3, 3] = (R @ T[:, :3, 3:]).squeeze(2) + x[:, 3:].clamp(-0.1, 0.1)
    return T


FEATURES = ("ov5", "ov10", "free", "agree", "back")


def evidence(T, P, nP, B):
    """Fractions of the sampled points of one fragment, seen by the other fragment B under pose T: (poses, 5)."""
    X = move(T, P)
    j, d = B.nearest(X)
    same = (nP @ T[:, :3, :3].transpose(1, 2) * B.N[j]).sum(2) > 0.8
    free, agree, back = B.visibility(X)
    return torch.stack([((d < 0.05) & same).float().mean(1), ((d < 0.1) & same).float().mean(1), free.float().mean(1), agree.float().mean(1), back.float().mean(1)], 1)
