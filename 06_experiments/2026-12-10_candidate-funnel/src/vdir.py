"""Viewpoint deviation score of SCVC (Xing et al., IEEE TIP 2024), batched over poses. Follows Pose_Verfication in the public C++ code (github.com/xingxuejun1989/SCVC)."""
import math

import torch


def voxel_mean(X, size):
    k = ((X - X.min(0).values) / size).floor().long()
    d = k.max(0).values + 1
    _, inv = torch.unique((k[:, 0] * d[1] + k[:, 1]) * d[2] + k[:, 2], return_inverse=True)
    n = torch.zeros(int(inv.max()) + 1, device=X.device).index_add_(0, inv, torch.ones(len(X), device=X.device))
    return torch.zeros(len(n), 3, device=X.device).index_add_(0, inv, X) / n[:, None]


def downsample(X, target=4000, slack=500):
    """Voxel grid with about `target` occupied cells; returns the points and the cell size."""
    lo, hi = 0.0001, 0.5
    diam = float((X.max(0).values - X.min(0).values).norm())
    s = 0.01
    if len(X) <= target - slack:  # the search would shrink the cell to nothing
        return voxel_mean(X, s * diam), s * diam
    for _ in range(100):
        P = voxel_mean(X, s * diam)
        if abs(len(P) - target) < slack:
            break
        lo, hi = (s, hi) if len(P) > target else (lo, s)
        s = (lo + hi) / 2
    return P, s * diam


def deviation(P, nP, Q, nQ, front, thr, cos_view, cos_normal):
    """Per point of P (poses, n, 3), seen from the origin: deviation from the surface Q along the two closest rays, and whether it agrees with Q.

    front=+1: points of P in front of Q count; front=-1: points of Q in front of P count.
    """
    rp, rq = P.norm(dim=2), Q.norm(dim=2)
    a, j = torch.topk((P / rp[..., None]) @ (Q / rq[..., None]).transpose(1, 2), 2, dim=2)
    r, d = torch.gather(rq[:, None].expand(-1, P.shape[1], -1), 2, j), None
    d = (r - rp[..., None]).abs()
    n = torch.stack([(torch.gather(nQ, 1, j[..., k, None].expand(-1, -1, 3)) * nP).sum(2) for k in (0, 1)], 2)
    seen, agree = a > cos_view, (n > cos_normal) & (d < thr)
    ahead = (r + thr >= rp[..., None]) if front > 0 else (rp[..., None] + thr >= r)
    first = seen[..., 0] & ~agree[..., 0] & ahead[..., 0]  # only then is the second ray examined
    hit = (seen[..., 0] & agree[..., 0]) | (first & seen[..., 1] & agree[..., 1])
    second = first & seen[..., 1] & ~agree[..., 1] & ahead[..., 1]
    return torch.where(hit, 0.0, torch.maximum(d[..., 0] * first, d[..., 1] * second)), hit


@torch.no_grad()
def vdir_terms(T, src, tgt, s, ns, d, nd, normals_fn, mult=2.5, view_deg=2.0, normal_deg=130.0, chunk=6):
    """(summed deviation, matched inliers, viewpoint overlap) for poses T: src -> tgt; s, d are matched points with normals ns, nd."""
    P, size = downsample(src)
    Q = voxel_mean(tgt, size)  # the target uses the cell size found on the source
    nP, nQ, thr = normals_fn(P), normals_fn(Q), mult * size
    cv, cn = math.cos(math.radians(view_deg)), math.cos(math.radians(normal_deg))
    out = []
    for t in T.split(chunk):
        R, o = t[:, :3, :3], t[:, None, :3, 3]
        m = ((s @ R.transpose(1, 2) + o - d).norm(dim=2) < thr) & (((ns @ R.transpose(1, 2)) * nd).sum(2) > cn)
        X, nX, B, nB = P @ R.transpose(1, 2) + o, nP @ R.transpose(1, 2), Q[None].expand(len(t), -1, -1), nQ[None].expand(len(t), -1, -1)
        d1, h1 = deviation(X, nX, B, nB, 1, thr, cv, cn)            # seen from the target sensor
        d2, h2 = deviation(X - o, nX, B - o, nB, -1, thr, cv, cn)   # seen from the source sensor
        out.append(torch.stack([d1.sum(1) + d2.sum(1), m.sum(1).float(), (h1.sum(1) + h2.sum(1)) / (len(P) + len(Q))], 1))
    return torch.cat(out)
