"""Dense descriptor evidence for candidate poses. Definition: results/descriptor_ablation/plan.md (frozen before any run).

For every probe point of one fragment all surface points of the other are ranked by FPFH distance. Under a candidate pose the
probe is paired with its nearest surface point (same gate as the overlap term ov10) and scored by how early that point ranks.
"""
import torch

from dense import inverse, move

SHRINK = 20.0


def attach(S, pts, feat, chunk=2048):
    """Descriptor of every surface point: the one of the nearest voxel point."""
    j = torch.cat([torch.cdist(x, pts).argmin(1) for x in S.split(chunk)])
    return feat[j]


class Ranks:
    """Descriptor distance D and rank of all surface points of B for every probe of A."""

    def __init__(self, fP, fS, n_full, k_hit=100):
        self.D = torch.cdist(fP, fS)
        M = self.D.shape[1]
        o = torch.argsort(self.D, dim=1, stable=True)
        r = torch.empty_like(o).scatter_(1, o, torch.arange(M, device=o.device).expand_as(o))
        u = (r.float() + 0.5) / M
        self.tab = {"desc": -torch.log(u), "drank": (u * n_full < k_hit).float(), "dsim": -self.D}


def contact(T, P, nP, B):
    """Index of the paired surface point and the gate, identical to the condition of ov10 in dense.evidence."""
    j, d = B.nearest(move(T, P))
    same = (nP @ T[:, :3, :3].transpose(1, 2) * B.N[j]).sum(2) > 0.8
    return j, (d < 0.1) & same


def one_way(T, P, nP, B, ranks, chunk=64):
    """Per candidate: number of paired probes and the pool-centred shrunk mean of every table."""
    J, G = zip(*[contact(t, P, nP, B) for t in T.split(chunk)])
    j, g = torch.cat(J), torch.cat(G).float()
    n, row, out, raw = g.sum(1), torch.arange(len(P), device=j.device)[None].expand_as(j), {}, {}
    for k, t in ranks.tab.items():
        s = (t[row, j] * g).sum(1)
        c = s.sum() / n.sum().clamp_min(1)
        out[k], raw[k] = (s - c * n) / (n + SHRINK), s
    return n, out, raw


def soft_tcd(T, P, fP, pts, feat, k=100, chunk=16):
    """Simplified FS-TCD: probes with at least one of their k most similar voxel points within 10 cm after the motion."""
    near = pts[torch.topk(torch.cdist(fP, feat), min(k, len(pts)), largest=False).indices]
    return torch.cat([((move(t, P)[:, :, None] - near[None]).norm(dim=3) < 0.1).any(2).float().sum(1) for t in T.split(chunk)])


def evidence(T, A, B, a, b, m=1024, controls=True):
    """T maps A to B. a, b: (voxel points, FPFH) of both fragments. Returns a dict of per-candidate tensors."""
    fA, fB, Ti = attach(A.S, *a), attach(B.S, *b), inverse(T)
    n1, f1, r1 = one_way(T, A.S[:m], A.N[:m], B, Ranks(fA[:m], fB, len(b[0])))
    n2, f2, r2 = one_way(Ti, B.S[:m], B.N[:m], A, Ranks(fB[:m], fA, len(a[0])))
    out = {k: f1[k] + f2[k] for k in f1} | {"n1": n1, "n2": n2, "raw1": r1["desc"], "raw2": r2["desc"]}
    if controls:
        out["ltcd"] = torch.log(soft_tcd(T, A.S[:m], fA[:m], *b) + 1) + torch.log(soft_tcd(Ti, B.S[:m], fB[:m], *a) + 1)
    return out
