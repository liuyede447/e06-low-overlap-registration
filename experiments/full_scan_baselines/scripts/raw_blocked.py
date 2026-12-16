"""Why the reference pose fails the SVC check on raw KITTI clouds: share of blocked points, and where they lie. 120 evenly spaced pairs on 10-30 m. Description only."""
import os
import sys
from multiprocessing import get_context
os.environ["SVC_RAW"] = "kitti"
sys.argv = [sys.argv[0], "kitti"]
import svc_raw as Q
import svc_run as S
import numpy as np
import torch
from svc_fast import View

T_DOT, TAU = 0.99997, 0.1


def blocked_points(P, V, T):
    """Indices of V's points that a non-overlapping point of T(P) hides, the hiding points (same steps as svc_fast.one_way, one pose)."""
    Pt = P @ T[:3, :3].T + T[:3, 3]
    i, j = V.near.pairs(Pt)
    over = torch.zeros(len(Pt), dtype=torch.bool, device=P.device)
    over[i[(Pt[i] - V.near.X[j]).norm(dim=1) <= V.tau]] = True
    non = (~over).nonzero().flatten()
    rn = Pt[non].norm(dim=1)
    un = Pt[non] / rn[:, None].clamp_min(1e-9)
    i, j = V.rays.pairs(un)
    q = V.rays.order[j]
    dot = (un[i] * V.u[q]).sum(1)
    k = dot > V.t_dot
    i, q, dot = i[k], q[k], dot[k]
    best = torch.zeros(len(V.X), device=P.device).scatter_reduce_(0, q, dot, "amax", include_self=False)
    h = (dot == best[q]) & (V.r[q] - rn[i] > V.tau)
    q, first = np.unique(q[h].cpu().numpy(), return_index=True)
    return q, Pt[non[i[h]]].cpu().numpy()[first]


ids = S.G.ids()
rows = []
for k in [ids[int(i)] for i in np.linspace(0, len(ids) - 1, 120)]:
    v = S.G.get(k)
    X, Y = (torch.tensor(x, dtype=torch.float32, device="cuda") for x in Q.raw(k))
    G = np.asarray(v["G"], float)
    t = lambda q: torch.tensor(q, dtype=torch.float32, device="cuda")
    try:
        with torch.no_grad():
            out = []
            for P, C, T in ((X, Y, G), (Y, X, np.linalg.inv(G))):
                q, B = blocked_points(P, View(C, T_DOT, TAU), t(T))
                A = C[torch.tensor(q, device="cuda")].cpu().numpy() if len(q) else np.zeros((0, 3))
                ground = lambda Z: -6 * Z[:, 1] < -1.4  # lidar height; the road lies at about -1.73 m
                out.append((len(q) / len(C), (ground(A) & ground(B)).mean() if len(q) else np.nan, 6 * np.median(np.linalg.norm(A, axis=1)) if len(q) else np.nan))
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        continue
    r = Q.read(Q.DST / f"{k}.npz")
    w = max(out)
    assert (w[0] < 0.02) == bool(r["truth_passes"]) or abs(w[0] - 0.02) < 1e-4, (k, out, r["truth_passes"])
    rows.append((str(r["cluster"]), k[:3], *w))
    torch.cuda.empty_cache()
F = np.array([x[2] for x in rows])
q = lambda m: np.round(100 * np.percentile(F[m], [10, 25, 50, 75, 90]), 2) if m.any() else None
c = np.array([x[0] for x in rows])
print("pairs", len(rows), "worse direction, blocked % at the reference pose, percentiles 10 25 50 75 90")
for n, m in (("all", F >= 0), ("pass", F < 0.02), ("fail", F >= 0.02), ("group 107", c == "107"), ("group 0", c == "0")):
    print(f"{n:10s} {m.sum():4d}", q(m), "both points on the road", np.round(100 * np.nanmedian([x[3] for x, y in zip(rows, m) if y]), 1), "median range of hidden points, m", np.round(np.nanmedian([x[4] for x, y in zip(rows, m) if y]), 1))
print("limits", {L: round(100 * float((F < L).mean()), 1) for L in (0.02, 0.03, 0.05, 0.1)})
