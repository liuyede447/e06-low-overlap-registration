"""Geometric type of the remaining development failures of the frozen method. Rules: results/failures/plan.md.

Usage (WSL): python scripts/failures.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from collect import DATA, DEV, good, iter_dev_fpfh, load_pth
from dense import Surface, evidence, inverse, move, refine
from method import Config, normals, register

KINDS = ("plane_sliding", "evidence_tie", "clustered", "near_miss")


def planes(X, rng, tol=0.05, frac=0.15, most=3):
    """Up to three planes, each holding at least frac of all points: (unit normal, centroid)."""
    rest, out = X, []
    while len(out) < most and len(rest) >= frac * len(X):
        t = rest[torch.tensor(rng.integers(0, len(rest), (500, 3)), device=X.device)]
        n = torch.nn.functional.normalize(torch.linalg.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), dim=1)
        near = ((rest @ n.T - (n * t[:, 0]).sum(1)).abs() < tol)
        j = int(near.sum(0).argmax())
        P = rest[near[:, j]]
        if len(P) < frac * len(X):
            break
        c = P.mean(0)
        out.append((torch.linalg.eigh(((P - c).T @ (P - c)).double())[1][:, 0].to(X.dtype), c))
        rest = rest[~near[:, j]]
    return out


def kinds(T, G, ev, ev_G, s, d, P):
    """P: planes of the source fragment in its own frame."""
    cos = lambda a, b: float((a * b).sum().abs())
    slide = any(cos(T[:3, :3] @ n, G[:3, :3] @ n) >= np.cos(np.radians(10)) and cos(G[:3, :3] @ n, (T[:3, :3] - G[:3, :3]) @ c + T[:3, 3] - G[:3, 3]) <= 0.1 for n, c in P)
    tie = float(ev[1] + ev[6]) >= float(ev_G[1] + ev_G[6]) and float(ev[2] + ev[7]) <= float(ev_G[2] + ev_G[7])

    def radius(M):
        x = s[(s @ M[:3, :3].T + M[:3, 3] - d).norm(dim=1) <= 0.1]
        return float((x - x.mean(0)).pow(2).sum(1).mean().sqrt()) if len(x) else float("nan")

    rot = float(torch.rad2deg(torch.arccos((0.5 * ((T[:3, :3] * G[:3, :3]).sum() - 1)).clamp(-1, 1))))
    return [slide, tie, radius(T) < 0.5 * radius(G), rot <= 30 and float((T[:3, 3] - G[:3, 3]).norm()) <= 0.6]


def main():
    cfg = Config(**json.loads((HERE / "results/freeze.json").read_text(encoding="utf-8"))["config"])
    rng, rows, total = np.random.default_rng(2026), [], 0
    for i, q in enumerate(iter_dev_fpfh("all", 5000, None)):
        if q["dataset"] != "dev_lo":
            continue
        total += 1
        k = q["pair_id"].split("/")[1]
        with np.load(HERE / f"results/development/pairs/{k}.npz") as z:
            if z["main_ok1"].all():
                continue
        with np.load(DATA / f"processed/dev_fpfh/{k}.npz") as z:
            X, Y = (torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[v])), device=DEV) for v in ("src", "tgt"))
        s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
        G64 = torch.tensor(q["trans_gt"], dtype=torch.float64, device=DEV)
        T, f = register(s, d, X, Y, cfg, seed=i, full=True)
        ok = good(f["T1"], G64)
        if ok[f["best"]]:
            continue
        g = torch.Generator().manual_seed(i)
        A, B = (Surface(x, normals, n_max=cfg.n_surface, gen=g) for x in (X, Y))
        G = G64.float()
        Gr = refine(G[None], A.S[:cfg.n_probe], A.N[:cfg.n_probe], B, steps=cfg.dense_steps)
        eG = torch.cat([evidence(Gr, A.S, A.N, B), evidence(inverse(Gr), B.S, B.N, A)], 1)[0]
        P = planes(A.S, rng)
        j = int(rng.choice(np.flatnonzero(~ok)))
        rows.append({"id": k, "scene": q["scene"], "in_pool": bool(ok.any()), "n_planes": len(P), "inliers": int(((s @ G[:3, :3].T + G[:3, 3] - d).norm(dim=1) <= 0.1).sum()),
                     "failure": kinds(T, G, f["e"][f["best"]], eG, s, d, P), "random_wrong": kinds(f["T1"][j], G, f["e"][j], eG, s, d, P)})
    res = {"dev_lo": total, "failures": len(rows)}
    for name, R in (("all", rows), ("correct_in_pool", [r for r in rows if r["in_pool"]]), ("not_in_pool", [r for r in rows if not r["in_pool"]])):
        a, b = (np.array([r[k] for r in R], float) for k in ("failure", "random_wrong"))
        u = np.random.default_rng(2026).integers(0, len(R), (10000, len(R)))
        res[name] = {"n": len(R), "median_true_inliers": float(np.median([r["inliers"] for r in R])), "none_of_the_types": round(100 * float((a.sum(1) == 0).mean()), 1)}
        for t, kd in enumerate(KINDS):
            e = 100 * (a[:, t] - b[:, t])
            res[name][kd] = {"failure": round(100 * a[:, t].mean(), 1), "random_wrong": round(100 * b[:, t].mean(), 1), "difference_ci95": [round(float(v), 1) for v in np.quantile(e[u].mean(1), [0.025, 0.975])]}
    res["by_scene"] = {s: sum(r["scene"] == s for r in rows) for s in sorted({r["scene"] for r in rows})}
    (HERE / "results/failures/rows.json").write_text(json.dumps(rows, indent=0), encoding="utf-8")
    (HERE / "results/failures/result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
