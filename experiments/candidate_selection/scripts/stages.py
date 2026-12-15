"""Where correct poses are lost, what the matches could give at best, and what the score does with injected poses. Rules: results/stages/plan.md.

Usage (WSL): python scripts/stages.py ledger|inject [--limit N]   |   python scripts/stages.py report
"""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import transfer as t
from dense import Surface, evidence, inverse, refine
from method import Residuals, distinct, hypotheses, normals, pose, register, rotation, support
from transfer_check import decoys

HERE = Path(__file__).resolve().parents[1]
OUT, C, DEV = HERE / "results/stages", t.FROZEN, t.DEV
STAGES = ("raw", "nms384", "irls384", "nms72", "dense72", "wide552", "all_refined")


def errors(T, G):
    """Rotation error in degrees and translation error in metres."""
    T = T.double()
    cos = 0.5 * (torch.einsum("bij,ij->b", T[:, :3, :3], G[:3, :3]) - 1)
    return torch.rad2deg(torch.arccos(cos.clamp(-1, 1))), (T[:, :3, 3] - G[:3, 3]).norm(dim=1)


def fit_rigid(A, B):
    """Least-squares pose for batches of matched points (b, n, 3)."""
    ca, cb = A.mean(1), B.mean(1)
    R = rotation((A - ca[:, None]).transpose(1, 2) @ (B - cb[:, None]))
    return pose(R, cb - (R @ ca[..., None]).squeeze(2))


class Pair:
    """The frozen pipeline of one pair with every intermediate pool."""

    def __init__(self, q, X, Y, i):
        self.s, self.d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
        self.G = torch.tensor(np.asarray(q["trans_gt"]), dtype=torch.float64, device=DEV)
        self.res = Residuals(self.s, self.d)
        U, inv = torch.unique(self.d, dim=0, return_inverse=True)
        self.sup = lambda T: torch.cat([support(self.res(x), C.tau, inv, len(U)) for x in T.split(1000)])
        g = torch.Generator().manual_seed(i)
        self.A, self.B = (Surface(x, normals, n_max=C.n_surface, gen=g) for x in (X, Y))
        self.X, self.Y, self.i = X, Y, i

    def dense(self, T):
        return torch.cat([refine(x, self.A.S[:C.n_probe], self.A.N[:C.n_probe], self.B, steps=C.dense_steps) for x in T.float().split(128)])

    def evidence(self, T):
        m = C.n_eval
        return torch.cat([evidence(T, self.A.S[:m], self.A.N[:m], self.B), evidence(inverse(T), self.B.S[:m], self.B.N[:m], self.A)], 1)

    def pools(self):
        raw = hypotheses(self.s, self.d, C)
        coarse = torch.cat([(((C.tau - self.res(x)).clamp_min(0) / C.tau) ** 2).sum(1) for x in raw.split(2000)])
        k = raw[distinct(raw, coarse, C.n_distinct)]
        irls = self.res.irls(k, C.tau, C.irls_steps)
        b = self.sup(irls)
        j = distinct(irls, b, C.n_dense)
        return {"raw": raw, "nms384": k, "irls384": irls, "nms72": irls[j], "dense72": self.dense(irls[j])}, b[j]


def pairs(limit):
    n = 0
    for k, q, X, Y, meta, i in t.pairs("dev", None):
        if meta["dataset"] == "dev_lo" and (not limit or n < limit):
            n += 1
            yield k, q, X, Y, meta, i


@torch.no_grad()
def ledger(limit):
    out = OUT / ("ledger" if not limit else "smoke_ledger")
    out.mkdir(parents=True, exist_ok=True)
    fake, t0 = decoys("dev"), time.time()
    for n, (k, q, X, Y, meta, i) in enumerate(pairs(limit), 1):
        if (out / f"{k}.npz").exists():
            continue
        p = Pair(q, X, Y, i)
        pools, b = p.pools()
        with np.load(HERE / f"results/development/pairs/{k}.npz") as z:
            assert len(z["main_bij"]) == len(b) and float(np.abs(z["main_bij"] - b.cpu().numpy()).max()) < 0.5, f"{k}: the replay differs from the stored run"
            changed = int((z["main_ok1"] != t.good(pools["dense72"], p.G)).sum())
        wide = register(p.s, p.d, X, Y, replace(C, n_distinct=1104, n_dense=552), seed=i, full=True)[1]
        pools["wide552"] = wide["T1"]
        pools["all_refined"] = p.dense(torch.cat([p.res.irls(x, C.tau, C.irls_steps) for x in pools["raw"].split(1000)]))
        F = torch.tensor(np.asarray(fake[k]), dtype=torch.float64, device=DEV)
        r = {"hits": [int(t.good(pools[v], p.G).sum()) for v in STAGES], "fake": [int(t.good(pools[v], F).sum()) for v in STAGES], "size": [len(pools[v]) for v in STAGES], "changed": changed}
        best = []
        for v in STAGES:
            a, m = errors(pools[v], p.G)
            j = int(torch.maximum(a / 15, m / 0.3).argmin())
            best.append([float(a[j]), float(m[j])])
        a, m = errors(wide["T1"], p.G)
        a0, m0 = errors(wide["T0"], p.G)
        r |= {"w_ok": t.good(wide["T1"], p.G), "w_bij": wide["bij"].cpu().numpy(), "w_bij1": p.sup(wide["T1"]).cpu().numpy(), "w_e": wide["e"].cpu().numpy(), "w_err": torch.stack([a, m, a0, m0], 1).cpu().numpy()}
        # what the true matches could give
        e = (p.s.double() @ p.G[:3, :3].T + p.G[:3, 3] - p.d).norm(dim=1)
        S, D = p.s[e < 0.1], p.d[e < 0.1]
        steps, triple, tried = np.zeros(3, bool), np.zeros(2, bool), 0
        if len(S) >= 3:
            T0 = fit_rigid(S[None], D[None])
            T1 = p.res.irls(T0, C.tau, C.irls_steps)
            steps = np.array([t.good(x, p.G)[0] for x in (T0, T1, p.dense(T1))])
            j = torch.randint(len(S), (200_000, 3), generator=torch.Generator(DEV).manual_seed(i), device=DEV)
            a, c = S[j], D[j]
            la, lc = ((x - x.roll(1, 1)).norm(dim=2) for x in (a, c))
            h = [torch.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], dim=1).norm(dim=1) / l.max(1).values.clamp_min(1e-9) for x, l in ((a, la), (c, lc))]
            j = j[((torch.minimum(la, lc) >= 0.1) & (torch.minimum(la, lc) >= 0.9 * torch.maximum(la, lc))).all(1) & (h[0] >= 0.05) & (h[1] >= 0.05)][:2000]
            tried = len(j)
            if tried:
                T0 = fit_rigid(S[j], D[j])
                triple = np.array([t.good(T0, p.G).any(), t.good(p.dense(p.res.irls(T0, C.tau, C.irls_steps)), p.G).any()])
        np.savez_compressed(out / f"{k}.npz", scene=meta["scene"], best=np.array(best), inliers=len(S), inliers5=int((e < 0.05).sum()), inlier_steps=steps, triple=triple, triples=tried, **r)
        torch.cuda.empty_cache()
        if limit or n % 50 == 0:
            print(n, round(time.time() - t0), "flags changed", changed, "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
    print("DONE", n, round(time.time() - t0), flush=True)


def shift(T, deg, metres, g):
    """T with its rotation turned by `deg` about a random axis and its translation moved by `metres`."""
    u, v = (torch.nn.functional.normalize(torch.randn(3, generator=g, dtype=torch.float64), dim=0) for _ in range(2))
    K = torch.tensor([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]], dtype=torch.float64)
    N = T.double().clone()
    N[:3, :3] = torch.linalg.matrix_exp(K * np.radians(deg)).to(T.device) @ N[:3, :3]
    N[:3, 3] = T[:3, 3].double() + metres * v.to(T.device)
    return N


@torch.no_grad()
def inject(limit):
    out = OUT / ("inject" if not limit else "smoke_inject")
    out.mkdir(parents=True, exist_ok=True)
    E = []
    for f in sorted((OUT / ("ledger" if not limit else "smoke_ledger")).glob("*.npz")):
        with np.load(f) as z:
            if z["hits"][STAGES.index("dense72")] == 0 and z["hits"][STAGES.index("wide552")] > 0:
                ok = np.flatnonzero(z["w_ok"])
                E.append(z["w_err"][ok[np.maximum(z["w_err"][ok, 0] / 15, z["w_err"][ok, 1] / 0.3).argmin()], 2:])
    E = np.array(E) if E else np.array([[6.7, 0.15]])
    print("error sample:", len(E), "pairs, median", np.median(E, 0).round(3), flush=True)
    t0 = time.time()
    for n, (k, q, X, Y, meta, i) in enumerate(pairs(limit), 1):
        if (out / f"{k}.npz").exists():
            continue
        p = Pair(q, X, Y, i)
        pools, b = p.pools()
        T1, e = pools["dense72"], p.evidence(pools["dense72"])
        with np.load(HERE / f"results/development/pairs/{k}.npz") as z:
            wrong = T1[int(z["main_best"])]
        g, rng = torch.Generator().manual_seed(i), np.random.default_rng(i)
        pick = E[rng.integers(0, len(E), 5)]
        before = [p.G[None].float(), p.G[None].float()] + [shift(p.G, *x, g)[None].float() for x in pick] + [shift(wrong, *x, g)[None].float() for x in pick]
        T0 = torch.cat(before)
        T = torch.cat([T0[:1], p.dense(T0[1:])])
        a, m = errors(T, p.G)
        np.savez_compressed(out / f"{k}.npz", scene=meta["scene"], ok=t.good(T1, p.G), bij=b.cpu().numpy(), bij1=p.sup(T1).cpu().numpy(), e=e.cpu().numpy(), inj_ok=t.good(T, p.G), inj_bij=p.sup(T0).cpu().numpy(),
                            inj_bij1=p.sup(T).cpu().numpy(), inj_e=p.evidence(T).cpu().numpy(), inj_err=torch.stack([a, m], 1).cpu().numpy(), start_err=torch.stack(errors(T0, p.G), 1).cpu().numpy())
        torch.cuda.empty_cache()
        if limit or n % 100 == 0:
            print(n, round(time.time() - t0), flush=True)
    print("DONE", n, round(time.time() - t0), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ledger", "inject", "report"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.what == "report":
        from stages_report import main
        main()
    else:
        {"ledger": ledger, "inject": inject}[a.what](a.limit)
