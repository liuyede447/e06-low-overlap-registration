"""Signals that tell whether the pose returned by the frozen method is correct. Rules: results/signal/plan.md.

Usage (WSL, from the experiment folder): python scripts/signals.py synthetic | collect --split dev|V1 [--limit N]
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent / "candidate_selection"
sys.path[:0] = [str(BASE / "scripts"), str(BASE / "src")]
import transfer as t
from dense import Surface, refine
from method import Residuals, features, normals, register
from pool_selection import NAMES, feats

OUT, C, DEV = HERE / "results/signal", t.FROZEN, t.DEV
HALVES, PUSHES, CAP = 4, 16, 10.0
MINE, THEIRS = ["scripts/signals.py", "scripts/signals_report.py", "results/signal/plan.md"], ["src/dense.py", "src/method.py", "scripts/transfer.py", "scripts/pool_selection.py", "scripts/make_split.py", "results/freeze.json"]


def digest():
    return "\n".join(f"{hashlib.sha256((b / f).read_bytes()).hexdigest()}  {f}" for b, F in ((HERE, MINE), (BASE, THEIRS)) for f in F) + "\n"


def apart(T, R):
    """Rotation (degrees) and translation (metres) between the poses T (b, 4, 4) and one pose R."""
    T, R = T.double(), R.double()
    cos = 0.5 * (torch.einsum("bij,ij->b", T[:, :3, :3], R[:3, :3]) - 1)
    return torch.rad2deg(torch.arccos(cos.clamp(-1, 1))), (T[:, :3, 3] - R[:3, 3]).norm(dim=1)


def margin(T, score, best):
    """Lead of the chosen pose over the best candidate that is a different answer, and how many of those exist."""
    a, m = apart(T, T[best])
    far = (a > 15) | (m > 0.3)
    return (min(float(score[best] - score[far].max()), CAP) if far.any() else CAP), int(far.sum())


def pushed(T, centre, g, n=PUSHES, deg=8.0, metres=0.15):
    """T after a turn about `centre` (a point of the source cloud) and a shift, both in random directions."""
    u, v = (torch.nn.functional.normalize(torch.randn(n, 3, generator=g, dtype=torch.float64), dim=1) for _ in range(2))
    K = torch.zeros(n, 3, 3, dtype=torch.float64)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -u[:, 2], u[:, 1], u[:, 2], -u[:, 0], -u[:, 1], u[:, 0]
    R, c, T = torch.linalg.matrix_exp(K * math.radians(deg)), centre.double().cpu(), T.double().cpu()
    N = torch.eye(4, dtype=torch.float64).repeat(n, 1, 1)
    N[:, :3, :3] = T[:3, :3] @ R
    N[:, :3, 3] = (T[:3, :3] @ (c - R @ c)[..., None]).squeeze(2) + T[:3, 3] + metres * v
    return N.float().to(DEV)


def comes_back(T, A, B, centre, g):
    S = refine(pushed(T, centre, g), A.S[:C.n_probe], A.N[:C.n_probe], B, steps=C.dense_steps)
    a, m = apart(S, T)
    return float(((a <= 2) & (m <= 0.05)).double().mean())


def spread(T, s, d):
    """Number of 0.2 m cells that hold target points of matches explained by T."""
    q = d[Residuals(s, d)(T[None])[0] < C.tau]
    return len(torch.unique(torch.floor(q / 0.2).long(), dim=0)) if len(q) else 0


def clock(f):
    torch.cuda.synchronize()
    a = time.perf_counter()
    x = f()
    torch.cuda.synchronize()
    return x, 1e3 * (time.perf_counter() - a)


@torch.no_grad()
def collect(split, limit):
    if split == "V1":
        gate = json.loads((OUT / "gate1.json").read_text(encoding="utf-8"))
        assert gate["passed"], "the development gate was not passed"
    out = OUT / (split.lower() if not limit else "smoke")
    out.mkdir(parents=True, exist_ok=True)
    rec = OUT / "code.sha256"
    if not limit:
        assert not rec.exists() or rec.read_text() == digest(), "code or plan changed since the first run"
        rec.write_text(digest())
    t0, changed = time.time(), 0
    for n, (k, q, X, Y, meta, i) in enumerate(t.pairs(split, limit), 1):
        if (out / f"{k}.npz").exists():
            continue
        s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
        G = torch.tensor(np.asarray(q["trans_gt"]), dtype=torch.float64, device=DEV)
        (T, f), ms0 = clock(lambda: register(s, d, X, Y, C, seed=i, full=True))
        F = features(f["bij"], f["e"])
        score, b = sum(w * F[v] for v, w in C.weights.items()), f["best"]
        with np.load(BASE / f"results/{'development' if split == 'dev' else 'v1'}/pairs/{k}.npz") as z:
            w = np.array([C.weights[v] for v in NAMES])  # on the development split main_best was chosen by support alone
            flip = bool(z["main_ok1"][(feats(z["main_bij"], z["main_e"], NAMES) @ w).argmax()] != t.good(T[None], G)[0])
        changed += flip
        (lead, rivals), ms4 = clock(lambda: margin(f["T1"], score, b))
        g = torch.Generator().manual_seed(i)
        A, B = (Surface(x, normals, n_max=C.n_surface, gen=g) for x in (X, Y))

        def halves():
            h, hit = torch.Generator().manual_seed(50_000 + i), []
            for _ in range(HALVES // 2):
                o = torch.randperm(len(s), generator=h).to(DEV)
                for j in (o[:len(s) // 2], o[len(s) // 2:]):
                    a, m = apart(register(s[j], d[j], X, Y, C, seed=i)[None], T)
                    hit.append(bool(a[0] <= 15 and m[0] <= 0.3))
            return hit

        hit, ms5 = clock(halves)
        back, ms6 = clock(lambda: comes_back(T, A, B, X.mean(0), torch.Generator().manual_seed(90_000 + i)))
        cells, ms7 = clock(lambda: spread(T, s, d))
        assert apart(T[None], T)[1][0] < 1e-6 and margin(T[None], score[b][None], 0)[0] == CAP
        np.savez_compressed(out / f"{k}.npz", scene=str(meta["scene"]), dataset=str(meta["dataset"]), overlap=float(q["overlap"]) if "overlap" in q else np.nan, ok=bool(t.good(T[None], G)[0]), flip=flip, score=float(score[b]),
                            lbij=float(F["lbij"][b]), lov10=float(F["lov10"][b]), free=float(F["free"][b]), lead=lead, rivals=rivals, agree=np.mean(hit), back=back, cells=cells, ms=np.array([ms0, ms4, ms5, ms6, ms7]))
        torch.cuda.empty_cache()
        if limit:
            print(k, "lead", round(lead, 2), "rivals", rivals, "agree", np.mean(hit), "back", back, "cells", cells, "ms", [round(v) for v in (ms0, ms4, ms5, ms6, ms7)], "flip", flip, flush=True)
        elif n % 100 == 0:
            print(n, round(time.time() - t0), "flags changed", changed, flush=True)
    print("DONE", n, round(time.time() - t0), "flags changed", changed, flush=True)


@torch.no_grad()
def synthetic():
    """Three walls fix a pose, one wall does not."""
    g = torch.Generator().manual_seed(0)
    uv = torch.rand(3, 6000, 2, generator=g) * 2 - 1
    one = torch.ones(6000)
    walls = [torch.stack([uv[0, :, 0], uv[0, :, 1], 2.5 * one], 1), torch.stack([1 * one, uv[1, :, 0], 1.5 + uv[1, :, 1]], 1), torch.stack([uv[2, :, 0], 1 * one, 1.5 + uv[2, :, 1]], 1)]
    for name, P in (("corner", torch.cat(walls)), ("plane", walls[0])):
        X, Y = ((P[torch.randperm(len(P), generator=g)[:len(P) // 2]] + 0.003 * torch.randn(len(P) // 2, 3, generator=g)).to(DEV) for _ in range(2))
        A, B = (Surface(x, normals, n_max=C.n_surface, gen=torch.Generator().manual_seed(1)) for x in (X, Y))
        print(name, "return rate", comes_back(torch.eye(4, device=DEV), A, B, X.mean(0), torch.Generator().manual_seed(2)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["collect", "synthetic"])
    ap.add_argument("--split", choices=["dev", "V1"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    synthetic() if a.what == "synthetic" else collect(a.split, a.limit)
