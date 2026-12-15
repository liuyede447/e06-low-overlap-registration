"""The frozen indoor method on outdoor LiDAR (KITTI loop closures). Rules: results/kitti/plan.md.

Usage (WSL): python scripts/kitti_test.py split | collect --part debug|tune|check [--limit N]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from kitti import SCALE, SETS, Kitti
from signals import BASE, C, DEV, HALVES, apart, comes_back, margin, spread
from baselines_official import official
from dense import Surface, evidence, inverse, refine
from hypergct import network, oriented
from method import features, normals, register

OUT = HERE / "results/kitti"
NATIVE = ("sc2pcr", "turbo_MAE", "turbo_MAE_wide", "hypergct")
MINE = ["scripts/kitti.py", "scripts/kitti_test.py", "scripts/kitti_report.py", "scripts/hypergct.py", "scripts/signals.py", "results/kitti/plan.md", "results/kitti/split.json"]
THEIRS = ["src/dense.py", "src/method.py", "scripts/transfer.py", "scripts/baselines_official.py", "results/freeze.json"]


def digest():
    return "\n".join(f"{hashlib.sha256((b / f).read_bytes()).hexdigest()}  {f}" for b, F in ((HERE, MINE), (BASE, THEIRS)) for f in F) + "\n"


def split():
    """Groups of pairs linked by shared scans; about 30% of the groups go to the tuning part."""
    K, parent = Kitti(), {}
    crc = {i.filename: i.CRC for i in K.z.infolist()}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    P = [(part, k) for part in SETS for k in K.keys(part)]
    scans = {(part, k): [crc["/".join(k) + f"/raw_{v}.pcd"] for v in ("src", "tgt")] for part, k in P}
    for a, b in scans.values():
        parent[find(a)] = find(b)
    group = {p: find(v[0]) for p, v in scans.items()}
    loops = sorted({group[p] for p in P if p[0] != "10m"})
    g = np.random.default_rng(2026).permutation(len(loops))
    tune = {loops[i] for i in g[:round(0.3 * len(loops))]}
    S = {"tune": [], "check": [], "debug": []}
    for p in P:
        name = ("debug" if group[p] not in loops else None) if p[0] == "10m" else "tune" if group[p] in tune else "check"
        if name:
            S[name].append([p[0], p[1][0], p[1][1], loops.index(group[p]) if name != "debug" else -1])
    (OUT / "split.json").write_text(json.dumps(S), encoding="utf-8")
    for n, v in S.items():
        print(n, len(v), "groups", len({x[3] for x in v}), {k: sum(x[0] == k for x in v) for k in SETS})


def wrong(G, c, seed):
    """The true pose spoiled by a turn of 15-30 degrees about the vertical axis and a horizontal shift of 3-6 m."""
    g = np.random.default_rng(seed)
    a, b = np.radians(g.uniform(15, 30)) * g.choice([-1, 1]), g.uniform(0, 2 * np.pi)
    R = torch.tensor([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=torch.float64, device=DEV)
    m, c = g.uniform(3, 6) / SCALE, c.double()
    D = torch.eye(4, dtype=torch.float64, device=DEV)
    D[:3, :3], D[:3, 3] = R, c - R @ c + torch.tensor([m * np.cos(b), 0, m * np.sin(b)], dtype=torch.float64, device=DEV)
    return (G @ D).float()


def found(P):
    ok = torch.isfinite(P).all(2).all(1)
    return ok & ((torch.linalg.det(torch.nan_to_num(P[:, :3, :3])) - 1).abs() < 0.01)


@torch.no_grad()
def collect(part, limit):
    import turboreg_gpu
    if part == "check":
        assert (OUT / "tune.json").exists() and json.loads((OUT / "debug.json").read_text(encoding="utf-8"))["sane"], "the sanity checks come first"
    out = OUT / (part if not limit else "smoke")
    out.mkdir(parents=True, exist_ok=True)
    rec = OUT / f"{part}.sha256"
    if not limit:
        assert not rec.exists() or rec.read_text() == digest(), "code or plan changed since the run started"
        rec.write_text(digest())
    K, sc2 = Kitti(), official("SC2-PCR", "config_KITTI.json")
    turbo = [turboreg_gpu.TurboRegGPU(6000, f * 0.012, 2000, 0.15, f * 0.1, "MAE") for f in (1, 2)]
    net = network("KITTI", inlier_threshold=1.2, seed_ratio=1.0)
    L, t0 = json.loads((OUT / "split.json").read_text())[part], time.time()
    for i, (sub, folder, num, group) in enumerate(L):
        dst = out / f"{sub}_{num}.npz"
        if dst.exists() or (limit and i % max(len(L) // limit, 1)):
            continue
        s, d, X, Y, G, lab = K.load((folder, num))
        s, d, X, Y = (torch.tensor(v, device=DEV) for v in (s, d, X, Y))
        G = torch.tensor(G, dtype=torch.float64, device=DEV)
        seed = int(num)
        T, f = register(s, d, X, Y, C, seed=seed, full=True)
        F = features(f["bij"], f["e"])
        score, b = sum(w * F[v] for v, w in C.weights.items()), f["best"]
        g = torch.Generator().manual_seed(seed)
        A, B = (Surface(x, normals, n_max=C.n_surface, gen=g) for x in (X, Y))
        S = sc2.SC2_PCR(s[None] * SCALE, d[None] * SCALE)[0].float()
        S[:3, 3] /= SCALE
        P = torch.stack([S] + [torch.as_tensor(m.run_reg(s, d)).to(DEV).float() for m in turbo] + [net(s * SCALE, d * SCALE, oriented(X * SCALE, s * SCALE, 1.2, None), oriented(Y * SCALE, d * SCALE, 1.2, None), seed)])
        P[3, :3, 3] /= SCALE
        ok = found(P)
        P = torch.where(ok[:, None, None], P, torch.eye(4, device=DEV))
        R = refine(P, A.S[:C.n_probe], A.N[:C.n_probe], B, steps=C.dense_steps)
        lead, rivals = margin(f["T1"], score, b)
        h, hit = torch.Generator().manual_seed(50_000 + seed), []
        for _ in range(HALVES // 2):
            o = torch.randperm(len(s), generator=h).to(DEV)
            for j in (o[:len(s) // 2], o[len(s) // 2:]):
                a, m = apart(register(s[j], d[j], X, Y, C, seed=seed)[None], T)
                hit.append(bool(a[0] <= 15 and m[0] <= 0.3))
        at = lambda Q: torch.stack(apart(Q, G), 1).cpu().numpy()  # degrees, metres / 6
        e = (s.double() @ G[:3, :3].T + G[:3, 3] - d).norm(dim=1)
        E = torch.cat([evidence(Q, U.S[:C.n_eval], U.N[:C.n_eval], V) for Q, U, V in ((G.float()[None], A, B), (inverse(G.float()[None]), B, A))], 1)
        W = wrong(G, X.mean(0), seed)
        U = evidence(W[None], A.S[:C.n_eval], A.N[:C.n_eval], B)[0, 2] + evidence(inverse(W[None]), B.S[:C.n_eval], B.N[:C.n_eval], A)[0, 2]
        r = {"wrong_free": float(U), "on_rays": float(E[0, [2, 3, 4]].sum() + E[0, [7, 8, 9]].sum()) / 2, "sub": sub, "num": num, "group": group, "inliers": int((e < 0.1).sum()), "labels": sum(v == b"1" for v in lab), "bij": f["bij"].cpu().numpy(), "e": f["e"].cpu().numpy(), "err0": at(f["T0"]), "err1": at(f["T1"]), "best": b,
             "native_found": ok.cpu().numpy(), "native_raw": at(P), "native_refined": at(R), "truth_e": E.cpu().numpy()[0], "score": float(score[b]), "lbij": float(F["lbij"][b]), "lov10": float(F["lov10"][b]), "free": float(F["free"][b]),
             "lead": lead, "rivals": rivals, "agree": np.mean(hit), "back": comes_back(T, A, B, X.mean(0), torch.Generator().manual_seed(90_000 + seed)), "cells": spread(T, s, d)}
        tmp = dst.with_suffix(".partial")
        with open(tmp, "wb") as w:
            np.savez_compressed(w, **r)
        tmp.replace(dst)
        torch.cuda.empty_cache()
        if limit:
            print(sub, num, "inliers", r["inliers"], r["labels"], "truth free", round(float(E[0, 2] + E[0, 7]), 4), "spoiled", round(r["wrong_free"], 4), "on rays", round(r["on_rays"], 2), "native errors", (r["native_raw"] * [1, 6]).round(1).tolist(), "own", (r["err1"][b] * [1, 6]).round(2).tolist(), "truth overlap", E[0, [1, 6]].cpu().numpy().round(2), "candidates", len(T), len(f["bij"]), "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
        elif i % 100 == 0:
            print(i, round(time.time() - t0), flush=True)
    print("DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["split", "collect"])
    ap.add_argument("--part", choices=["debug", "tune", "check"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    split() if a.what == "split" else collect(a.part, a.limit)
