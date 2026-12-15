"""Frozen selection module on candidates from other generators. Rules: results/transfer/plan.md.

Usage (WSL): python scripts/transfer.py --split dev|V1 [--limit N] [--out NAME]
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
sys.path[:0] = [str(HERE / "scripts"), str(HERE / "src")]
import method
from baselines_official import official
from collect import DATA, DEV, good, iter_dev_fpfh, load_pth
from dense import Surface, refine
from method import Config, Residuals, distinct, normals, pose, register, rotation
from svc_fast import View, both_ways

OWN = method.hypotheses
FROZEN = Config(**json.loads((HERE / "results/freeze.json").read_text(encoding="utf-8"))["config"])
FILES = ["src/dense.py", "src/method.py", "src/svc_fast.py", "scripts/transfer.py", "scripts/baselines_official.py", "results/freeze.json", "results/transfer/plan.md"]


class SC2:
    """Official SC2-PCR; the seed-wise poses are read from its own call of rigid_transform_3d."""

    def __init__(self):
        self.net = official("SC2-PCR", "config_3DMatch.json")
        scope, self.calls = type(self.net).cal_seed_trans.__globals__, []
        inner = scope["rigid_transform_3d"]

        def record(*a, **k):
            self.calls.append(inner(*a, **k))
            return self.calls[-1]

        scope["rigid_transform_3d"] = record

    def __call__(self, s, d, seed):
        self.calls.clear()
        out = self.net.SC2_PCR(s[None], d[None])[0]
        pool = self.calls[0].view(-1, 4, 4).clone()
        s, d = s[:self.net.max_points], d[:self.net.max_points]
        n = torch.cat([((s @ t[:, :3, :3].transpose(1, 2) + t[:, None, :3, 3] - d).norm(dim=2) < self.net.inlier_threshold).sum(1) for t in pool.split(200)])
        best = self.net.post_refinement(pool[n.argmax()][None], s[None], d[None], 20)[0]
        assert float((best - out).abs().max()) < 1e-3, "the recorded pool does not reproduce the official output"
        return pool, out


def ransac(s, d, seed, draws=2_000_000, ratio=0.9, edge=0.1, height=0.05, keep=8000):
    """Valid three-point poses in sampling order; native output: most inliers among all of them, then IRLS."""
    g, out = torch.Generator(DEV).manual_seed(seed), []
    for _ in range(4):
        i = torch.randint(len(s), (draws // 4, 3), generator=g, device=DEV)
        A, B = s[i], d[i]
        a, b = ((x - x.roll(1, 1)).norm(dim=2) for x in (A, B))
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        h = [torch.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], dim=1).norm(dim=1) / e.max(1).values.clamp_min(1e-9) for x, e in ((A, a), (B, b))]
        out.append(i[((lo >= edge) & (lo >= ratio * hi)).all(1) & (h[0] >= height) & (h[1] >= height)])
    i = torch.cat(out)
    if not len(i):
        return torch.empty(0, 4, 4, device=DEV), None, 0
    res, T, n = Residuals(s, d), [], []
    for j in i.split(2000):
        A, B = s[j], d[j]
        ca, cb = A.mean(1), B.mean(1)
        R = rotation((A - ca[:, None]).transpose(1, 2) @ (B - cb[:, None]))
        T.append(pose(R, cb - (R @ ca[..., None]).squeeze(2)))
        n.append((res(T[-1]) < 0.1).sum(1))
    T, n = torch.cat(T), torch.cat(n)
    return T[:keep], res.irls(T[n.argmax()][None], 0.1, FROZEN.irls_steps)[0], len(T)


def pairs(split, limit):
    if split == "dev":
        for i, q in enumerate(iter_dev_fpfh("all", 5000, limit)):
            k = q["pair_id"].split("/")[1]
            with np.load(DATA / f"processed/dev_fpfh/{k}.npz") as z:
                X, Y = (torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[v])), device=DEV) for v in ("src", "tgt"))
            yield k, q, X, Y, {"scene": q["scene"], "dataset": q["dataset"]}, i
    else:
        from holdout import read_pair, release
        assert (HERE / "results/v1/DONE").exists(), "the V1 judgement comes first"
        for p in release("V1")[1][:limit]:
            yield p.stem, *read_pair(p), int(p.stem)


@torch.no_grad()
def one(pool, native, s, d, X, Y, G, views, i):
    pool = pool[torch.isfinite(pool).all(2).all(1)]
    if not len(pool) or native is None:
        no = np.zeros(1, bool)
        return {"n_pool": 0, "pool_ok": False, "ok384": False, "ok0": no, "ok1": no, "bij": np.zeros(1, np.float32), "e": np.zeros((1, 10), np.float32), "best": 0, "svc1": no, "native_ok": np.zeros(2, bool), "ms": 0.0}
    c, res, pool, native = FROZEN, Residuals(s, d), pool.float(), native.float()
    coarse = torch.cat([(((c.tau - res(t)).clamp_min(0) / c.tau) ** 2).sum(1) for t in pool.split(2000)])
    T384 = res.irls(pool[distinct(pool, coarse, c.n_distinct)], c.tau, c.irls_steps)
    method.hypotheses = lambda *_: pool
    try:
        torch.cuda.synchronize()
        t = time.perf_counter()
        _, f = register(s, d, X, Y, c, seed=i, full=True)
        torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - t)
    finally:
        method.hypotheses = OWN
    g = torch.Generator().manual_seed(i)
    A, B = (Surface(x, normals, n_max=c.n_surface, gen=g) for x in (X, Y))
    nat = torch.stack([native, refine(native[None], A.S[:c.n_probe], A.N[:c.n_probe], B, steps=c.dense_steps)[0]])
    return {"n_pool": len(pool), "pool_ok": good(pool, G).any(), "ok384": good(T384, G).any(), "ok0": good(f["T0"], G), "ok1": good(f["T1"], G), "bij": f["bij"], "e": f["e"],
            "best": f["best"], "svc1": both_ways(X, Y, *views, f["T1"]), "native_ok": good(nat, G), "ms": ms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "V1"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    ap.add_argument("--check-own", action="store_true", help="also run the original generator and compare with the stored development results")
    a = ap.parse_args()
    out = HERE / "results/transfer" / (a.out or a.split.lower())
    out.mkdir(parents=True, exist_ok=True)
    sha = "\n".join(f"{hashlib.sha256((HERE / f).read_bytes()).hexdigest()}  {f}" for f in FILES) + "\n"
    rec = out.parent / f"{out.name}.sha256"
    assert not rec.exists() or rec.read_text() == sha, "code or plan changed since this run started"
    rec.write_text(sha)
    sc2, t0, n, info = SC2(), time.time(), 0, []
    for k, q, X, Y, meta, i in pairs(a.split, a.limit):
        n += 1
        dst = out / f"{k}.npz"
        if dst.exists():
            continue
        s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
        G, views, r = torch.tensor(q["trans_gt"], dtype=torch.float64, device=DEV), (View(X), View(Y)), {}
        with torch.no_grad():
            P, N = sc2(s, d, i)
            made = [("sc2", P, N, len(P))] + [(name, *ransac(s, d, i + 100_000 * j)) for j, name in enumerate(("ransac", "ransac_b", "ransac_c"))]
        for name, pool, native, valid in made:
            r[f"{name}_n_valid"] = valid
            r |= {f"{name}_{v}": x.cpu().numpy() if torch.is_tensor(x) else x for v, x in one(pool, native, s, d, X, Y, G, views, i).items()}
        if a.check_own:
            f = register(s, d, X, Y, FROZEN, seed=i, full=True)[1]
            with np.load(HERE / f"results/development/pairs/{k}.npz") as z:
                same = len(z["main_bij"]) == len(f["bij"]) and np.allclose(z["main_bij"], f["bij"].cpu().numpy(), atol=1e-2, rtol=1e-3) and float(np.abs(z["main_e"] - f["e"].cpu().numpy()).max()) < 0.01
            info.append(same)
            print(k, "own pool reproduced:", same, "| pool sizes", r["sc2_n_pool"], r["ransac_n_pool"], "valid", r["ransac_n_valid"], "| kept", len(r["sc2_bij"]), len(r["ransac_bij"]),
                  "| peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
        tmp = dst.with_suffix(".partial")
        with open(tmp, "wb") as h:
            np.savez_compressed(h, **meta, **r)
        tmp.replace(dst)
        torch.cuda.empty_cache()
        if n % 100 == 0:
            print(n, round(time.time() - t0), flush=True)
    print("DONE", n, round(time.time() - t0), *([f"own pool reproduced in {sum(info)} of {len(info)}"] if info else []), flush=True)


if __name__ == "__main__":
    main()
