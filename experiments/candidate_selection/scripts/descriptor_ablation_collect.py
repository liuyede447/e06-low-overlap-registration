"""Round 3: B0 candidates with descriptor evidence on the development split. Rules: results/descriptor_ablation/plan.md.

Usage (WSL): python scripts/descriptor_ablation_collect.py --subset lo|all [--limit N] [--out results/descriptor_ablation/pairs]
"""
import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "scripts"), str(HERE.parent / "feature_preparation/src/tools")]
from collect import DATA, DEV, good, iter_dev_fpfh, load_pth
from dense import Surface, refine
from dense import evidence as dense_evidence
from descriptor import evidence
from extract_dev_fpfh import fpfh
from method import Config, Residuals, normals, register, support

ROOT = DATA / "external/predator/data/indoor"


def b0():
    c = Config(**json.loads((HERE / "results/freeze.json").read_text(encoding="utf-8"))["config"])
    return replace(c, n_distinct=768, n_dense=200, n_eval=1024)


class Features:
    def __init__(self):
        self.mem = {}

    def __call__(self, rel):
        if rel not in self.mem:
            p, f = fpfh(np.asarray(load_pth(ROOT / rel), dtype=np.float64))
            self.mem[rel] = (p.astype(np.float32), f.astype(np.float32))
        return tuple(torch.tensor(x, device=DEV) for x in self.mem[rel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["lo", "all"], required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="results/descriptor_ablation/pairs")
    a = ap.parse_args()
    out, cfg, feats, n, t0 = HERE / a.out, b0(), Features(), 0, time.time()
    out.mkdir(parents=True, exist_ok=True)
    files = ["src/descriptor.py", "src/dense.py", "src/method.py", "scripts/descriptor_ablation_collect.py", "results/descriptor_ablation/plan.md"]
    sha = "\n".join(f"{hashlib.sha256((HERE / f).read_bytes()).hexdigest()}  {f}" for f in files) + "\n"
    rec = out.parent / f"{out.name}.sha256"
    assert not rec.exists() or rec.read_text() == sha, "code or plan changed since this run started"
    rec.write_text(sha)
    for i, q in enumerate(iter_dev_fpfh("all", 5000, None)):
        if a.subset == "lo" and q["dataset"] != "dev_lo":
            continue
        if a.limit and n >= a.limit:
            break
        n += 1
        k = q["pair_id"].split("/")[1]
        dst = out / f"{k}.npz"
        if dst.exists():
            continue
        with np.load(DATA / f"processed/dev_fpfh/{k}.npz") as z:
            rel, kp = (str(z["src"]), str(z["tgt"])), z["kpts_src"]
        X, Y = (torch.tensor(load_pth(ROOT / r), device=DEV) for r in rel)
        fa, fb = feats(rel[0]), feats(rel[1])
        assert np.array_equal(fa[0].cpu().numpy(), kp), f"{k}: voxel points differ from the stored matches"
        s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
        G = torch.tensor(q["trans_gt"], dtype=torch.float64, device=DEV)
        _, f = register(s, d, X, Y, cfg, seed=i, full=True)
        g = torch.Generator().manual_seed(i)
        A, B = (Surface(x, normals, n_max=cfg.n_surface, gen=g) for x in (X, Y))
        T = f["T1"]
        e = evidence(T, A, B, fa, fb, cfg.n_eval)
        m = cfg.n_eval
        gap = max(float((e[v] / len(Z.S[:m]) - f["e"][:, c]).abs().max()) * len(Z.S[:m]) for v, Z, c in (("n1", A, 1), ("n2", B, 6)))
        assert gap < 2.5, f"{k}: gate differs from ov10 by {gap} points"  # rebuilding the surface index is not bitwise repeatable on the GPU
        # diagnostic only: descriptor evidence of the aligned true pose, centred with the pool it is compared to
        tg = refine(G[None].float(), A.S[:cfg.n_probe], A.N[:cfg.n_probe], B, steps=cfg.dense_steps)
        eg = evidence(torch.cat([T, tg]), A, B, fa, fb, cfg.n_eval, controls=False)
        np.savez_compressed(dst, scene=q["scene"], dataset=q["dataset"], ok=good(T, G), bij=f["bij"].cpu().numpy(), e=f["e"].cpu().numpy(),
                            gt_ok=good(tg, G), gate_gap=gap, desc_with_gt=eg["desc"].cpu().numpy(), **{v: x.cpu().numpy() for v, x in e.items()})
        torch.cuda.empty_cache()
        if n % 50 == 0:
            print(n, round(time.time() - t0), flush=True)
    print("DONE", n, round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
