"""Recall of the frozen method when one structural parameter is changed, development split. Weights and all other settings stay fixed.

Descriptive only: nothing is chosen from this table. Usage (WSL): python scripts/sensitivity.py [--limit N]
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from signals import C, DEV, clock
import transfer as t
from method import register

GRID = {"n_dense": (18, 36, 144), "n_distinct": (192, 768), "tau": (0.05, 0.075, 0.15), "dense_steps": (0, 2, 10), "n_probe": (512, 2048), "n_eval": (1024, 2048), "irls_steps": (4, 16), "num_pivot": (1000, 4000)}

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int)
a = ap.parse_args()
S = {"frozen": C} | {f"{k}={v}": replace(C, **{k: v}) for k, V in GRID.items() for v in V}
out, t0, R = HERE / "results/sensitivity/rows.json", time.time(), []
with torch.no_grad():
    for n, (k, q, X, Y, meta, i) in enumerate(t.pairs("dev", a.limit), 1):
        s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
        G, r = torch.tensor(np.asarray(q["trans_gt"]), dtype=torch.float64, device=DEV), {"id": k, "dataset": meta["dataset"], "scene": meta["scene"]}
        for name, c in S.items():
            T, ms = clock(lambda: register(s, d, X, Y, c, seed=i))
            r[name] = [bool(t.good(T[None], G)[0]), round(ms, 2)]
        R.append(r)
        torch.cuda.empty_cache()
        if n % 100 == 0:
            print(n, round(time.time() - t0), flush=True)
if not a.limit:
    out.write_text(json.dumps(R))
for name in S:
    print(f"{name:18s} low {100 * np.mean([r[name][0] for r in R if r['dataset'] == 'dev_lo']):.2f} high {100 * np.mean([r[name][0] for r in R if r['dataset'] != 'dev_lo'] or [0]):.2f} median ms {np.median([r[name][1] for r in R]):.0f}")
