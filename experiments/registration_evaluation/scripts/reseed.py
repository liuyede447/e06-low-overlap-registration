"""Repeat the development split and V1 with another random seed; keep the poses and the scores that RegScorer gives to the same candidates. Usage (WSL): python scripts/reseed.py --split dev|V1 [--limit N]"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from reliable import answer
from rival_regscorer import RegScorer
from signals import DEV, clock
import transfer as t

SHIFT = 7_000_000

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["dev", "V1"], required=True)
ap.add_argument("--limit", type=int)
a = ap.parse_args()
out = HERE / "results/reseed" / (a.split.lower() if not a.limit else "smoke")
out.mkdir(parents=True, exist_ok=True)
t0, rival = time.time(), RegScorer()
for n, (k, q, X, Y, meta, i) in enumerate(t.pairs(a.split, a.limit), 1):
    if (out / f"{k}.npz").exists():
        continue
    s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
    T, v, f = answer(s, d, X, Y, SHIFT + i)
    g, ms = clock(lambda: rival(X, Y, f["T1"], i))
    if a.limit:
        ok = t.good(f["T1"], torch.tensor(np.asarray(q["trans_gt"]), dtype=torch.float64, device=DEV))
        print(k, "frozen right", bool(ok[f["best"]]), "| RegScorer's choice right", bool(ok[int(g.argmax())]), "| best score", round(float(g.max()), 3), "| right / wrong candidates", round(float(g.cpu()[ok].mean()), 3) if ok.any() else None, round(float(g.cpu()[~ok].mean()), 3) if (~ok).any() else None, "| ms", round(ms), flush=True)
    tmp = out / f"{k}.partial"
    with open(tmp, "wb") as h:
        np.savez_compressed(h, scene=str(meta["scene"]), dataset=str(meta["dataset"]), pose=T.cpu().numpy(), truth=np.asarray(q["trans_gt"], dtype=float), T1=f["T1"].cpu().numpy(), bij=f["bij"].cpu().numpy(), e=f["e"].cpu().numpy(), best=int(f["best"]), reg=g.cpu().numpy(), reg_ms=ms, **v)
    tmp.replace(out / f"{k}.npz")
    torch.cuda.empty_cache()
    if n % 200 == 0:
        print(n, round(time.time() - t0), flush=True)
print("DONE", n, round(time.time() - t0))
