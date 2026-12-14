"""Wall time per pair of the method, its trust signals and the controls on development pairs; run with no other GPU job.

Usage (WSL): python scripts/timing.py [--pairs 300]
Everything after the inputs are on the GPU is counted, including the preparation of the full clouds; file reading is not. 20 pairs warm up the device. The order of the methods rotates.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from hypergct import network, oriented
from method import register
from reliable import answer
from rival_regscorer import RegScorer
from signals import C, DEV, clock
import transfer as t

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", type=int, default=300)
a = ap.parse_args()
out = HERE / "results/timing/timing.json"
assert not out.exists() or a.pairs < 300, "a timing run is not repeated"
others = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()
load = float(Path("/proc/loadavg").read_text().split()[0])

import turboreg_gpu
turbo = turboreg_gpu.TurboRegGPU(7000, 0.012, 2000, 0.15, 0.1, "IN")
sc2, net, rival = t.SC2(), network("3DMatch", inlier_threshold=0.1), RegScorer()
M = {
    "TurboReg": lambda s, d, X, Y, i: turbo.run_reg(s, d),
    "SC2-PCR": lambda s, d, X, Y, i: sc2(s, d, i),
    "HyperGCT": lambda s, d, X, Y, i: net(s, d, oriented(X, s), oriented(Y, d), i),
    "method": lambda s, d, X, Y, i: register(s, d, X, Y, C, seed=i),
    "method with trust score": lambda s, d, X, Y, i: answer(s, d, X, Y, i),
}
T, n = {k: [] for k in (*M, "RegScorer on the 72 poses")}, 0
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    for j, (k, q, X, Y, meta, i) in enumerate(t.pairs("dev", a.pairs + 20)):
        s, d = (torch.tensor(q[v], device=DEV) for v in ("kpts_src", "kpts_dst"))
        row, names = {}, list(M)
        for name in names[j % len(M):] + names[:j % len(M)]:
            x, row[name] = clock(lambda: M[name](s, d, X, Y, i))
            if name == "method with trust score":
                pool = x[2]["T1"]
        _, row["RegScorer on the 72 poses"] = clock(lambda: rival(X, Y, pool, i))
        if j >= 20:
            n += 1
            for name, ms in row.items():
                T[name].append(ms)
res = {"pairs": n, "gpu": torch.cuda.get_device_name(), "load_average_at_start": load, "gpu_processes_at_start": len(others), "peak_gb_all_methods_loaded": round(torch.cuda.max_memory_allocated() / 1e9, 2),
       "ms": {k: {"median": round(float(np.median(v)), 1), "mean": round(float(np.mean(v)), 1), "p95": round(float(np.quantile(v, 0.95)), 1)} for k, v in T.items()}}
if a.pairs >= 300:
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
