"""Wall time per pair of the method and the controls on the full development split; run with no other GPU job.

Usage (WSL): python scripts/timing.py --out results/development/timing.json [--split dev|V1] [--limit N]
20 development pairs warm up the device and are not counted. Counts everything after the inputs are on the GPU, including the preparation of the full fragments. File reading is excluded.
"""
import argparse
import json
import sys
import time
from itertools import chain
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from collect import DATA, DEV, Controls, F, iter_dev_fpfh, load_pth
from method import Config, Residuals, register, support
from svc_fast import View, both_ways


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", default="dev", choices=["dev", "V1"])
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists(), f"{out} exists; a timing run is not repeated"
    frozen = None
    ctl = Controls()  # refuses to run without the official C++ TurboReg
    cfg = Config(weights={"lbij": 3.14, "lov10": 1.2, "free": -78.8})  # the values do not affect the time

    def line(s, d, X, Y, seed):
        """Control line on its own 72-pose pool: bij + full-cloud SVC + normal/Fisher terms."""
        ctl.f(s, d)
        T = ctl.cap["pool"]
        Uq, inv = torch.unique(d, dim=0, return_inverse=True)
        return ctl.select(T, support(Residuals(s, d)(T), 0.1, inv, len(Uq)), both_ways(X, Y, View(X), View(Y), T), torch.unique(s, dim=0), Uq)

    methods = {"turbo": lambda s, d, X, Y, seed: ctl.turbo(s, d), "line72": line, "method": lambda s, d, X, Y, seed: register(s, d, X, Y, cfg, seed=seed).cpu()}
    t, n = {k: [] for k in methods}, []

    def dev(limit):
        for i, q in enumerate(iter_dev_fpfh("all", 5000, limit)):
            with np.load(DATA / f"processed/dev_fpfh/{q['pair_id'].split('/')[1]}.npz") as z:
                yield (q, *(torch.tensor(load_pth(DATA / "external/predator/data/indoor" / str(z[k])), device=DEV) for k in ("src", "tgt")), i)

    def holdout():
        for p in files[:a.limit]:
            yield *read_pair(p)[:3], int(p.stem)

    if a.split != "dev":
        from holdout import only_process, read_pair, release
        assert a.limit is None, "the validation timing covers every pair"
        assert (HERE / f"results/{a.split.lower()}/DONE").exists(), "run the accuracy pass first"
        lock = only_process(a.split)  # held until exit
        cfg, files, frozen = release(a.split)
    n_warm, t_files = 20, None if a.split == "dev" else len(files)
    for i, (q, X, Y, seed) in enumerate(chain(dev(n_warm), dev(a.limit) if a.split == "dev" else holdout())):
        s, d = (torch.tensor(q[k], device=DEV) for k in ("kpts_src", "kpts_dst"))
        names = list(methods)
        for k in names[i % 3:] + names[:i % 3]:
            torch.cuda.synchronize()
            b = time.perf_counter()
            methods[k](s, d, X, Y, seed)
            torch.cuda.synchronize()
            if i >= n_warm:
                t[k].append(1e3 * (time.perf_counter() - b))
        if i >= n_warm:
            n.append(len(s))
    t, n = {k: np.array(v) for k, v in t.items()}, np.array(n)
    assert t_files in (None, len(n))
    res = {"split": a.split, "freeze": frozen, "pairs": len(n), "turbo_backend": "C++", "ratio_exact": float(t["method"].mean() / t["turbo"].mean()), "mean_ms": {k: round(float(v.mean()), 1) for k, v in t.items()}, "median_ms": {k: round(float(np.median(v)), 1) for k, v in t.items()},
           "p95_ms": {k: round(float(np.quantile(v, 0.95)), 1) for k, v in t.items()}, "ratio_of_means": {k: round(float(v.mean() / t["turbo"].mean()), 3) for k, v in t.items()},
           "by_n_corr": {f"{lo}-{hi}": [int(((n >= lo) & (n < hi)).sum())] + [round(float(v[(n >= lo) & (n < hi)].mean()), 1) for v in t.values()] for lo, hi in ((0, 2000), (2000, 4000), (4000, 5001)) if ((n >= lo) & (n < hi)).any()}}
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    tmp.replace(out)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
