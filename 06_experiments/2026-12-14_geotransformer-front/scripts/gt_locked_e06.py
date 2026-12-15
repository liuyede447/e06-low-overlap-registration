"""Locked addendum, stage 2: frozen E06, every control, and GeoTransformer's own pose raw and after the same dense refinement. Rules: plan_locked.md.
Usage (WSL, plain venv python, cwd = 2026-12-11_registration-accept): python .../gt_locked_e06.py     resumable; prints progress only
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
RA = HERE.parent / "2026-12-11_registration-accept"
sys.path[:0] = [str(RA / "scripts"), str(HERE / "scripts")]
import final  # noqa: E402
from v2 import DEV, Everything, save  # noqa: E402
import transfer as t  # noqa: E402
import usedhalf  # noqa: E402
from gt_refine import refined  # noqa: E402
from locked_common import gate, locked_half  # noqa: E402

IN, OUT = HERE / "results/geotr_locked", HERE / "results/locked_geotr"


def main():
    gate()
    half, low = locked_half(final)
    rule = json.loads((RA / "results/v2/freeze.json").read_text(encoding="utf-8"))["rules"]
    OUT.mkdir(parents=True, exist_ok=True)
    run, t0 = Everything(rule), time.time()
    for i, key in low:
        p = OUT / f"{key[0]}_{re.sub('[^A-Za-z0-9-]', '_', key[1])}_{key[2]}_{key[3]}.npz"
        if p.exists():
            continue
        with np.load(IN / f"{key[0]}_{key[1]}_{key[2]}_{key[3]}.npz") as g:
            assert int(g["index"]) == i
            s, d, own, infer_s = g["s"].astype(np.float32), g["d"].astype(np.float32), g["own_first_to_second"].astype(np.float64), float(g["infer_s"])
        n = len(s)
        if n > usedhalf.MAX_MATCHES:
            j = np.sort(np.random.default_rng(1000 + i).choice(n, usedhalf.MAX_MATCHES, replace=False))
            s, d = s[j], d[j]
        G = half.matches(key, "fpfh", i, cap=0)[2]
        X, Y = (half.cloud(key[1], v).to(DEV) for v in key[2:])
        r = run(s, d, X, Y, G, i)
        R = refined(np.stack([own, *r["native_pose"].astype(np.float64)]), X, Y, i)  # the six baselines are refined again only to verify the rebuilt surfaces
        good = lambda P: bool(np.isfinite(P).all()) and bool(t.good(torch.tensor(P[None], dtype=torch.float64, device=DEV), torch.tensor(G, dtype=torch.float64, device=DEV))[0])
        save(p, scene=key[1], dataset="lo", pair=np.array(key[2:]), geotr_pose=own, geotr_ok=good(own), geotr_refined_pose=R[0], geotr_refined_ok=good(R[0]), refine_check=float(np.abs(R[1:] - r["native_refined_pose"]).max()),
             geotr_n=n, geotr_infer_s=infer_s, **r)
        if i % 100 == 0:
            print(i, round(time.time() - t0), flush=True)
    assert len(list(OUT.glob("*.npz"))) == 905
    print("DONE", len(low), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
