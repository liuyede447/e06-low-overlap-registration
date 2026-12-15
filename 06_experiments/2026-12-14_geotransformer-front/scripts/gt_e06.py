"""Stage 2: frozen E06 and every control of the final test, fed GeoTransformer's correspondences. Rules: plan.md.
Same code path as 2026-12-11_registration-accept/scripts/final.py (imported, not edited); only the match source differs.

Usage (WSL, plain venv python, cwd = 2026-12-11_registration-accept as run_used.sh):
  python .../2026-12-14_geotransformer-front/scripts/gt_e06.py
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
sys.path.insert(0, str(RA / "scripts"))
from v2 import DEV, Everything, save  # noqa: E402
import transfer as t  # noqa: E402
import usedhalf  # noqa: E402  (refuses the locked scenes)

IN, OUT = HERE / "results/geotr_used", HERE / "results/used_geotr"


def main():
    rule = json.loads((RA / "results/v2/freeze.json").read_text(encoding="utf-8"))["rules"]
    half = usedhalf.Half()
    keys = half.keys()
    assert len(keys) == 876 + 845
    OUT.mkdir(parents=True, exist_ok=True)
    run, t0 = Everything(rule), time.time()
    for i, key in enumerate(keys):
        p = OUT / f"{key[0]}_{re.sub('[^A-Za-z0-9-]', '_', key[1])}_{key[2]}_{key[3]}.npz"
        if p.exists():
            continue
        with np.load(IN / f"{key[0]}_{key[1]}_{key[2]}_{key[3]}.npz") as g:
            s, d, own = g["s"].astype(np.float32), g["d"].astype(np.float32), g["own_first_to_second"].astype(np.float64)  # already in archive direction (gt_match.archive_direction)
            infer_s = float(g["infer_s"])
        n = len(s)
        if usedhalf.MAX_MATCHES and n > usedhalf.MAX_MATCHES:  # the existing cap, seeded by pair index as in usedhalf.matches
            j = np.sort(np.random.default_rng(1000 + i).choice(n, usedhalf.MAX_MATCHES, replace=False))
            s, d = s[j], d[j]
        G = half.matches(key, "fpfh", i, cap=0)[2]  # archive reference pose, first -> second (the same for every descriptor)
        X, Y = (half.cloud(key[1], v).to(DEV) for v in key[2:])
        r = run(s, d, X, Y, G, i)
        own_ok = bool(np.isfinite(own).all()) and bool(t.good(torch.tensor(own[None], device=DEV), torch.tensor(G, dtype=torch.float64, device=DEV))[0])
        save(p, scene=key[1], dataset="lo" if key[0] == "3DLoMatch" else "hi", pair=np.array(key[2:]), geotr_pose=own, geotr_ok=own_ok, geotr_n=n, geotr_infer_s=infer_s, **r)
        if i % 100 == 0:
            print(i, round(time.time() - t0), flush=True)
    print("DONE", len(keys), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
