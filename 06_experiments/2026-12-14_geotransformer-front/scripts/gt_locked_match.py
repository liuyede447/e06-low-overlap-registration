"""Locked addendum, stage 1: GeoTransformer matches and own pose for the 905 locked 3DLoMatch pairs. Rules: plan_locked.md.
Usage (WSL): bash scripts/env.sh scripts/gt_locked_match.py     resumable; prints progress only
"""
import ast
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
import gt_match as g  # noqa: E402  (official model, matching settings and direction convention of the first run)
from locked_common import HERE, RA, gate, sha  # noqa: E402

OUT = HERE / "results/geotr_locked"


def final_scenes():
    """LOCKED and the unlock check of final.py, without importing its GPU dependencies."""
    import hashlib
    import json
    src = ast.parse((RA / "scripts/final.py").read_text(encoding="utf-8"))
    ns = {"hashlib": hashlib, "json": json, "Path": Path, "HERE": RA, "OUT": RA / "results/final", "BASE": RA.parent / "2026-12-10_candidate-funnel", "USED": g.usedhalf.USED}
    body = [n for n in src.body if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "LOCKED") or (isinstance(n, ast.FunctionDef) and n.name == "permitted")]
    exec(compile(ast.Module(body, []), "final.py", "exec"), ns)
    return type("final", (), {"LOCKED": ns["LOCKED"], "permitted": staticmethod(ns["permitted"])})


def main():
    from locked_common import locked_half
    gate()
    half, low = locked_half(final_scenes())
    cfg = g.make_cfg()
    lim, model, order = g.neighbor_limits(cfg), g.load_model(cfg), g.official_order()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, key in low:
        p = OUT / g.name(key)
        if p.exists():
            continue
        d = g.pair_dict(half, key, order)
        r = g.infer(model, cfg, lim, d)
        s, dd, own = g.archive_direction(key, d, r)
        tmp = p.with_suffix(".partial")
        with open(tmp, "wb") as h:
            np.savez_compressed(h, bench=key[0], scene=key[1], pair=np.array(key[2:]), index=i, ref_frame=d["ref_frame"], s=s, d=dd, own_first_to_second=own, **r)
        tmp.replace(p)
        if i % 100 == 0:
            print(i, round(time.time() - t0), flush=True)
        torch.cuda.empty_cache()
    assert len(list(OUT.glob("*.npz"))) == 905
    print("DONE", len(low), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
