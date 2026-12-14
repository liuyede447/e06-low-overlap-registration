"""Compare this implementation with the frozen FOFS-Reg, bit for bit, on the development split only.

Usage (WSL): python scripts/check_equivalence.py --out results/equivalence [--limit N]
Both versions run on every pair with seeds 0-4; poses must be exactly equal. No ground truth is used.
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT.parent / "2026-12-10_fofs-reg/results/confirmation/frozen_code"


def load(root):
    """Import `src` from `root` without leaving it in sys.modules, so both versions can coexist."""
    sys.path.insert(0, str(root))
    mod = importlib.import_module("src.fofs_reg")
    assert Path(mod.__file__).is_relative_to(root), mod.__file__
    for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
        del sys.modules[k]
    sys.path.pop(0)
    return mod.FOFSReg


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--limit", type=int)
    a = a.parse_args()
    Old, New = load(FROZEN), load(ROOT)
    assert Old is not New
    sys.path.insert(0, str(ROOT))
    from src.datasets import iter_dev_fpfh

    c = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
    p = c["descriptor_protocols"]["dev_fpfh"]
    kw = {k: p[k] for k in ("tau_length_consis", "num_pivot", "radiu_nms", "tau_inlier")} | c["fofs_params"]
    old, new = Old(max_N=7000, **kw), New(max_N=7000, **kw)
    n, diff, rerun = 0, [], 0
    for q in iter_dev_fpfh("all", 5000, a.limit):
        s, d = (torch.tensor(q[k], device="cuda") for k in ("kpts_src", "kpts_dst"))
        for seed in range(5):
            x, y = old(s, d, seed=seed), new(s, d, seed=seed)
            n += 1
            if not np.array_equal(x, y):
                diff.append({"pair_id": q["pair_id"], "seed": seed, "max_abs": float(np.abs(x - y).max())})
            if seed == 0:  # does the frozen code reproduce itself exactly?
                rerun += not np.array_equal(x, old(s, d, seed=0))
    res = {"runs": n, "n_different": len(diff), "different": diff, "frozen_vs_itself_different": int(rerun)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print({k: v for k, v in res.items() if k != "different"}, diff[:5])


if __name__ == "__main__":
    main()
