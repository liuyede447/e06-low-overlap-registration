"""Run the frozen method and the controls once on a locked validation split.

Usage (WSL): python scripts/holdout.py --split V1
Refuses to run without results/freeze.json, when a frozen file has changed, or when the split has already been run to completion.
"""
import argparse
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from collect import DATA, DEV, Controls, load_pth, run_pair
from method import Config
from src.datasets import subsample_indices


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fragments_digest(files):
    """One hash over the full fragments used by the split, in path order."""
    rel = set()
    for p in files:
        with np.load(p) as z:
            rel |= {str(z["src"]), str(z["tgt"])}
    return hashlib.sha256("".join(r + sha(DATA / "external/predator_holdout" / r) for r in sorted(rel)).encode()).hexdigest()


def release(split, fz=HERE / "results/freeze.json"):
    """Check the freeze file and the inputs; return the frozen configuration, the input files and the hash of the freeze file."""
    if not fz.exists():
        raise PermissionError("no results/freeze.json: the method is not frozen")
    freeze = json.loads(fz.read_text(encoding="utf-8"))
    if split not in freeze["allowed_splits"]:
        raise PermissionError(f"{split} is not released by results/freeze.json")
    for rel, h in freeze["sha256"].items():
        assert sha((HERE / rel).resolve()) == h, f"frozen file changed: {rel}"
    root = DATA / f"processed/holdout_{split.lower()}"
    files, inputs = sorted(root.glob("*.npz")), freeze["inputs"][split]
    assert sha(root / "manifest.json") == inputs["manifest"], "manifest changed"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert len(files) == manifest["n_pairs"]
    assert hashlib.sha256("".join(sha(p) for p in files).encode()).hexdigest() == manifest["files_sha256"], "inputs changed"
    assert fragments_digest(files) == inputs["fragments"], "fragments changed"
    return Config(**freeze["config"]), files, sha(fz)


def only_process(split):
    lock = open(f"/tmp/holdout_{split}.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lock


def check_saved(p, frozen):
    """A stored pair must be readable in full and come from the current freeze."""
    with np.load(p) as z:
        assert str(z["freeze"]) == frozen, f"{p.name} comes from another freeze"
        assert all(z[k] is not None for k in z.files) and len(z["ctl_ok1"]) == 5 and len(z["main_svc1"]), p.name


def read_pair(p):
    with np.load(p) as z:
        sel = subsample_indices(len(z["kpts_src"]), int(p.stem), 5000, mode="random_seeded")
        assert float(z["overlap"]) > 0.1
        q = {"kpts_src": z["kpts_src"][sel].astype(np.float32), "kpts_dst": z["kpts_dst"][sel].astype(np.float32), "trans_gt": z["trans_gt"]}
        X, Y = (torch.tensor(load_pth(DATA / "external/predator_holdout" / str(z[k])), device=DEV) for k in ("src", "tgt"))
        return q, X, Y, {"scene": str(z["scene"]), "dataset": "lo" if float(z["overlap"]) <= 0.3 else "hi"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["V1", "V2"])
    a = ap.parse_args()
    lock = only_process(a.split)  # held until exit
    cfg, files, frozen = release(a.split)
    out = HERE / f"results/{a.split.lower()}/pairs"
    if (out.parent / "DONE").exists():
        raise PermissionError(f"{a.split} has already been run")
    out.mkdir(parents=True, exist_ok=True)
    ctl, t0 = Controls(), time.time()
    for i, p in enumerate(files):
        dst = out / p.name
        if dst.exists():
            check_saved(dst, frozen)
            continue
        q, X, Y, meta = read_pair(p)
        tmp = dst.with_suffix(".partial")  # never matches *.npz, so an interrupted write is not read as a result
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **meta, freeze=frozen, **run_pair(ctl, cfg, q, X, Y, int(p.stem)))
        tmp.replace(dst)
        torch.cuda.empty_cache()
        if (i + 1) % 50 == 0:
            print(i + 1, round(time.time() - t0), flush=True)
    for p in files:
        check_saved(out / p.name, frozen)
    assert len(list(out.glob("*.npz"))) == len(files)
    (out.parent / "DONE").write_text(f"{len(files)} pairs\n", encoding="utf-8")


if __name__ == "__main__":
    main()
