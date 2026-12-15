"""Write results/freeze.json: configuration, hashes of every file the V1 run depends on, hashes of the inputs.

Usage (WSL): python scripts/freeze.py. Refuses to overwrite an existing freeze.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import holdout
import timing
import v1_report

PLANS = ("results/v1/plan.md", "results/development/plan.md", "results/development/result.json", "data_split/split.json", "data_split/plan.md")


def main():
    out = HERE / "results/freeze.json"
    assert not out.exists(), "already frozen"
    files = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    files = {p for p in files if p.is_file() and (HERE.parent in p.parents or "turboreg" in p.name.lower())}  # torch registers modules without a real file | {HERE / p for p in PLANS}
    files |= {Path(holdout.Controls.__init__.__globals__["BASE"]).resolve() / "configs/default.json", HERE / "scripts/freeze.py"}

    def name(p):
        for base, prefix in ((HERE, ""), (HERE.parent, "../")):
            if base in p.parents:
                return prefix + p.relative_to(base).as_posix()
        return p.as_posix()

    root = holdout.DATA / "processed/holdout_v1"
    inputs = {"V1": {"manifest": holdout.sha(root / "manifest.json"), "fragments": holdout.fragments_digest(sorted(root.glob("*.npz")))}}
    weights = json.loads((HERE / "results/development/result.json").read_text(encoding="utf-8"))["weights_all_dev_lo"]
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps({"allowed_splits": ["V1"], "config": {"weights": weights}, "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "numpy": np.__version__},
                               "inputs": inputs, "sha256": {name(p): holdout.sha(p) for p in sorted(files)}}, indent=1), encoding="utf-8")
    cfg, pairs, _ = holdout.release("V1", tmp)
    scenes = json.loads((HERE / "data_split/split.json").read_text(encoding="utf-8"))["V1"]["scenes"]
    assert {int(p.stem) for p in pairs} == {i for x in scenes.values() for b in ("lo", "hi") for i in x[b]}
    tmp.replace(out)  # published only after every check has passed
    print(cfg, len(pairs), "pairs;", len(files), "files hashed")
    print("\n".join(name(p) for p in sorted(files)))


if __name__ == "__main__":
    main()
