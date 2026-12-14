"""Build the inputs of the two locked validation splits with the parameters of dev_fpfh. No registration method is run here.

Usage (WSL): python scripts/prepare_holdout.py
Reads data_split/split.json; writes 04_data/external/predator_holdout (fragments) and 04_data/processed/holdout_{v1,v2}.
"""
import hashlib
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parents[1] / "04_data"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT.parent / "2026-12-09_banditclique-reg/src/tools"))
from extract_dev_fpfh import PARAMS, load_pkl, process


def main():
    pred, split = DATA / "external/predator", json.loads((ROOT / "data_split/split.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((pred / "train_info.pkl").read_bytes()).hexdigest() == split["train_info_sha256"]
    info = load_pkl(pred / "train_info.pkl")
    chosen = {v: [i for s in split[v]["scenes"].values() for b in ("lo", "hi") for i in s[b]] for v in ("V1", "V2")}
    need = sorted({info[k][i] for v in chosen.values() for i in v for k in ("src", "tgt")})
    frag = DATA / "external/predator_holdout"
    with zipfile.ZipFile(pred / "data.zip") as z:
        names = {}
        for n in z.namelist():
            parts = PurePosixPath(n).parts
            if len(parts) >= 3 and n.endswith(".pth"):
                names["/".join(parts[-3:])] = n
        for rel in need:
            out = frag / rel
            assert ".." not in PurePosixPath(rel).parts and out.resolve().is_relative_to(frag.resolve()), rel
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(names[rel]))
    print("fragments", len(need), flush=True)
    for v, ids in chosen.items():
        out = DATA / f"processed/holdout_{v.lower()}"
        out.mkdir(parents=True, exist_ok=False)
        jobs = [(i, str(frag), info["src"][i], info["tgt"][i], info["rot"][i], info["trans"][i], info["overlap"][i], str(out)) for i in ids]
        with ProcessPoolExecutor(max_workers=4) as ex:
            stats = sorted(ex.map(process, jobs, chunksize=4), key=lambda r: r["idx"])
        ir, lo = np.array([s["inlier_ratio"] for s in stats]), np.array([s["overlap"] <= 0.3 for s in stats])
        summary = {"split": v, "params": PARAMS, "n_pairs": len(stats), "n_lo": int(lo.sum()), "n_hi": int((~lo).sum()),
                   "median_n_corr": float(np.median([s["n_corr"] for s in stats])), "median_inlier_ratio_lo": float(np.median(ir[lo])),
                   "median_inlier_ratio_hi": float(np.median(ir[~lo])),
                   "files_sha256": hashlib.sha256("".join(hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.npz"))).encode()).hexdigest(), "pairs": stats}
        (out / "manifest.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        (out / "LOCKED.md").write_text("锁定：方法冻结之前，不得在这里计算任何方法的成绩。规则见 06_experiments/2026-12-10_candidate-funnel/data_split/plan.md。\n", encoding="utf-8")
        print({k: x for k, x in summary.items() if k != "pairs"}, flush=True)


if __name__ == "__main__":
    main()
