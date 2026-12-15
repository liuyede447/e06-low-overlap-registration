"""Run the frozen FOFS-Reg configuration against official TurboReg (MSE) on the development split only.

Usage (WSL): python scripts/verify_dev.py --out results/dev_verification [--limit N]
See results/dev_timing/plan.md for the decision rule, which was written before the full run.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baselines import TurboRegOfficialOrTorch
from src.datasets import iter_dev_fpfh
from src.fofs_reg import FOFSReg
from src.metrics_stats import is_success, mcnemar_exact_test, paired_bootstrap_ci, pose_errors

SEEDS = [0, 1, 2, 3, 4]


def build():
    c = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
    p = c["descriptor_protocols"]["dev_fpfh"]
    common = {k: p[k] for k in ("tau_length_consis", "num_pivot", "radiu_nms", "tau_inlier")}
    base = TurboRegOfficialOrTorch(max_N=7000, metric_str="MSE", **common)
    if not base.using_cpp:
        raise SystemExit("official turboreg_gpu is required")
    fofs = FOFSReg(max_N=7000, **common, **c["fofs_params"])
    ctrl = FOFSReg(max_N=7000, **common, **c["fofs_params"], use_surface=False)
    runs = {"base": lambda s, d: base(s, d), "ctrl": lambda s, d: ctrl(s, d)}
    runs.update({f"fofs_s{k}": (lambda s, d, k=k: fofs(s, d, seed=k)) for k in SEEDS})
    return runs


def summarise(rows):
    out = {}
    for ds in ("dev_lo", "dev_hi"):
        R = [r for r in rows if r["dataset"] == ds]
        ok = {m: np.array([r["runs"][m]["ok"] for r in R], dtype=bool) for m in R[0]["runs"]}
        cand = np.stack([ok[f"fofs_s{k}"] for k in SEEDS])
        diff = 100.0 * (cand.mean(0) - ok["base"])
        scenes = np.array([r["scene"] for r in R])
        names = sorted(set(scenes))
        rng = np.random.default_rng(2026)
        groups = [diff[scenes == n] for n in names]
        cl = [np.concatenate([groups[i] for i in rng.integers(0, len(names), len(names))]).mean() for _ in range(10000)]
        out[ds] = {
            "n": len(R),
            "rr_base": round(100 * ok["base"].mean(), 2),
            "rr_fofs_by_seed": [round(100 * c.mean(), 2) for c in cand],
            "delta_by_seed_pp": [round(100 * (c.mean() - ok["base"].mean()), 2) for c in cand],
            "mean_delta_pp": round(float(diff.mean()), 2),
            "rr_ctrl_no_surface": round(100 * ok["ctrl"].mean(), 2),
            "bootstrap": paired_bootstrap_ci(ok["base"], cand),
            "mcnemar_by_seed": [mcnemar_exact_test(ok["base"], c) for c in cand],
            "scene_bootstrap_ci95_pp": [round(float(v), 2) for v in np.quantile(cl, [0.025, 0.975])],
            "by_scene": {n: {"n": len(g), "delta_pp": round(float(g.mean()), 2)} for n, g in zip(names, groups)},
        }
    ms = {m: np.array([r["runs"][m]["ms"] for r in rows]) for m in rows[0]["runs"]}
    f = np.concatenate([ms[f"fofs_s{k}"] for k in SEEDS])
    out["time"] = {
        "base_mean_ms": round(float(ms["base"].mean()), 2), "fofs_mean_ms": round(float(f.mean()), 2),
        "base_median_ms": round(float(np.median(ms["base"])), 2), "fofs_median_ms": round(float(np.median(f)), 2),
        "ratio_mean": round(float(f.mean() / ms["base"].mean()), 3),
        "ratio_median": round(float(np.median(f) / np.median(ms["base"])), 3),
        "ctrl_mean_ms": round(float(ms["ctrl"].mean()), 2),
    }
    n, fm = np.array([r["n"] for r in rows]), np.mean([ms[f"fofs_s{k}"] for k in SEEDS], axis=0)
    out["time"]["by_n"] = {
        f"[{a},{b})": {"pairs": int(m.sum()), "base_ms": round(float(ms["base"][m].mean()), 2), "fofs_ms": round(float(fm[m].mean()), 2),
                       "ratio": round(float(fm[m].mean() / ms["base"][m].mean()), 3)}
        for a, b in ((0, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5001)) if (m := (n >= a) & (n < b)).any()
    }
    lo, hi = out["dev_lo"], out["dev_hi"]
    out["decision"] = {
        "1_mean_ge_2_and_all_positive": lo["mean_delta_pp"] >= 2.0 and min(lo["delta_by_seed_pp"]) > 0,
        "2_ci_low_gt_0": lo["bootstrap"]["ci95_low_pp"] > 0,
        "3_mcnemar_4_of_5": sum(m["p_value"] < 0.05 for m in lo["mcnemar_by_seed"]) >= 4,
        "4_dev_hi_ge_minus_0.5": hi["mean_delta_pp"] >= -0.5,
        "5_time_ratio_le_1.4": out["time"]["ratio_mean"] <= 1.4,
    }
    out["decision"] = {k: bool(v) for k, v in out["decision"].items()}
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--limit", type=int)
    a.add_argument("--summarise-only", action="store_true", help="rebuild result.json from an existing predictions.json")
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.summarise_only:
        rows = json.loads((out / "predictions.json").read_text(encoding="utf-8"))
    else:
        rows = evaluate(a.limit)
        (out / "predictions.json").write_text(json.dumps(rows), encoding="utf-8")
    files = ["configs/default.json", "scripts/verify_dev.py", *sorted(str(f.relative_to(ROOT)) for f in (ROOT / "src").glob("*.py"))]
    res = {"summary": summarise(rows), "sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res["summary"], indent=1, ensure_ascii=False))


def evaluate(limit):
    runs, rows, t0 = build(), [], time.time()
    names = list(runs)
    for i, p in enumerate(iter_dev_fpfh("all", 5000, limit)):
        src, dst = (torch.tensor(p[k], device="cuda") for k in ("kpts_src", "kpts_dst"))
        if i == 0:
            for _ in range(5):
                for f in runs.values():
                    f(src, dst)
        rec = {"pair_id": p["pair_id"], "dataset": p["dataset"], "scene": p["scene"], "n": len(src), "runs": {}}
        for j in range(len(names)):  # rotate the order so no method is always first on a pair
            m = names[(i + j) % len(names)]
            torch.cuda.synchronize()
            t = time.perf_counter()
            T = runs[m](src, dst)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t) * 1000
            re, te = pose_errors(p["trans_gt"], T)
            rec["runs"][m] = {"ok": is_success(re, te), "re": round(re, 4), "te": round(te, 4), "ms": round(ms, 3)}
        rows.append(rec)
        if (i + 1) % 100 == 0:
            print(i + 1, f"{time.time() - t0:.0f}s", flush=True)
    return rows


if __name__ == "__main__":
    main()
