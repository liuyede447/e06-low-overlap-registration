"""Post-hoc, descriptive: conflict of E06's correct winners vs camera motion on V4 (reads v4_pairs from the npz files).
Usage: OMP_NUM_THREADS=1 python -I scripts/v4_posthoc_motion.py"""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[1]; E = H.parent; V4 = E / "2026-12-12_scenefun3d-validation/results"
th = json.loads((V4 / "result.json").read_text(encoding="utf-8"))["same pool"]["threshold"]
out = {}
for band in ("lo", "hi"):
    c, mv = [], []
    for p in sorted((V4 / "pairs").glob("*.npz")):
        with np.load(p) as z:
            if str(z["dataset"]) != band or not bool(z["ok"]): continue
            e = z["e"].astype(float); f = int(z["best"]); c.append(e[f, 2] + e[f, 7]); mv.append(float(z["motion_m"]))
    c, mv = np.array(c), np.array(mv)
    res = {"e06_correct": len(c), "conflict_gt_th": int((c > th).sum()), "share_gt_th": round(float((c > th).mean()), 3),
           "conflict_median": round(float(np.median(c)), 4), "conflict_p90": round(float(np.quantile(c, .9)), 4)}
    for name, m in (("motion<=1m", mv <= 1), ("motion>1m", mv > 1)):
        res[name] = {"n": int(m.sum()), "share_gt_th": round(float((c[m] > th).mean()), 3), "conflict_median": round(float(np.median(c[m])), 4)}
    out[band] = res
(H / "results/v4_posthoc_motion.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); print(json.dumps(out))
