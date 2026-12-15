"""Post-hoc, descriptive: share of E06's correct low-overlap winners with two-way conflict above the hard threshold
on the development split and V1 (stored round2b / v1 archives, frozen weights). Same quantity as v4_posthoc_motion.py.
Usage: OMP_NUM_THREADS=1 python -I scripts/devv1_conflict.py"""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[1]; E = H.parent; F = E / "2026-12-10_candidate-funnel"
sys.path.insert(0, str(F / "scripts"))
from supplement import arrays  # noqa: E402
from round2 import load, feats, NAMES  # noqa: E402
W = json.loads((F / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]; w0 = np.array([W[n] for n in NAMES])
th = json.loads((E / "2026-12-12_scenefun3d-validation/results/result.json").read_text(encoding="utf-8"))["same pool"]["threshold"]
out = {}
for tag, run, ds in (("dev", "round2b", "dev_lo"), ("V1", "v1", "lo")):
    c = []
    for r in load(run):
        if r["dataset"] != ds: continue
        b, e = r["main_bij"][:72].astype(float), r["main_e"][:72].astype(float); ok = arrays(r)["ok"].astype(bool)
        f = int((feats(b, e, NAMES) @ w0).argmax())
        if ok[f]: c.append(e[f, 2] + e[f, 7])
    c = np.array(c)
    out[tag] = {"e06_correct": len(c), "conflict_gt_th": int((c > th).sum()), "share_gt_th": round(float((c > th).mean()), 3),
                "conflict_median": round(float(np.median(c)), 4), "conflict_p90": round(float(np.quantile(c, .9)), 4)}
(H / "results/devv1_conflict.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); print(json.dumps(out))
