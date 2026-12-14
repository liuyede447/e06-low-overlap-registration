"""Independent recomputation of the final test from stored poses. Imports nothing from this project: numpy and scipy only.

python scripts/recheck_final.py used|locked
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

F = Path(__file__).resolve().parents[1] / "results"
part, rule = sys.argv[1], json.loads((F / "v2/freeze.json").read_text())["rules"]


def right(P, G):
    P = np.asarray(P, float).reshape(-1, 4, 4)
    a = np.degrees((Rotation.from_matrix(P[:, :3, :3]).inv() * Rotation.from_matrix(G[:3, :3])).magnitude())
    return (a <= 15) & (np.linalg.norm(P[:, :3, 3] - G[:3, 3], axis=1) <= 0.3)


for kind in ("fpfh", "fcgf", "predator"):
    Z = [dict(np.load(p)) for p in sorted((F / f"final/{part}_{kind}").glob("*.npz"))]
    if not Z:
        continue
    low = np.array([str(z["dataset"]) == "lo" for z in Z])
    ok = np.array([right(z["pose"], z["truth"])[0] for z in Z])
    assert np.array_equal(ok, [bool(z["ok"]) for z in Z]), "frozen labels differ"
    for pose, flag in (("native_pose", "native_raw"), ("native_refined_pose", "native_refined")):
        got = np.array([right(z[pose], z["truth"]) & z["native_found"] for z in Z])
        assert np.array_equal(got, [z[flag] for z in Z]), flag
        print(kind, flag, "low / high", *(np.round(100 * got[m].mean(0), 2) for m in (low, ~low)))
    pool = np.array([right(z["T1"], z["truth"])[int(np.argmax(z["reg"]))] for z in Z])
    print(kind, len(Z), "pairs; frozen", *(round(100 * ok[m].mean(), 2) for m in (low, ~low)), " RegScorer on the same poses", *(round(100 * pool[m].mean(), 2) for m in (low, ~low)))
    f = rule["main"]
    X = np.array([[np.log1p(z["cells"]) if k == "lcells" else z[k] for k in f["inputs"]] for z in Z], float)
    c = (X - f["mean"]) / f["std"] @ np.array(f["weights"]) + f["intercept"]
    for what, m in (("low", low), ("high", ~low)):
        a = m & (c >= f["threshold"])
        print(f"   {what}: accepted {a.sum()}/{m.sum()} = {100 * a.sum() / m.sum():.2f}%, wrong {(~ok[a]).sum()} = {100 * (~ok[a]).mean():.2f}%")
    for s in np.unique([str(z["scene"]) for z in Z]):
        m = low & np.array([str(z["scene"]) == s for z in Z])
        print("  ", s[:28], int(m.sum()), "frozen", round(100 * ok[m].mean(), 2))
