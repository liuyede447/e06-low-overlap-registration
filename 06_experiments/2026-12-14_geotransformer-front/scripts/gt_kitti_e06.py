"""KITTI stage 2: kitti_test.collect (frozen E06 and the KITTI controls, unchanged) on GeoTransformer's correspondences.
Rules: plan_kitti.md. Only the match source and the output folder differ; frozen files are imported, never edited.

Usage (WSL, plain venv python, cwd = 2026-12-11_registration-accept): python .../gt_kitti_e06.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
RA = HERE.parent / "2026-12-11_registration-accept"
sys.path.insert(0, str(RA / "scripts"))
import kitti as kk  # noqa: E402
import kitti_test as kt  # noqa: E402

IN, OUT = HERE / "results/geotr_kitti", HERE / "results/kitti_e06"
CAP = 5000


class GeoKitti(kk.Kitti):
    """The archive pair (clouds, reference pose, labels) with GeoTransformer's matches in place of the archive FPFH matches."""

    def load(self, key, raw=False):
        s, d, X, Y, H, lab = super().load(key, raw)
        folder, num = key
        sub = next(k for k, v in kk.SETS.items() if v == folder) if folder != "kitti_10m_fpfh" else "10m"
        with np.load(IN / f"{sub}_{num}.npz") as g:
            a, b = g["s"].astype(np.float64), g["d"].astype(np.float64)  # metres, source / target, as the archive matches
        if len(a) > CAP:
            j = np.sort(np.random.default_rng(1000 + int(num)).choice(len(a), CAP, replace=False))
            a, b = a[j], b[j]
        f = lambda x: (x @ kk.AXES.T / kk.SCALE).astype(np.float32)  # the unit change of kitti.Kitti.load
        return f(a), f(b), X, Y, H, lab


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S = json.loads((RA / "results/kitti/split.json").read_text())
    group = {(f, n): int(gr) for part in S.values() for _, f, n, gr in part}  # linked-scan groups of the original split (bootstrap units)
    pairs = []
    for p in sorted(IN.glob("*.npz")):
        with np.load(p) as g:
            f, n = str(g["folder"]), str(g["num"])
            pairs.append([str(g["sub"]), f, n, group.get((f, n), 100000 + int(n))])  # KITTI-10m pairs outside the split: own group
    assert len(pairs) == 977, len(pairs)
    (OUT / "split.json").write_text(json.dumps({"geotr": pairs}))
    kt.OUT, kt.Kitti = OUT, GeoKitti
    kt.collect("geotr", None)


if __name__ == "__main__":
    main()
