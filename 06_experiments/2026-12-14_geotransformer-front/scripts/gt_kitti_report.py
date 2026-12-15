"""KITTI stage 3: descriptive report (plan_kitti.md). Rows and intervals reuse kitti_report.outcomes / compare unchanged.

Usage (WSL, plain venv python): python scripts/gt_kitti_report.py
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
RA = HERE.parent / "2026-12-11_registration-accept"
sys.path.insert(0, str(RA / "scripts"))
import kitti_report as kr  # noqa: E402

E06, GEO = HERE / "results/kitti_e06/geotr", HERE / "results/geotr_kitti"
ZIP = Path(__file__).resolve().parents[3] / "04_data/external/MAC++/kitti_1tok.zip"


def own_errors(R):
    """GeoTransformer's own estimate against the archive pose, in degrees and metres."""
    z, out = zipfile.ZipFile(ZIP), []
    for r in R:
        sub, num = str(r["sub"]), str(r["num"])
        with np.load(GEO / f"{sub}_{num}.npz") as g:
            T, folder = g["own_src_to_tgt"], str(g["folder"])
        G = np.loadtxt(io.BytesIO(z.read(f"{folder}/{num}/fpfh@gtmat.txt")))
        D = np.linalg.inv(G) @ T
        out.append((float(np.degrees(Rotation.from_matrix(D[:3, :3]).magnitude())) if np.isfinite(D).all() else 1e9, float(np.linalg.norm(T[:3, 3] - G[:3, 3])) if np.isfinite(T).all() else 1e9))
    return np.array(out)


def main():
    R = []
    for p in sorted(E06.glob("*.npz")):
        with np.load(p) as z:
            R.append({k: z[k] for k in z.files})
    assert len(R) == 977, len(R)
    sub, grp = np.array([str(r["sub"]) for r in R]), np.array([int(r["group"]) for r in R])
    err = own_errors(R)
    res = {"pairs": {s: int((sub == s).sum()) for s in ("lc0", "lc1", "lc2", "10m")}, "note": "Descriptive (plan_kitti.md). KITTI-LC rows: sequence 08 of the judged check split only."}
    for strict in (False, True):
        H = kr.outcomes(R, strict)
        H["geotr"] = np.array([(e[0] <= 5) and (e[1] <= (0.6 if strict else kr.LIMIT[s])) for e, s in zip(err, sub)], float)
        far, near = np.isin(sub, ["lc1", "lc2"]), sub == "lc0"
        z = res["strict_0.6m" if strict else "usual"] = {"recall": {k: {s: round(100 * float(v[sub == s].mean()), 2) for s in ("lc0", "lc1", "lc2", "10m")} | {"lc_10_30m": round(100 * float(v[far].mean()), 2)} for k, v in H.items()}}
        for tag, m in (("lc_10_30m", far), ("lc_0_10m", near), ("10m", sub == "10m")):
            z[f"frozen_minus_{tag}"] = {k: {q: (round(x, 2) if isinstance(x, float) else [round(y, 2) for y in x] if isinstance(x, list) else x) for q, x in kr.compare(H["frozen"], H[k], grp, m).items()} for k in H if k != "frozen"}
    res["10m_geotransformer_criterion_rre5_rte2"] = {"geotr": round(100 * float(((err[:, 0] < 5) & (err[:, 1] < 2))[sub == "10m"].mean()), 2)}
    (HERE / "results/report_kitti.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k in ("usual", "strict_0.6m"):
        print(k, "recall", json.dumps({m: res[k]["recall"][m] for m in ("frozen", "geotr", "hypergct_refined", "sc2pcr_refined", "hard", "support", "pool72")}))
        print("  frozen minus (10-30 m)", json.dumps({m: (v["delta_pp"], v["ci95_groups"], v["better"], v["worse"]) for m, v in res[k]["frozen_minus_lc_10_30m"].items()}))
    print("10m GeoTransformer criterion", res["10m_geotransformer_criterion_rre5_rte2"])


if __name__ == "__main__":
    main()
