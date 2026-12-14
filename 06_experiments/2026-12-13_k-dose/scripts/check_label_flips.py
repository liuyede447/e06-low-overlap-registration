"""Do the non-orthonormal stored rotations change any 15 deg / 0.30 m label? Development pools with poses
(false-consensus g0_refined), labels with the stored trans_gt versus its nearest rotation. Usage: python -I scripts/check_label_flips.py"""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[1]; E = H.parent; R = E.parent
def good(T, G):
    Rr = np.einsum("nji,jk->nik", T[:, :3, :3], G[:3, :3])
    ang = np.degrees(np.arccos(np.clip((np.trace(Rr, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return (ang <= 15) & (np.linalg.norm(T[:, :3, 3] - G[:3, 3], axis=1) <= .3), ang
def polar(G):
    U, _, Vt = np.linalg.svd(G[:3, :3]); T = G.copy(); T[:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt; return T
flips, pools_flipped, cand, near = 0, 0, 0, []
for f in sorted((E / "2026-12-12_false-consensus/results/splits").glob("*.npz")):
    with np.load(f) as z: T1 = z["g0_refined"].astype(float)
    G = np.load(R / "04_data/processed/dev_fpfh" / f.name)["trans_gt"].astype(float)
    a, angA = good(T1, G); b, angB = good(T1, polar(G))
    cand += len(T1); n = int((a != b).sum()); flips += n; pools_flipped += n > 0
    m = np.abs(angA - 15) < 1; near += list(np.abs(angA - angB)[m])
out = {"pools": 653, "candidates": cand, "label_flips": flips, "pools_with_a_flip": pools_flipped,
       "abs_angle_change_deg_for_candidates_within_1deg_of_15": {"n": len(near), "median": float(np.median(near)) if near else None, "max": float(np.max(near)) if near else None}}
(H / "results/check_label_flips.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); print(json.dumps(out, indent=1))
