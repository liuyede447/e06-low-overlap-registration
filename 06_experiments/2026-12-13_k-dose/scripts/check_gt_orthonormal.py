"""Why the archived truth support differs: is the stored rotation of trans_gt orthonormal, and does the frozen
expanded residual formula (which assumes |Rs| = |s|) reproduce the archived value with that rotation?
Usage: python -I scripts/check_gt_orthonormal.py"""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H / "scripts"))
from k_dose_lib import sub, support
E = H.parent; R = E.parent; F = E / "2026-12-10_candidate-funnel"

def support_expanded(T, s, d, tau=.1):
    """The frozen Residuals formula: r^2 = |s|^2+|d|^2+|t|^2+2t.Rs-2d.t-2d.Rs (exact only for orthonormal R)."""
    Rm, t = T[:3, :3], T[:3, 3]
    r2 = (s ** 2).sum(1) + (d ** 2).sum(1) + t @ t + 2 * (s @ (Rm.T @ t)) - 2 * d @ t - 2 * np.einsum("ni,ij,nj->n", d, Rm, s)
    r = np.sqrt(np.clip(r2, 0, None)); w = np.clip((tau - r) / tau, 0, None) ** 2
    U, inv = np.unique(d, axis=0, return_inverse=True); b = np.zeros(len(U)); np.maximum.at(b, inv.ravel(), w); return float(b.sum())

rows = []
for p in sorted((F / "results/stages/inject").glob("*.npz")):
    with np.load(p) as q: a = float(q["inj_bij"][0]); se = float(q["start_err"][0, 0])
    with np.load(R / "04_data/processed/dev_fpfh" / p.name) as m:
        S, D, G = m["kpts_src"], m["kpts_dst"], m["trans_gt"].astype(float)
    j = sub(len(S), int(p.stem)); s, d = S[j].astype(np.float64), D[j].astype(np.float64)
    dev = float(np.abs(G[:3, :3].T @ G[:3, :3] - np.eye(3)).max())
    rows.append([p.stem, dev, se, a, support(G, s, d), support_expanded(G, s, d)])
x = np.array([r[1:] for r in rows])
ortho_bad = x[:, 0] > 1e-4
out = {"pairs": len(rows), "pairs_with_|RtR-I|>1e-4": int(ortho_bad.sum()),
       "max_|RtR-I|": float(x[:, 0].max()), "self_rotation_error_deg_median_when_bad": float(np.median(x[ortho_bad, 1])) if ortho_bad.any() else None,
       "archived_minus_direct_abs": {"orthonormal_pairs_max": float(np.abs(x[~ortho_bad, 2] - x[~ortho_bad, 3]).max()), "bad_pairs_median": float(np.median(np.abs(x[ortho_bad, 2] - x[ortho_bad, 3]))) if ortho_bad.any() else None},
       "archived_minus_expanded_formula_abs": {"median": float(np.median(np.abs(x[:, 2] - x[:, 4]))), "max": float(np.abs(x[:, 2] - x[:, 4]).max())},
       "direct_minus_archived_sign_on_bad_pairs": {"direct_higher": int((x[ortho_bad, 3] > x[ortho_bad, 2] + .1).sum()), "direct_lower": int((x[ortho_bad, 3] < x[ortho_bad, 2] - .1).sum())},
       "examples": [[r[0], round(r[1], 5), round(r[2], 2), round(r[3], 3), round(r[4], 3), round(r[5], 3)] for r in rows if r[1] > 1e-4][:6]}
(H / "results/check_gt_orthonormal.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); print(json.dumps(out, indent=1))
