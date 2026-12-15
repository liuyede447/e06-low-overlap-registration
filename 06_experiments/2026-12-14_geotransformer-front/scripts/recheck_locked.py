"""Independent recomputation of the locked addendum from stored poses: numpy only, nothing imported from the project. Usage: python recheck_locked.py"""
import json
from pathlib import Path

import numpy as np

F = Path(__file__).resolve().parents[1] / "results"


def ok(P, G):
    if not np.isfinite(P).all():
        return False
    U, _, V = np.linalg.svd(P[:3, :3].astype(float).T @ G[:3, :3])
    return bool(np.degrees(np.arccos(np.clip((np.trace(U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V) - 1) / 2, -1, 1))) <= 15 and np.linalg.norm(P[:3, 3] - G[:3, 3]) <= 0.3)


R, bad = [], {}
for p in sorted((F / "locked_geotr").glob("*.npz")):
    with np.load(p) as z:
        G = z["truth"]
        r = {"e06": (ok(z["pose"], G), z["ok"]), "raw": (ok(z["geotr_pose"], G), z["geotr_ok"]), "refined": (ok(z["geotr_refined_pose"], G), z["geotr_refined_ok"])}
        r |= {f"b{i}": (ok(z["native_refined_pose"][i], G) and bool(z["native_found"][i]), z["native_refined"][i]) for i in range(6)}
        r["pool"] = (any(ok(T, G) for T in z["T1"]), z["ok1"].any())
        for k, (a, b) in r.items():
            if a != bool(b):
                bad.setdefault(k, []).append(p.stem)
        assert np.abs(z["pose"] - z["T1"][int(z["best"])]).max() < 1e-4, p.name
        R.append([str(z["scene"]), int(z["pair"][0])] + [r[k][0] for k in ("e06", "raw", "refined", "b4", "pool")])
A = np.array([x[2:] for x in R], float)
u, j = np.unique([f"{x[0]}/{x[1]}" for x in R], return_inverse=True)
W = np.random.default_rng(99).multinomial(len(u), np.full(len(u), 1 / len(u)), 20000)
ci = lambda d: np.quantile(100 * (W @ np.bincount(j, d)) / (W @ np.bincount(j)), [0.025, 0.975]).round(2).tolist()
print(len(R), "pairs", len(u), "fragments; label disagreements", bad)
print("recall E06 / GeoTransformer raw / refined / HyperGCT refined / pool", (100 * A.mean(0)).round(2).tolist())
for k, i in (("raw", 1), ("refined", 2), ("HyperGCT refined", 3)):
    d = A[:, 0] - A[:, i]
    print("E06 minus", k, round(100 * d.mean(), 2), ci(d), "wins", int((d > 0).sum()), "losses", int((d < 0).sum()))
