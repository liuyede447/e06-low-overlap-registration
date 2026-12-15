"""Poses made by f2c.py against the ones 3DMatch ships and against the authors' own output and manual truth. python scripts/check_f2c.py [results/f2c_known]"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from fragments import Sequence, overlap

H = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(H.parent / "2026-12-10_candidate-funnel/scripts")]
sys.path.append(str(H.parent / "2026-12-09_banditclique-reg/src/tools"))
from extract_dev_fpfh import load_pth
from make_split import PRED, SafeUnpickler

num, info = (lambda s: int(s.split("_")[-1][:-4])), []
for f in ("train_info.pkl", "val_info.pkl"):
    d = SafeUnpickler(open(PRED / f, "rb"), encoding="latin1").load()
    info += [(a.split("/")[1], num(a), num(b), float(o), np.asarray(r), np.asarray(t).ravel()) for a, b, o, r, t in zip(d["src"], d["tgt"], d["overlap"], d["rot"], d["trans"])]
angle = lambda R: np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
SIX = ["brown_cogsci_1-brown_cogsci_1", "brown_cs_3-brown_cs3", "harvard_c3-hv_c3_1", "harvard_c5-hv_c5_1", "harvard_c6-hv_c6_1", "mit_dorm_next_sj-dorm_next_sj_oct_30_2012_scan1_erika"]
folder = H / (sys.argv[1] if len(sys.argv) > 1 else "results/f2c_known")
found = sorted(p.stem for p in folder.glob("*.npz"))
total, per, OV = [], {}, []
for p in [folder / f"{s}.npz" for s in found]:
    T = np.load(p)["T"]
    e = []
    for s, a, b, o, r, t in info:
        if s == "sun3d-" + p.stem and 50 * max(a, b) >= len(T):
            e.append((180.0, 99.0, o))  # not covered: counts as bad
        elif s == "sun3d-" + p.stem and not (np.isfinite(T[50 * a]).all() and np.isfinite(T[50 * b]).all()):
            e.append((180.0, 99.0, o))  # no valid pose: counts as bad
        elif s == "sun3d-" + p.stem:
            M = np.linalg.inv(T[50 * b]) @ T[50 * a]
            e.append((angle(M[:3, :3].T @ r), np.linalg.norm(M[:3, 3] - t), o))
    e = np.array(e)
    if len(e):
        for g, m in (("low", e[:, 2] <= .3), ("high", e[:, 2] > .3)):
            if m.any():
                print(p.stem, g, int(m.sum()), "pairs: rotation median/90%/max", *(f"{v:.2f}" for v in np.quantile(e[m, 0], [.5, .9, 1])), "translation", *(f"{v:.3f}" for v in np.quantile(e[m, 1], [.5, .9, 1])), f"beyond 15 deg or 0.3 m: {100 * ((e[m, 0] > 15) | (e[m, 1] > .3)).mean():.1f}%")
    total += e.tolist() if len(e) else []
    per[p.stem] = {"pairs": len(e), "low": int((e[:, 2] <= .3).sum()) if len(e) else 0, "bad_pct": 100 * float(((e[:, 0] > 15) | (e[:, 1] > .3)).mean()) if len(e) else None}
    worst = max(globals().get("worst", 0), ((e[:, 0] > 15) | (e[:, 1] > .3)).mean())
    S = Sequence(H.parents[1] / f"04_data/external/sun3d_known/{p.stem}.zip").use(T)
    F, D = {}, []
    for k in sorted({k for s, a, b, *_ in info if s == "sun3d-" + p.stem for k in (a, b)}):
        f = S.fragment(k)
        if f is not None and len(f[0]) >= 1000:
            F[k] = f
            for root in ("04_data/external/predator_holdout/train", "04_data/external/predator/data/indoor/train"):
                q = H.parents[1] / root / f"sun3d-{p.stem}/cloud_bin_{k}.pth"
                if q.exists():
                    q = load_pth(q)
                    D.append((np.median(cKDTree(f[0]).query(q)[0]), np.median(cKDTree(q).query(f[0])[0]), len(f[0]) / len(q)))
                    break
    if D:
        print("  fragments against shipped, median over", len(D), "fragments: shipped to ours %.3f m, ours to shipped %.3f m, points ratio %.2f" % tuple(np.median(D, 0)))
    O = np.array([(overlap(F[a][0], F[b][0], np.linalg.inv(F[b][1]) @ F[a][1]), o) for s, a, b, o, *_ in info if s == "sun3d-" + p.stem and a in F and b in F])
    if len(O):
        OV += O.tolist()
        print("  overlap: bias %+.3f, mean abs diff %.3f, corr %.3f; %d of %d shipped low pairs are low here" % ((O[:, 0] - O[:, 1]).mean(), np.abs(O[:, 0] - O[:, 1]).mean(), np.corrcoef(O.T)[0, 1], ((O[:, 1] <= .3) & (O[:, 0] > .1) & (O[:, 0] <= .3)).sum(), (O[:, 1] <= .3).sum()), flush=True)
total = np.array(total)
bad = (total[:, 0] > 15) | (total[:, 1] > .3)
r = [bad.mean(), bad[total[:, 2] <= .3].mean(), worst]
import json
ok = r[0] <= .05 and r[1] <= .05 and r[2] <= .10 and found == SIX and all(v["pairs"] > 0 for v in per.values())
if folder.name == "f2c_known":
    (H / "results/check_f2c.json").write_text(json.dumps({"sequences": per, "missing": sorted(set(SIX) - set(found)), "pairs": len(total), "bad_pct": {"all": 100 * r[0], "low": 100 * r[1], "worst_sequence": 100 * r[2]}, "median_translation_m": float(np.median(total[:, 1])), "overlap_against_published": {"pairs": len(OV), "mean_abs_diff": float(np.abs(np.diff(np.array(OV), axis=1)).mean()), "corr": float(np.corrcoef(np.array(OV).T)[0, 1]), "published_low": int((np.array(OV)[:, 1] <= .3).sum()), "of_them_low_here": int(((np.array(OV)[:, 1] <= .3) & (np.array(OV)[:, 0] > .1) & (np.array(OV)[:, 0] <= .3)).sum())}, "accepted": bool(ok)}, indent=1))
print("ALL", len(total), "pairs; bad: all %.2f%%, low overlap %.2f%%, worst sequence %.2f%%" % tuple(100 * np.array(r)), "| median translation %.3f m" % np.median(total[:, 1]), "| accepted:", ok, "| sequences", len(found), "of 6")
