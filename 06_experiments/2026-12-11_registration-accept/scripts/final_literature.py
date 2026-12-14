"""Literature-style registration recall (RMSE of ground-truth correspondences <= 0.2 m, Redwood/Predator protocol) for the
final test. Report only, judges nothing: the decision rules stay those of results/v2/plan.md (15 deg / 0.3 m).

Usage: python scripts/final_literature.py used|locked
Reads results/final/{part}_{kind}/*.npz and the 3DLoMatch gt.log / gt.info shipped with HyperGCT (05_code/third_party).
Only 3DLoMatch pairs: the 3DMatch gt.info files are not available locally, so 3DMatch keeps the plan's metric only.
Every stored ground truth is first checked against gt.log; a mismatch stops the script.
Revised after the Antigravity review (mailbox [5]): recall is reported both over all pairs and over non-consecutive pairs only
(the benchmark utilities count only j - i > 1), and pairs whose gt.info has a zero first element are skipped and listed.
Written 2026-12-14, before the locked scenes were read.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parents[1]
F = HERE / "results/final"
BENCH = HERE.parents[1] / "05_code/third_party/HyperGCT/benchmarks"
NATIVE = ("turbo_IN", "turbo_MAE", "turbo_MSE", "sc2pcr", "hypergct", "line")
ERR2 = 0.2 ** 2


def blocks(path, rows):
    """{(i, j): matrix} from a Redwood .log (rows=4) or .info (rows=6) file."""
    L = [l.split() for l in path.read_text().splitlines() if l.strip()]
    return {(int(L[k][0]), int(L[k][1])): np.array(L[k + 1:k + 1 + rows], dtype=float) for k in range(0, len(L), rows + 1)}


def rmse2(est, gt, info):
    """computeTransformationErr of the Predator/SC2-PCR benchmark utilities, on inv(gt) @ est."""
    d = np.linalg.inv(gt) @ est
    q = Rotation.from_matrix(d[:3, :3]).as_quat()          # x, y, z, w
    q = q if q[3] >= 0 else -q
    e = np.concatenate([d[:3, 3], q[:3]])
    return float(e @ info @ e / info[0, 0])


def main(part):
    gt, out = {}, {}
    for kind in ("fpfh", "fcgf", "predator"):
        files = sorted((F / f"{part}_{kind}").glob("*.npz"))
        if not files:
            continue
        rows, worst, zero_info = [], 0.0, []
        for p in files:
            with np.load(p) as z:
                if str(z["dataset"]) != "lo":
                    continue
                bench = "3DLoMatch"
                s, (a, b) = str(z["scene"]), map(int, z["pair"])
                if (bench, s) not in gt:
                    gt[bench, s] = blocks(BENCH / bench / s / "gt.log", 4), blocks(BENCH / bench / s / "gt.info", 6)
                a, b = (a, b) if (a, b) in gt[bench, s][0] else (b, a)   # the archive names pairs in either order
                G, I = gt[bench, s][0][a, b], gt[bench, s][1][a, b]
                assert np.abs(G - z["truth"]).max() < 5e-3 or np.abs(np.linalg.inv(G) - z["truth"]).max() < 5e-3, p.name
                if np.abs(G - z["truth"]).max() >= 5e-3:
                    raise SystemExit(f"{p.name}: stored truth is the inverse of gt.log; convention must be fixed before use")
                worst = max(worst, float(np.abs(G - z["truth"]).max()))
                if I[0, 0] == 0:
                    zero_info.append(f"{s}/{a}-{b}")
                    continue
                poses = {"frozen": z["pose"].astype(float), "regscorer": z["T1"][int(z["reg"].argmax())].astype(float)}
                for i, n in enumerate(NATIVE):
                    poses[f"{n}_raw"], poses[f"{n}_refined"] = z["native_pose"][i].astype(float), z["native_refined_pose"][i].astype(float)
                ok = {k: bool(np.isfinite(T).all()) and rmse2(T, G, I) <= ERR2 for k, T in poses.items()}
                rows.append({"bench": bench, "scene": s, "nonconsecutive": b - a > 1 or a - b > 1, **ok})
        assert worst < 5e-3, f"stored ground truth differs from gt.log by {worst}"
        res = {}
        for bench in ("3DLoMatch",):
            q = [r for r in rows if r["bench"] == bench]
            if not q:
                continue
            keys = [k for k in q[0] if k not in ("bench", "scene", "nonconsecutive")]
            scenes = sorted({r["scene"] for r in q})
            def rr(q):
                return {"pairs": len(q),
                        "pooled_rr": {k: round(100 * np.mean([r[k] for r in q]), 2) for k in keys},
                        "scene_mean_rr": {k: round(100 * np.mean([np.mean([r[k] for r in q if r["scene"] == s]) for s in scenes]), 2) for k in keys}}
            res[bench] = {"all_pairs": rr(q), "nonconsecutive_pairs": rr([r for r in q if r["nonconsecutive"]])}
        out[kind] = res | {"max_gt_difference": worst, "skipped_zero_info": zero_info}
        for bench, x in res.items():
            for part_name, r in x.items():
                print(kind, bench, part_name, r["pairs"], "frozen", r["pooled_rr"]["frozen"], "scene-mean", r["scene_mean_rr"]["frozen"],
                      "best other", max((float(v), k) for k, v in r["pooled_rr"].items() if k != "frozen"), flush=True)
        print(kind, "skipped (gt.info first element 0):", zero_info, flush=True)
    (F / f"literature_{part}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
