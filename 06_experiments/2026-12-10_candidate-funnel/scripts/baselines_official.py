"""Official SC2-PCR and SC2-PCR++ on the pairs used by the other baselines. Plan: results/baselines_official/plan.md.

Usage (WSL): python scripts/baselines_official.py --split dev|V1 [--limit N]
"""
import argparse
import importlib
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "scripts"), str(HERE.parent / "2026-12-09_banditclique-reg/src/tools")]
from collect import DATA, DEV, good, iter_dev_fpfh, load_pth
from dense import Surface, refine
from extract_dev_fpfh import fpfh, load_pth as load_pth64
from method import Config, normals

CODE = HERE.parents[1] / "05_code/third_party"


def official(repo, config):
    """The Matcher class of an official repository, built with one of its own configuration files."""
    own = ("SC2_PCR", "common", "utils")
    drop = lambda: [sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in own]
    drop()
    sys.path.insert(0, str(CODE / repo))
    cls = importlib.import_module("SC2_PCR").Matcher
    assert Path(sys.modules["SC2_PCR"].__file__).parent == CODE / repo
    sys.path.pop(0)
    drop()
    c = json.loads((CODE / repo / "config_json" / config).read_text())
    names = ["inlier_threshold", "num_node", "use_mutual", "d_thre", "num_iterations", "ratio", "nms_radius", "max_points", "k1", "k2", "FS_TCD_thre", "relax_match_num", "NS_by_IC"]
    return cls(**{k: c[k] for k in names if k in c})


@lru_cache(maxsize=400)
def features(path):
    p, f = fpfh(load_pth64(path))
    return p.astype(np.float32), f, f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-6)


def locate(a, b):
    """Index in b of every row of a; rows of b are distinct."""
    idx = {r.tobytes(): i for i, r in enumerate(b)}
    return np.array([idx[r.tobytes()] for r in a])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "V1"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cfg, names = Config(), ["sc2pcr", "sc2pcr_pp", "sc2pcr_pp_match"]
    sc2, pp = official("SC2-PCR", "config_3DMatch.json"), official("SC2-PCR-plusplus", "config_3DMatch_FPFH.json")
    relax = pp.relax_match_num

    def dev():
        for i, q in enumerate(iter_dev_fpfh("all", 5000, a.limit)):
            k = q["pair_id"].split("/")[1]
            yield k, q, DATA / f"processed/dev_fpfh/{k}.npz", DATA / "external/predator/data/indoor", {"scene": q["scene"], "dataset": q["dataset"]}, i

    def holdout():
        from holdout import read_pair, release
        assert (HERE / "results/v1/result.json").exists(), "the V1 judgement comes first"
        for p in release("V1")[1][:a.limit]:
            q, _, _, meta = read_pair(p)
            yield p.stem, q, p, DATA / "external/predator_holdout", meta, int(p.stem)

    def select(near, seeds, src, s, d):
        T = pp.select_best_trans(seeds, src, *near, s, d)
        return None if T is None else pp.post_refinement(T, s, d, 20)

    rows, t0 = [], time.time()
    for k, q, npz, root, meta, i in (dev() if a.split == "dev" else holdout()):
        with np.load(npz) as z:
            paths, full_src, full_dst = [root / str(z[v]) for v in ("src", "tgt")], z["kpts_src"], z["kpts_dst"]
        (ps, rs, fs), (pt, rt, ft) = (features(p) for p in paths)
        j, own = locate(q["kpts_src"], ps), locate(q["kpts_dst"], pt)
        assert np.array_equal(ps, full_src) and np.array_equal(full_dst[j], pt[own]), f"{k}: correspondences not reproduced"
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=DEV)[None]
        s, d, G, T, ms = t(q["kpts_src"]), t(q["kpts_dst"]), torch.tensor(q["trans_gt"], dtype=torch.float64, device=DEV), [], []
        u, v = (torch.tensor(x, dtype=torch.float64, device=DEV) for x in (rs[j], rt))
        near, kept = torch.cat([torch.cdist(x, v).min(1).values for x in u.split(1000)]), (u - v[own]).norm(dim=1)
        assert float((kept - near).max()) < 1e-3, f"{k}: the stored matches are not the nearest neighbours of the extracted features"
        pp.relax_match_num = min(relax, len(pt))
        with torch.no_grad():
            def timed(f):
                torch.cuda.synchronize()
                tic = time.perf_counter()
                out = f()
                torch.cuda.synchronize()
                ms.append(1e3 * (time.perf_counter() - tic))
                return out
            T.append(timed(lambda: sc2.SC2_PCR(s, d)))
            src, pts, dist, s2, d2 = timed(lambda: pp.match_pair(s, t(pt), t(fs[j]), t(ft)))
            T.append(timed(lambda: select((pts, dist), pp.SC2_PCR(s, d)[0], src, s, d)))
            T.append(timed(lambda: select((pts, dist), pp.SC2_PCR(s2, d2)[0], src, s2, d2)))
        found = np.array([x is not None and bool(torch.isfinite(x).all()) for x in T])
        P = torch.stack([x[0] if f else torch.eye(4, device=DEV) for x, f in zip(T, found)]).float()
        X, Y = (torch.tensor(load_pth(p), device=DEV) for p in paths)
        g = torch.Generator().manual_seed(i)
        A, B = (Surface(x, normals, n_max=cfg.n_surface, gen=g) for x in (X, Y))
        R = refine(P, A.S[:cfg.n_probe], A.N[:cfg.n_probe], B, steps=cfg.dense_steps)
        rows.append({"id": k, **meta, "raw": (good(P, G) & found).astype(int).tolist(), "refined": (good(R, G) & found).astype(int).tolist(), "found": found.astype(int).tolist(),
                     "same_match": round(float((d2 == d).all(-1).float().mean()), 4), "ms": [round(ms[0], 1), round(ms[1] + ms[2], 1), round(ms[1] + ms[3], 1)]})
        if len(rows) % 100 == 0:
            print(len(rows), round(time.time() - t0), flush=True)
    bins = sorted({r["dataset"] for r in rows})
    res = {"n": {b: sum(r["dataset"] == b for r in rows) for b in bins}, "median_same_match": float(np.median([r["same_match"] for r in rows])), "methods": {}}
    for m, name in enumerate(names):
        res["methods"][name] = {f"{v}_{b}": round(100 * float(np.mean([r[v][m] for r in rows if r["dataset"] == b])), 2) for b in bins for v in ("raw", "refined")}
        res["methods"][name] |= {"no_pose": sum(1 - r["found"][m] for r in rows), "mean_ms": round(float(np.mean([r["ms"][m] for r in rows[20:] or rows])), 1)}
    if a.limit is None:
        out = HERE / f"results/baselines_official/{a.split.lower()}"
        out.mkdir(exist_ok=True)
        (out / "rows.json").write_text(json.dumps({"methods": names, "rows": rows}), encoding="utf-8")
        (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
