"""Judgement of the generator transfer test. Rules: results/transfer/plan.md. Usage: python scripts/transfer_report.py"""
import json
import sys

import numpy as np

from make_split import space
from pool_selection import NAMES, ROOT, RUN, compare, feats, fit, load
from supplement import arrays, masked, train_dense, train_hard

SOURCES = ("sc2", "ransac", "ransac_b", "ransac_c")  # the last two are further seeds, reported only


def stored(split, n):
    R = []
    for p in sorted((ROOT / f"results/transfer/{split}").glob("*.npz")):
        with np.load(p) as z:
            R.append({k: z[k] for k in z.files} | {"id": p.stem})
    assert len(R) == n, f"{split}: {len(R)} of {n} pairs"
    for r in R:
        r["scene"], r["lo"] = str(r["scene"]), str(r["dataset"]).endswith("lo")
    return R


def choose(r, s, w, wd, ph):
    """Correctness of every selection rule on the refined candidates of one pair."""
    b, e, ok = r[s + "_bij"], r[s + "_e"], r[s + "_ok1"]
    X = feats(b, e, NAMES)
    H, okh = masked({"X": X, "conflict": e[:, 2] + e[:, 7], "ok": ok}, ph[0])
    fixed, _ = masked({"X": X, "conflict": e[:, 2] + e[:, 7], "ok": ok}, ph[0])
    svc = r[s + "_svc1"] if r[s + "_svc1"].any() else np.ones(len(ok), bool)
    return {"frozen": ok[(X @ w).argmax()], "hard": okh[(H @ ph[1]).argmax()], "hard_fixed": okh[(fixed @ w[:2]).argmax()], "svc": ok[np.where(svc, b, -1).argmax()], "support": ok[b.argmax()], "two": ok[(X[:, 1:] @ wd).argmax()],
            "native": r[s + "_native_ok"][1], "native_raw": r[s + "_native_ok"][0], "pool_raw": r[s + "_pool_ok"], "pool_384": r[s + "_ok384"], "pool_72": ok.any()}


def main():
    D = [r for r in load(RUN) if r["dataset"] == "dev_lo"]
    AD, sd = [arrays(r) for r in D], np.array([r["scene"] for r in D])
    w0 = np.array([json.loads((ROOT / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"][n] for n in NAMES])
    par = {"V1": (w0, train_dense(AD), train_hard(AD))}
    for s in np.unique(sd):
        tr = [AD[i] for i in np.flatnonzero(sd != s)]
        par[s] = (fit([a["X"] for a in tr], [a["ok"] for a in tr]), train_dense(tr), train_hard(tr))
    own = {"dev": {r["id"]: r for r in load(RUN)}, "v1": {r["id"]: r for r in load("v1")}}
    res = {}
    for split, n in (("dev", 1331), ("v1", 1313)):
        R = stored(split, n)
        sc, lo = np.array([r["scene"] for r in R]), np.array([r["lo"] for r in R])
        sp = np.array([space(x) for x in sc])
        p = lambda r: par["V1" if split == "v1" else r["scene"]]
        o = np.array([own[split][r["id"]]["main_ok1"][(feats(own[split][r["id"]]["main_bij"], own[split][r["id"]]["main_e"], NAMES) @ p(r)[0]).argmax()] for r in R], float)
        res[split] = {"own_generator": {"lo": round(100 * o[lo].mean(), 2), "hi": round(100 * o[~lo].mean(), 2)}}
        for s in SOURCES:
            C = [choose(r, s, *p(r)) for r in R]
            H = {k: np.array([c[k] for c in C], float) for k in C[0]}
            cmp = lambda k, m: compare(H["frozen"][m], H[k][m], sc[m]) | {"ci95_space": compare(H["frozen"][m], H[k][m], sp[m])["ci95_scene"]}
            t = {"recall": {k: {"lo": round(100 * v[lo].mean(), 2), "hi": round(100 * v[~lo].mean(), 2)} for k, v in H.items()},
                 "lo_minus": {k: cmp(k, lo) for k in ("native", "hard", "hard_fixed", "svc", "support", "two")}, "hi_minus": {k: cmp(k, ~lo) for k in ("native", "hard", "support")},
                 "lo_minus_own_generator": compare(H["frozen"][lo], o[lo], sc[lo]), "chosen_when_available_lo": {k: round(100 * H[k][lo & (H["pool_72"] > 0)].mean(), 2) for k in ("frozen", "hard", "hard_fixed", "svc", "support", "two")},
                 "median_pool": float(np.median([r[s + "_n_pool"] for r in R])), "fewer_than_72": int(sum(len(r[s + "_ok1"]) < 72 for r in R)), "median_ms": round(float(np.median([r[s + "_ms"] for r in R])), 1),
                 "by_scene_lo": {v: [int((lo & (sc == v)).sum()), round(100 * H["native"][lo & (sc == v)].mean(), 1), round(100 * H["frozen"][lo & (sc == v)].mean(), 1)] for v in np.unique(sc[lo])}}
            floor = lambda c: min(c["ci95"][0], c["ci95_scene"][0], c["ci95_space"][0])
            c, g = t["lo_minus"], t["hi_minus"]
            u = np.unique(sp[lo])
            t["spaces_lo"] = len(u)
            t["worst_without_one_space"] = {k: round(min(100 * (H["frozen"] - H[k])[lo & (sp != v)].mean() for v in u), 2) for k in ("native", "hard", "support")}
            t["transfers"] = bool(c["native"]["delta_pp"] >= 3 and floor(c["native"]) > 0 and floor(c["support"]) > 0 and g["native"]["delta_pp"] >= -0.5)
            t["soft_beats_hard"] = bool(floor(c["hard"]) > 0 and g["hard"]["delta_pp"] >= -0.5)
            t["empty_pools"] = int(sum(r[s + "_n_pool"] == 0 for r in R))
            if s == "sc2":
                old = {x["id"]: x["refined"][0] for x in json.loads((ROOT / f"results/baselines_official/{split}/rows.json").read_text(encoding="utf-8"))["rows"]}
                t["native_differs_from_archive"] = int(sum(old[r["id"]] != int(r["sc2_native_ok"][1]) for r in R))
            res[split][s] = t
    (ROOT / "results/transfer/result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda v: v.item()), encoding="utf-8")
    for split in res:
        print("==", split, res[split]["own_generator"])
        for s in SOURCES:
            print("--", s, *(f"\n   {k}: {v}" for k, v in res[split][s].items() if k != "by_scene_lo"))


if __name__ == "__main__":
    main()
