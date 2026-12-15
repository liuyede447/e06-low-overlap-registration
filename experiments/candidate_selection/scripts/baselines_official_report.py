"""Compare the frozen method with the official SC2-PCR family. Rules: results/baselines_official/plan.md. Usage: python scripts/baselines_official_report.py"""
import json

import numpy as np

from make_split import space
from pool_selection import CONTROLS, NAMES, ROOT, RUN, candidates, compare, load

OUT = ROOT / "results/baselines_official"


def main():
    w = json.loads((ROOT / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]
    res, best = {}, None
    for split, folder, lo_name in (("dev", RUN, "dev_lo"), ("v1", "v1", "lo")):
        B = json.loads((OUT / split / "rows.json").read_text(encoding="utf-8"))
        R, by = load(folder), {r["id"]: r for r in B["rows"]}
        assert len(R) == len(by) == len(B["rows"]) and all(str(r["id"]) in by and by[str(r["id"])]["dataset"] == r["dataset"] for r in R)
        rows = [by[str(r["id"])] for r in R]
        if split == "v1":
            h = np.array([r["main_ok1"][int(r["main_best"])] for r in R], float)
        else:  # frozen weights; in-sample on the development split
            h = np.array([ok[(X @ np.array([w[n] for n in NAMES])).argmax()] for X, ok in (candidates(r, "main", NAMES) for r in R)], float)
        line = np.array([r["ctl_ok1"][CONTROLS.index("line_fine")] for r in R], float)
        sc, lo = np.array([r["scene"] for r in R]), np.array([r["dataset"] == lo_name for r in R])
        M = {f"{m}_{v}": np.array([r[v][i] for r in rows], float) for i, m in enumerate(B["methods"]) for v in ("raw", "refined")}
        if best is None:
            best = max((m for m in B["methods"]), key=lambda m: M[m + "_refined"][lo].mean())
        rr = lambda x: [round(100 * float(x[lo].mean()), 2), round(100 * float(x[~lo].mean()), 2)]
        res[split] = {"lo_hi": {"method": rr(h), "line_fine_refined": rr(line), **{k: rr(x) for k, x in M.items()}}, "no_pose": {m: sum(1 - r["found"][i] for r in rows) for i, m in enumerate(B["methods"])}}
        for name, m in (("lo", lo), ("hi", ~lo)):
            x = compare(h[m], M[best + "_refined"][m], sc[m])
            if split == "v1":
                x["ci95_space"] = compare(h[m], M[best + "_refined"][m], np.array([space(s) for s in sc[m]]))["ci95_scene"]
            res[split][f"method_minus_{best}_refined_{name}"] = x
    res["best_on_dev"] = best
    (OUT / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
