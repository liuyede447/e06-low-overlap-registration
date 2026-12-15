"""Compare the frozen method with MAC (official basic Python version) and TEASER++. Rules: results/baselines_official/plan_mac_teaser.md.

Usage (WSL): python scripts/baselines_mac_teaser_report.py
"""
import json

import numpy as np

from baselines_mac_teaser import KEYS, NAMES
from make_split import space
from pool_selection import CONTROLS, ROOT, RUN, candidates, compare, load
from pool_selection import NAMES as TERMS

OUT = ROOT / "results/baselines_official"


def main():
    w = json.loads((ROOT / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]
    res = {}
    for split, folder, lo_name in (("dev", RUN, "dev_lo"), ("v1", "v1", "lo")):
        B = [json.loads(x) for x in (OUT / f"mac_teaser_{split}/rows.jsonl").read_text(encoding="utf-8").splitlines()]
        R, by = load(folder), {str(r["id"]): r for r in B}
        assert len(R) == len(by) == len(B) and all(by[str(r["id"])]["dataset"] == r["dataset"] for r in R)
        rows = [by[str(r["id"])] for r in R]
        S = json.loads((OUT / split / "rows.json").read_text(encoding="utf-8"))  # the official SC2-PCR run on the same pairs
        sby = {str(r["id"]): r for r in S["rows"]}
        sc2 = np.array([sby[str(r["id"])]["refined"][S["methods"].index("sc2pcr")] for r in R], float)
        if split == "v1":
            h = np.array([r["main_ok1"][int(r["main_best"])] for r in R], float)
        else:  # frozen weights; in-sample on the development split
            h = np.array([ok[(X @ np.array([w[n] for n in TERMS])).argmax()] for X, ok in (candidates(r, "main", TERMS) for r in R)], float)
        line = np.array([r["ctl_ok1"][CONTROLS.index("line_fine")] for r in R], float)
        sc, lo = np.array([r["scene"] for r in R]), np.array([r["dataset"] == lo_name for r in R])
        rr = lambda x: [round(100 * float(x[m].mean()), 2) for m in (lo, ~lo)]

        def diff(a, b, m):
            x = compare(a[m], b[m], sc[m])
            if split == "v1":
                x["ci95_space"] = compare(a[m], b[m], np.array([space(s) for s in sc[m]]))["ci95_scene"]
            return x

        z = res[split] = {"n_lo_hi": [int(lo.sum()), int((~lo).sum())], "recall_lo_hi": {"method": rr(h), "line_fine_refined": rr(line), "sc2pcr_refined": rr(sc2)}, "runs": {}, "differences": {}}
        for m, name in enumerate(NAMES):
            raw, ref, found = (np.array([r[v][m] for r in rows], float) for v in ("raw", "refined", "found"))
            z["recall_lo_hi"] |= {name + "_raw": rr(raw), name + "_refined": rr(ref)}
            if name == "mac_basic_unrefined":
                z["differences"]["mac_basic_minus_unrefined_lo"] = diff(np.array([r["refined"][0] for r in rows], float), ref, lo)
                continue
            ok = found > 0
            for part, p in (("lo", lo), ("hi", ~lo)):
                info = [r[KEYS[m]] for r, q in zip(rows, p) if q]
                st, t = [x["status"] for x in info], [x["total_s"] for x in info]
                z["runs"][f"{name}_{part}"] = {"status": {x: st.count(x) for x in sorted(set(st))}, "no_usable_pose": int((p & ~ok).sum()), "over_30_s": sum(x > 30 for x in t),
                                               "seconds_median_p90_max": [round(float(np.quantile(t, q)), 2) for q in (0.5, 0.9, 1)], "refined_recall_if_pose": round(100 * float(ref[p & ok].mean()), 2)}
                z["differences"][f"method_minus_{name}_refined_{part}"] = diff(h, ref, p)
                if (p & ~ok).any():
                    z["differences"][f"method_minus_{name}_refined_{part}_if_pose"] = diff(h, ref, p & ok)
            z["differences"][f"{name}_minus_sc2pcr_refined_lo"] = diff(ref, sc2, lo)
    (OUT / "mac_teaser_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
