"""Judge the single V1 run against results/v1/plan.md. Usage: python scripts/v1_report.py

The result of the method is the choice it made online (main_best); nothing is refitted on V1.
"""
import hashlib
import json
import re

import numpy as np

from make_split import space
from pool_selection import CONTROLS, NAMES, ROOT, RUN, VARIANTS, candidates, compare, fit, load

DATA = ROOT.parents[1] / "04_data"
SAME_SERIES = re.compile(r"^(bundlefusion-|7-scenes-|rgbd-scenes-v2-|sun3d-harvard|analysis-by-synthesis-)")  # series that also supplied development scenes


def main():
    out = ROOT / "results/v1"
    assert (out / "DONE").exists(), "the run is not complete"
    assert not list((out / "pairs").glob("*.partial"))
    frozen = hashlib.sha256((ROOT / "results/freeze.json").read_bytes()).hexdigest()
    w0 = json.loads((ROOT / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"]
    M = json.loads((DATA / "processed/holdout_v1/manifest.json").read_text(encoding="utf-8"))
    split = json.loads((ROOT / "data_split/split.json").read_text(encoding="utf-8"))["V1"]["scenes"]
    truth = {i: (s, b) for s, x in split.items() for b in ("lo", "hi") for i in x[b]}
    R, D = load("v1"), [r for r in load(RUN) if r["dataset"] == "dev_lo"]
    assert len(R) == M["n_pairs"] and {int(r["id"]) for r in R} == set(truth)
    assert all((r["scene"], r["dataset"]) == truth[int(r["id"])] and str(r["freeze"]) == frozen for r in R), "label or freeze mismatch"
    sc, lo = np.array([r["scene"] for r in R]), np.array([r["dataset"] == "lo" for r in R])
    assert (lo.sum(), (~lo).sum()) == (M["n_lo"], M["n_hi"])
    sp = np.array([space(s) for s in sc])

    h = np.array([r["main_ok1"][int(r["main_best"])] for r in R], float)
    offline = [candidates(r, "main", NAMES) for r in R]
    differ = sum(int((X @ np.array([w0[n] for n in NAMES])).argmax()) != int(r["main_best"]) for r, (X, _) in zip(R, offline))

    def variant(var, names, svc=None):
        w = fit(*zip(*[candidates(r, var, names, svc) for r in D]))  # development pairs only
        C = [candidates(r, var, names, svc) for r in R]
        return np.array([ok[(X @ w).argmax()] for X, ok in C], float)

    V = {k: variant(*v) for k, v in VARIANTS.items()}
    ctl = {f"{n}_{t}": np.array([r["ctl_ok" + k][i] for r in R], float) for i, n in enumerate(CONTROLS) for k, t in (("0", "raw"), ("1", "refined"))}
    line, pp = ctl["line_fine_refined"], lambda x, y, m: 100 * float((x[m] - y[m]).mean())
    rr = lambda x: {"lo": round(100 * float(x[lo].mean()), 2), "hi": round(100 * float(x[~lo].mean()), 2)}
    both = lambda x, y, m: {k: v for k, v in compare(x[m], y[m], sc[m]).items() if k != "without_heads"} | {"ci95_space": compare(x[m], y[m], sp[m])["ci95_scene"]}
    cmp = lambda x, y: {"lo": both(x, y, lo), "hi": both(x, y, ~lo)}
    e = 100 * (h - line)[lo]
    low = float(np.quantile(e[np.random.default_rng(2026).integers(0, len(e), (10000, len(e)))].mean(1), 0.025))
    far = lo & np.array([not SAME_SERIES.match(s) for s in sc])
    timing = json.loads((out / "timing.json").read_text(encoding="utf-8")) if (out / "timing.json").exists() else None
    if timing:
        assert timing["freeze"] == frozen and timing["split"] == "V1" and timing["pairs"] == len(R) and timing["turbo_backend"] == "C++"
    J = {"1_lo_gain_ci_low": low, "wording_lo_gain_space_ci_low": compare(h[lo], line[lo], sp[lo], 12)["ci95_scene"][0], "2_hi_vs_turbo_raw_pp": pp(h, ctl["turbo_raw"], ~lo), "2_hi_vs_turbo_refined_pp": pp(h, ctl["turbo_refined"], ~lo), "3_time_ratio": timing["ratio_exact"] if timing else None}
    J["pass"] = None if timing is None else bool(low > 0 and min(J["2_hi_vs_turbo_raw_pp"], J["2_hi_vs_turbo_refined_pp"]) >= -0.5 and J["3_time_ratio"] <= 1.4)
    res = {"judgement": J, "n": {"lo": int(lo.sum()), "hi": int((~lo).sum()), "scenes": len(set(sc)), "spaces": len(set(sp))}, "offline_choice_differs": int(differ),
           "method": rr(h), "controls": {k: rr(x) for k, x in ctl.items()}, "pool": rr(np.array([r["main_ok1"].any() for r in R], float)),
           **{f"method_minus_{k}": cmp(h, ctl[k]) for k in ("line_fine_refined", "line72_refined", "svc_fine_refined", "turbo_raw", "turbo_refined")},
           "variants": {k: rr(x) | {"method_minus": both(h, x, lo)} for k, x in V.items()},
           "other_series_lo": {"n": int(far.sum()), "scenes": len(set(sc[far])), "method": round(100 * float(h[far].mean()), 2), "line": round(100 * float(line[far].mean()), 2), "method_minus_line": both(h, line, far)},
           "by_scene_lo": {s: [int((lo & (sc == s)).sum())] + [round(100 * float(x[lo & (sc == s)].mean()), 1) for x in (h, line, ctl["turbo_raw"])] for s in np.unique(sc[lo])},
           "by_scene_hi": {s: [int((~lo & (sc == s)).sum())] + [round(100 * float(x[~lo & (sc == s)].mean()), 1) for x in (h, line, ctl["turbo_raw"])] for s in np.unique(sc[~lo])}, "timing": timing}
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
