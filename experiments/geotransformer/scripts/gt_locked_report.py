"""Locked addendum, stage 3: report and fill the sentences fixed in plan_locked.md. Judges nothing; the case is chosen by rule, not by hand.
Usage (WSL, plain venv python): gt_locked_report.py | gt_locked_report.py sentences   (the second prints the empty templates)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
EARLIER = {"FPFH": 20.11, "FCGF": 14.25, "Predator": 7.07}  # smallest margin over the ten correspondence-based rows on the same 905 pairs (registration-accept/results/final/result.json)
LABEL = {"turbo_IN": "TurboReg (IN)", "turbo_MAE": "TurboReg (MAE)", "turbo_MSE": "TurboReg (MSE)", "sc2pcr": "SC$^2$-PCR", "hypergct": "HyperGCT"}

S = {
    "main_1": r"After these runs we read the same 905 pairs once more, post hoc, with GeoTransformer matches \cite{qin2022geotransformer} and unchanged E06 parameters (Supplementary Section~S9).",
    "main_2": {
        "lead": r"E06 reached @E\%, @D\,pp above GeoTransformer's own pose @V (@G\%; $[@L, @H]$; @W).",
        "zero": r"E06 reached @E\% and GeoTransformer's own pose @V @G\% (@W); the interval of the difference includes zero ($@D$\,pp, $[@L, @H]$), so E06 shows no reliable gain over this matcher's own registration.",
        "behind": r"E06 reached @E\%, @D\,pp below GeoTransformer's own pose @V (@G\%; $[@L, @H]$; @W), so full-scan selection over our candidate pool did worse than this matcher's own registration."},
    "main_2_version": {"refined": ["after the same dense refinement", r"@R\% without it"], "raw": ["before dense refinement", r"@R\% after it"]},
    "main_3": {
        "lead": r"Its margin over the strongest correspondence-based row (@N) was @d\,pp ($[@l, @h]$), against 20.11, 14.25 and 7.07\,pp with FPFH, FCGF and Predator@T.",
        "zero": r"Its margin over the strongest correspondence-based row (@N) was $@d$\,pp with an interval that includes zero ($[@l, @h]$), against 20.11, 14.25 and 7.07\,pp with FPFH, FCGF and Predator@T.",
        "behind": r"It fell @d\,pp below the strongest correspondence-based row (@N, $[@l, @h]$), after leading by 20.11, 14.25 and 7.07\,pp with FPFH, FCGF and Predator."},
    "main_3_tail": {"smaller": "; the system gain shrinks as the matches improve", "not smaller": "; the system gain did not keep shrinking"},
    "main_hard": {
        "lead": r"The same-pool hard threshold, first run on these scenes here, trailed E06 by @x\,pp ($[@y, @z]$).",
        "zero": r"Against the same-pool hard threshold, first run on these scenes here, the interval includes zero ($@x$\,pp, $[@y, @z]$).",
        "behind": r"The same-pool hard threshold, first run on these scenes here, exceeded E06 by @x\,pp ($[@y, @z]$ for E06 minus threshold)."},
    "main_4": r"Of the @F remaining failures, @P had no correct pose in the pool.",
    "main_5": r"Across all eight scenes, four of them used in development, E06 reached @A\% with GeoTransformer matches; SVC reports 82.37\% with its own GeoTransformer correspondences \cite{zhang2024svcpreprint}, which is not directly comparable.",
    "abstract": {
        "lead": r"In a post hoc run with GeoTransformer matches on the same 905 locked 3DLoMatch pairs, E06 led that matcher's own pose by @D\,pp ([@L, @H])@B.",
        "zero": r"In a post hoc run with GeoTransformer matches on the same 905 locked 3DLoMatch pairs, E06 showed no reliable gain over that matcher's own pose (@D\,pp, [@L, @H])@B.",
        "behind": r"In a post hoc run with GeoTransformer matches on the same 905 locked 3DLoMatch pairs, E06 trailed that matcher's own pose by @D\,pp ([@L, @H])@B."},
    "abstract_tail": {"lead": r" and led the strongest correspondence-based baseline by @d\,pp ([@l, @h])", "zero": r", with no reliable gain over the strongest correspondence-based baseline (@d\,pp, [@l, @h])", "behind": r" and trailed the strongest correspondence-based baseline by @d\,pp ([@l, @h])"},
    "limitation": r"on locked 3DLoMatch, margins over the ten correspondence-based rows were 20--23\,pp (FPFH), 14--19\,pp (FCGF), 7--12\,pp (Predator, descriptive) and $@m$ to $@M$\,pp (GeoTransformer, post hoc)",
    "conclusion": {"lead": "", "zero": "With GeoTransformer matches on those scenes, a post hoc run showed no reliable gain over that matcher's own registration.", "behind": "With GeoTransformer matches on those scenes, a post hoc run trailed that matcher's own registration."},
}


def case(lo, hi):
    return "lead" if lo > 0 else "behind" if hi < 0 else "zero"


def fill(x, v):
    for k, w in v.items():
        x = x.replace("@" + k, w)
    return x


def main():
    from locked_common import gate
    gate()
    import gt_report as g
    th, wh = g.hard_rule()
    U, K = g.read(HERE / "results/used_geotr", th, wh), g.read(HERE / "results/locked_geotr", th, wh)
    assert len(U) == 1721 and len(K) == 905 and all(r["low"] for r in K)
    check = []
    for R, f in ((U, HERE / "results/used_geotr_refined"), (K, HERE / "results/locked_geotr")):
        own = {}
        for p in f.glob("*.npz"):
            with np.load(p) as z:
                own[str(z["dataset"]), str(z["scene"]), tuple(int(x) for x in z["pair"])] = (bool(z["geotr_refined_ok"] if "geotr_refined_ok" in z else z["ok"]), (z["geotr_refined_pose"] if "geotr_refined_pose" in z else z["pose"]).astype(float))
                if "refine_check" in z:
                    check.append(float(z["refine_check"]))
        for r in R:
            r["geotr_refined"], r["geotr_refined_pose"] = own["lo" if r["low"] else "hi", r["scene"], r["pair"]]
    rows = ["geotr", "geotr_refined", *g.ROWS, *g.SAME_POOL]
    keys = ["frozen", *rows, "pool72"]
    ten = [k for k in g.ROWS if not k.startswith("line")]
    res = {"refine_check_max": max(check), "matches_median_locked": float(np.median([r["geotr_n"] for r in K]))}
    for name, R, low in (("locked_3DLoMatch", K, True), ("development_3DLoMatch", U, True), ("development_3DMatch", U, False), ("all_eight_3DLoMatch", [r for r in U if r["low"]] + K, True)):
        m = np.array([r["low"] == low for r in R])
        ok = {k: np.array([r[k] for r in R], bool)[m] for k in keys}
        sc = np.array([r["scene"] for r in R])[m]
        res[name] = {"pairs": int(m.sum()), "recall": {k: round(100 * float(v.mean()), 2) for k, v in ok.items()}, "e06_minus": g.boot(R, rows, low=low),
                     "failures": int((~ok["frozen"]).sum()), "failures_without_correct_pose_in_pool": int((~ok["frozen"] & ~ok["pool72"]).sum()),
                     "by_scene": {s: {"pairs": int((sc == s).sum())} | {k: round(100 * float(ok[k][sc == s].mean()), 2) for k in ("frozen", "geotr", "geotr_refined", "hypergct_refined", "hard", "pool72")} for s in sorted(set(sc))},
                     "strongest_of_ten": max(ten, key=lambda k: res_mean(ok[k]))}
        if name != "all_eight_3DLoMatch":
            res[name]["literature_rmse_0.2_nonconsecutive"] = g.literature(R, "3DLoMatch" if low else "3DMatch", low)
    L = res["locked_3DLoMatch"]
    own = "geotr_refined" if L["recall"]["geotr_refined"] >= L["recall"]["geotr"] else "geotr"  # the stronger of GeoTransformer's two versions
    a, best, x = L["e06_minus"][own], L["strongest_of_ten"], L["e06_minus"]["hard"]
    ver, other = S["main_2_version"]["refined" if own == "geotr_refined" else "raw"], "geotr" if own == "geotr_refined" else "geotr_refined"
    b = L["e06_minus"][best]
    ca, cb, cx = case(*a["ci95"]), case(*b["ci95"]), case(*x["ci95"])
    n, w = best.rsplit("_", 1)
    e8 = res["all_eight_3DLoMatch"]["recall"]["frozen"]
    f2 = lambda x, c: f"{abs(x):.2f}" if c != "zero" else f"{x:+.2f}"
    margins = [L["e06_minus"][k]["delta_pp"] for k in ten]
    v = {"E": f"{L['recall']['frozen']:.2f}", "G": f"{L['recall'][own]:.2f}", "V": ver[0], "W": ver[1].replace("@R", f"{L['recall'][other]:.2f}"), "x": f2(x["delta_pp"], cx), "y": f"{x['ci95'][0]:.2f}", "z": f"{x['ci95'][1]:.2f}", "D": f2(a["delta_pp"], ca), "L": f"{a['ci95'][0]:.2f}", "H": f"{a['ci95'][1]:.2f}", "N": ("refined " if w == "refined" else "raw ") + LABEL[n],
         "d": f2(b["delta_pp"], cb), "l": f"{b['ci95'][0]:.2f}", "h": f"{b['ci95'][1]:.2f}", "T": S["main_3_tail"]["smaller" if b["delta_pp"] < EARLIER["Predator"] else "not smaller"], "F": str(L["failures"]), "P": str(L["failures_without_correct_pose_in_pool"]),
         "A": f"{e8:.2f}", "m": f"{min(margins):+.1f}", "M": f"{max(margins):+.1f}"}
    res["case"] = {"GeoTransformer version compared": own, "against GeoTransformer": ca, "against same-pool hard threshold": cx, "against strongest correspondence-based row": cb}
    res["sentences"] = {"main": " ".join([S["main_1"], fill(S["main_2"][ca], v), fill(S["main_3"][cb], v), fill(S["main_hard"][cx], v), fill(S["main_4"], v), fill(S["main_5"], v)]),
                        "abstract": fill(S["abstract"][ca].replace("@B", S["abstract_tail"][cb]), v), "limitation": fill(S["limitation"], v), "conclusion": S["conclusion"][ca]}
    res["kitti_seq08"] = kitti()
    (HERE / "results/report_locked.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: (x if not isinstance(x, dict) or "recall" not in x else {"pairs": x["pairs"], "recall": x["recall"], "best": x["strongest_of_ten"]}) for k, x in res.items()}, indent=1))


def kitti():
    """GeoTransformer's own KITTI pose after the same refinement, next to the stored rows of gt_kitti_report.py."""
    import gt_kitti_report as gk
    kr, R = gk.kr, []
    for p in sorted(gk.E06.glob("*.npz")):
        with np.load(p) as z:
            R.append({k: z[k] for k in z.files})
    sub, grp, err, dev = np.array([str(r["sub"]) for r in R]), np.array([int(r["group"]) for r in R]), [], []
    for r in R:
        with np.load(HERE / f"results/kitti_geotr_refined/{r['sub']}_{r['num']}.npz") as z:
            err.append([z["raw_err"], z["refined_err"]])
            dev.append(float(z["surface_check"]))
    err, H, far, out = np.array(err), kr.outcomes(R, False), np.isin(sub, ["lc1", "lc2"]), {"surface_check_max": max(dev)}
    for k, e in (("geotr", err[:, 0]), ("geotr_refined", err[:, 1])):
        v = np.array([kr.good(x, s, False) for x, s in zip(e, sub)], float)
        out[k] = {s: round(100 * float(v[sub == s].mean()), 2) for s in ("lc0", "lc1", "lc2", "10m")} | {"lc_10_30m": round(100 * float(v[far].mean()), 2), "e06_minus_10_30m": kr.compare(H["frozen"], v, grp, far)}
    return out


def res_mean(v):
    return float(v.mean())


if __name__ == "__main__":
    print(json.dumps(S, indent=1)) if sys.argv[1:] == ["sentences"] else main()
