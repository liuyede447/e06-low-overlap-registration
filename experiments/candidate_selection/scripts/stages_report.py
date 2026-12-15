"""Reading of scripts/stages.py. Rules: results/stages/plan.md. Usage: python scripts/stages_report.py"""
import json

import numpy as np

from make_split import space
from pool_selection import NAMES, ROOT, compare, feats, fit

OUT = ROOT / "results/stages"
STAGES = ("raw", "nms384", "irls384", "nms72", "dense72", "wide552", "all_refined")


def read(name):
    R = []
    for p in sorted((OUT / name).glob("*.npz")):
        with np.load(p) as z:
            R.append({k: z[k] for k in z.files} | {"id": p.stem})
    assert len(R) == 653, f"{name}: {len(R)} of 653"
    return R


def main():
    L, J = read("ledger"), read("inject")
    assert [r["id"] for r in L] == [r["id"] for r in J]
    w = np.array([json.loads((ROOT / "results/freeze.json").read_text(encoding="utf-8"))["config"]["weights"][n] for n in NAMES])
    sc = np.array([str(r["scene"]) for r in L])
    sp = np.array([space(x) for x in sc])
    hit, fake = np.array([r["hits"] for r in L]) > 0, np.array([r["fake"] for r in L]) > 0
    S = {v: hit[:, i] for i, v in enumerate(STAGES)}
    # two-term weights, leaving one physical space out, fitted on the stored 72-candidate pools
    X72 = [feats(r["bij"], r["e"], NAMES) for r in J]
    two = {s: fit([X72[i][:, 1:] for i in np.flatnonzero(sp != s)], [J[i]["ok"] for i in np.flatnonzero(sp != s)]) for s in np.unique(sp)}
    rules = {"frozen": lambda b, b1, e, s: feats(b, e, NAMES) @ w, "support_after_refinement": lambda b, b1, e, s: feats(b1, e, NAMES) @ w,
             "support_dropped": lambda b, b1, e, s: feats(b, e, NAMES)[:, 1:] @ w[1:], "support_dropped_refitted": lambda b, b1, e, s: feats(b, e, NAMES)[:, 1:] @ two[s], "support_only": lambda b, b1, e, s: b}
    base = np.array([r["ok"][rules["frozen"](r["bij"], r["bij1"], r["e"], s).argmax()] for r, s in zip(J, sp)])
    G = {"won": base, "chosen_wrong": S["dense72"] & ~base, "only_in_552": ~S["dense72"] & S["wide552"], "in_neither": ~S["dense72"] & ~S["wide552"]}
    res = {"n": {k: int(v.sum()) for k, v in G.items()}, "flags_changed": int(sum(r["changed"] for r in L)),
           "stages": {v: {"pairs": int(S[v].sum()), "coverage": round(100 * S[v].mean(), 2), "decoy_coverage": round(100 * fake[:, i].mean(), 2), "median_size": float(np.median([r["size"][i] for r in L]))} for i, v in enumerate(STAGES)},
           "steps": {f"{a}->{b}": {"lost": int((S[a] & ~S[b]).sum()), "first_found": int((~S[a] & S[b]).sum())} for a, b in zip(STAGES[:4], STAGES[1:5])}}
    last = ~S["dense72"]
    res["last_stage_with_a_correct_pose_among_the_empty_72"] = {v: int((last & S[v] & ~np.any([S[u] for u in STAGES[i + 1:4]], axis=0)).sum()) if i < 3 else int((last & S[v]).sum()) for i, v in enumerate(STAGES[:4])} | {"none": int((last & ~np.any([S[v] for v in STAGES[:4]], axis=0)).sum())}
    f = (S["all_refined"].astype(float), S["wide552"].astype(float))
    res["1_funnel_all_refined_minus_552"] = compare(*f, sc) | {"net_pairs": int(f[0].sum() - f[1].sum())}
    # 2. search or input
    inl, inl5 = np.array([int(r["inliers"]) for r in L]), np.array([int(r["inliers5"]) for r in L])
    st, tr = np.array([r["inlier_steps"] for r in L]), np.array([r["triple"] for r in L])
    floor = float(np.quantile(inl[base], 0.05))
    none = ~S["all_refined"] & ~S["wide552"] & ~S["dense72"]
    searchable = (inl >= floor) & tr[:, 0] & st[:, 1]
    tab = lambda m: {"pairs": int(m.sum()), "inliers_10cm_median": float(np.median(inl[m])) if m.any() else None, "inliers_5cm_median": float(np.median(inl5[m])) if m.any() else None, "fewer_than_3_inliers": int((inl[m] < 3).sum()), "below_inlier_floor": int((inl[m] < floor).sum()),
                     "all_inliers_least_squares_ok": int(st[m, 0].sum()), "then_irls_ok": int(st[m, 1].sum()), "then_dense_ok": int(st[m, 2].sum()), "a_true_triple_ok": int(tr[m, 0].sum()), "a_true_triple_ok_after_refinement": int(tr[m, 1].sum()), "missed_by_search": int(searchable[m].sum())}
    res["2_search_or_input"] = {"inlier_floor": floor, "no_pose_anywhere": tab(none), "empty_72": tab(last), "won": tab(base), "missed_by_search_by_space": {s: int((none & searchable & (sp == s)).sum()) for s in np.unique(sp)}}
    # 3. real candidates of the 552 pool
    W = {k: np.array([r["w_ok"][fn(r["w_bij"], r["w_bij1"], r["w_e"], s).argmax()] for r, s in zip(L, sp)]) for k, fn in rules.items()}
    new, rank, gap, err = np.flatnonzero(G["only_in_552"]), [], [], []
    for i in new:
        r, X = L[i], feats(L[i]["w_bij"], L[i]["w_e"], NAMES) * w
        t, ok = X.sum(1), np.flatnonzero(r["w_ok"])
        j, c = ok[t[ok].argmax()], t.argmax()
        rank.append(int((t > t[j]).sum()) + 1)
        err.append(r["w_err"][j][:2])
        if not r["w_ok"][c]:
            gap.append(X[j] - X[c])
    gap, err = np.array(gap), np.array(err)
    res["3_real_candidates"] = {"newly_covered": len(new), "chosen": {k: int(v[new].sum()) for k, v in W.items()}, "rank_of_best_correct_quartiles": np.quantile(rank, [0.25, 0.5, 0.75]).tolist(), "rank_2_to_5": int(sum(2 <= x <= 5 for x in rank)),
                                "median_error_of_best_correct": np.median(err, 0).round(3).tolist(), "median_weighted_gap_to_the_chosen_wrong_pose": dict(zip(NAMES, np.median(gap, 0).round(2).tolist())),
                                "pairs_where_this_term_is_the_largest_deficit": {n: int((gap.argmin(1) == a).sum()) for a, n in enumerate(NAMES)},
                                "recall_552": {k: round(100 * v.mean(), 2) for k, v in W.items()},
                                "minus_frozen_552": {k: compare(v.astype(float), W["frozen"].astype(float), sc) | {"net_by_space": {s: int(v[sp == s].sum() - W["frozen"][sp == s].sum()) for s in np.unique(sp)}} for k, v in W.items() if k != "frozen"}}
    # 4. injections
    I = {}
    for k, fn in rules.items():
        out = np.zeros((len(J), 4))
        for n, (r, s) in enumerate(zip(J, sp)):
            q, keep = int(r["bij"].argmin()), None
            hits = []
            for a in range(len(r["inj_ok"])):
                b, b1, e, ok = r["bij"].copy(), r["bij1"].copy(), r["e"].copy(), r["ok"].copy()
                b[q], b1[q], e[q], ok[q] = r["inj_bij"][a], r["inj_bij1"][a], r["inj_e"][a], r["inj_ok"][a]
                hits.append(ok[fn(b, b1, e, s).argmax()])
            out[n] = hits[0], hits[1], np.mean(hits[2:7]), np.mean(hits[7:12])
        I[k] = out
    own = {k: np.array([r["ok"][fn(r["bij"], r["bij1"], r["e"], s).argmax()] for r, s in zip(J, sp)], float) for k, fn in rules.items()}
    inj = np.array([np.concatenate([r["inj_ok"][:2], [r["inj_ok"][2:7].mean()]]) for r in J], float)
    res["4_injection"] = {g: {"injected_pose_still_correct": dict(zip(("truth", "refined_truth", "error_matched"), np.round(100 * inj[m].mean(0), 1).tolist()))} | {k: {"original_pool": round(100 * own[k][m].mean(), 1)} | dict(zip(("truth", "refined_truth", "error_matched", "same_shift_on_the_chosen_pose"), np.round(100 * I[k][m].mean(0), 1).tolist())) for k in rules} for g, m in G.items() if m.any()}
    res["4_refined_truth_minus_error_matched_only_in_552"] = compare(I["frozen"][G["only_in_552"], 1], I["frozen"][G["only_in_552"], 2], sc[G["only_in_552"]])
    (OUT / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda v: v.item()), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=lambda v: v.item()))


if __name__ == "__main__":
    main()
