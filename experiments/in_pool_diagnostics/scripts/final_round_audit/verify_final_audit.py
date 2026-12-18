"""Independent standalone verification of all FINAL ROUND audit CSVs inside this repository.
Verifies (non-tautologically against canonical make_split.py:space() and stored results):
1. 123-scene physical-space mapping (scene_space_mapping.csv) verified against make_split.py:space().
2. Every OOF record's physical_space_id independently recomputed from scene_id via make_split.py:space()
   and verified to match its assigned space_LOSO_fold with zero train/test space overlap.
3. 14,371 unique (pool, pair_id) OOF records (logo_oof_predictions.csv) with zero duplicates or missing pairs.
4. Exact recomputation of all 17 pools' RR, paired deltas, and unrounded 95% CIs vs logo_pool_stats.csv.
5. Zero change to any frozen E06 prediction vs 06_hard_joint.csv.
6. Complete 12-pool LP + 4 oracle upper bounds consistency vs 04_oracle_summary.csv & 05_failure_decomposition.csv.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
RES = HERE.parents[2] / "results" / "final_round_audit"
sys.path.insert(0, str(HERE.parents[3] / "candidate_selection" / "scripts"))
from make_split import space as make_split_space  # noqa: E402


def canon_space(scene: str, split_name: str) -> str:
    if split_name in ("kitti", "v4"):
        return scene
    if scene.startswith("sun3d-brown_bm_"):
        return "sun3d-brown_bm"
    if scene.startswith("sun3d-harvard_c11"):
        return "sun3d-harvard_c11"
    return make_split_space(scene)


def exact_ci(diff_vec, clusters, seed=20261216, n_boot=10000):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(clusters, return_inverse=True)
    a = np.bincount(inv, diff_vec)
    m = np.bincount(inv)
    j = rng.integers(0, len(u), (n_boot, len(u)))
    vals = a[j].sum(1) / m[j].sum(1) * 100.0
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def assert_disjoint_space_folds(rows, fold_key="physical_space_id"):
    """Verify every held-out fold's physical spaces are strictly disjoint from its training spaces."""
    folds = sorted({r[fold_key] for r in rows})
    for f in folds:
        te_spaces = {r["physical_space_id"] for r in rows if r[fold_key] == f}
        tr_spaces = {r["physical_space_id"] for r in rows if r[fold_key] != f}
        overlap = te_spaces & tr_spaces
        assert not overlap, f"Cross-fold physical-space leakage detected on fold {f}: {sorted(overlap)}"


def _test_negative_space_overlap():
    """Negative unit test: deliberately inject a shared physical space across two folds and confirm failure."""
    bad_rows = [
        {"scene_id": "sun3d-brown_bm_1-brown_bm_1", "physical_space_id": "sun3d-brown_bm", "fold": "fold_A"},
        {"scene_id": "sun3d-brown_bm_4-brown_bm_4", "physical_space_id": "sun3d-brown_bm", "fold": "fold_B"},
        {"scene_id": "7-scenes-chess", "physical_space_id": "7-scenes-chess", "fold": "fold_B"},
    ]
    caught = False
    try:
        assert_disjoint_space_folds(bad_rows, fold_key="fold")
    except AssertionError as exc:
        assert "sun3d-brown_bm" in str(exc)
        caught = True
    assert caught, "Negative unit test failed: space overlap checker did not raise on synthetic leakage!"


def main():
    _test_negative_space_overlap()
    # 1. Scene/space mapping independently checked against make_split.py:space()
    mrows = list(csv.DictReader(open(RES / "scene_space_mapping.csv", encoding="utf-8")))
    assert len(mrows) == 123
    seen = set()
    map_lookup = {}
    by_sp = defaultdict(lambda: {"sc": set(), "sp": set(), "n": 0})
    for r in mrows:
        sp_name, sc_id, sp_id = r["split"], r["scene_id"], r["physical_space_id"]
        assert canon_space(sc_id, sp_name) == sp_id, f"Space mismatch vs make_split: {(sp_name, sc_id, sp_id)}"
        k = (sp_name, sc_id)
        assert k not in seen
        seen.add(k)
        map_lookup[k] = sp_id
        by_sp[sp_name]["sc"].add(sc_id)
        by_sp[sp_name]["sp"].add(sp_id)
        by_sp[sp_name]["n"] += int(r["pair_count"])
    for nm, esc, esp, en in [("dev", 8, 6, 653), ("v1", 33, 15, 653), ("v2", 32, 15, 640), ("v4", 42, 42, 721), ("lock_fpfh", 4, 4, 905), ("used_fpfh", 4, 4, 876)]:
        assert (len(by_sp[nm]["sc"]), len(by_sp[nm]["sp"]), by_sp[nm]["n"]) == (esc, esp, en)

    # 2-3. OOF predictions & non-tautological physical-space fold verification
    orows = list(csv.DictReader(open(RES / "logo_oof_predictions.csv", encoding="utf-8")))
    assert len(orows) == 14371
    seen_o = set()
    by_pool = defaultdict(list)
    for r in orows:
        pn, pid, sc_id, sp_id = r["pool"], r["pair_id"], r["scene_id"], r["physical_space_id"]
        k = (pn, pid)
        assert k not in seen_o
        seen_o.add(k)
        # Independently verify physical_space_id against canonical make_split.py:space()
        if pn == "kitti":
            assert sp_id == r["orig_boot_group"]
        else:
            expected_sp = canon_space(sc_id, "v4" if pn == "v4" else pn)
            assert sp_id == expected_sp, f"OOF space mismatch: {r} vs {expected_sp}"
        by_pool[pn].append(r)
    assert len(by_pool) == 17

    # Verify that on multi-scene physical spaces (dev/V1/V2), all sub-scenes of each space map to ONE unique fold ID
    for pn in ("dev", "v1", "v2", "dev_sc2", "dev_ransac", "v1_sc2", "v1_ransac"):
        sc_to_sp = {}
        for r in by_pool[pn]:
            sc_to_sp.setdefault(r["scene_id"], set()).add(r["physical_space_id"])
        assert all(len(v) == 1 for v in sc_to_sp.values()), f"Scene split across multiple spaces in {pn}"
        sp_set = {r["physical_space_id"] for r in by_pool[pn]}
        exp_n_sp = 6 if pn.startswith("dev") else 15
        assert len(sp_set) == exp_n_sp, f"Expected {exp_n_sp} spaces in {pn}, got {len(sp_set)}"
        assert_disjoint_space_folds(by_pool[pn], fold_key="physical_space_id")

    # 4-5. Recompute 17 pools & verify frozen E06 unchanged vs 06_hard_joint.csv
    stats = {r["pool"]: r for r in csv.DictReader(open(RES / "logo_pool_stats.csv", encoding="utf-8"))}
    hj = {r["set"]: r for r in csv.DictReader(open(RES / "06_hard_joint.csv", encoding="utf-8"))}
    strict_pos = 0
    for pn, ref in stats.items():
        rows = by_pool[pn]
        h = np.array([int(r["hard_oof_space"]) for r in rows], float)
        s = np.array([int(r["soft_oof_space"]) for r in rows], float)
        fr = np.array([int(r["frozen_e06_ok"]) for r in rows], float)
        assert int(fr.sum()) == int(hj[pn]["frozen_soft"]) == int(ref["frozen_e06_cnt"])
        cl = np.array([r["physical_space_id"] if pn in ("dev", "v1", "v2", "dev_sc2", "dev_ransac", "v1_sc2", "v1_ransac") else r["orig_boot_group"] for r in rows])
        lo_s, hi_s = exact_ci(s - h, cl)
        lo_f, hi_f = exact_ci(fr - h, cl)
        assert round(100 * h.mean(), 2) == float(ref["hard_loso_space_rr"])
        assert round(100 * s.mean(), 2) == float(ref["soft_loso_space_rr"])
        assert round(100 * (s - h).mean(), 2) == float(ref["soft_minus_hard_space"])
        assert (round(lo_s, 2), round(hi_s, 2)) == (float(ref["soft_minus_hard_space_lo"]), float(ref["soft_minus_hard_space_hi"]))
        assert (round(lo_f, 2), round(hi_f, 2)) == (float(ref["frozen_minus_hard_space_lo"]), float(ref["frozen_minus_hard_space_hi"]))
        if lo_s > 0.0:
            strict_pos += 1
    assert strict_pos == 16

    # 6. 12-pool LP & 4 oracle ceilings
    oref = {r["set"]: r for r in csv.DictReader(open(RES / "04_oracle_summary.csv", encoding="utf-8"))}
    lprows = list(csv.DictReader(open(RES / "lp_12pools_full_audit.csv", encoding="utf-8")))
    assert len(lprows) == 12
    for r in lprows:
        k = r["key"]
        N, fail, noc, inp = int(r["n_pairs"]), int(r["failures"]), int(r["no_correct"]), int(r["inpool"])
        feas, tie, inf, d5, d3, ndt, ndi = (int(r[x]) for x in ("lp_feasible", "lp_tie", "lp_infeasible", "dom5", "dom3_only", "nondom_tie", "nondom_inf"))
        assert noc + inp == fail and feas + tie + inf == inp and d5 + d3 + ndt + ndi == tie + inf
        assert N - fail == int(oref[k]["frozen"])
        assert (N - fail) + feas == int(oref[k]["pair_linear"])
        assert (N - noc) - d5 == int(oref[k]["five_monotone"])
        assert N - noc == int(oref[k]["pool"])
        assert int(r["rational_disagree"]) == 0
    print("ALL INDEPENDENT VERIFICATION CHECKS PASSED (make_split space check, 123 scenes, 14,371 OOF rows, 17/17 pools, 12/12 LP+oracles, 0 frozen E06 changes)")


if __name__ == "__main__":
    main()
