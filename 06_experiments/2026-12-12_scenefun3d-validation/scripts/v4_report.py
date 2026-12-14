"""Judgement of V4. Rules: results/plan.md (frozen copy of protocol_candidate.md). Adapted from v3_report.py.

After reseed: python scripts/v4_report.py --reseed (separate result_reseed.json).
Usage: python -W ignore scripts/v4_report.py [--smoke DIR]
--smoke DIR runs the code on DIR/pairs (a completed smoke folder of the excluded visit, judges nothing) and writes
DIR/smoke_result.json. DIR is refused unless smoke_folder() accepts it: not the formal results folder or anything inside
it except a smoke_421254_* folder, a complete smoke_summary.json, 13 pairs of visit 421254 marked freeze "smoke".
Changes from V3: the resampling unit is the visit; every qualified visit is drawn, also for high overlap (a visit
without high pairs contributes none; a draw without any is dropped and counted); A1 is judged on the rows fixed in
freeze.json (all12) and both row sets are always reported; the "suspect" pairs are those with a large
laser correction; camera-motion strata, pairs checkable at both ends, and the sensitivity lists are reported only.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]
OLD, FUNNEL, V3 = H.parent / "2026-12-11_registration-accept", H.parent / "2026-12-10_candidate-funnel", H.parent / "2026-12-11_sun3d-new"
sys.path[:0] = [str(H / "scripts"), str(V3 / "scripts"), str(OLD / "scripts"), str(FUNNEL / "scripts")]
NATIVE, MODELS, LAST = ("turbo_IN", "turbo_MAE", "turbo_MSE", "sc2pcr", "hypergct", "line"), ("main", "refit", "lead", "score"), -1e9


def trust(v, rule):
    """Log-odds that the pose is right: logistic model on the inputs and their hinges (no knots: linear)."""
    x = [np.asarray(v[k], float) for k in rule["inputs"]]
    B = x + [np.maximum(a - k, 0) for a, q in zip(x, rule.get("knots", [])) for k in q]
    return sum(w * (b - m) / s for b, m, s, w in zip(B, rule["mean"], rule["std"], rule["weights"])) + rule["intercept"]


def smoke_folder(d):
    """Refuse any folder but a completed smoke of the excluded visit (checked before any pair is read)."""
    d = Path(d).resolve()
    formal = (H / "results").resolve()
    if d == formal or d in formal.parents or (formal in d.parents and (d.parent != formal or not d.name.startswith("smoke_421254_"))):
        raise ValueError(f"not a smoke folder: {d}")
    for sub in ("pairs", "matches"):  # neither may be a link that leads out of the smoke folder (e.g. to formal results)
        if (d / sub).exists() and (d / sub).resolve() != d / sub:
            raise ValueError(f"smoke {sub} folder leads elsewhere: {(d / sub).resolve()}")
    summary = d / "smoke_summary.json"
    if summary.is_symlink() or summary.exists():
        inside(summary, d)  # before the first read (review M-R6-03)
    info = json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else {}
    if not isinstance(info, dict):
        raise ValueError(f"smoke summary is not an object: {d}")
    files = sorted((d / "pairs").glob("*.npz"))
    if info.get("status") != "complete" or info.get("visit") != "421254" or info.get("pairs") != 13 or len(files) != 13:
        raise ValueError(f"incomplete or foreign smoke folder: {d}")
    for f in files:
        inside(f, d / "pairs")
        with np.load(f) as z:
            if str(z["freeze"]) != "smoke" or str(z["scene"]) != "421254":
                raise ValueError(f"not a smoke result: {f}")


HARD_WORDING = {  # protocol 11.9: the wording ceiling of the secondary analysis (frozen minus SVC-style hard threshold)
    "lower": "lower bound > 0 on this batch: descriptive only (secondary analysis, power about 0.44)",
    "upper": "upper bound < 0: the SVC-style hard threshold is more accurate on this batch",
    "zero": "interval contains 0: not shown",
    "none": "not estimable"}


def hard_wording(q):
    """The four pre-registered wording classes of protocol 11.9; v4_recheck derives them on its own."""
    if q is None or len(q) != 2 or any(v is None for v in q) or not np.isfinite(np.asarray(q, float)).all():
        return HARD_WORDING["none"]
    return HARD_WORDING["lower"] if q[0] > 0 else HARD_WORDING["upper"] if q[1] < 0 else HARD_WORDING["zero"]


def inside(f, folder):
    """Refuse, before the file is opened, a smoke file that is a link or whose real path is not directly in folder."""
    f, folder = Path(f), Path(folder).resolve()
    if f.is_symlink() or f.resolve().parent != folder or f.resolve() != folder / f.name:
        raise ValueError(f"smoke file outside its folder: {f}")


def read(trying):
    R = []
    folder = (Path(trying) / "pairs") if trying else H / "results/pairs"
    for p in sorted(folder.glob("*.npz")):
        if trying:
            inside(p, folder)
        with np.load(p) as z:
            R.append({k: z[k] for k in z.files})
        if "match_file" in R[-1] and str(R[-1]["match_file"]) != p.name:  # the result names its own pair's matches
            raise ValueError(f"match_file of {p.name} names another pair: {R[-1]['match_file']}")
    return R


def true_matches(rows, folder):
    """k of protocol 11.9 (analysis only, never a method input): rows of the matches file the method saw (the same
    seeded subsample of at most 5000 rows, pair id = file stem) whose residual under the reference pose, applied as a
    direct transform, is below 0.1 m. None when the folder holds no matches file for a pair (V2 archive)."""
    import ast
    src = FUNNEL.parent / "2026-12-10_fofs-reg-fast/src/datasets.py"  # the function the method uses (via holdout); taken
    tree = ast.parse(src.read_text(encoding="utf-8"))               # from the source text: no torch, no Unix-only holdout
    ns = {"np": np}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "subsample_indices"],
                            type_ignores=[]), str(src), "exec"), ns)
    subsample_indices = ns["subsample_indices"]
    import re
    k = []
    for r in rows:
        name = str(r.get("match_file", ""))
        if not re.fullmatch(r"\d{5}\.npz", name):  # a pair id file name: no absolute path, no "..", no folder part
            if "match_file" in r:
                raise ValueError(f"match_file is not a pair file name: {name!r}")
            return None
        f = Path(folder) / name
        if not f.is_file():
            return None
        inside(f, folder)  # before the first open (formal folder too: a link out of it is refused)
        with np.load(f) as w:
            j = subsample_indices(len(w["kpts_src"]), int(f.stem), 5000, mode="random_seeded")
            s, d = w["kpts_src"][j].astype(float), w["kpts_dst"][j].astype(float)
        G = np.asarray(r["truth"], float)
        k.append(int((np.linalg.norm(s @ G[:3, :3].T + G[:3, 3] - d, axis=1) < 0.1).sum()))
    return np.array(k)


def lists():
    """Sensitivity lists of the data preparation (prep_summary.json), reported only."""
    s = json.loads((H / "results/prep_summary.json").read_text(encoding="utf-8"))
    return {k: set(map(str, s[k]["scenes"])) for k in ("axis3", "axis20_strict_laser", "axis20_without_first4")}


def arkit(rows):
    """Use the first retained depth frame of each original 50-frame fragment."""
    import zipfile
    from scipy.spatial.transform import Rotation
    out = [None] * len(rows)
    for visit in sorted({str(r["scene"]) for r in rows}):
        meta = json.loads((H / f"results/scenes/{visit}.json").read_text())
        video = str(meta["video"])
        root = H.parents[1] / "04_data/external/scenefun3d_v4/raw" / visit / video
        def stamps(name, ext):
            with zipfile.ZipFile(root / name) as z:
                return {float(n.rsplit("_", 1)[1].rsplit(".", 1)[0]) for n in z.namelist() if n.endswith(ext)}
        depth = np.array(sorted(stamps("lowres_depth.zip", ".png")))
        intr = stamps("lowres_wide_intrinsics.zip", ".pincam")
        frames = []
        for t in np.loadtxt(root / "hires_poses.traj", usecols=0):
            d = depth[np.abs(depth - t).argmin()]
            if abs(d - t) <= .010 and d in intr:
                frames.append(d)
        a = np.loadtxt(root / "lowres_wide.traj")
        world = np.linalg.inv(np.load(root / f"{video}_refined_transform.npy"))
        def camera(idx):
            t = frames[50 * int(idx)]
            row = a[np.abs(a[:, 0] - t).argmin()]
            if abs(row[0] - t) > .010:
                return None
            P = np.eye(4)
            P[:3, :3] = Rotation.from_rotvec(row[1:4]).as_matrix()
            P[:3, 3] = row[4:7]
            return world @ np.linalg.inv(P)
        ids = [i for i, r in enumerate(rows) if str(r["scene"]) == visit]
        for i, pair in zip(ids, meta["pairs"], strict=True):
            if not np.allclose(rows[i]["truth"], pair["truth"], atol=1e-6, rtol=0):
                raise ValueError("scene order")
            x, y = camera(pair["src"]), camera(pair["tgt"])
            if x is not None and y is not None:
                out[i] = np.linalg.inv(y) @ x
    return out


from v4_integrity import project, rotation_error, success  # one official formula (stored reference rotation, bounds inclusive)


def projected_truth(G):
    """Reference with its rotation replaced by the nearest rotation (SVD, det +1); the translation is kept."""
    G = np.array(G, float)
    G[:3, :3] = project(G[:3, :3])
    return G


def rotation_sensitivity(R, lo, N):
    """Reported only, never judged. For the frozen pose and the 12 rows: rotation error with the reference rotation as
    stored (official) and with R_G projected to SO(3) (R_P as returned), and the labels of both readings, each by the
    trace threshold and the translation bound (v4_integrity.success). Only valid poses enter: finite, and for a
    control native_found; a pair without one counts in neither the errors nor the label changes."""
    G = [np.asarray(r["truth"], float) for r in R]
    GP = [projected_truth(g) for g in G]
    out = {"reference max |R^T R - I|": float(max(np.abs(g[:3, :3].T @ g[:3, :3] - np.eye(3)).max() for g in G)),
           "definition": "projected: R_G -> nearest rotation, R_P unchanged; labels by the trace threshold"}
    rows = [("frozen", lambda r: r["pose"])] + [(k, (lambda j, f: lambda r: r[f][j])(j // 2, "native_pose" if j % 2 == 0 else "native_refined_pose")) for j, k in enumerate(N)]
    for name, get in rows:
        P = [np.asarray(get(r), float) for r in R]
        valid = np.array([x.shape == (4, 4) and np.isfinite(x).all() for x in P])
        if name != "frozen":
            valid &= np.array([bool(r["native_found"][N.index(name) // 2]) for r in R])
        a = np.array([rotation_error(x, g) if v else np.nan for x, g, v in zip(P, G, valid)])
        b = np.array([rotation_error(x, g, projected=True) if v else np.nan for x, g, v in zip(P, G, valid)])
        lab_a = np.array([bool(v) and success(x, g) for x, g, v in zip(P, G, valid)])
        lab_b = np.array([bool(v) and success(x, g) for x, g, v in zip(P, GP, valid)])
        med = lambda x, m: float(np.median(x[m])) if m.any() else None
        out[name] = {"valid_low": int((valid & lo).sum()), "valid_high": int((valid & ~lo).sum()),
                     "max_abs_diff_deg": float(np.abs(a - b)[valid].max()) if valid.any() else None,
                     "median_stored_deg_low": med(a, valid & lo), "median_projected_deg_low": med(b, valid & lo),
                     "labels_differ_low": int((lab_a != lab_b)[lo].sum()), "labels_differ_high": int((lab_a != lab_b)[~lo].sum())}
    return out


CASE6 = ["the full pre-specified report", "the independent recheck (v4_recheck)", "the sensitivity reports",
         "the second-seed run (reseed)"]


def stop_loss(res, N):
    """Pre-specified outcome cases of protocol section 11.3 (several can hold at once). Case 4 reads "no stable gain
    over the public methods" as: the 10 public rows do not all pass the A1 threshold. Case 6 holds for every outcome:
    it is an obligation, listed, not a record that the work was done. Cases 1-4 and 2b concern A and case 5 concerns B.
    Case 2b (user decision 2026-12-13): A1 passed, A2 not, hard threshold separated, whatever B gives; it is written as
    case 2 (A not fully passed, the low-overlap advantage reported within its evidence). With 2b every A outcome falls in
    one of 1, 2, 2b, 3, 4; the flag below stays as a check that this holds."""
    a1, a2 = res["A"]["1"], res["A"]["2"]
    pub = res["A, both row sets (reported)"]["public10"]["1"]
    lb = res["low: frozen minus"]["hard"]["ci95"][0]
    estimable = lb is not None and bool(np.isfinite(lb))
    hard = bool(estimable and lb > 0)
    b = all(res["B"].values())
    cases = [c for c, holds in ((1, a1 and a2), (2, not a1 and pub), ("2b", a1 and not a2 and hard), (3, a1 and not hard),
                                (4, not a1 and not pub), (5, not b)) if holds]
    return {"cases": cases, "A outcome not covered by cases 1-4": not any(c in cases for c in (1, 2, "2b", 3, 4)),
            "case 6 obligations (every outcome; not a record of completion)": CASE6,
            "A1 primary": a1, "A2 secondary": a2, "A complete (A1 and A2)": a1 and a2, "public10 A1": pub,
            "hard threshold lower bound estimable": estimable, "hard threshold separated (lower bound > 0)": hard,
            "B secondary": b}


def main(trying, reseed=False):
    if trying:
        smoke_folder(trying)
    else:
        from v4 import verified_results
        stamp = verified_results()
        if reseed:
            from v4 import verified_reseed
            verified_reseed()
    from round2 import NAMES, RUN, feats
    from signals_report import accept, area, errors_in_top, excess
    from supplement import arrays, masked, train_dense, train_hard
    from v3 import rules
    R = read(trying)
    frozen = None if trying else json.loads((H / "results/freeze.json").read_text(encoding="utf-8"))
    if not trying and (len(R) != frozen["pairs"] or frozen["a1_rows"] != "all12"):
        raise ValueError("freeze mismatch")
    a1_rows = "all12" if trying else frozen["a1_rows"]
    rule, first = rules() if trying else frozen["rules"], json.loads((OLD / "results/v2/freeze.json").read_text(encoding="utf-8"))["rules"]
    sp, house, lo = (np.array([f(r) for r in R]) for f in (lambda r: str(r["scene"]), lambda r: str(r["building"]), lambda r: str(r["dataset"]) == "lo"))
    ov, suspect = np.array([float(r["overlap"]) for r in R]), np.array([bool(r["suspect"]) for r in R])
    motion, both = np.array([float(r["motion_m"]) for r in R]), np.array([bool(r["both_checkable"]) for r in R])
    ALL = np.unique(house)  # every qualified visit is a resampling unit, also for the high-overlap part
    sub = house.copy()  # for subsets reported only (strata, lists): resample the visits that have pairs in the subset
    dropped = {}
    valid = np.array([np.isfinite(r["pose"]).all() for r in R])
    AD = []
    for path in sorted((FUNNEL / f"results/{RUN}/pairs").glob("*.npz")):
        with np.load(path) as dev:
            if str(dev["dataset"]) == "dev_lo":
                AD.append(arrays(dev))
    wd, (th, wh), L = train_dense(AD), train_hard(AD), []
    del AD
    picks = []
    for r, v in zip(R, valid):
        x, ok = feats(r["bij"], r["e"], NAMES), r["ok1"]
        m, okm = masked({"X": x, "conflict": r["e"][:, 2] + r["e"][:, 7], "ok": ok}, th)
        ids = np.flatnonzero(r["e"][:, 2] + r["e"][:, 7] <= th)
        if not len(ids):
            ids = np.arange(len(ok))
        picks.append([int(ids[(m @ wh).argmax()]), int(r["bij"].argmax()),
                      int((x[:, 1:] @ wd).argmax()), int(r["reg"].argmax())])
        L.append({"frozen": bool(r["ok"]) and v, "hard": okm[(m @ wh).argmax()], "support": ok[r["bij"].argmax()], "no_support": ok[(x[:, 1:] @ wd).argmax()], "pool72": ok.any(), "regscorer_same_pool": ok[r["reg"].argmax()]} | {f"{n}_{w}": r[f"native_{w}"][i] for i, n in enumerate(NATIVE) for w in ("raw", "refined")})
    rec = {k: np.array([h[k] for h in L], float) for k in L[0]}
    ok = rec["frozen"]
    V = {k: np.array([float(r[k]) for r in R]) for k in rule["main"]["inputs"]}
    score = np.array([float(r["score"]) for r in R])
    rate = np.clip(np.array([float(r["reg"][int(r["best"])]) for r in R]), 1e-7, 1 - 1e-7)
    raw = {k: score if k == "score" else trust(V, rule[k]) for k in MODELS} | {"v2 model": trust(V, first["main"]), "regscorer": np.log(rate / (1 - rate))}
    missing = {"pose": int((~valid).sum())} | {k: int((~np.isfinite(v)).sum()) for k, v in raw.items()}
    c = {k: np.where(valid & np.isfinite(v), v, LAST) for k, v in raw.items()}
    A = {k: c[k] >= rule[k]["threshold"] for k in MODELS} | {"v2 model": c["v2 model"] >= first["main"]["threshold"]}
    bad, every = 1 - ok, np.ones(len(ok), bool)

    def ci(f, m, unit=house, tag=None):  # the protocol resamples visits; all of them, a draw without pairs is dropped
        U, g = (ALL if unit is house else np.unique(unit[m])), np.random.default_rng(2026)
        ix = [np.flatnonzero(m & (unit == u)) for u in U]
        draws = (np.concatenate([ix[j] for j in g.integers(0, len(U), len(U))]) for _ in range(10000))
        q = np.array([f(u) if len(u) else np.nan for u in draws])
        if tag:
            dropped[tag] = int(np.isnan(q).sum())
        return np.nanquantile(q, [0.025, 0.975]).tolist()

    counts = {}
    def compare(d, m, unit=house, tag=None):
        if not m.any():
            return {"delta_pp": None, "ci95": [None, None], "better": 0, "worse": 0}
        U = ALL if unit is house else np.unique(unit[m])
        if len(U) not in counts:
            draws = np.random.default_rng(2026).integers(len(U), size=(10000, len(U)))
            counts[len(U)] = np.array([np.bincount(row, minlength=len(U)) for row in draws], dtype=np.int16)
        idx = np.searchsorted(U, unit[m])
        W = counts[len(U)]
        n = W @ np.bincount(idx, minlength=len(U))
        q = W @ np.bincount(idx, weights=d[m], minlength=len(U))
        if tag:
            dropped[tag] = int((n == 0).sum())
        return {"delta_pp": float(d[m].mean()), "ci95": np.quantile(q[n>0]/n[n>0], [.025,.975]).tolist(),
                "better": int((d[m] > 0).sum()), "worse": int((d[m] < 0).sum())}

    def versus(k, m, unit=house, tag=None):
        return compare(100 * (ok - rec[k]), m, unit, tag)

    def part(k, m):
        if not m.any():
            return {"n": 0, "accepted": 0, "accepted_wrong": 0, "error_pct": None, "accepted_pct": None}
        a = m & A[k]
        return {"n": int(m.sum()), "wrong": int(bad[m].sum()), "accepted": int(a.sum()), "accepted_pct": 100 * float(a.sum() / m.sum()), "accepted_wrong": int(bad[a].sum()), "error_pct": 100 * float(bad[a].mean()) if a.any() else float("nan"), "excess": excess(ok[m], c[k][m]), "best_possible_at_5pct": accept(ok[m], c[k][m], 0.05)}

    def wrong(k, m, unit=house):
        return ci(lambda u: 100 * bad[u][A[k][u]].mean() if A[k][u].any() else np.nan, m, unit)

    def upper(k, m):
        U, g = ALL, np.random.default_rng(2026)
        ix = [np.flatnonzero(m & A[k] & (house == u)) for u in U]
        q = (np.concatenate([ix[j] for j in g.integers(0, len(U), len(U))]) for _ in range(10000))
        n, e = int((m & A[k]).sum()), int(bad[m & A[k]].sum())
        return float(max(np.quantile([100 * bad[u].mean() for u in q if len(u)], 0.95), 100 * beta.ppf(0.95, e + 1, n - e))) if n else None

    N = [f"{n}_{v}" for n in NATIVE for v in ("raw", "refined")]
    res = {"pairs": [int(lo.sum()), int((~lo).sum())], "spaces": len(np.unique(sp)), "buildings": len(np.unique(house)), "missing": missing,
           "resampling unit": "visit (SceneFun3D visit id; 'spaces' and 'buildings' both count visits, no house id exists)",
           "recall low/high": {k: [100 * v[lo].mean(), 100 * v[~lo].mean() if (~lo).any() else None] for k, v in rec.items()},
           "low: frozen minus": {k: versus(k, lo) for k in N + ["regscorer_same_pool", "hard", "support", "no_support"]},
           "high: frozen minus": {k: versus(k, ~lo, tag="high") for k in N + ["regscorer_same_pool", "hard", "support", "no_support"]} if (~lo).any() else {},
           "trust, low": {k: part(k, lo) | {"error_ci95": wrong(k, lo), "error_upper95": upper(k, lo)} for k in A},
           "trust, high": {k: part(k, ~lo) for k in A} if (~lo).any() else {}}
    T, gain = res["trust, low"], lambda k, u: 100 * (A["main"][u].astype(float) - A[k][u]).mean()
    res["main against"] = {k: {"excess_smaller_pct": 100 * (1 - T["main"]["excess"] / T[k]["excess"]) if T[k]["excess"] > 0 else 0.0, "area_ci95": ci(lambda u: area(ok[u], c["main"][u]) - area(ok[u], c[k][u]), lo), "accepts_more_pp": gain(k, lo), "accepts_more_ci95": ci(lambda u: gain(k, u), lo)} for k in MODELS[1:]}
    top = int(A["main"][lo].sum())
    res["wrong at the coverage of main"] = {k: errors_in_top(ok[lo], v[lo], top) for k, v in c.items()}
    def more_wrong(k, u):
        n = int(A["main"][u].sum())
        return 100 * (errors_in_top(ok[u], c[k][u], n) - errors_in_top(ok[u], c["main"][u], n)) / n if 0 < n <= (c[k][u] > LAST).sum() else np.nan

    res["more wrong at the coverage of main"] = {k: {"pp": more_wrong(k, np.flatnonzero(lo)), "ci95": ci(lambda u: more_wrong(k, u), lo)} for k in MODELS[1:]}
    res["regscorer checks the frozen pose"] = {"excess": excess(ok[lo], c["regscorer"][lo]), "best_possible_at_5pct": accept(ok[lo], c["regscorer"][lo], 0.05), "area main minus regscorer ci95": ci(lambda u: area(ok[u], c["main"][u]) - area(ok[u], c["regscorer"][u]), lo)}
    res["by space (low), reported only"] = {k: versus(k, lo, sp)["ci95"] for k in N} | {"error of main": wrong("main", lo, sp)}
    def summary(m):
        return {"pairs": int(m.sum()), "visits": int(len(np.unique(house[m]))),
                "recall": {k: 100 * v[m].mean() if m.any() else None for k, v in rec.items()},
                "main": part("main", m), "frozen minus": {k: versus(k, m, sub) for k in N}}

    def points(m):
        return {k: 100 * (ok[m] - rec[k][m]).mean() if m.any() else None for k in N} | {"B1": part("main", m)["error_pct"]}
    full = points(lo)
    omit = {u: points(lo & (house != u)) for u in ALL}
    changes = {}
    for k, v in full.items():
        diff = {u: abs(row[k]-v) for u,row in omit.items() if row[k] is not None and np.isfinite(row[k])}
        changes[k] = {"max_abs_change_pp": max(diff.values()), "visit": max(diff, key=diff.get)} if diff and np.isfinite(v) else None
    res["one visit left out (low)"] = {"full": full, "omitted": omit, "changes": changes}
    res["without large laser correction (low)"] = summary(lo & ~suspect)
    res["overlap"] = {g: summary(m) for g,m in (("0.1-0.2", lo & (ov <= .2)), ("0.2-0.3", lo & (ov > .2)))}
    for band, mask in (("low", lo), ("high", ~lo)):
        res[f"each space ({band})"] = {u: summary(mask & (house == u)) for u in ALL}
    Lw, Hi, M = res["low: frozen minus"], res["high: frozen minus"], res["main against"]
    word = lambda q, better, worse: ("not estimable" if q[0] is None or q[1] is None or not np.isfinite(q).all()
                                     else better if q[0] > 0 else worse if q[1] < 0 else "no difference confirmed")
    res["wording, regscorer"] = {"choosing": word(Lw["regscorer_same_pool"]["ci95"], "ours is more accurate", "the learned score is more accurate"), "finding errors": word(res["regscorer checks the frozen pose"]["area main minus regscorer ci95"], "the learned score is better", "ours is better")}
    more, fewer = M["lead"]["accepts_more_ci95"][0] > 0 and T["main"]["error_pct"] <= 5, res["more wrong at the coverage of main"]["lead"]["ci95"][0] > 0
    res["wording, several signals"] = "better than the lead alone" if more and fewer else "accepts more under the same calibration" if more else "gain over the lead alone not confirmed"
    PUBLIC = [k for k in N if not k.startswith("line")]
    JUDGED = N if a1_rows == "all12" else PUBLIC
    a1 = lambda rows: all(Lw[k]["delta_pp"] >= 2 and Lw[k]["ci95"][0] > 0 for k in rows)
    a2 = lambda rows: bool(Hi) and all(Hi[k]["ci95"][0] > -1 for k in rows)  # no high-overlap pair: not passed
    res["A"] = {"1": a1(JUDGED), "2": a2(JUDGED)}
    res["A rows judged"] = a1_rows
    res["A, both row sets (reported)"] = {"all12": {"1": a1(N), "2": a2(N)}, "public10": {"1": a1(PUBLIC), "2": a2(PUBLIC)}}
    res["high-overlap draws dropped (no high pair drawn)"] = dropped.get("high", 0)
    res["camera motion strata (low), reported only"] = {g: {"pairs": int(m.sum())} | {k: versus(k, m, sub) for k in N} for g, m in (("at most 1 m", lo & (motion <= 1)), ("above 1 m", lo & (motion > 1)))}
    res["pairs checkable at both ends, reported only"] = {"low": {k: versus(k, lo & both, sub) for k in N}, "high": {k: versus(k, ~lo & both, sub) for k in N} if (~lo & both).any() else {}}
    L3 = lists() if not trying else {"smoke: every second visit": set(np.unique(house)[::2])}
    res["sensitivity lists, reported only"] = {name: {"visits": len(v), "low": {k: versus(k, lo & np.isin(house, list(v)), sub) for k in N}, "high": {k: versus(k, ~lo & np.isin(house, list(v)), sub) for k in N},
                                                          "B1 error of main (%)": part("main", lo & np.isin(house, list(v)))["error_pct"]} for name, v in L3.items()}
    res["B"] = {"1": bool(T["main"]["error_pct"] <= 5), "2": bool(T["main"]["accepted_pct"] >= 60), "3": all(M[k]["excess_smaller_pct"] >= 25 and M[k]["area_ci95"][1] < 0 for k in ("score", "refit")), "4": all(M[k]["accepts_more_pp"] >= 10 and M[k]["accepts_more_ci95"][0] > 0 for k in ("score", "refit"))}
    res["passed"] = {"A": all(res["A"].values()), "B": all(res["B"].values())}
    res["endpoints and outcome cases"] = stop_loss(res, N)
    try:  # reported only: a failure here marks the statistic not estimable and changes no decision
        res["rotation error, stored vs projected reference (reported only)"] = rotation_sensitivity(R, lo, N)
    except Exception as exc:
        res["rotation error, stored vs projected reference (reported only)"] = {"not estimable": repr(exc)[:300]}
    pool = ["hard", "support", "no_support", "regscorer_same_pool"]
    res["same pool"] = {"order": pool, "indices": picks, "threshold": th, "hard_weights": list(wh),
                        "dense_weights": list(wd), "correct": np.stack([rec[k] for k in pool], 1).astype(int).tolist(),
                        "wording": {k: hard_wording(Lw[k]["ci95"]) if k == "hard" else
                                    word(Lw[k]["ci95"], "ours is more accurate", k + " is more accurate") for k in pool}}
    # protocol 11.9: key secondary test, pre-registered; the verdict line is the visit-cluster lower bound > 0
    from scipy.stats import binomtest
    def key(m):
        row = versus("hard", m)
        n = row["better"] + row["worse"]
        row["mcnemar_exact_p_two_sided"] = float(binomtest(row["better"], n, 0.5).pvalue) if n else 1.0
        row["lower bound > 0"] = bool(row["ci95"][0] is not None and np.isfinite(row["ci95"][0]) and row["ci95"][0] > 0)
        row["wording (protocol 11.9)"] = hard_wording(row["ci95"])
        return row
    if trying:
        kt = true_matches(R, Path(trying) / "matches")
    else:
        from v4 import PAIRS
        kt = true_matches(R, PAIRS)
    if kt is None and not trying:
        raise ValueError("matches missing for the key test")
    weak = None if kt is None else lo & (kt >= 20) & (kt < 70)
    res["key test: frozen vs same-pool SVC-style hard threshold (protocol 11.9)"] = {
        "low overlap (primary line)": key(lo),
        "weak-evidence stratum 20 <= k < 70 (secondary)": (
            {"not estimable": "no matches files", "wording (protocol 11.9)": HARD_WORDING["none"]} if weak is None
            else dict(key(weak), pairs=int(weak.sum())) if weak.any()
            else {"not estimable": "no pair in the stratum", "wording (protocol 11.9)": HARD_WORDING["none"]}),
        "k by pair": None if kt is None else kt.tolist()}
    res["accepted by pair"] = {k: A[k].astype(int).tolist() for k in MODELS}
    old = json.loads((OLD / "results/v2/result.json").read_text(encoding="utf8"))
    res["separate estimates"] = {b: {k: {"V2": old[b+"_frozen_minus"][k], "V4": d[k]}
                                      for k in N + pool if k in d} for b,d in (("low", Lw), ("high", Hi))}
    if trying and any(k not in r for r in R for k in ("io_s","primary_s","match_s")):
        res["timing, memory limited with swap"] = None
    else:
        times = {k: np.array([float(r[k]) for r in R]) for k in ("io_s","primary_s","match_s")}
        times["end_to_end_s"] = sum(times.values())
        if any(not np.all(np.isfinite(v) & (v >= 0)) for v in times.values()):
            raise ValueError("timing")
        res["timing, memory limited with swap"] = {k: {"total": v.sum(), "mean": v.mean(), "median": np.median(v)} for k,v in times.items()}
    if not trying:
        import hashlib
        res["stamp"] = stamp
        if not reseed:
            G = arkit(R)
            mask = lo & np.array([g is not None for g in G])
            alt = {}
            for j, k in enumerate(N):
                field = "native_pose" if j%2 == 0 else "native_refined_pose"
                d = np.zeros(len(R))
                for i in np.flatnonzero(mask):
                    r = R[i]
                    d[i] = 100 * (int(success(r["pose"], G[i])) - int(r["native_found"][j//2] and success(r[field][j//2], G[i])))
                alt[k] = compare(d, mask, sub)
            res["ARKit official transform"] = {"matched_low": int(mask.sum()), "missing_low": int((lo & ~mask).sum()),
                                                "A1": alt, "original on matched": {k: versus(k, mask, sub) for k in N}}
        else:
            folder = H / "results/reseed"
            shifted = []
            for r in R:
                with np.load(folder / str(r["match_file"])) as z:
                    if not np.array_equal(z["truth"], r["truth"]) or str(z["scene"]) != str(r["scene"]):
                        raise ValueError("reseed order")
                    shifted.append(success(z["pose"], r["truth"]))
            y = np.array(shifted, float)
            res = {"stamp": stamp, "shift": 7000000, "bands": {
                b: {"recall_pct": 100*y[m].mean(), "vs original": compare(100*(y-ok),m),
                    "vs native": {k: compare(100*(y-rec[k]),m) for k in N}}
                for b,m in (("low",lo), ("high",~lo)) if m.any()}}
        if reseed:
            verified_reseed()
        res["freeze"] = hashlib.sha256((H / "results/freeze.json").read_bytes()).hexdigest()
        if any(str(r["freeze"]) != res["freeze"] for r in R) or stamp != verified_results():
            raise ValueError("results changed")
    dst, text = (Path(trying) / "smoke_result.json") if trying else H / "results/result.json", json.dumps(res, indent=1, default=lambda v: v.item())
    if reseed:
        dst = dst.with_name("result_reseed.json")
    if trying or not dst.exists():
        import os, tempfile
        with tempfile.NamedTemporaryFile("w", dir=dst.parent, delete=False, encoding="utf8") as tmp:
            tmp.write(text)
        try:
            if trying:
                os.replace(tmp.name, dst)
            else:
                os.link(tmp.name, dst)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    else:  # the formal result is written once; judging again may only confirm it
        same = json.dumps(json.loads(text)) == json.dumps(json.loads(dst.read_text(encoding="utf-8")))  # as text, so that a missing value equals itself
        if not same:
            raise ValueError("judging again gives another result")
        print("equal to the stored result.json, which is left untouched")
    show = lambda v: {k: show(x) for k, x in v.items()} if isinstance(v, dict) else [show(x) for x in v] if isinstance(v, (list, tuple)) else round(float(v), 2) if isinstance(v, (float, np.floating)) else v
    for k, v in show({k:v for k,v in res.items() if k not in ("accepted by pair", "same pool", "each space (low)", "each space (high)", "one visit left out (low)")}).items():
        print(f"== {k}", *(f"\n   {a}: {b}" for a, b in v.items()) if isinstance(v, dict) else [v])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", type=Path, metavar="DIR", help="a smoke folder (excluded visit); judges nothing")
    mode.add_argument("--reseed", action="store_true")
    args = parser.parse_args()
    main(args.smoke or False, args.reseed)
