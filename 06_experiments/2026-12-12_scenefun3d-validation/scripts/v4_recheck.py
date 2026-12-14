"""Independent V4 judgement. Uses v4 integrity API and original development fit routines."""
import sys
sys.dont_write_bytecode = True
import json
import hashlib
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H / "scripts"))


# protocol 11.9 wording classes (texts fixed by the protocol; the class is derived independently below)
HARD = {"lower": "lower bound > 0 on this batch: descriptive only (secondary analysis, power about 0.44)",
        "upper": "upper bound < 0: the SVC-style hard threshold is more accurate on this batch",
        "zero": "interval contains 0: not shown",
        "none": "not estimable"}


def require(condition, message="recheck failed"):
    if not condition:
        raise ValueError(message)


from v4 import verified_results
stamp = verified_results()
F = json.loads((H / "results/freeze.json").read_text(encoding="utf-8"))
require(F["a1_rows"] == "all12")
SCENES = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (H / "results/scenes").glob("*.json")}


def right(P, G):
    """Official label, written independently of v4_integrity.success: trace of R_P^T R_G with the reference rotation as
    stored (not projected), cos(angle) >= cos 15 deg and translation <= 0.3 m, both inclusive."""
    P = np.asarray(P, float).reshape(-1, 4, 4)
    G = np.asarray(G, float)
    valid = np.isfinite(P).all((1,2))
    P = np.where(valid[:,None,None], P, np.eye(4))
    cos = 0.5 * (np.einsum("bij,ij->b", P[:, :3, :3], G[:3, :3]) - 1)
    return valid & (cos >= np.cos(np.radians(15))) & (np.linalg.norm(P[:, :3, 3] - G[:3, 3], axis=1) <= 0.3)


def right_projected(P, G):
    """Sensitivity reading only, never used for a decision. Same definition as v4_report.rotation_sensitivity, written
    here again: only the reference rotation is replaced by its nearest rotation (SVD, det +1), R_P is kept, and the
    label is the official trace reading of right()."""
    G = np.array(G, float)
    U, _, Vt = np.linalg.svd(G[:3, :3])
    G[:3, :3] = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return right(P, G)


CASE6 = ["the full pre-specified report", "the independent recheck (v4_recheck)", "the sensitivity reports",
         "the second-seed run (reseed)"]


def sensitivity_rows(Z, names, low):
    """Per row and band, written again: valid poses (finite; a control also native_found) and the labels that change
    between the stored and the projected reference. names: the 12 control rows, i % 6 = control index."""
    out = {}
    for n in ["frozen"] + list(names):
        c = [0, 0, 0, 0]  # valid low, valid high, changed low, changed high
        for z, lo in zip(Z, low):
            if n == "frozen":
                P, found = np.asarray(z["pose"], float).reshape(1, 4, 4), True
            else:
                j = list(names).index(n) % 6
                P = np.asarray(z["native_pose" if n.endswith("_raw") else "native_refined_pose"], float)[j:j + 1]
                found = bool(z["native_found"][j])
            if not (found and np.isfinite(P).all()):
                continue
            changed = bool(right(P, z["truth"])[0] != right_projected(P, z["truth"])[0])
            c[0 if lo else 1] += 1
            c[2 if lo else 3] += int(changed)
        out[n] = tuple(c)
    return out


Z = []
for path in sorted((H / "results/pairs").glob("*.npz")):
    with np.load(path) as f:
        Z.append(dict(f))
require(len(Z) == F['pairs'] and {str(z['scene']) for z in Z} == {v for v, r in SCENES.items() if r['qualifies']}, "report or input mismatch")
worst, k = 0, {}
for z in Z:  # ground truth against the data preparation, pair by pair in the stored order
    v = str(z["scene"])
    k[v] = k.get(v, -1) + 1
    require(np.isfinite(z["truth"]).all(), v)
    require(str(z["building"]) == v and (str(z["dataset"]) == "lo") == (float(z["overlap"]) <= .3), v)
    require(np.array_equal(right(z["T1"], z["truth"]), z["ok1"]), ("candidate labels", v, k[v]))
    worst = max(worst, np.abs(np.array(SCENES[v]["pairs"][k[v]]["truth"]) - z["truth"]).max())
require(all(len(SCENES[v]["pairs"]) == n+1 for v,n in k.items()))
require(worst < 1e-06, 'worst < 1e-6')
print("largest difference between stored and recomputed ground truth", worst)
valid = np.array([np.isfinite(z["pose"]).all() for z in Z])
ok = np.array([bool(v) and right(z["pose"], z["truth"])[0] for z, v in zip(Z, valid)])
require(np.array_equal(ok, [bool(z['ok']) for z in Z]), "report or input mismatch")
low, sp = np.array([float(z["overlap"]) <= 0.3 for z in Z]), np.array([str(z["building"]) for z in Z])
ALL = np.unique(sp)  # every qualified visit, as in v4_report
base = {k: np.array([right(z[p], z["truth"]) & z["native_found"] for z in Z]) for k, p in (("raw", "native_pose"), ("refined", "native_refined_pose"))}
for k, v in base.items():
    require(np.array_equal(v, [z[f'native_{k}'] for z in Z]), 'np.array_equal(v, [z[f"native_{k}"] for z in Z])')
print(len(Z), "pairs, all labels agree; frozen recall low / high", *(round(100 * ok[m].mean(), 2) if m.any() else None for m in (low, ~low)))
g, U = np.random.default_rng(7), ALL
W = np.array([np.bincount(g.integers(0, len(U), len(U)), minlength=len(U)) for _ in range(10000)])  # other seed, weighted form
n = np.array([(low & (sp == u)).sum() for u in U])
for k, v in base.items():
    d = np.array([[(ok[m].astype(float) - v[m, i]).sum() for i in range(v.shape[1])] for m in (low & (sp == u) for u in U)])
    q = 100 * np.quantile(W @ d / (W @ n)[:, None], [.025, .975], axis=0)
    print(k, "low: frozen minus (IN, MAE, MSE, SC2-PCR, HyperGCT, line)", np.round(100 * d.sum(0) / n.sum(), 2), "lower", q[0].round(2), "upper", q[1].round(2))
C = {}
for name, f in F["rules"].items():
    if name == "score":
        c = np.array([float(z["score"]) for z in Z])
    else:
        X = np.array([[float(np.log1p(z["cells"]) if k == "lcells" else z[k]) for k in f["inputs"]] for z in Z])
        B = np.hstack([X] + [np.clip(X[:, j] - k, 0, None)[:, None] for j, q in enumerate(f.get("knots", [])) for k in q])
        c = (B - f["mean"]) / np.array(f["std"]) @ np.array(f["weights"]) + f["intercept"]
    C[name] = np.where(valid & np.isfinite(c), c, -1e9)  # no valid pose: last
    if name == "main":
        COUNT_MAIN = C[name]
    for what, m in (("low", low), ("high", ~low)):
        if not m.any():
            continue
        a = m & (C[name] >= f["threshold"])
        print(f"{name:6s} {what:4s} accepted {a.sum()}/{m.sum()} = {100 * a.sum() / m.sum():.2f}%, wrong {int((~ok[a]).sum())}" + (f" = {100 * (~ok[a]).mean():.2f}%" if a.any() else ""))

report = H / "results/result.json"
original = report.read_bytes()
res = json.loads(original)
require(res["stamp"] == stamp and res["freeze"] == hashlib.sha256((H / "results/freeze.json").read_bytes()).hexdigest())
require(res["A rows judged"] == "all12")
for name, c in C.items():
    take = c >= F["rules"][name]["threshold"]
    require(np.array_equal(take, res["accepted by pair"][name]), name)
    for band, mask in (("low",low), ("high",~low)):
        if mask.any():
            t = res["trust, " + band][name]
            require((t["n"],t["accepted"],t["accepted_wrong"]) == (mask.sum(),(mask & take).sum(),(mask & take & ~ok).sum()), name)

names = [f"{n}_{v}" for v in ("raw", "refined") for n in ("turbo_IN", "turbo_MAE", "turbo_MSE", "sc2pcr", "hypergct", "line")]
mine = {f"{what}/{n}": 100 * (ok[m].astype(float) - base[n.rsplit("_", 1)[1]][m, i % 6]).mean() for what, m in (("low", low), ("high", ~low)) if m.any() for i, n in enumerate(names)}
for k, v in mine.items():
    what, n = k.split("/")
    require(abs(v - res[f'{what}: frozen minus'][n]['delta_pp']) < 1e-06, k)
a = low & (COUNT_MAIN >= F["rules"]["main"]["threshold"])
require((int(a.sum()), int((~ok[a]).sum())) == (res['trust, low']['main']['accepted'], res['trust, low']['main']['accepted_wrong']), "report or input mismatch")


def weights(m):
    """Copies of every pair in each of 10000 resamples of buildings: the draws of v3_report (generator 2026, buildings sorted)."""
    U, g = ALL, np.random.default_rng(2026)
    W = np.array([np.bincount(g.integers(0, len(U), len(U)), minlength=len(U)) for _ in range(10000)], dtype=np.int16)
    return W[:, np.searchsorted(U, sp)] * m


def area_w(o, c, w):
    """Mean error rate in percent over accepted counts 1..N, N copies in all; equal scores share their errors evenly."""
    k = w > 0
    o, c, w = o[k], c[k], w[k]
    s = np.argsort(-c, kind="stable")
    o, c, w = o[s], c[s], w[s]
    end = np.flatnonzero(np.r_[np.diff(c) != 0, True])
    n, e = np.cumsum(w)[end], np.cumsum(w * (1 - o))[end]
    j = np.arange(1, n[-1] + 1)
    return 100 * float((np.interp(j, np.r_[0, n], np.r_[0, e]) / j).mean())


def q95(v):
    return np.quantile(v, [0.025, 0.975]).tolist()


okf, one = ok.astype(float), np.ones(len(ok), int)
WL = weights(low)[:,low]
mine = {"A1": {}, "A2": {}}
for i, n in enumerate(names):
    d = 100 * (okf - base[n.rsplit("_", 1)[1]][:, i % 6])
    mine["A1"][n] = (d[low].mean(), q95(WL @ d[low] / WL.sum(1)))
    if (~low).any():
        WH = weights(~low)[:,~low] if i == 0 else WH
        keep = WH.sum(1) > 0  # a draw without high pairs is dropped, as in v4_report
        mine["A2"][n] = q95((WH @ d[~low])[keep] / WH.sum(1)[keep])
acc = {k: low & (C[k] >= F["rules"][k]["threshold"]) for k in ("main", "refit", "score")}
B = {"error": 100 * (~ok[acc["main"]]).mean() if acc["main"].any() else float("nan"), "accepted": 100 * acc["main"].sum() / low.sum()}
for k in ("score", "refit"):
    ex = {q: area_w(okf, C[q], low * one) - area_w(okf, okf, low * one) for q in ("main", k)}
    B[k] = {"smaller": 100 * (1 - ex["main"] / ex[k]) if ex[k] > 0 else 0.0, "area": q95([area_w(okf[low], C["main"][low], w) - area_w(okf[low], C[k][low], w) for w in WL]),
            "more": 100 * (acc["main"].astype(float) - acc[k])[low].mean(), "more_ci": q95(WL @ (100 * (acc["main"].astype(float) - acc[k]))[low] / WL.sum(1))}
rows = [n for n in names if F["a1_rows"] == "all12" or not n.startswith("line")]
flags = {"A": {"1": all(mine["A1"][n][0] >= 2 and mine["A1"][n][1][0] > 0 for n in rows), "2": bool(mine["A2"]) and all(mine["A2"][n][0] > -1 for n in rows)},
         "B": {"1": bool(B["error"] <= 5), "2": bool(B["accepted"] >= 60), "3": all(B[k]["smaller"] >= 25 and B[k]["area"][1] < 0 for k in ("score", "refit")), "4": all(B[k]["more"] >= 10 and B[k]["more_ci"][0] > 0 for k in ("score", "refit"))}}
close = lambda a, b: np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=1e-6, equal_nan=True)
for n, (dv, ci) in mine["A1"].items():
    require(close([dv, *ci], [res['low: frozen minus'][n]['delta_pp'], *res['low: frozen minus'][n]['ci95']]), n)
for n, ci in mine["A2"].items():
    require(close(ci, res['high: frozen minus'][n]['ci95']), n)
T, M = res["trust, low"]["main"], res["main against"]
require(close([B['error'], B['accepted']], [T['error_pct'], T['accepted_pct']]), "report or input mismatch")
for k in ("score", "refit"):
    require(close([B[k]['smaller'], *B[k]['area'], B[k]['more'], *B[k]['more_ci']], [M[k]['excess_smaller_pct'], *M[k]['area_ci95'], M[k]['accepts_more_pp'], *M[k]['accepts_more_ci95']]), k)
require(flags['A'] == res['A'] and flags['B'] == res['B'], (flags, res['A'], res['B']))
require({'A': all(flags['A'].values()), 'B': all(flags['B'].values())} == res['passed'], "report or input mismatch")
print("intervals, B3, B4 and the pass flags recomputed here agree:", flags)

def control_parameters():
    """Rebuild development inputs without relying on the report's saved fit."""
    root = H.parent / "2026-12-10_candidate-funnel"
    sys.path.insert(0, str(root / "scripts"))
    from supplement import train_dense, train_hard
    training = []
    for path in sorted((root / "results/round2b/pairs").glob("*.npz")):
        with np.load(path) as f:
            if str(f["dataset"]) != "dev_lo":
                continue
            b, e = f["main_bij"][:72], f["main_e"][:72]
            support = np.log(np.maximum(b, .3))
            conflict = e[:,2]+e[:,7]
            x = np.column_stack((support-support.max(), np.log(e[:,1]+.02)+np.log(e[:,6]+.02), conflict))
            training.append(dict(X=x, conflict=conflict, ok=f["main_ok1"][:72]))
    return train_dense(training), train_hard(training)


pool = res["same pool"]
dense_w, (threshold, hard_w) = control_parameters()
require(threshold == pool["threshold"] and close(dense_w, pool["dense_weights"]) and close(hard_w, pool["hard_weights"]), "control parameters")
controls = ["hard", "support", "no_support", "regscorer_same_pool"]
require(pool["order"] == controls)
chosen, labels = [], []
for z in Z:
    b, e = z["bij"], z["e"]
    require(0 < len(b) == len(e) == len(z["reg"]) == len(z["ok1"]) <= 72, "pool size")
    conflict = e[:,2] + e[:,7]
    dense = np.log(e[:,1]+.02) + np.log(e[:,6]+.02)
    support = np.log(np.maximum(b,.3))
    ids = np.flatnonzero(conflict <= threshold)
    if ids.size == 0:
        ids = np.arange(len(b))
    hard = np.column_stack((support-support.max(),dense))[ids] @ hard_w
    no_support = np.column_stack((dense,conflict)) @ dense_w
    idx = [ids[hard.argmax()], b.argmax(), no_support.argmax(), z["reg"].argmax()]
    chosen.append(idx)
    labels.append(right(z["T1"][idx], z["truth"]))
require(np.array_equal(chosen, pool["indices"]), "same pool indices")
require(np.array_equal(labels, pool["correct"]), "same pool labels")
require(res["high-overlap draws dropped (no high pair drawn)"] == (int((~keep).sum()) if (~low).any() else 0))
for band, mask, weights_band in (("low",low,WL), ("high",~low,WH if (~low).any() else None)):
    if not mask.any():
        continue
    den = weights_band.sum(1)
    for i, key in enumerate(controls):
        d = 100 * (okf[mask] - np.array(labels)[mask,i])
        q = q95((weights_band @ d)[den>0] / den[den>0])
        row = res[band+": frozen minus"][key]
        require(close([d.mean(), *q], [row["delta_pp"], *row["ci95"]]), key)
        require((row["better"], row["worse"]) == ((d>0).sum(), (d<0).sum()), key)
        if band == "low" and key == "hard":
            hard_lb = float(q[0])  # this recheck's own bound, used for outcome case 3
        if band == "low":
            if not np.isfinite(q).all():
                wording = "not estimable"
            elif key == "hard":  # protocol 11.9 wording classes, derived here from this script's own interval
                wording = (HARD["lower"] if q[0] > 0 else HARD["upper"] if q[1] < 0 else HARD["zero"])
            else:
                wording = "ours is more accurate" if q[0]>0 else key+" is more accurate" if q[1]<0 else "no difference confirmed"
            require(pool["wording"][key] == (HARD["none"] if key == "hard" and wording == "not estimable" else wording), key)
# protocol 11.9 key test, rechecked with this script's own labels, k and bootstrap weights
from scipy.stats import binomtest
KT = res["key test: frozen vs same-pool SVC-style hard threshold (protocol 11.9)"]
my_k = []
for z in Z:
    f = H.parents[1] / "04_data/processed/scenefun3d_v4/pairs" / str(z["match_file"])
    with np.load(f) as w:
        n_rows = len(w["kpts_src"])
        j = np.arange(n_rows) if n_rows <= 5000 else np.sort(np.random.default_rng(1000 + int(f.stem)).choice(n_rows, size=5000, replace=False))
        G = np.asarray(z["truth"], float)
        my_k.append(int((np.linalg.norm(w["kpts_src"][j].astype(float) @ G[:3, :3].T + G[:3, 3] - w["kpts_dst"][j].astype(float), axis=1) < 0.1).sum()))
my_k = np.array(my_k)
require(KT["k by pair"] == my_k.tolist(), "key test k")
hard_col = np.array(labels)[:, 0]
for tag, sub in (("low overlap (primary line)", np.ones(low.sum(), bool)),
                 ("weak-evidence stratum 20 <= k < 70 (secondary)", (my_k[low] >= 20) & (my_k[low] < 70))):
    row = KT[tag]
    if not sub.any():
        require(row == {"not estimable": "no pair in the stratum", "wording (protocol 11.9)": HARD["none"]}, tag)
        continue
    d = 100 * (okf[low] - hard_col[low])[sub]
    W = WL[:, sub]
    den = W.sum(1)
    q = q95((W @ d)[den > 0] / den[den > 0])
    better, worse = int((d > 0).sum()), int((d < 0).sum())
    p_exact = float(binomtest(better, better + worse, 0.5).pvalue) if better + worse else 1.0
    require(close([d.mean(), *q, p_exact], [row["delta_pp"], *row["ci95"], row["mcnemar_exact_p_two_sided"]]), tag)
    require((row["better"], row["worse"], row["lower bound > 0"]) == (better, worse, bool(np.isfinite(q[0]) and q[0] > 0)), tag)
    mine_word = (HARD["none"] if not np.isfinite(q).all() else HARD["lower"] if q[0] > 0 else HARD["upper"] if q[1] < 0 else HARD["zero"])
    require(row.get("wording (protocol 11.9)") == mine_word, tag + " wording")
    require(tag.startswith("low") or row.get("pairs") == int(sub.sum()), tag + " pairs")
print("key test (11.9) recomputed:", {t: KT[t].get("lower bound > 0") for t in KT if t != "k by pair"})
for group in ("all12","public10"):
    subset = [n for n in names if group=="all12" or not n.startswith("line")]
    require(res["A, both row sets (reported)"][group] == {
        "1": all(mine["A1"][n][0]>=2 and mine["A1"][n][1][0]>0 for n in subset),
        "2": bool(mine["A2"]) and all(mine["A2"][n][0]>-1 for n in subset)})
# rotation sensitivity: reported only. Not estimable (report or here) is recorded and does not block the certificate;
# when both sides compute, every row and band must agree exactly.
S = res["rotation error, stored vs projected reference (reported only)"]
if "not estimable" in S:
    sens = {"status": "not estimable in the report", "detail": S["not estimable"]}
else:
    try:
        rows_s = sensitivity_rows(Z, names, low)
    except Exception as exc:
        rows_s, sens = None, {"status": "not computable in the recheck", "detail": repr(exc)[:300]}
    if rows_s is not None:
        require(set(S) - {"reference max |R^T R - I|", "definition"} == set(rows_s), "rotation sensitivity rows")
        for n, c in rows_s.items():
            r = S[n]
            require((r["valid_low"], r["valid_high"], r["labels_differ_low"], r["labels_differ_high"]) == c, "rotation sensitivity " + n)
        sens = {"status": "agrees row by row and band by band", "rows": len(rows_s),
                "label changes": {n: c[2] + c[3] for n, c in rows_s.items()}}
print("rotation sensitivity (reported only):", sens)
# outcome cases of protocol 11.3, recomputed from the decisions checked above and this recheck's own hard bound
estimable = bool(np.isfinite(hard_lb))
sep = bool(estimable and hard_lb > 0)
a1, a2, b_ok = flags["A"]["1"], flags["A"]["2"], all(flags["B"].values())
pub = all(mine["A1"][n][0] >= 2 and mine["A1"][n][1][0] > 0 for n in names if not n.startswith("line"))
cases = [c for c, holds in ((1, a1 and a2), (2, not a1 and pub), ("2b", a1 and not a2 and sep), (3, a1 and not sep),
                            (4, not a1 and not pub), (5, not b_ok)) if holds]  # 2b: written as case 2 (user decision 2026-12-13)
E = res["endpoints and outcome cases"]
require({k: E[k] for k in ("cases", "A outcome not covered by cases 1-4", "case 6 obligations (every outcome; not a record of completion)",
         "A1 primary", "A2 secondary", "A complete (A1 and A2)", "public10 A1", "hard threshold lower bound estimable",
         "hard threshold separated (lower bound > 0)", "B secondary")}
        == {"cases": cases, "A outcome not covered by cases 1-4": not any(c in cases for c in (1, 2, "2b", 3, 4)), "case 6 obligations (every outcome; not a record of completion)": CASE6,
            "A1 primary": a1, "A2 secondary": a2, "A complete (A1 and A2)": a1 and a2, "public10 A1": pub,
            "hard threshold lower bound estimable": estimable, "hard threshold separated (lower bound > 0)": sep, "B secondary": b_ok}, "outcome cases")
print("outcome cases recomputed:", cases)
require(report.read_bytes() == original, "report changed")
from v4_integrity import atomic
from v4 import certify
certify(stamp)
atomic(H / "results/recheck_sensitivity.json", sens)  # written only after every check and the certificate have passed
print("candidate labels, four same-pool controls, decisions and intervals agree")
