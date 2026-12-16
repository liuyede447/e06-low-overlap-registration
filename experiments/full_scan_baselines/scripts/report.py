"""Differences, intervals, cases and the sentences fixed in plan.md. Usage: report.py  (needs svc, scvc and refined results of every group)"""
import json
import re

import numpy as np

from inputs import DATA, GROUPS, HERE, OUT, Group, read

NAMES = {"v4": "V4", "lo_fpfh": "3DLoMatch with FPFH", "lo_fcgf": "3DLoMatch with FCGF", "lo_predator": "3DLoMatch with Predator", "lo_geotr": "3DLoMatch with GeoTransformer", "kitti": "KITTI"}
SCVC = ("v4", "lo_fpfh", "lo_fcgf", "kitti")
MAIN = {"A": GROUPS, "B": GROUPS, "C": SCVC}
NUMBER = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def draws(name, u):
    """Cluster counts per resample, as in v4_report.compare, final_report.judge and kitti_report.compare."""
    g = np.random.default_rng(2026)
    if name.startswith("lo_") or name.startswith("used_"):
        return np.array([np.bincount(g.integers(0, u, u), minlength=u) for _ in range(5000)])
    if name == "kitti":
        return g.multinomial(u, np.full(u, 1 / u), 10000)
    return np.array([np.bincount(r, minlength=u) for r in g.integers(u, size=(10000, u))])


def compare(name, x, y, c):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if name == "kitti":
        c = np.asarray(c, int)
    d = 100 * (x - y)
    u, j = (np.unique(c, return_inverse=True) if name == "kitti" or name.startswith("v4") else first_seen(c))
    W = draws(name, len(u))
    q = (W @ np.bincount(j, d)) / (W @ np.bincount(j))
    lo, hi = np.quantile(q, [0.025, 0.975])
    m = 16
    return dict(e06=round(100 * x.mean(), 2), other=round(100 * y.mean(), 2), delta=round(float(d.mean()), 2), lo=round(float(lo), 2), hi=round(float(hi), 2), rescued=int((d > 0).sum()), lost=int((d < 0).sum()), n=len(d), clusters=len(u),
                adjusted=[round(float(v), 2) for v in np.quantile(q, [0.025 / m, 1 - 0.025 / m])], case="lead" if lo > 0 else "behind" if hi < 0 else "zero")


def first_seen(c):
    """Clusters numbered in the order of their first pair, the order final_report.py draws from."""
    u = list(dict.fromkeys(c))
    return u, np.array([u.index(v) for v in c])


def group(name):
    g = Group(name)
    ids = g.ids()
    if name.startswith("lo_"):  # final_report.py reads the files in name order
        ids = sorted(ids, key=lambda k: k + ".npz")
    S = [read(OUT / f"svc/{name}/{k}.npz") for k in ids]
    R = [read(OUT / f"refined/{name}/{k}.npz") for k in ids]
    D = {"e06": [r["e06"] for r in S], "support_overlap_svc": [r["a_ok"] for r in S], "support_overlap": [r["a_first_ok"] for r in S], "inliers": [r["ic_first_ok"] for r in S], "inliers_svc": [r["ic_ok"] for r in S],
         "support_svc": [r["ded_ok"] for r in S], "svc_raw": [r["b_ok"] for r in S], "svc_refined": [r["b_ok"] for r in R], "sc2_inliers": [r["b_first_ok"] for r in S], "pool": [r["pool"] for r in S]}
    note = {"svc_fallback": int(sum(int(r["a_rank"]) == 0 for r in S)), "published_fallback": int(sum(int(r["b_rank"]) == 0 for r in S)), "published_failed": int(sum(int(r["b_rank"]) < 0 for r in S)), "surface_check_above_1e-3": int(sum(float(r["check"]) > 1e-3 for r in R))}
    if name in SCVC or name == "v4hi":
        V = [read(OUT / f"scvc/{name}/{k}.npz") for k in ids]
        assert [int(v["e06"]) for v in V] == [int(x) for x in D["e06"]]
        for i in range(3):
            D |= {f"scvc_raw_{i + 1}": [v["ok"][i] for v in V], f"scvc_refined_{i + 1}": [r["s_ok"][i] for r in R]}
        D["scvc_scoring"] = [v["win_ok"] for v in V]
        note["scvc_failures"] = [int(sum(not np.isfinite(v["pose"][i]).all() for v in V)) for i in range(3)]
        note["scvc_seconds_median"] = round(float(np.nanmedian([v["sec"] for v in V])), 2)
    return {k: np.array(v, float) for k, v in D.items()}, np.array([str(r["cluster"]) for r in S]), note


def reproduction():
    """Recall of our build on the 1,726 pairs of the authors' table (three repeats), E06 is not touched."""
    out = {}
    for kind, (lo, hi) in {"fpfh": (60.2, 64.6), "fcgf": (62.4, 67.3)}.items():
        ok = []
        for part in ("used", "lo"):
            for p in sorted((OUT / f"scvc/{part}_{kind}").glob("*.npz")):
                a, b = map(int, p.stem.split("_")[-2:])
                if abs(a - b) >= 2:
                    ok.append(read(p)["ok"])
        r = 100 * np.mean(ok, 0)
        out[kind] = dict(pairs=len(ok), recall=r.round(2).tolist(), limits=[lo, hi], holds=bool(len(ok) == 1726 and lo <= r[0] <= hi))
    return out


def sentences():
    """The templates, read from plan.md so that only one copy exists."""
    t = (HERE / "plan.md").read_text(encoding="utf-8")
    S, where, case = {}, None, None
    for l in t.split("\n"):
        if m := re.match(r"### 正文：(开头|A|B|C)", l):
            where, case = m[1], "all" if m[1] == "开头" else None
        elif l.startswith("### 摘要"):
            where = "abstract"
        elif l.startswith("### 结论"):
            where = None
        elif where in "ABC" if where and len(where) == 1 else False:
            case = {"**领先**": "lead", "**跨零**": "zero", "**落后**": "behind"}.get(l.strip(), case)
            if l.startswith("> "):
                S[where, case] = l[2:]
        if where == "开头" and l.startswith("> "):
            S["open"] = l[2:]
        if where == "abstract" and (m := re.match(r"\| (领先|跨零|落后) \| (.*) \| (.*) \|$", l)):
            c = {"领先": "lead", "跨零": "zero", "落后": "behind"}[m[1]]
            S["abstract A", c], S["abstract C", c] = m[2], m[3]
    assert len(S) == 1 + 9 + 6, len(S)
    return S


def fill(t, R):
    """R: group -> comparison. The listed groups are those of the overall case."""
    case = overall(R)
    by = {c: [g for g in R if R[g]["case"] == c] for c in ("lead", "zero", "behind")}
    d = {g: R[g]["delta"] for g in R}
    small = min(d, key=d.get)
    pp = lambda g: f"{NAMES[g]}, ${R[g]['delta']:+.2f}$\\,pp $[{R[g]['lo']:.2f}, {R[g]['hi']:.2f}]$"
    V = {"list": "; ".join(pp(g) for g in by[case]), "m": f"{min(d.values()):.2f}", "M": f"{max(d.values()):.2f}", "a": NUMBER.get(len(by["lead"]), "none"), "b": NUMBER.get(len(by["zero"]), "none"), "c": NUMBER.get(len(by["behind"]), "none"),
         "S": NAMES[small], "L": f"{R[small]['lo']:.2f}", "H": f"{R[small]['hi']:.2f}"}
    s = re.sub(r"@(list|[mMabcSLH])\b", lambda m: V[m[1]], t)
    if case == "behind" and (by["lead"] or by["zero"]):
        s = s.rstrip(".") + f"; E06 led in {V['a']} and {V['b']} were inconclusive."
    return s


def overall(R):
    c = [R[g]["case"] for g in R]
    return "behind" if "behind" in c else "zero" if "zero" in c else "lead"


def main():
    res = {"reproduction": reproduction(), "main": {"A": {}, "B": {}, "C": {}}, "other": {}, "recall": {}, "notes": {}}
    for name in (*GROUPS, "v4hi"):
        D, c, note = group(name)
        res["recall"][name] = {k: round(100 * float(v.mean()), 2) for k, v in D.items()}
        better = lambda a, b: a if D[a].mean() >= D[b].mean() else b
        use = {"A": "support_overlap_svc", "B": better("svc_raw", "svc_refined")} | ({"C": better("scvc_raw_1", "scvc_refined_1")} if "scvc_raw_1" in D else {})
        for q, k in use.items():
            (res["main"][q] if name != "v4hi" else res["other"].setdefault(name, {}))[name if name != "v4hi" else q] = compare(name, D["e06"], D[k], c) | {"version": k}
        res["other"].setdefault(name, {}).update({k: compare(name, D["e06"], D[k], c) for k in ("inliers_svc", "support_svc", "scvc_scoring", "scvc_raw_2", "scvc_raw_3", "scvc_refined_2", "scvc_refined_3") if k in D})
        res["notes"][name] = note
    T = sentences()
    res["case"] = {q: overall(R) for q, R in res["main"].items()}
    res["sentences"] = {"main open": T["open"]} | {f"main {q}": fill(T[q, res["case"][q]], R) for q, R in res["main"].items()} | {f"abstract {q}": fill(T[f"abstract {q}", res["case"][q]], res["main"][q]) for q in "AC"}
    ok = all(v["holds"] for v in res["reproduction"].values())
    if not ok:
        res["sentences"]["abstract C"] = "(withheld: the build did not reproduce the published recall)"
        res["sentences"]["main C"] += " Our build gave " + " and ".join(f"{v['recall'][0]:.1f}\\% with {k.upper()}" for k, v in res["reproduction"].items()) + " on the authors' 1,726 pairs, against 62.2--62.6\\% with FPFH and 64.4--65.3\\% with FCGF in their table."
    (OUT / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# SVC 与 SCVC 事后补跑：结果\n", "由 `scripts/report.py` 生成。差值为 E06 减对照，单位百分点；区间为 95% 整组自助。\n", f"SCVC 复现：{json.dumps(res['reproduction'])}\n"]
    for q, n in (("A", "SVC 规则，同一批候选"), ("B", "SVC 原论文系统"), ("C", "SCVC 官方系统")):
        L += [f"\n## {q}：{n}，整项判定 {res['case'][q]}\n", "| 组 | 对数 | E06 | 对照 | 版本 | 差值 | 95% 区间 | 救回:丢失 | 判定 |", "|---|---:|---:|---:|---|---:|---|---:|---|"]
        L += [f"| {NAMES[g]} | {r['n']} | {r['e06']} | {r['other']} | {r['version']} | {r['delta']:+.2f} | [{r['lo']:.2f}, {r['hi']:.2f}] | {r['rescued']}:{r['lost']} | {r['case']} |" for g, r in res["main"][q].items()]
    L += ["\n## 自动选出的句子\n"] + [f"**{k}**\n\n> {v}\n" for k, v in res["sentences"].items()]
    (OUT / "result.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
