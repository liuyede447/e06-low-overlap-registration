"""KITTI with the raw-cloud SVC check merged into the main tables by the rule of addendum_kitti_raw.md. Writes results/result_raw.json and .md; result.json stays."""
import copy
import json

import numpy as np

import report as Q
from inputs import OUT, Group, read

ids = Group("kitti").ids()
N, O, F, FO = ([read(OUT / d / f"{k}.npz") for k in ids] for d in ("svc_raw/kitti", "svc/kitti", "svc_raw/refined", "refined/kitti"))
c, e = [str(r["cluster"]) for r in N], np.array([int(r["e06"]) for r in N])
assert [int(r["e06"]) for r in O] == e.tolist() and [str(r["cluster"]) for r in O] == c
col = lambda R, q: np.array([float(r[q]) for r in R])
rows = {"A grid": col(O, "a_ok"), "A raw clouds": col(N, "a_ok"), "B grid": col(O, "b_ok"), "B grid, refined": col(FO, "b_ok"), "B raw clouds": col(N, "b_ok"), "B raw clouds, refined": col(F, "b_ok"),
        "inlier order grid": col(O, "ic_ok"), "inlier order raw clouds": col(N, "ic_ok"), "support order grid": col(O, "ded_ok"), "support order raw clouds": col(N, "ded_ok"),
        "support+overlap, no check": col(N, "a_first_ok"), "inlier order, no check": col(N, "ic_first_ok")}
R = {k: Q.compare("kitti", e, v, c) for k, v in rows.items()}
res, out = json.loads((OUT / "result.json").read_text(encoding="utf-8")), {"kitti": R, "main": {}, "case": {}, "sentences": {}}
T = Q.sentences()
for q in "AB":
    best = max((k for k in rows if k.startswith(q + " ")), key=lambda k: rows[k].mean())
    M = copy.deepcopy(res["main"][q])
    M["kitti"] = R[best] | {"version": best}
    out["main"][q], out["case"][q] = M, Q.overall(M)
    out["sentences"][f"main {q}"] = Q.fill(T[q, Q.overall(M)], M)
    if q == "A":
        out["sentences"]["abstract A"] = Q.fill(T["abstract A", Q.overall(M)], M)
out["truth_passes"] = round(100 * float(np.mean([bool(r["truth_passes"]) for r in N])), 2)
out["none_passed"] = {q: [int(sum(int(r[f"{q}_rank"]) == 0 for r in S)) for S in (O, N)] for q in "ab"}
(OUT / "result_raw.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
L = ["# KITTI：原始点云版 SVC\n", "由 `scripts/report_raw.py` 生成，规则见 `addendum_kitti_raw.md`。差值为 E06 减对照，单位百分点；95% 整组自助区间，1,968 对，68 个扫描组。\n",
     f"真值位姿通过率（原始点云，全部 1,968 对）：{out['truth_passes']}%。无一候选通过的对数（抽稀、原始）：{out['none_passed']}\n",
     "| 行 | 对照召回 | 差值 | 95% 区间 | 救回:丢失 | 判定 |", "|---|---:|---:|---|---:|---|"]
L += [f"| {k} | {r['other']} | {r['delta']:+.2f} | [{r['lo']:.2f}, {r['hi']:.2f}] | {r['rescued']}:{r['lost']} | {r['case']} |" for k, r in R.items()]
L += ["\n## 换入后的整项判定和句子\n"] + [f"- {q}：KITTI 取 `{out['main'][q]['kitti']['version']}`，整项 {out['case'][q]}" for q in "AB"] + [""] + [f"**{k}**\n\n> {v}\n" for k, v in out["sentences"].items()]
(OUT / "result_raw.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
