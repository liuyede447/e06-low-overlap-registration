"""Summarise results/funnel/pairs.jsonl: where each failing dev_lo pair loses the correct pose. Usage: python -I scripts/attribute.py"""
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(x) for x in (ROOT / "results/funnel/pairs.jsonl").read_text(encoding="utf-8").splitlines()]
pct = lambda v: round(100 * float(np.mean(v)), 2)
print("n", len(rows))
for k in rows[0]["hits"]:
    print(f"{k:16s}", {h: pct([r["hits"][k][h] for r in rows]) for h in rows[0]["hits"][k]})
for k in rows[0]["rr"]:
    print(f"{k:12s}", {m: pct([r["rr"][k][m] for r in rows]) for m in rows[0]["rr"][k]})


def cause(r):
    if r["rr"]["pool72"]["det_svc"]:
        return "0 成功"
    if not r["hits"]["A_all"]["fine"]:
        return "1 搜索没有产生"
    if not r["hits"]["C_pool72"]["fine"]:
        return "2 筛选丢失"
    if not r["good_passes_svc"]["pool72"]["sees"]:
        return "3 视线规则拒绝或未检查到"
    return "4 得分不如错误位姿"


C = collections.defaultdict(list)
for r in rows:
    C[cause(r)].append(r)
fail = sum(len(v) for k, v in C.items() if k[0] != "0")
for k in sorted(C):
    v = C[k]
    med = lambda f: round(float(np.median([f(r) for r in v])), 3)
    print(k, len(v), "占失败 %.1f%%" % (100 * len(v) / fail) if k[0] != "0" else "", {
        "真内点": med(lambda r: r["gt_inliers"]), "内点率%": med(lambda r: 100 * r["gt_inliers"] / r["n_corr"]), "真值得分/最高错误": med(lambda r: r["gt_bij"] / max(r["best_wrong_bij"], 1e-6)),
        "真值超过错误%": pct([r["gt_bij"] > r["best_wrong_bij"] for r in v]), "真值过视线%": pct([r["gt_passes_svc"] for r in v]), "最好名次": med(lambda r: r["best_rank"] if r["best_rank"] is not None else 4000),
        "正确候选数": med(lambda r: r["n_good_raw"]), "三点全真%": pct([r["max_true_in_clique"] == 3 for r in v]), "加真值后成功%": pct([r["rr"]["pool72+gt"]["det_svc"] for r in v]), "全部候选成功%": pct([r["rr"]["all"]["det_svc"] for r in v])})
    print("   场景", dict(collections.Counter(r["scene"] for r in v)))
