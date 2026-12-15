"""Figure for part C: truth support and best wrong support versus k (development pairs, with V1 medians), and the
fitted probability that the truth wins, by support alone and by the full frozen score after injection.
Reads results/pairs_k.csv and results/k_dose.json; writes 07_results/figures/k_dose_support.png.
Usage: python -I scripts/plot_k_dose.py"""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm

H = Path(__file__).resolve().parents[1]; R = H.parents[1]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
rows = list(csv.DictReader(open(H / "results/pairs_k.csv", encoding="utf-8")))
res = json.loads((H / "results/k_dose.json").read_text(encoding="utf-8"))
edges = [0, 10, 20, 35, 70]; names = ["k<10", "10-19", "20-34", "35-69", ">=70"]

def med(tag, key):
    out = []
    for lo, hi in zip(edges, edges[1:] + [10**9]):
        v = [float(r[key]) for r in rows if r["set"] == tag and lo <= int(r["k"]) < hi]
        out.append(np.median(v))
    return np.array(out)

plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=200)

# left: dev scatter of the support difference, bin medians of the two supports (dev solid, V1 dashed)
dev = [r for r in rows if r["set"] == "dev"]
k = np.array([int(r["k"]) for r in dev]); ds = np.array([float(r["dsupport"]) for r in dev])
a.scatter(k + 1, ds, s=6, color=MUTED, alpha=.35, linewidths=0, label="开发集逐对：真值支持 − 最好错解支持")
x = np.array([5, 15, 27, 50, 140]) + 1
for tag, ls in (("dev", "-"), ("V1", "--")):
    a.plot(x, med(tag, "truth_support"), ls, color=BLUE, lw=2, marker="o", ms=4, label=f"真值支持，分档中位（{'开发集' if tag == 'dev' else 'V1'}）")
    a.plot(x, med(tag, "best_wrong_support"), ls, color=ORANGE, lw=2, marker="o", ms=4, label=f"池内最好错解支持，分档中位（{'开发集' if tag == 'dev' else 'V1'}）")
a.axhline(0, color=INK, lw=.8)
a.set_xscale("log"); a.set_xlabel("真匹配数 k + 1（对数轴）"); a.set_ylabel("冻结支持度")
a.set_ylim(-40, 80); a.grid(axis="y", color=GRID, lw=.6)
a.set_title("支持度与 k（分档中位点画在档内代表位置）", fontsize=9, color=INK, loc="left")
a.legend(fontsize=6.5, frameon=False, loc="upper left")

# right: fitted P(truth wins) versus k, by support alone and after injection with the full frozen score
grid = np.logspace(0, np.log10(800), 200)
def curve(key, cont):
    y = np.array([float(float(r[key]) > 0) if cont else float(r[key] == "True") for r in dev])
    f = sm.Logit(y, sm.add_constant(np.log1p(k))).fit(disp=0)
    return f.predict(sm.add_constant(np.log(grid)))
C = res["C"]["dev"]
for key, cont, col, lab, ks in (("dsupport", True, BLUE, "真值支持 > 池内最好错解支持", C["k_star_support"]),
                               ("inject_refined", False, ORANGE, "注入真值后按完整冻结打分", C["k_star_injected_truth_refined"])):
    b.plot(grid, curve(key, cont), color=col, lw=2, label=f"{lab}，k* = {ks['k_star']:.0f}（{ks['space_bootstrap_95'][0]:.0f}–{ks['space_bootstrap_95'][1]:.0f}）")
    b.axvline(ks["k_star"] + 1, color=col, lw=.8, ls=":")
b.axhline(.9, color=INK, lw=.8, ls="--"); b.text(560, .87, "0.9", fontsize=7, color=INK, ha="right")
b.set_xscale("log"); b.set_xlabel("真匹配数 k + 1（对数轴）"); b.set_ylabel("拟合概率"); b.set_ylim(0, 1.02)
b.grid(axis="y", color=GRID, lw=.6)
b.set_title("真值胜出概率的 logistic 拟合（开发集 653 对）", fontsize=9, color=INK, loc="left")
b.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0, .86))
fig.text(.01, .01, "探索性分析。k 为 5000 行子采样中真值残差 < 0.1 m 的匹配数，需用真值才能算。区间为按空间的聚类自助法（6 个空间，2000 次）。",
         fontsize=6.5, color=MUTED)
fig.tight_layout(rect=(0, .04, 1, 1))
out = R / "07_results/figures/k_dose_support.png"; out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out); print(out)
