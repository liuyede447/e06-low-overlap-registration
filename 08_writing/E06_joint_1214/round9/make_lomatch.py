"""Turn results/final/result.json (3DLoMatch/3DMatch final test) into the LaTeX table and a plain summary.

Reads only the aggregate result.json written by scripts/final_report.py; never the per-pair files.
Usage: python make_lomatch.py  -> writes paper/_r5floats/tab_lomatch.tex and lomatch_summary.txt
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parents[2] / "06_experiments/2026-12-11_registration-accept/results/final/result.json"
NATIVE = [("turbo_IN", "TurboReg (IN)"), ("turbo_MAE", "TurboReg (MAE)"), ("turbo_MSE", "TurboReg (MSE)"),
          ("sc2pcr", "SC$^2$-PCR"), ("hypergct", "HyperGCT"), ("line", "\\texttt{line\\_fine}")]
KINDS = [k for k in ("fpfh", "fcgf", "predator")]


N_PAIRS = {("recall_low", False): 905, ("recall_high", False): 778, ("recall_low", True): 1781}


def f(x, n=None):
    """Format a recall. result.json stores 2-decimal percentages of k/n; recover k and round once."""
    if x is None:
        return "--"
    if n:
        k = round(x * n / 100)
        assert abs(100 * k / n - x) < 0.006, (x, n)
        x = 100 * k / n
    return f"{x:.1f}"


def main():
    r = json.loads(RES.read_text(encoding="utf-8"))
    kinds = [k for k in KINDS if k in r]
    cols = [(k, "recall_low", False) for k in kinds] + [(k, "recall_high", False) for k in kinds if k != "predator"] \
        + [(k, "recall_low", True) for k in kinds]
    def get(k, part, eight):
        x = r[k]["all_eight_scenes"] if eight else r[k]
        return x[part]
    for k, part, eight in cols:  # main table shows refined baselines; raw must not be higher anywhere shown
        g = get(k, part, eight)
        for key, _ in NATIVE:
            assert g[key + "_raw"] <= g[key + "_refined"] + 1e-9, (k, part, eight, key)
    lines = []
    for key, name in NATIVE:
        lines.append(f"{name} & " + " & ".join(f(get(k, p_, e)[key + '_refined'], N_PAIRS[(p_, e)]) for k, p_, e in cols) + " \\\\")
    lines.append("\\midrule")
    lines.append("RegScorer (same pool) & " + " & ".join(f(get(k, p_, e)["regscorer"], N_PAIRS[(p_, e)]) for k, p_, e in cols) + " \\\\")
    lines.append("E06 & " + " & ".join("\\textbf{" + f(get(k, p_, e)["frozen"], N_PAIRS[(p_, e)]) + "}" for k, p_, e in cols) + " \\\\")
    lines.append("\\midrule")
    lines.append("Correct pose in pool & " + " & ".join(f(get(k, p_, e)["pool72"], N_PAIRS[(p_, e)]) for k, p_, e in cols) + " \\\\")
    hd = {"fpfh": "FPFH", "fcgf": "FCGF", "predator": "Pred."}
    head = " & ".join(hd[k] for k, _, _ in cols)
    nlo, nhi = len(kinds), len([c for c in cols if c[1] == "recall_high"])
    tex = (r"""\begin{table*}[t]
\centering\footnotesize
\caption{Registration recall (\%%) on the standard 3DMatch/3DLoMatch test scenes. Locked columns: the four scenes not used before this single run, which alone decide criterion A$'$. All-eight columns add the four scenes used during development and are given for orientation only (the literature protocol is reported in the text). Baselines are shown after refinement; raw variants were lower in every column (locked columns in Supplementary Table~S18). All methods share the same correspondences for a given descriptor. Predator is reported on 3DLoMatch only. Success: rotation error $\le 15^\circ$ and translation error $\le 0.30$\,m. Pred.: Predator.}
\label{tab:lomatch}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{l%s}
\toprule
 & \multicolumn{%d}{c}{3DLoMatch, locked (905)} & \multicolumn{%d}{c}{3DMatch, locked (778)} & \multicolumn{%d}{c}{3DLoMatch, all eight (1781)} \\
\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}\cmidrule(lr){%d-%d}
Method & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % ("c" * len(cols), nlo, nhi, nlo, 1 + nlo, 2 + nlo, 1 + nlo + nhi, 2 + nlo + nhi, 1 + len(cols), head, "\n".join(lines)))
    (HERE / "paper/_r5floats/tab_lomatch.tex").write_text(tex, encoding="utf-8")
    # full raw/refined table for the supplement (locked scenes; Predator 3DLoMatch only)
    sc = [(k, "recall_low") for k in kinds] + [(k, "recall_high") for k in kinds if k != "predator"]
    sl = []
    for key, name in NATIVE:
        for v in ("raw", "refined"):
            sl.append(f"{name} {v} & " + " & ".join(f(r[k][p_][key + '_' + v], N_PAIRS[(p_, False)]) for k, p_ in sc) + " \\\\")
    sl.append("\\midrule")
    sl.append("RegScorer (same pool) & " + " & ".join(f(r[k][p_]["regscorer"], N_PAIRS[(p_, False)]) for k, p_ in sc) + " \\\\")
    sl.append("E06 & " + " & ".join(f(r[k][p_]["frozen"], N_PAIRS[(p_, False)]) for k, p_ in sc) + " \\\\")
    stex = (r"""\begin{table}[ht]
\centering\footnotesize
\caption{Recall (\%%) of every comparator row on the four locked scenes, raw and refined. Criterion A$'$ compares E06 with each of the twelve baseline rows.}
\label{tab:s_lomatch_full}
\begin{tabular}{l%s}
\toprule
 & \multicolumn{%d}{c}{3DLoMatch (905)} & \multicolumn{%d}{c}{3DMatch (778)} \\
\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}
Method & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % ("c" * len(sc), nlo, nhi, 1 + nlo, 2 + nlo, 1 + len(sc), " & ".join(hd[k] for k, _ in sc), "\n".join(sl)))
    (HERE / "supp_lomatch_full.tex").write_text(stex, encoding="utf-8")
    (HERE / "paper/supp/lomatch_full.tex").write_text(stex, encoding="utf-8")

    out = []
    v = r["verdict"]
    out.append(f"verdict: {json.dumps(v)}")
    for k in kinds:
        x = r[k]
        out.append(f"== {k}: A_holds={x['A_holds']} {x['A']}")
        out.append("  low minus: " + ", ".join(f"{a}={b:.2f}" for a, b in x["low_minus"].items()))
        out.append("  high minus: " + ", ".join(f"{a}={b:.2f}" for a, b in x["high_minus"].items()))
        out.append("  min low margin over 12 rows: %.2f" % min(b for a, b in x["low_minus"].items() if a != "regscorer"))
        out.append("  ci95 fragments low (min lower bound over rows): %.2f" % min(c[0] for a, c in x["ci95_fragments_low"].items() if a != "regscorer"))
        for s, d in x["by_scene_low_minus"].items():
            out.append(f"  scene {s}: min over rows {min(b for a, b in d.items() if a != 'regscorer'):.2f}  regscorer {d['regscorer']:.2f}")
        t = x["trust_low"]["main"]
        out.append(f"  trust low main: accepted {t.get('accepted')} ({t.get('accepted_pct')}%), wrong {t.get('accepted_wrong')}, error {t.get('error_pct')}%")
        if "all_eight_scenes" in x:
            e = x["all_eight_scenes"]
            out.append(f"  ALL EIGHT low: frozen {e['recall_low']['frozen']}, regscorer {e['recall_low']['regscorer']}, best native {max((b, a) for a, b in e['recall_low'].items() if a not in ('frozen', 'regscorer', 'pool72'))}")
            out.append(f"  ALL EIGHT high: frozen {e['recall_high']['frozen']}, best native {max((b, a) for a, b in e['recall_high'].items() if a not in ('frozen', 'regscorer', 'pool72'))}")
    (HERE / "lomatch_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
