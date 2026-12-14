"""Data figures of the paper, drawn only from stored results. Usage: python scripts/paper_figures.py [--draft]

--draft uses the rehearsal pairs where the confirmatory results do not exist yet and writes to results/draft_figures, never to 07_results.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from reliable_score import trust

DRAFT = "--draft" in sys.argv
OUT = HERE / "results/draft_figures" if DRAFT else HERE.parents[1] / "07_results/figures"
RULES = json.loads((HERE / "results/v2/freeze.json").read_text(encoding="utf-8"))["rules"]
LAST = -1e9
# fixed colours and line styles: identity is never carried by colour alone
LOOK = {"main": ("All seven signals", "#257de0", "-"), "lead": ("Score margin only", "#f47230", "--"), "refit": ("Evidence terms, refitted", "#00b894", "-."), "score": ("Selection score", "#2b2b2b", ":")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.4})


def rows(folder):
    """Labels and the four scores of the low-overlap pairs of an indoor run."""
    R = []
    for p in sorted(Path(folder).glob("*.npz")):
        with np.load(p) as z:
            if str(z["dataset"]) == "lo":
                v = {k: float(z[k]) for k in RULES["main"]["inputs"]}
                R.append([bool(z["ok"]), float(z["score"])] + [trust(v, RULES[k]) for k in ("main", "lead", "refit")])
    R = np.array(R, float)
    return R[:, 0], dict(zip(("score", "main", "lead", "refit"), np.where(np.isfinite(R[:, 1:]), R[:, 1:], LAST).T))


def kitti():
    """Outdoor pairs beyond 10 m with the models fitted indoors; the labels use 5 degrees and 1.2 or 1.8 m."""
    ok, R = [], []
    for p in sorted((HERE / "results/kitti/check").glob("*.npz")):
        with np.load(p) as z:
            if str(z["sub"]) == "lc0":
                continue
            deg, sixth = z["err1"][int(z["best"])]
            ok.append(deg <= 5 and 6 * sixth <= {"lc1": 1.2, "lc2": 1.8}[str(z["sub"])])
            v = {k: float(z[k]) for k in ("lbij", "lov10", "free", "lead", "agree", "back")} | {"lcells": float(np.log1p(z["cells"]))}
            R.append([float(z["score"])] + [trust(v, RULES[k]) for k in ("main", "lead", "refit")])
    return np.array(ok, float), dict(zip(("score", "main", "lead", "refit"), np.array(R).T))


def curve(ok, c):
    o = np.argsort(-c, kind="stable")
    end = np.flatnonzero(np.r_[np.diff(c[o]) != 0, True])
    return 100 * (end + 1) / len(ok), 100 * np.cumsum(1 - ok[o])[end] / (end + 1)


def risk(panels, name):
    """Error among accepted pairs against the share accepted; a dot marks the threshold frozen before the run."""
    fig, A = plt.subplots(1, len(panels), figsize=(7.1, 2.35), sharey=True, constrained_layout=True)
    for a, (title, (ok, C), operating) in zip(A, panels):
        for k in ("score", "refit", "lead", "main"):
            x, y = curve(ok, C[k])
            m = x >= 5  # the first few pairs say nothing
            a.plot(x[m], y[m], LOOK[k][2], color=LOOK[k][1], label=LOOK[k][0], zorder=3 if k == "main" else 2)
            take = C[k] >= RULES[k]["threshold"]
            if operating and take.any():
                a.plot(100 * take.mean(), 100 * (1 - ok[take]).mean(), "o", ms=5, mfc=LOOK[k][1], mec="white", mew=0.8, zorder=4)
        a.axhline(5, color="#555555", lw=0.7, zorder=1)
        a.set(title=title, xlabel="Accepted pairs (%)", xlim=(5, 100), ylim=(0, 25))
        a.title.set_size(8)
    A[0].set_ylabel("Wrong among accepted (%)")
    A[0].annotate("5% target", (7, 5.4), fontsize=7, color="#555555")
    h, l = A[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="outside lower center", ncol=4, fontsize=7.5, handlelength=2.6)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    f = HERE / "results/final"
    if DRAFT:
        P = [("Used test scenes, FPFH (rehearsal)", rows(f / "used_fpfh"), True), ("KITTI, 10-30 m", kitti(), False)]
    else:
        P = [("V2, new indoor spaces", rows(HERE / "results/v2/pairs"), True), ("3DLoMatch, locked scenes", rows(f / "locked_fpfh"), True), ("KITTI, 10-30 m", kitti(), False)]
    risk(P, "risk_coverage")
    print("written to", OUT)
