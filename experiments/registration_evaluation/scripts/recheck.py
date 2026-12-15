"""Independent recomputation. Imports nothing from this project: numpy, scipy and scikit-learn only.

python scripts/recheck.py reseed        signals and labels of the repeated runs against the first runs
python scripts/recheck.py v2 [--smoke]  labels, recall, acceptance and error of the V2 run from stored poses
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parents[1]
DATA = HERE.parents[1] / "04_data/processed"
COLS = ["lbij", "lov10", "free", "lead", "agree", "back", "lcells"]


def right(P, G):
    """Rotation within 15 degrees and translation within 0.3 m, through quaternions."""
    P, G = np.asarray(P, float).reshape(-1, 4, 4), np.asarray(G, float)
    ang = np.degrees((Rotation.from_matrix(P[:, :3, :3]).inv() * Rotation.from_matrix(G[:3, :3])).magnitude())
    return (ang <= 15) & (np.linalg.norm(P[:, :3, 3] - G[:3, 3], axis=1) <= 0.3)


def room(s):
    """Physical space of a scan, written from the description in data_split/plan.md."""
    for head in ("sun3d-brown_cs", "sun3d-hotel_nips2012", "sun3d-hotel_sf", "sun3d-mit_32_d507", "sun3d-mit_46_ted_lab1", "sun3d-mit_76_417", "sun3d-mit_w20_athena", "analysis-by-synthesis-apt1", "analysis-by-synthesis-office2"):
        if s.startswith(head):
            return head
    if s.startswith("bundlefusion-"):
        return s.split("_")[0]
    m = re.fullmatch(r"rgbd-scenes-v2-scene_(\d\d)", s)
    return f"rgbd-{(int(m[1]) - 1) // 4}" if m else s


def table(folder, inputs=None):
    R = []
    for p in sorted(folder.glob("*.npz")):
        z = dict(np.load(p))
        r = {"id": p.stem, "room": room(str(z["scene"])), "low": str(z["dataset"]) in ("dev_lo", "lo"), "score": float(z["score"])}
        r |= {k: float(np.log1p(z["cells"]) if k == "lcells" else z[k]) for k in COLS}
        r["ok"] = bool(right(z["pose"], z["truth"])[0]) if "pose" in z else bool(z["ok"])
        if inputs:
            q = np.load(inputs / p.name)
            assert np.array_equal(q["trans_gt"], z["truth"]), p.name
            r["overlap"] = float(q["overlap"])
        R.append((r, z))
    return R


def grid(rows, name=None):
    return np.array([[r[k] for k in (name or COLS)] for r, _ in rows])


def rate_area(ok, c):
    """Average over tie orders is approximated by 200 random tie breaks."""
    g, a = np.random.default_rng(0), []
    for _ in range(200):
        o = np.lexsort((g.random(len(c)), -c))
        a.append(100 * np.mean(np.cumsum(~ok[o]) / np.arange(1, len(o) + 1)))
    return float(np.mean(a))


def reseed():
    for split, folder in (("dev", "dev_fpfh"), ("v1", "holdout_v1")):
        a, b = (table(HERE / p / split, DATA / folder if i else None) for i, p in enumerate(("results/signal", "results/reseed")))
        assert [r["id"] for r, _ in a] == [r["id"] for r, _ in b]
        oa, ob, low = (np.array([r[k] for r, _ in t]) for t, k in ((a, "ok"), (b, "ok"), (b, "low")))
        print(f"{split}: {len(a)} pairs; right {100 * oa[low].mean():.2f} -> {100 * ob[low].mean():.2f} (low), {100 * oa[~low].mean():.2f} -> {100 * ob[~low].mean():.2f} (high); label changed in {int((oa != ob).sum())}")
        if split == "dev":
            A0, B0 = (a, oa, low), (b, ob, low)
            continue
        ov = np.array([r["overlap"] for r, _ in b])
        for tag, (D, yd, _), T, y in (("first run", A0, a, oa), ("other seed", B0, b, ob)):
            for m, what in ((ov <= 0.2, "overlap 0.1-0.2"), (low, "low list")):
                out = []
                for cols in (COLS, COLS[:3], ["lead"]):
                    X = grid(D, cols)
                    mu, sd = X.mean(0), X.std(0)
                    f = LogisticRegression(C=1.0, tol=1e-10, max_iter=5000).fit((X - mu) / sd, yd)
                    out.append(f.decision_function((grid(T, cols) - mu) / sd))
                out.append(grid(T, ["score"])[:, 0])
                ideal = rate_area(y[m], y[m].astype(float))
                print(f"   {tag}, {what}: {int(m.sum())} pairs, {int((~y[m]).sum())} wrong; excess area all / three / lead / score:", *(f"{rate_area(y[m], c[m]) - ideal:.2f}" for c in out))


def v2(smoke):
    root = HERE / "results/v2"
    rows = table(root / ("smoke" if smoke else "pairs"), None if smoke else DATA / "holdout_v2")
    ok, low = (np.array([r[k] for r, _ in rows]) for k in ("ok", "low"))
    assert all(r["ok"] == bool(z["ok"]) for r, z in rows), "labels differ"
    for k in ("native", "native_refined"):
        p, flag = ("native_pose", "native_raw") if k == "native" else ("native_refined_pose", "native_refined")
        got = np.array([right(z[p], z["truth"]) & z["native_found"] for _, z in rows])
        assert np.array_equal(got, np.array([z[flag] for _, z in rows])), k
        print(k, "recall low / high", *(np.round(100 * got[m].mean(0), 2) if m.any() else "-" for m in (low, ~low)))
    print(len(rows), "pairs, every label agrees; frozen recall", *(round(100 * ok[m].mean(), 2) if m.any() else "-" for m in (low, ~low)))
    if smoke:
        return
    rule = json.loads((root / "freeze.json").read_text())["rules"]
    train = {room(str(dict(np.load(p))["scene"])) for s in ("dev", "v1") for p in (HERE / "results/signal" / s).glob("*.npz")}
    assert not train & {r["room"] for r, _ in rows}, "a V2 space was used for calibration"
    for name, f in rule.items():
        if "threshold" not in f:  # reported only, accepts nothing
            continue
        c = grid(rows, ["score"])[:, 0] if name == "score" else (grid(rows, f["inputs"]) - f["mean"]) / np.array(f["std"]) @ np.array(f["weights"]) + f["intercept"]
        for what, m in (("low", low), ("high", ~low)):
            a = m & (c >= f["threshold"])
            print(f"{name:6s} {what:4s} accepted {a.sum()}/{m.sum()} = {100 * a.sum() / m.sum():.2f}%, wrong {int((~ok[a]).sum())} = {100 * (~ok[a]).mean() if a.any() else 0:.2f}%, excess area {rate_area(ok[m], c[m]) - rate_area(ok[m], ok[m].astype(float)):.2f}")


if __name__ == "__main__":
    reseed() if sys.argv[1] == "reseed" else v2("--smoke" in sys.argv)
