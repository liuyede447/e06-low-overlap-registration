"""Frozen rule against RegScorer on the same candidates, and the spread over seeds. Rules: results/reseed/plan.md."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from recheck import right
from signals_report import FOLDER, NEW, OLD, accept, area, excess, fit, load, space

ROOT = HERE.parents[1] / "04_data/processed"


def lead(T, s, b):
    """Margin of candidate b over the best candidate that is another answer, at most 10."""
    R, t = T[:, :3, :3].astype(float), T[:, :3, 3].astype(float)
    a = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", R, R[b]) - 1) / 2, -1, 1)))
    far = (a > 15) | (np.linalg.norm(t - t[b], axis=1) > 0.3)
    return min(s[b] - s[far].max(), 10.0) if far.any() else 10.0


def read(split):
    R = []
    for p in sorted((HERE / "results/reseed" / split.lower()).glob("*.npz")):
        with np.load(p) as z:
            g, ok = np.clip(z["reg"].astype(float), 1e-7, 1 - 1e-7), right(z["T1"], z["truth"])
            o, b = np.log(g / (1 - g)), int(g.argmax())
            r = {k: float(z[k]) for k in ("score", "lbij", "lov10", "free", "lead", "agree", "back", "lcells", "reg_ms")}
            R.append(r | {"id": p.stem, "space": space(str(z["scene"])), "low": str(z["dataset"]) in ("dev_lo", "lo"), "ok": float(right(z["pose"], z["truth"])[0]), "reg_ok": float(ok[b]), "reg_best": o[b], "reg_lead": lead(z["T1"], o, b), "reg_of_frozen": o[int(z["best"])], "pool": float(ok.any()), "same": float(lead(z["T1"][[b, int(z["best"])]], np.zeros(2), 0) == 10.0)})
        with np.load(ROOT / FOLDER[split] / p.name) as z:
            R[-1]["overlap"] = float(z["overlap"])
    return {k: np.array([r[k] for r in R]) for k in R[0]}


def ci(x, sp, n=10000):
    u, j = np.unique(sp, return_inverse=True)
    W = np.random.default_rng(2026).multinomial(len(u), np.full(len(u), 1 / len(u)), n)
    return np.quantile((W @ np.bincount(j, x)) / (W @ np.bincount(j)), [0.025, 0.975])


if __name__ == "__main__":
    D, res = {s: read(s) for s in ("dev", "V1")}, {}
    for s, A in D.items():
        old = load(s)
        assert np.array_equal(old["id"], A["id"])
        for name, m in (("low", A["low"]), ("high", ~A["low"]), ("overlap 0.1-0.2", A["overlap"] <= 0.2)):
            d = 100 * (A["ok"] - A["reg_ok"])[m]
            r = res[f"{s} {name}"] = {"n": int(m.sum()), "first_seed": 100 * old["ok"][m].mean(), "frozen": 100 * A["ok"][m].mean(), "regscorer": 100 * A["reg_ok"][m].mean(), "pool": 100 * A["pool"][m].mean(), "frozen_minus_regscorer": d.mean(), "ci95_space": ci(d, A["space"][m]).tolist(), "better_worse": [int((d > 0).sum()), int((d < 0).sum())], "same_answer": 100 * A["same"][m].mean()}
            print(s, name, {k: np.round(v, 2).tolist() if not isinstance(v, int) else v for k, v in r.items()})
    A, X = D["V1"], lambda D, v: np.stack([D[k] for k in v], 1)
    sets = {"main": OLD + NEW, "lead": ("lead",), "refit": OLD, "main+reg": OLD + NEW + ("reg_of_frozen",)}
    P = {k: fit(X(D["dev"], v), D["dev"]["ok"])(X(A, v)) for k, v in sets.items()}
    for name, m in (("low", A["low"]), ("overlap 0.1-0.2", A["overlap"] <= 0.2)):
        print(f"== trust on V1, {name}: own pose of each method; excess area, accepted at 5% and 10% error")
        for k, c, ok in [(k, v, A["ok"]) for k, v in P.items()] + [("reg score of the frozen pose", A["reg_of_frozen"], A["ok"]), ("RegScorer best score", A["reg_best"], A["reg_ok"]), ("RegScorer lead", A["reg_lead"], A["reg_ok"])]:
            r = res[f"trust {name} {k}"] = {"excess": excess(ok[m], c[m]), "area": area(ok[m], c[m]), "at5": accept(ok[m], c[m], 0.05), "at10": accept(ok[m], c[m], 0.10)}
            print(f"   {k:30s}", {a: round(float(b), 2) for a, b in r.items()})
    print("median ms of RegScorer", np.median(A["reg_ms"]))
    (HERE / "results/reseed/result.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
