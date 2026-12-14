"""Summarise the data preparation so far (results/scenes/*.json): no registration method is involved.

python -I scripts/prep_summary.py   ->  results/prep_summary.json and a printed table
Keeps both axis-residual rules side by side (3 degrees as first written, 20 degrees after the 01:02 amendment), the
variant without the first 4 processed scenes (seen before the amendment), and pair-level laser coverage, as asked in
the 2026-12-12 review. Power uses the V2 discordance d = 70/640 and within-scene correlation rho = 0.108 (power_estimate.md).
"""
import json
from math import erf, sqrt
from pathlib import Path

H = Path(__file__).resolve().parents[1]
FIRST4 = {"421015", "421005", "468074", "468104"}  # processed 00:59-01:00, before the axis amendment
D, RHO, Z = 70 / 640, 0.108, 1.959964


def power(pairs_per_scene, effect=0.03):
    n = sum(pairs_per_scene)
    if n == 0:
        return None, None
    m = sum(k * k for k in pairs_per_scene) / n          # size-weighted mean cluster size
    se = sqrt(D * (1 + (m - 1) * RHO) / n)
    return se * 100, 0.5 * (1 + erf((effect / se - Z) / sqrt(2)))


def main():
    order = [s["visit"] for s in json.loads((H / "results/scenes.json").read_text())["order"]]
    R = {p.stem: json.loads(p.read_text()) for p in (H / "results/scenes").glob("*.json")}
    deferred = json.loads((H / "results/deferred.json").read_text()) if (H / "results/deferred.json").exists() else {}
    rows, out = [], {}
    for v in order:
        if v not in R:
            continue
        r = R[v]
        ax = (r.get("axis_fix") or {}).get("residual_deg")
        low = [p for p in r.get("pairs", []) if p["overlap"] <= 0.3]
        chk = [p for p in low if p["both_checkable"]]
        strict = r["qualifies"] and len(chk) >= 5 and sum(p["laser_deg"] <= 2 and p["laser_m"] <= 0.05 for p in chk) >= 0.95 * len(chk)
        rows.append({"visit": v, "qualifies_20": r["qualifies"], "axis_deg": ax, "qualifies_strict_laser": strict,
                     "qualifies_3": r["qualifies"] and ax is not None and ax <= 3.0,
                     "reason": r["reason"], "low_drawn": len(low) if r["qualifies"] else 0,
                     "low_both_checkable": sum(p["both_checkable"] for p in low) if r["qualifies"] else 0,
                     "first4": v in FIRST4})
    for name, keep in (("axis20", lambda x: x["qualifies_20"]), ("axis3", lambda x: x["qualifies_3"]),
                       ("axis20_strict_laser", lambda x: x["qualifies_strict_laser"]),
                       ("axis20_without_first4", lambda x: x["qualifies_20"] and not x["first4"])):
        q = [x for x in rows if keep(x)]
        base = [x for x in rows if not (name.endswith("first4") and x["first4"])]
        k = [x["low_drawn"] for x in q]
        se, pw = power(k)
        out[name] = {"processed": len(base), "qualified": len(q), "rate": len(q) / len(base) if base else None,
                     "low_pairs": sum(k), "low_per_scene": sum(k) / len(q) if q else None,
                     "low_both_checkable": sum(x["low_both_checkable"] for x in q),
                     "scenes": [x["visit"] for x in q]}
        out[name]["pair_check_share"] = out[name]["low_both_checkable"] / sum(k) if sum(k) else None
    rate = out["axis20"]["rate"]
    ks = [x["low_drawn"] for x in rows if x["qualifies_20"]]
    if rate and ks:  # resample the observed per-scene pair counts (review, S5), median over 2000 draws
        import random
        rnd = random.Random(20261212)
        out["projection_axis20"] = {}
        for n_scenes in (50, 100, 150, 200, 250, 314):
            q = round(n_scenes * rate)
            draws = sorted(power([rnd.choice(ks) for _ in range(q)]) for _ in range(2000))
            se, pw = draws[1000]
            out["projection_axis20"][n_scenes] = {"qualified": q, "se_pp": se, "power_3pp": pw,
                                                  "power_4.69pp": power([rnd.choice(ks) for _ in range(q)], 0.0469)[1]}
    out["deferred_low_memory"] = deferred
    out["rows"] = rows
    (H / "results/prep_summary.json").write_text(json.dumps(out, indent=1))
    for name in ("axis20", "axis3", "axis20_strict_laser", "axis20_without_first4"):
        o = out[name]
        print(f"{name:24s} processed {o['processed']:3d} qualified {o['qualified']:3d} rate {o['rate'] or 0:.2f} "
              f"low {o['low_pairs']:4d} per scene {o['low_per_scene'] or 0:.1f} both-checkable {o['pair_check_share'] or 0:.3f}")
    for n_scenes, p in out.get("projection_axis20", {}).items():
        print(f"  {n_scenes} downloaded -> {p['qualified']} qualified, SE {p['se_pp']:.2f} pp, power(3 pp) {p['power_3pp']:.2f}, power(4.69 pp) {p['power_4.69pp']:.2f}")
    print("deferred:", deferred)
    for x in rows:
        if not x["qualifies_20"]:
            print("  OUT", x["visit"], x["reason"])


if __name__ == "__main__":
    main()
