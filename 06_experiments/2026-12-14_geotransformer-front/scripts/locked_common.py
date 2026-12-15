"""Shared gate of the locked-scene addendum (plan_locked.md): the plan must be the hashed one and every file frozen for V2 and for the first unlock must be unchanged."""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RA = HERE.parent / "2026-12-11_registration-accept"
MINE = ("plan_locked.md", "scripts/locked_common.py", "scripts/gt_locked_match.py", "scripts/gt_locked_e06.py", "scripts/gt_refine.py", "scripts/gt_locked_report.py",
        "scripts/gt_match.py", "scripts/gtx.py", "scripts/gt_report.py", "scripts/gt_kitti_report.py", "results/neighbor_limits.json")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate():
    want = {f: h for h, f in (l.split(" *") for l in (HERE / "plan_locked.sha256").read_text().split("\n") if l.strip())}
    assert set(want) == set(MINE), "hash list incomplete"
    for f in MINE:
        assert sha(HERE / f) == want[f], f"changed after the plan was frozen: {f}"


def locked_half(final):
    """The archive reader of final.py switched to the four locked scenes, after final.permitted() has checked all frozen files."""
    import usedhalf
    final.permitted()
    usedhalf.USED = final.LOCKED
    half = usedhalf.Half()
    keys = half.keys()
    low = [(i, k) for i, k in enumerate(keys) if k[0] == "3DLoMatch"]  # i = the pair index of the earlier runs (seeds and match cap)
    assert len(keys) == 1683 and len(low) == 905 and not set(usedhalf.USED) & {"7-scenes-redkitchen"}
    return half, low
