"""Windows driver: prepare the downloaded scenes of results/scenes.json one at a time, in order, with process.py in WSL.

python -I scripts/run_batch.py <first_n>
Resource rules (user, 2026-12-12): one process, lowest priority, CPU only; below PAUSE_GIB of free Windows memory the
scene's process is frozen (SIGSTOP) until two readings 5 s apart are back at PAUSE_GIB or more (3 GiB at first,
lowered to 2 GiB by the user at 00:58 after the first scene stayed frozen for 17 minutes); below 1.5 GiB it is
killed and the scene is redone later from scratch (its JSON is written atomically at the end). The WSL process runs
in a systemd scope with MemoryHigh=1088M, under nice 19, with one thread for numerical libraries.
Raw files are not deleted here.
"""
import ctypes as c
import json
import os
import subprocess as sp
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parents[1]
R = H.parents[1]
RAW, MAN = R / "04_data/external/scenefun3d_v4/raw", R / "04_data/external/scenefun3d_v4/manifest.jsonl"
OUT, FRAG = H / "results/scenes", R / "04_data/processed/scenefun3d_v4/fragments"
W = lambda p: "/mnt/" + str(p).replace("\\", "/").replace(":", "").replace("D/", "d/", 1)
FLAG = sp.CREATE_NO_WINDOW
WSL = ["wsl.exe", "-d", "Ubuntu-24.04", "--exec"]
PAUSE_GIB, KILL_GIB = 2.0, 1.5
MAX_KILLS, DEFERRED_GIB = 3, 3.0  # after 3 low-memory kills a scene waits until the others are done; state per visit in results/deferred.json
DEFER = H / "results/deferred.json"


def mem():
    b = (c.c_uint64 * 8)()
    b[0] = 64
    if not c.windll.kernel32.GlobalMemoryStatusEx(c.byref(b)):
        raise OSError()
    return b[2] / 2 ** 30


def note(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def wait_ok(level=PAUSE_GIB):
    while True:
        a = mem()
        if a >= level:
            time.sleep(5)
            if mem() >= level:
                return
        note("waiting, free %.2f GiB" % a)
        time.sleep(30)


def scope_signal(unit, sig):
    return sp.run(WSL + ["systemctl", "--user", "kill", "--signal=" + sig, unit + ".scope"], creationflags=FLAG).returncode


def run(s):
    unit = f"v4-prep-{s['visit']}-{os.getpid()}"
    cmd = WSL + ["systemd-run", "--user", "--scope", "--quiet", "--unit=" + unit, "-p", "MemoryHigh=1088M",
                 "env", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "nice", "-n", "19",
                 "/opt/local/venvs/pcr/bin/python", "-I", W(H / "scripts/process.py"), W(RAW / s["visit"]), s["video"],
                 W(OUT / f"{s['visit']}.json"), W(FRAG / s["visit"])]
    p = sp.Popen(cmd, creationflags=FLAG)
    frozen, vmin = False, mem()
    while p.poll() is None:
        v = mem()
        vmin = min(v, vmin)
        if v < KILL_GIB:
            note(s["visit"], "free %.2f GiB: killed, will redo" % v)
            scope_signal(unit, "SIGKILL")
            p.wait()
            return False
        if v < PAUSE_GIB and not frozen:
            note(s["visit"], "free %.2f GiB: frozen" % v)
            frozen = scope_signal(unit, "SIGSTOP") == 0
        elif v >= PAUSE_GIB and frozen:
            time.sleep(5)
            if mem() >= PAUSE_GIB:
                note(s["visit"], "resumed")
                scope_signal(unit, "SIGCONT")
                frozen = False
        time.sleep(2)
    note(s["visit"], "exit", p.returncode, "min free %.2f GiB" % vmin)
    return "ok" if p.returncode == 0 else "error"  # a non-zero exit is never a scene verdict (2026-12-12 review, M2)


def ready(d):
    """Latest manifest record of a visit is final: complete, or missing files only by HTTP 404 (review, M3)."""
    return d is not None and (d["complete"] or all(f["ok"] or f.get("http") == 404 for f in d["files"]))


def main():
    n = int(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    order = json.loads((H / "results/scenes.json").read_text())["order"][:n]
    Q = json.loads(DEFER.read_text()) if DEFER.exists() else {}
    for v, x in list(Q.items()):  # old format: visit -> number of memory kills
        if isinstance(x, int):
            Q[v] = {"memory_kills": x, "errors": 0, "status": "deferred" if x >= MAX_KILLS else "pending"}
    while True:
        man = {}
        if MAN.exists():
            for d in map(json.loads, MAN.read_text().splitlines()):
                man[d["visit"]] = d  # the latest record wins
        for v, q in Q.items():
            if (OUT / f"{v}.json").exists() and q["status"] != "done":
                q["status"], q["done_at"] = "done", time.strftime("%F %T")
        DEFER.write_text(json.dumps(Q, indent=1))
        todo = [s for s in order if ready(man.get(s["visit"])) and not (OUT / f"{s['visit']}.json").exists()
                and Q.get(s["visit"], {}).get("status") != "needs_inspection"]
        first = [s for s in todo if Q.get(s["visit"], {}).get("status") != "deferred"]
        downloads_done = all(ready(man.get(s["visit"])) for s in order)
        if not todo or (not first and not downloads_done):
            if not todo and downloads_done:
                left = [v for v, q in Q.items() if q["status"] == "needs_inspection"]
                note("all", n, "scenes handled; needs inspection:", left)
                return
            time.sleep(60)  # wait for the download
            continue
        # deferred scenes go last, the least-tried first, and only at 3 GiB
        s = first[0] if first else min(todo, key=lambda t: Q[t["visit"]]["memory_kills"] + Q[t["visit"]]["errors"])
        wait_ok(PAUSE_GIB if first else DEFERRED_GIB)
        res = run(s)
        if res == "ok" or (OUT / f"{s['visit']}.json").exists():
            continue
        q = Q.setdefault(s["visit"], {"memory_kills": 0, "errors": 0, "status": "pending"})
        if res is False:
            q["memory_kills"] += 1
            if q["memory_kills"] >= MAX_KILLS and q["status"] == "pending":
                q["status"] = "deferred"
                note(s["visit"], "deferred after", MAX_KILLS, "low-memory kills; not a scene failure")
        else:
            q["errors"] += 1
            if q["errors"] >= 3:
                q["status"] = "needs_inspection"
                note(s["visit"], "3 non-zero exits: needs inspection, not a scene failure")
        DEFER.write_text(json.dumps(Q, indent=1))


if __name__ == "__main__":
    main()
