"""The authors' gt.log of 3DLoMatch against the stored true poses: pair order, pose direction, size of the 1,726-pair count."""
import json
import numpy as np
from inputs import DATA, OUT, Group, read

def log(scene):
    p = DATA / f"external/scvc/benchmarks/benchmarks/3DLoMatch/{scene}/gt.log"
    L = [l.split() for l in p.read_text().splitlines() if l.strip()]
    return {(int(L[i][0]), int(L[i][1])): np.array(L[i + 1:i + 5], float) for i in range(0, len(L), 5)}

if __name__ == "__main__":
    n = dict(pairs=0, same_order=0, reversed=0, missing=0, author_count=0)
    err = []
    for name in ("used_fpfh", "lo_fpfh"):
        g, logs = Group(name), {}
        for k, (i, key, p) in g.items.items():
            L = logs.setdefault(key[1], log(key[1]))
            a, b = key[2:]
            G = read(p)["truth"].astype(float)
            n["pairs"] += 1
            n["author_count"] += abs(a - b) >= 2
            if (a, b) in L:
                n["same_order"] += 1
                err.append(np.abs(np.linalg.inv(L[a, b]) - G).max())   # the authors compare Pose.inverse() with the log entry
            elif (b, a) in L:
                n["reversed"] += 1
                err.append(np.abs(L[b, a] - G).max())
            else:
                n["missing"] += 1
        print(name, {s: len(v) for s, v in logs.items()})
    print(n, "largest entry difference between the two references: median", np.median(err), "max", np.max(err))
