"""The complete method: one pose for a pair, the signals that tell whether to trust it, and the frozen accept / reject rule."""
import numpy as np
import torch

from signals import C, DEV, HALVES, apart, comes_back, margin, spread
from dense import Surface
from method import features, normals, register
from reliable_score import INPUTS, trust  # noqa: F401


@torch.no_grad()
def answer(s, d, X, Y, seed=0):
    """Pose source -> target, the seven signals, and the candidate pool with its evidence."""
    T, f = register(s, d, X, Y, C, seed=seed, full=True)
    F = features(f["bij"], f["e"])
    score, b = sum(w * F[v] for v, w in C.weights.items()), f["best"]
    lead, rivals = margin(f["T1"], score, b)
    g = torch.Generator().manual_seed(seed)
    A, B = (Surface(x, normals, n_max=C.n_surface, gen=g) for x in (X, Y))
    h, hit = torch.Generator().manual_seed(50_000 + seed), []
    for _ in range(HALVES // 2):
        o = torch.randperm(len(s), generator=h).to(DEV)
        for j in (o[:len(s) // 2], o[len(s) // 2:]):
            a, m = apart(register(s[j], d[j], X, Y, C, seed=seed)[None], T)
            hit.append(bool(a[0] <= 15 and m[0] <= 0.3))
    back = comes_back(T, A, B, X.mean(0), torch.Generator().manual_seed(90_000 + seed))
    cells = spread(T, s, d)
    v = {"score": float(score[b]), "lbij": float(F["lbij"][b]), "lov10": float(F["lov10"][b]), "free": float(F["free"][b]), "lead": lead, "rivals": rivals, "agree": float(np.mean(hit)), "back": back, "cells": cells, "lcells": float(np.log1p(cells))}
    return T, v, f | {"A": A, "B": B}
