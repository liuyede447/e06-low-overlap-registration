"""Shared helpers: frozen subsampling and frozen support (truncated quadratic, max per unique target)."""
import numpy as np


def sub(n, i, k=5000):
    return np.arange(n) if n <= k else np.sort(np.random.default_rng(1000 + i).choice(n, size=k, replace=False))


def support(T, s, d, tau=.1):
    U, inv = np.unique(d, axis=0, return_inverse=True); inv = inv.ravel()
    r = np.linalg.norm(s @ T[:3, :3].T + T[:3, 3] - d, axis=1); w = np.clip((tau - r) / tau, 0, None) ** 2
    b = np.zeros(len(U)); np.maximum.at(b, inv, w); return float(b.sum())
