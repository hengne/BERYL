# Author: Hengne Li <Hengne.Li@cern.ch>
"""Numpy read-out of 1-D Gaussian mixtures (no scipy, no torch).

``quantiles`` reproduces ``train_pf_mdn.points`` (CDF on a fixed grid, linear interpolation). The error function is a
piecewise Chebyshev interpolant of ``math.erf`` accurate to ~1e-15, so the read-out is vectorised without scipy.
"""
from __future__ import annotations

import math

import numpy as np

GRID = np.linspace(-1.0, 3.4, 1761)
_SEG, _DEG, _XMAX = 0.5, 24, 6.0
_COEF = None


def _build():
    global _COEF
    n = int(_XMAX / _SEG)
    coef = []
    for i in range(n):
        a, b = i * _SEG, (i + 1) * _SEG
        k = np.arange(_DEG + 1)
        t = np.cos(np.pi * (k + 0.5) / (_DEG + 1))                 # Chebyshev nodes on [-1, 1]
        xs = 0.5 * (a + b) + 0.5 * (b - a) * t
        y = np.array([math.erf(x) for x in xs])
        coef.append(np.polynomial.chebyshev.chebfit(t, y, _DEG))
    _COEF = np.array(coef)


def erf(x) -> np.ndarray:
    """Vectorised error function (|error| < 1e-14)."""
    if _COEF is None:
        _build()
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    out = np.ones_like(ax)
    seg = np.minimum((ax / _SEG).astype(np.int64), len(_COEF))
    for i in np.unique(seg):
        if i >= len(_COEF):
            continue
        sel = seg == i
        t = (ax[sel] - (i + 0.5) * _SEG) / (0.5 * _SEG)
        out[sel] = np.polynomial.chebyshev.chebval(t, _COEF[i])
    return np.copysign(out, x)


def _cdf_at(pi, mu, sig, x):
    """Mixture CDF at one point per row: x (n,), pi/mu/sig (n, K)."""
    return (pi * 0.5 * (1 + erf((x[:, None] - mu) / sig / math.sqrt(2)))).sum(-1)


def quantiles(logpi, mu, sig, ps=(0.5, 0.16, 0.84), grid=GRID) -> np.ndarray:
    """Quantiles ``ps`` of the mixtures sum_k pi_k N(mu_k, sig_k); returns (N, len(ps)) float64.

    Same result as ``train_pf_mdn.points``: with idx = #(grid points whose CDF < p) clipped to [1, G-1], the quantile
    is linearly interpolated between grid[idx-1] and grid[idx]. Since the CDF is monotone, idx is found by bisection
    on the grid (~11 CDF evaluations per electron instead of 1761), which is exactly equivalent and ~100x faster.
    """
    logpi, mu, sig = (np.asarray(a, dtype=np.float64) for a in (logpi, mu, sig))
    grid = np.asarray(grid, dtype=np.float64)
    pi = np.exp(logpi)
    G, n = len(grid), len(mu)
    dg = grid[1] - grid[0]
    out = np.empty((n, len(ps)), dtype=np.float64)
    nit = int(np.ceil(np.log2(G + 1))) + 1
    for j, p in enumerate(ps):
        lo = np.zeros(n, dtype=np.int64)
        hi = np.full(n, G, dtype=np.int64)                      # invariant: answer in [lo, hi]
        for _ in range(nit):
            mid = np.minimum((lo + hi) // 2, G - 1)
            below = _cdf_at(pi, mu, sig, grid[mid]) < p
            active = lo < hi
            lo = np.where(active & below, mid + 1, lo)
            hi = np.where(active & ~below, mid, hi)
        idx = np.clip(lo, 1, G - 1)
        c0 = _cdf_at(pi, mu, sig, grid[idx - 1])
        c1 = _cdf_at(pi, mu, sig, grid[idx])
        out[:, j] = grid[idx - 1] + (p - c0) / np.maximum(c1 - c0, 1e-12) * dg
    return out
