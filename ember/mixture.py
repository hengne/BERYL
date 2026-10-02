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


def quantiles(logpi, mu, sig, ps=(0.5, 0.16, 0.84), grid=GRID, chunk=2048) -> np.ndarray:
    """Quantiles ``ps`` of the mixtures sum_k pi_k N(mu_k, sig_k); returns (N, len(ps)) float64."""
    logpi, mu, sig = (np.asarray(a, dtype=np.float64) for a in (logpi, mu, sig))
    grid = np.asarray(grid, dtype=np.float64)
    pi = np.exp(logpi)
    dg = grid[1] - grid[0]
    out = np.empty((len(mu), len(ps)), dtype=np.float64)
    for i in range(0, len(mu), chunk):
        sl = slice(i, i + chunk)
        z = (grid[None, :, None] - mu[sl, None, :]) / sig[sl, None, :] / math.sqrt(2)
        cdf = (pi[sl, None, :] * 0.5 * (1 + erf(z))).sum(-1)
        for j, p in enumerate(ps):
            idx = np.clip((cdf < p).sum(1), 1, len(grid) - 1)
            c0 = np.take_along_axis(cdf, (idx - 1)[:, None], 1)[:, 0]
            c1 = np.take_along_axis(cdf, idx[:, None], 1)[:, 0]
            out[sl, j] = grid[idx - 1] + (p - c0) / np.maximum(c1 - c0, 1e-12) * dg
    return out
