# Author: Hengne Li <Hengne.Li@cern.ch>
"""Post-hoc calibration: bin-wise median shift of log(p_corr / p_reco) as a function of the predicted width."""
from __future__ import annotations

import numpy as np


def apply(log_scale, key, edges, corr) -> np.ndarray:
    """``log_scale - corr[digitize(key, edges)]``."""
    return np.asarray(log_scale, dtype=np.float64) - np.asarray(corr)[np.digitize(key, edges)]


def make_table(log_scale_raw_val, y_val, key_val, nb=10):
    """Median log-residual of the validation set in ``nb`` quantile bins of ``key_val`` -> (edges, corr).

    Identical to ``pipeline/p6_page.py::calib_table``; bins with <= 30 entries get a zero correction.
    """
    key_val = np.asarray(key_val)
    edges = np.quantile(key_val, np.linspace(0, 1, nb + 1)[1:-1])
    ib = np.digitize(key_val, edges)
    r = np.asarray(log_scale_raw_val) - np.asarray(y_val)
    corr = np.array([np.median(r[ib == b]) if (ib == b).sum() > 30 else 0.0 for b in range(nb)])
    return edges, corr
