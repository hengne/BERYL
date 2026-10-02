# Author: Hengne Li <Hengne.Li@cern.ch>
"""Bundle validation: reproduce the resolution metric of a model bundle on a data_v4-style npz file."""
from __future__ import annotations

import numpy as np


def sigma68(x) -> float:
    """Half of the 16-84 percentile range."""
    lo, hi = np.percentile(np.asarray(x, dtype=np.float64), [15.865, 84.135])
    return float(0.5 * (hi - lo))


def validate_bundle(model=None, data="data_v4/test.npz", backend="auto", n=None, batch=4096, verbose=True) -> dict:
    """Run the bundle on ``data`` (keys cell_feats, cell_mask, clus_feats, clus_mask, glob_feats, target) and report
    sigma68 of ``exp(log_scale - target)`` (the corrected-over-true momentum ratio) plus its median."""
    from .corrector import Corrector
    from .features import FeatureBatch

    cor = Corrector.from_bundle(model, backend=backend)
    d = np.load(data, allow_pickle=True)
    total = len(d["target"]) if n is None else min(int(n), len(d["target"]))
    ls = []
    for i in range(0, total, batch):
        sl = slice(i, min(i + batch, total))
        m = sl.stop - sl.start
        fb = FeatureBatch(cells=d["cell_feats"][sl], mask=d["cell_mask"][sl], clus=d["clus_feats"][sl],
                          kmask=d["clus_mask"][sl], glob=d["glob_feats"][sl], status=np.zeros(m, dtype=np.int32),
                          p_reco=np.ones((m, 4)), p_trk=np.ones(m), pt_trk=np.ones(m))
        ls.append(cor.predict(fb)["log_scale"])
    ls = np.concatenate(ls)
    ratio = np.exp(ls - d["target"][:total].astype(np.float64))
    res = {"n": int(total), "sigma68": sigma68(ratio), "median": float(np.median(ratio)), "version": cor.version}
    if verbose:
        print(f"BERYL-{cor.version}: n={res['n']}  sigma68(exp(log_scale - target)) = {res['sigma68']:.5f}  "
              f"median = {res['median']:.5f}")
    return res
