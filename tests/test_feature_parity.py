# Author: Hengne Li <Hengne.Li@cern.ch>
"""Parity of beryl.features.compute_features with the reference training arrays (data_v4/{test,train}.npz).

Runnable with pytest or as a script: ``python3 tests/test_feature_parity.py``.
"""
from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np
import uproot

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from beryl import features as F  # noqa: E402
from beryl.featurespec import STATUS_MISSING_INPUT  # noqa: E402

BASE = "/Users/lihengne/local/ai/projects/20260929ElectronReco"
FILES = sorted(glob.glob(os.path.join(BASE, "zeeroot", "*.root")))
TREE = "zee/DecayTree"
N_TRAIN = 20000
ATOL, RTOL = 1e-6, 1e-5


def _branches(prefix_list, t):
    br = list(F.REQUIRED_EVENT_BRANCHES)
    for p in prefix_list:
        br += [f"{p}_{b}" for b in F.REQUIRED_PARTICLE_BRANCHES]
        br += [f"{p}_{b}" for b in F.OPTIONAL_PARTICLE_BRANCHES if f"{p}_{b}" in t]
    return br


def run_parity(npz_path, limit=None):
    """Return (stats dict, n electrons, time spent in compute_features)."""
    d = np.load(npz_path)
    meta = d["meta"][:limit]
    n = len(meta)
    ref = {k: d[k][:n] for k in ("cell_feats", "cell_mask", "clus_feats", "clus_mask", "glob_feats")}
    out = {"cell": 0.0, "clus": 0.0, "glob": 0.0}
    n_status_bad = n_mask_bad = n_rows_bad = 0
    t_comp = 0.0
    fidx = meta[:, 0].astype(int); ent = meta[:, 1].astype(int); chg = meta[:, 2].astype(int)
    for fi in np.unique(fidx):
        t = uproot.open(FILES[fi])[TREE]
        sel_f = np.where(fidx == fi)[0]
        lo, hi = int(ent[sel_f].min()), int(ent[sel_f].max()) + 1
        for q, p in ((+1, "ep"), (-1, "em")):
            rows = sel_f[chg[sel_f] == q]
            if rows.size == 0:
                continue
            evfull = t.arrays(_branches([p], t), entry_start=lo, entry_stop=hi, library="np")
            local = ent[rows] - lo
            ev = {k: v[local] for k, v in evfull.items()}
            t0 = time.time()
            fb = F.compute_features(ev, p)
            t_comp += time.time() - t0
            n_status_bad += int((fb.status != 0).sum())
            n_mask_bad += int((fb.mask != ref["cell_mask"][rows]).sum() + (fb.kmask != ref["clus_mask"][rows]).sum())
            for key, a, b in (("cell", fb.cells, ref["cell_feats"][rows]), ("clus", fb.clus, ref["clus_feats"][rows]),
                              ("glob", fb.glob, ref["glob_feats"][rows])):
                out[key] = max(out[key], float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()))
                n_rows_bad += int((~np.isclose(a, b, atol=ATOL, rtol=RTOL)).reshape(len(rows), -1).any(1).sum())
    return {"max_abs_dev": out, "n_status_bad": n_status_bad, "n_mask_bad": n_mask_bad, "n_rows_bad": n_rows_bad}, n, t_comp


def _check(name, npz, limit=None):
    res, n, t = run_parity(npz, limit)
    print(f"[{name}] {n} electrons | compute_features {t:.1f}s ({n / max(t, 1e-9):.0f} e/s) | "
          f"max|dev| cell {res['max_abs_dev']['cell']:.3g} clus {res['max_abs_dev']['clus']:.3g} glob {res['max_abs_dev']['glob']:.3g} | "
          f"status!=0: {res['n_status_bad']} mask mismatches: {res['n_mask_bad']} rows outside tol: {res['n_rows_bad']}")
    assert res["n_status_bad"] == 0
    assert res["n_mask_bad"] == 0
    assert res["n_rows_bad"] == 0


def test_parity_test_split():
    _check("test", os.path.join(BASE, "data_v4", "test.npz"))


def test_parity_train_sample():
    _check("train[:%d]" % N_TRAIN, os.path.join(BASE, "data_v4", "train.npz"), N_TRAIN)


def test_missing_input_row():
    d = np.load(os.path.join(BASE, "data_v4", "test.npz"))
    m = d["meta"][0]
    p = "ep" if m[2] > 0 else "em"
    t = uproot.open(FILES[int(m[0])])[TREE]
    e = int(m[1])
    ev = t.arrays(_branches([p], t), entry_start=e, entry_stop=e + 1, library="np")
    fb = F.compute_features(ev, p)
    assert fb.status[0] == 0 and fb.mask[0].any()
    ev[f"{p}_hasCalo"] = np.zeros_like(ev[f"{p}_hasCalo"], dtype=bool)
    fb = F.compute_features(ev, p)
    assert fb.status[0] & STATUS_MISSING_INPUT
    assert not fb.mask.any() and not fb.kmask.any()
    assert not fb.cells.any() and not fb.glob.any() and not fb.clus.any()


if __name__ == "__main__":
    test_missing_input_row()
    test_parity_test_split()
    test_parity_train_sample()
    print("OK")
