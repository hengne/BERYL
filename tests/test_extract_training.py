# Author: Hengne Li <Hengne.Li@cern.ch>
"""Parity of ``ember.train.extract_training`` with the research arrays data_v4/test.npz and data_v4/pf_test.npz.

Runs the extraction on the 22 test-split files only (a few tens of seconds with 12 workers).
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ember.train import extract_training as X  # noqa: E402

BASE = "/Users/lihengne/local/ai/projects/20260929ElectronReco"
ROOT_DIR = os.path.join(BASE, "zeeroot")
REF = os.path.join(BASE, "data_v4")
pytestmark = pytest.mark.skipif(not (os.path.isdir(ROOT_DIR) and os.path.isfile(os.path.join(REF, "pf_test.npz"))),
                                reason="research data not available")


def _compare(a, b, name):
    assert sorted(a.files) == sorted(b.files), name
    worst = {}
    for k in b.files:
        x, y = a[k], b[k]
        assert x.shape == y.shape, (name, k, x.shape, y.shape)
        if x.dtype.kind in "US":
            assert (x == y).all(), (name, k)
        elif x.dtype == bool:
            assert (x == y).all(), (name, k)
        else:
            worst[k] = float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max())
            assert np.allclose(x, y, atol=1e-6, rtol=0), (name, k, worst[k])
    return worst


def test_extract_training_parity_test_split():
    with tempfile.TemporaryDirectory() as out:
        X.extract(ROOT_DIR, out, workers=12, seed=42, only_split="test", verbose=False)
        w1 = _compare(np.load(os.path.join(out, "test.npz")), np.load(os.path.join(REF, "test.npz")), "test.npz")
        w2 = _compare(np.load(os.path.join(out, "pf_test.npz")), np.load(os.path.join(REF, "pf_test.npz")), "pf_test.npz")
    print("max |diff|:", {**w1, **w2})


def test_cell_ids_roundtrip():
    d = np.load(os.path.join(REF, "test.npz"))
    cf, mk = d["cell_feats"][:200], d["cell_mask"][:200]
    cid = X.cell_ids_from_feats(cf)
    area, row, col = (cid >> 12) & 3, (cid >> 6) & 63, cid & 63
    assert (row[mk] == np.rint(cf[:, :, 6][mk])).all() and (col[mk] == np.rint(cf[:, :, 5][mk])).all()
    assert ((cid >> 14) == 2).all()
