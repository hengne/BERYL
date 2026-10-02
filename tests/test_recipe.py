# Author: Hengne Li <Hengne.Li@cern.ch>
"""Prediction-recipe parity: the Corrector must reproduce the research 'p5ec' result (ensemble + calibration).

Run with ``python3 -m pytest tests/test_recipe.py -x -q`` or directly as a script. torch and scipy must not be
imported in the same process; this file uses neither scipy nor any research code.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
BASE = os.environ.get("BERYL_RESEARCH_DIR", os.path.dirname(ROOT))
RUNS = [os.path.join(BASE, "runs_v2", r) for r in ("pf_mdn_reco", "pf_mdn_reco_s7", "pf_mdn_reco_s123")]
TEST_NPZ = os.path.join(BASE, "data_v4", "test.npz")
BUNDLE = os.environ.get("BERYL_MODEL_PATH") or os.path.join(ROOT, "models", "BERYL-v1.0.0")

from beryl import calibration  # noqa: E402
from beryl.corrector import Corrector  # noqa: E402
from beryl.featurespec import STATUS_MISSING_INPUT  # noqa: E402

_CACHE: dict = {}


def s68(x):
    lo, hi = np.percentile(x, [16, 84])
    return 0.5 * (hi - lo)


def make_fb(d, sl=slice(None)):
    glob = d["glob_feats"][sl]
    meta = d["meta"][sl]
    n = len(glob)
    return SimpleNamespace(cells=d["cell_feats"][sl], mask=d["cell_mask"][sl], clus=d["clus_feats"][sl],
                           kmask=d["clus_mask"][sl], glob=glob, status=np.zeros(n, np.int32),
                           p_reco=glob[:, 2:6].astype(np.float64) * 1000.0,
                           p_trk=meta[:, 13] * 1000.0, pt_trk=meta[:, 12] * 1000.0)


def data():
    if "d" not in _CACHE:
        _CACHE["d"] = dict(np.load(TEST_NPZ))
    return _CACHE["d"]


def reference_p5ec():
    """p5ec exactly as pipeline/p6_page.py builds it from the stored per-seed predictions."""
    if "ref" not in _CACHE:
        te = [np.load(os.path.join(r, "test_pred.npz")) for r in RUNS]
        va = [np.load(os.path.join(r, "val_pred.npz")) for r in RUNS]
        P = np.mean([s["pred"] for s in te], 0).astype(np.float64)
        Pv = np.mean([s["pred"] for s in va], 0).astype(np.float64)
        wt = np.mean([s["width"].astype(np.float64) for s in te], 0)
        wv = np.mean([s["width"].astype(np.float64) for s in va], 0)
        e, c = calibration.make_table(Pv, va[0]["target"], wv, 10)
        _CACHE["ref"] = (P, calibration.apply(P, wt, e, c), te[0]["target"].astype(np.float64))
    return _CACHE["ref"]


def torch_out():
    if "torch" not in _CACHE:
        cor = Corrector.from_bundle(BUNDLE, backend="torch")
        _CACHE["torch"] = cor.predict(make_fb(data()))
    return _CACHE["torch"]


def test_torch_reproduces_p5ec():
    out = torch_out()
    raw, ref, y = reference_p5ec()
    assert np.allclose(data()["target"], y)
    diff = np.abs(out["log_scale"] - ref)
    print(f"torch vs p5ec recipe: max|dlog_scale| = {diff.max():.2e}")
    assert diff.max() < 1e-5
    sig = s68(np.exp(out["log_scale"] - y))
    print(f"sigma68 (ensemble + calibration) = {sig:.4f}")
    assert round(sig, 4) == 0.0445


def test_onnx_agrees_with_torch():
    n = 6000
    rows = slice(0, n)
    cor = Corrector.from_bundle(BUNDLE, backend="onnx")
    assert cor.backend == "onnx"
    out = cor.predict(make_fb(data(), rows))
    t = torch_out()
    for k in ("log_scale", "scale", "sigma", "q16", "q84", "brem_frac"):
        assert np.abs(out[k] - t[k][rows]).max() < 1e-4, k
    assert np.median(np.abs(out["log_scale"] - t["log_scale"][rows])) < 1e-5


def test_brem_frac_finite_and_sensible():
    out = torch_out()
    assert np.isfinite(out["brem_frac"]).all()
    assert np.isfinite(out["sigma"]).all() and (out["q16"] < out["scale"]).all() and (out["scale"] < out["q84"]).mean() > 0.99
    assert out["brem_frac"].min() > -1.0 and out["brem_frac"].max() < 1.0


def test_status_propagation():
    n = 50
    fb = make_fb(data(), slice(0, n))
    fb.status = fb.status.copy()
    fb.status[[3, 7]] = STATUS_MISSING_INPUT
    fb.status[5] = 2          # out of domain: still predicted
    fb.mask = fb.mask.copy()
    fb.mask[[3, 7]] = False
    fb.cells = np.where(fb.mask[:, :, None], fb.cells, 0.0).astype(np.float32)
    cor = Corrector.from_bundle(BUNDLE, backend="torch")
    out = cor.correct(fb)
    ref = torch_out()
    for i in (3, 7):
        assert out["scale"][i] == 1.0 and out["log_scale"][i] == 0.0
        assert np.isnan(out["sigma"][i]) and np.isnan(out["q16"][i]) and np.isnan(out["q84"][i]) and np.isnan(out["brem_frac"][i])
        assert out["status"][i] == STATUS_MISSING_INPUT and out["PE"][i] == fb.p_reco[i, 3]
    ok = np.ones(n, bool)
    ok[[3, 7]] = False
    assert np.abs(out["log_scale"][ok] - ref["log_scale"][:n][ok]).max() < 1e-5
    assert out["status"][5] == 2 and np.isfinite(out["scale"][5])
    assert out["status"].dtype == np.int32
    assert np.allclose(out["PT"][ok], np.hypot(fb.p_reco[ok, 0], fb.p_reco[ok, 1]) * out["scale"][ok])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
