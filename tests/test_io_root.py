# Author: Hengne Li <Hengne.Li@cern.ch>
"""Tests for ember.io_root (friend and merge modes) on tests/data/small_zee.root.

small_zee.root: the first 40 entries of zeeroot/zee_mc_subjob_0105.root, all 693 branches of ``zee/DecayTree``
(copied with uproot, LZMA-compressed; every branch round-trips, none had to be dropped).
"""
import os
import subprocess
import sys

import numpy as np
import pytest

uproot = pytest.importorskip("uproot")
from ember.featurespec import STATUS_MISSING_INPUT  # noqa: E402
from ember.io_root import correct_file  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SMALL = os.path.join(HERE, "data", "small_zee.root")
TREE = "zee/DecayTree"
VARS = ["PX", "PY", "PZ", "PE", "PT", "P", "Scale", "Sigma", "Q16", "Q84", "BremFrac"]


@pytest.fixture(scope="module")
def corrector():
    # The shipped ensemble.onnx currently has a static batch dimension of 4, so use the torch backend when available.
    from ember.corrector import Corrector
    try:
        return Corrector.from_bundle(backend="torch")
    except Exception:  # noqa: BLE001
        return Corrector.from_bundle()


@pytest.fixture(scope="module")
def friend(tmp_path_factory, corrector):
    out = str(tmp_path_factory.mktemp("io") / "friend.root")
    summary = correct_file(SMALL, out, corrector=corrector, chunk=70)  # several chunks
    return out, summary


def test_friend_mode(friend):
    out, summary = friend
    assert summary["n_entries"] == 40
    t = uproot.open(out)[TREE]
    assert t.num_entries == 40
    keys = set(t.keys())
    for p in ("ep", "em"):
        for v in VARS:
            assert f"{p}_EMBER_{v}" in keys
        assert f"{p}_EMBER_Status" in keys
    assert "EMBER_Version" in keys
    a = t.arrays(library="np")
    assert a["EMBER_Version"][0].startswith("EMBER-") and " spec " in a["EMBER_Version"][0]
    src = uproot.open(SMALL)[TREE].arrays(["ep_PX", "ep_PY", "ep_PZ", "ep_PE", "em_PX", "em_PY", "em_PZ", "em_PE"], library="np")
    n_ok = 0
    for p in ("ep", "em"):
        st = a[f"{p}_EMBER_Status"]
        assert st.dtype == np.int32 and a[f"{p}_EMBER_Scale"].dtype == np.float64
        miss = (st & STATUS_MISSING_INPUT) != 0
        assert np.all(a[f"{p}_EMBER_Scale"][miss] == 1.0)
        ok = ~miss
        n_ok += ok.sum()
        assert np.all(a[f"{p}_EMBER_Scale"][ok] > 0)
        s = a[f"{p}_EMBER_Scale"]
        pt = s * np.hypot(src[f"{p}_PX"], src[f"{p}_PY"])
        np.testing.assert_allclose(a[f"{p}_EMBER_PT"], pt, rtol=1e-9)
        np.testing.assert_allclose(a[f"{p}_EMBER_PX"], s * src[f"{p}_PX"], rtol=1e-9)
        assert np.all(np.isfinite(a[f"{p}_EMBER_P"]))
        assert summary["status_counts"][p]["ok"] == int((st == 0).sum())
    assert n_ok > 0


def _root_ok():
    r = subprocess.run([sys.executable, "-c", "import ROOT"], capture_output=True)
    return r.returncode == 0


def test_merge_mode(tmp_path, corrector):
    if not _root_ok():
        pytest.skip("PyROOT not importable in a subprocess")
    out = str(tmp_path / "merged.root")
    correct_file(SMALL, out, mode="merge", corrector=corrector)
    assert not os.path.exists(out + ".friend.tmp.root")
    t = uproot.open(out)[TREE]
    assert t.num_entries == 40
    keys = set(t.keys())
    assert "ep_P" in keys and "ep_EMBER_P" in keys and "Z0_M" in keys and "em_EMBER_Status" in keys
    a = t.arrays(["ep_P", "ep_EMBER_P", "ep_EMBER_Scale"], library="np")
    ok = np.isfinite(a["ep_EMBER_P"])
    np.testing.assert_allclose(a["ep_EMBER_P"][ok], (a["ep_EMBER_Scale"] * np.sqrt(
        uproot.open(SMALL)[TREE].arrays(["ep_PX", "ep_PY", "ep_PZ"], library="np")["ep_PX"] ** 2
        + uproot.open(SMALL)[TREE].arrays(["ep_PY"], library="np")["ep_PY"] ** 2
        + uproot.open(SMALL)[TREE].arrays(["ep_PZ"], library="np")["ep_PZ"] ** 2))[ok], rtol=1e-9)


def test_friend_aligned_with_input(friend):
    out, _ = friend
    a = uproot.open(SMALL)[TREE]["ep_P"].array(library="np")
    b = uproot.open(out)[TREE]["ep_EMBER_Scale"].array(library="np")
    assert len(a) == len(b) == 40
