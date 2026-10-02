# Author: Hengne Li <Hengne.Li@cern.ch>
"""Smoke test of ``ember.train.train``: 1 epoch on 3000 electrons of data_v4, then strict load with ``ember.model.load_seed``."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ember import model as M  # noqa: E402
from ember.train import train as T  # noqa: E402

DATA = "/Users/lihengne/local/ai/projects/20260929ElectronReco/data_v4"
pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(DATA, "pf_train.npz")), reason="data_v4 not available")

PRED_KEYS = {"pred", "pred_median", "pred_mode", "pred_mean", "width", "raw", "t_up", "target", "meta", "E_up_true"}


def test_train_one_epoch_and_load_seed():
    with tempfile.TemporaryDirectory() as out:
        T.main(["--data", DATA, "--out", out, "--seed", "42", "--epochs", "1", "--max-train", "3000",
                "--max-val", "3000", "--max-test", "3000", "--device", "cpu"])
        ck = torch.load(os.path.join(out, "best.pt"), map_location="cpu", weights_only=False)
        assert set(ck) == {"state", "args", "stats", "epoch", "n_params"}
        assert ck["args"]["anchor"] == "reco"
        model = M.load_seed(ck["state"], ck["stats"])           # strict
        assert sum(p.numel() for p in model.parameters()) == ck["n_params"] == 96174
        for name in ("val", "test"):
            z = np.load(os.path.join(out, f"{name}_pred.npz"))
            assert PRED_KEYS <= set(z.files), set(z.files)
            assert z["raw"].shape == (3000, 12) and np.isfinite(z["raw"]).all() and np.isfinite(z["pred"]).all()
        # the inference forward of the loaded model reproduces the stored mixture parameters
        z = np.load(os.path.join(out, "val_pred.npz"))
        d = T.load(DATA, "val", 64)
        with torch.no_grad():
            lp, mu, sg = model(torch.from_numpy(d["cells"]), torch.from_numpy(d["mask"]), torch.from_numpy(d["clus"]),
                               torch.from_numpy(d["kmask"]), torch.from_numpy(d["glob"]))
        assert np.allclose(mu.numpy(), z["raw"][:64, 4:8], atol=1e-3)
        assert os.path.isfile(os.path.join(out, "history.json"))
