# Author: Hengne Li <Hengne.Li@cern.ch>
"""``Corrector``: FeatureBatch -> corrected electron momentum (docs/INTERFACES.md sections 4 and 5)."""
from __future__ import annotations

import glob
import os
import re
import warnings

import numpy as np

from . import calibration, mixture
from .bundle import Bundle, load_bundle
from .featurespec import STATUS_MISSING_INPUT

_FIELDS = ("cells", "mask", "clus", "kmask", "glob")


def default_bundle_path() -> str:
    """``$BERYL_MODEL_PATH`` or the newest ``models/BERYL-v*`` directory next to the package root."""
    env = os.environ.get("BERYL_MODEL_PATH")
    if env:
        return env
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = []
    for d in glob.glob(os.path.join(root, "models", "BERYL-v*")):
        m = re.fullmatch(r"BERYL-v(\d+(?:\.\d+)*)", os.path.basename(d))
        if m and os.path.isfile(os.path.join(d, "manifest.json")):
            cands.append((tuple(int(x) for x in m.group(1).split(".")), d))
    if not cands:
        raise FileNotFoundError("no BERYL model bundle found: set $BERYL_MODEL_PATH or pass a path")
    return max(cands)[1]


class _TorchBackend:
    def __init__(self, bundle: Bundle):
        import torch
        from .model import load_seed
        self.torch = torch
        self.models = [load_seed(sd, bundle.stats, bundle.hparams, bundle.K) for sd in bundle.seeds]

    def __call__(self, cells, mask, clus, kmask, glob_):
        t = self.torch
        xs = [t.from_numpy(np.ascontiguousarray(x)) for x in (cells, mask, clus, kmask, glob_)]
        with t.no_grad():
            outs = [m(*xs) for m in self.models]
        return [np.stack([o[i].numpy() for o in outs], 0) for i in range(3)]


class _OnnxBackend:
    def __init__(self, bundle: Bundle):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(bundle.onnx_path, providers=["CPUExecutionProvider"])

    def __call__(self, cells, mask, clus, kmask, glob_):
        feed = {"cells": np.ascontiguousarray(cells, np.float32), "mask": np.ascontiguousarray(mask, bool),
                "clus": np.ascontiguousarray(clus, np.float32), "kmask": np.ascontiguousarray(kmask, bool),
                "glob": np.ascontiguousarray(glob_, np.float32)}
        return self.sess.run(["logpi", "mu", "sig"], feed)


def _has(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None


class Corrector:
    def __init__(self, bundle: Bundle, backend: str = "auto", batch_size: int = 4096):
        if backend == "auto":
            backend = "onnx" if _has("onnxruntime") else "torch"
        if backend not in ("onnx", "torch"):
            raise ValueError(f"unknown backend {backend!r}")
        self.bundle, self.backend, self.batch_size = bundle, backend, batch_size
        self._net = _OnnxBackend(bundle) if backend == "onnx" else _TorchBackend(bundle)
        self.version = bundle.manifest["version"]
        self.spec_hash = bundle.manifest["spec_hash"]
        self.n_seeds = len(bundle.manifest["seeds"])
        self._check_spec()

    @classmethod
    def from_bundle(cls, path: str | None = None, backend: str = "auto") -> "Corrector":
        path = path or default_bundle_path()
        return cls(load_bundle(path, load_seeds=(backend == "torch" or not _has("onnxruntime") and backend == "auto")),
                   backend)

    def _check_spec(self):
        try:
            from .featurespec import spec_hash
        except ImportError:
            return
        if self.spec_hash not in ("pending", spec_hash()):
            warnings.warn("feature specification of the package differs from the one the model was trained with "
                          f"(bundle {self.spec_hash[:12]}, package {spec_hash()[:12]})", RuntimeWarning)

    def _mixture(self, fb, rows):
        """Per-seed (logpi, mu, sig) for the selected rows, batched."""
        parts = []
        for i in range(0, len(rows), self.batch_size):
            r = rows[i:i + self.batch_size]
            parts.append(self._net(*[getattr(fb, k)[r] for k in _FIELDS]))
        return [np.concatenate([p[j] for p in parts], 1) for j in range(3)]

    def predict(self, fb) -> dict:
        n = len(fb.status)
        status = np.asarray(fb.status, dtype=np.int32).copy()
        out = {"log_scale": np.zeros(n), "scale": np.ones(n), "sigma": np.full(n, np.nan), "q16": np.full(n, np.nan),
               "q84": np.full(n, np.nan), "brem_frac": np.full(n, np.nan)}
        rows = np.flatnonzero((status & STATUS_MISSING_INPUT) == 0)
        if len(rows):
            logpi, mu, sig = self._mixture(fb, rows)
            qs = [mixture.quantiles(logpi[s], mu[s], sig[s]) for s in range(len(logpi))]
            med = np.mean([q[:, 0] for q in qs], 0)
            q16 = np.mean([q[:, 1] for q in qs], 0)
            q84 = np.mean([q[:, 2] for q in qs], 0)
            width = np.mean([0.5 * (q[:, 2] - q[:, 1]) for q in qs], 0)
            ls = calibration.apply(med, width, self.bundle.edges, self.bundle.corr)
            shift = med - ls
            scale = np.exp(ls)
            p_reco = np.asarray(fb.p_reco, dtype=np.float64)[rows]
            pmag = np.sqrt((p_reco[:, :3] ** 2).sum(1))
            out["log_scale"][rows] = ls
            out["scale"][rows] = scale
            out["sigma"][rows] = width
            out["q16"][rows] = np.exp(q16 - shift)
            out["q84"][rows] = np.exp(q84 - shift)
            out["brem_frac"][rows] = 1.0 - np.asarray(fb.p_trk, dtype=np.float64)[rows] / (pmag * scale)
        out["status"] = status
        return out

    def correct(self, fb) -> dict:
        out = self.predict(fb)
        p = np.asarray(fb.p_reco, dtype=np.float64)
        s = out["scale"]
        out.update({"PX": p[:, 0] * s, "PY": p[:, 1] * s, "PZ": p[:, 2] * s, "PE": p[:, 3] * s,
                    "PT": np.hypot(p[:, 0], p[:, 1]) * s, "P": np.sqrt((p[:, :3] ** 2).sum(1)) * s})
        return out
