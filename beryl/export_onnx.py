# Author: Hengne Li <Hengne.Li@cern.ch>
"""Export the seed ensemble of a bundle as ONE onnx graph and check torch/onnx agreement.

Inputs  cells(N,96,23) f32, mask(N,96) bool, clus(N,8,12) f32, kmask(N,8) bool, glob(N,80) f32
Outputs logpi(S,N,K), mu(S,N,K), sig(S,N,K) f32 (S = number of seeds); the mixture read-out stays in numpy.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from .bundle import load_bundle
from .model import load_seed

INPUTS = ["cells", "mask", "clus", "kmask", "glob"]
OUTPUTS = ["logpi", "mu", "sig"]


class EnsembleWrapper(nn.Module):
    """Runs every seed and stacks logpi/mu/sig on a leading axis."""

    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, cells, mask, clus, kmask, glob):
        outs = [m(cells, mask, clus, kmask, glob) for m in self.models]
        return tuple(torch.stack([o[i] for o in outs], 0) for i in range(3))


def build_ensemble(bundle) -> EnsembleWrapper:
    models = [load_seed(sd, bundle.stats, bundle.hparams, bundle.K) for sd in bundle.seeds]
    return EnsembleWrapper(models).eval()


def _dummy(n=4, seed=0):
    rng = np.random.default_rng(seed)
    return (torch.from_numpy(rng.normal(size=(n, 96, 23)).astype(np.float32)), torch.rand(n, 96) > 0.7,
            torch.from_numpy(rng.normal(size=(n, 8, 12)).astype(np.float32)), torch.rand(n, 8) > 0.5,
            torch.from_numpy(rng.normal(size=(n, 80)).astype(np.float32)))


def _inline_weights(path):
    """Store the weights inside the .onnx file (the dynamo exporter may write an external .data file)."""
    import onnx
    model = onnx.load(path, load_external_data=True)
    onnx.save_model(model, path, save_as_external_data=False)
    data = path + ".data"
    if os.path.exists(data):
        os.remove(data)


def _check_dynamic(path):
    import onnx
    m = onnx.load(path, load_external_data=False)
    for i in m.graph.input:
        if not i.type.tensor_type.shape.dim[0].dim_param:
            raise RuntimeError("batch axis of the exported graph is not dynamic")


def export(bundle_path, out=None, opset=18, verbose=True) -> str:
    """Write ``ensemble.onnx`` into the bundle (or ``out``); returns the path. Tries the dynamo exporter first."""
    bundle = load_bundle(bundle_path)
    ens = build_ensemble(bundle)
    out = out or os.path.join(bundle.path, bundle.manifest.get("onnx", "ensemble.onnx"))
    args = _dummy()
    dyn = {k: {0: "N"} for k in INPUTS}
    dyn_out = {k: {1: "N"} for k in OUTPUTS}
    errors = []
    for use_dynamo in (True, False):
        try:
            kw = dict(input_names=INPUTS, output_names=OUTPUTS, opset_version=opset)
            if use_dynamo:
                torch.onnx.export(ens, args, out, dynamic_shapes=tuple({0: torch.export.Dim("N", min=1, max=1 << 20)} for _ in INPUTS),
                                  dynamo=True, **kw)
            else:
                torch.onnx.export(ens, args, out, dynamic_axes={**dyn, **dyn_out}, dynamo=False, **kw)
            _inline_weights(out)
            _check_dynamic(out)
            if verbose:
                print(f"exported {out} (dynamo={use_dynamo})")
            return out
        except Exception as e:  # noqa: BLE001 - fall back to the next exporter
            errors.append(f"dynamo={use_dynamo}: {type(e).__name__}: {str(e)[:300]}")
            if verbose:
                print("export failed:", errors[-1])
    raise RuntimeError("onnx export failed: " + " | ".join(errors))


def check_agreement(bundle_path, data="data_v4/test.npz", n=2000, bs=500) -> dict:
    """Compare torch and onnxruntime outputs on ``n`` electrons of ``data``; returns max abs differences."""
    import onnxruntime as ort
    from . import mixture
    bundle = load_bundle(bundle_path)
    ens = build_ensemble(bundle)
    d = np.load(data)
    X = [d["cell_feats"][:n], d["cell_mask"][:n], d["clus_feats"][:n], d["clus_mask"][:n], d["glob_feats"][:n]]
    sess = ort.InferenceSession(bundle.onnx_path, providers=["CPUExecutionProvider"])
    to, tt = [], []
    for i in range(0, n, bs):
        xs = [x[i:i + bs] for x in X]
        to.append(sess.run(OUTPUTS, dict(zip(INPUTS, xs))))
        with torch.no_grad():
            tt.append([t.numpy() for t in ens(*[torch.from_numpy(np.ascontiguousarray(x)) for x in xs])])
    o = [np.concatenate([b[j] for b in to], 1) for j in range(3)]
    t = [np.concatenate([b[j] for b in tt], 1) for j in range(3)]
    res = {f"max_abs_{k}": float(np.abs(a - b).max()) for k, a, b in zip(OUTPUTS, o, t)}
    ls = []
    for src in (o, t):
        q = [mixture.quantiles(src[0][s], src[1][s], src[2][s], ps=(0.5,))[:, 0] for s in range(len(src[0]))]
        ls.append(np.mean(q, 0))
    res["median_abs_log_scale_raw"] = float(np.median(np.abs(ls[0] - ls[1])))
    res["max_abs_log_scale_raw"] = float(np.abs(ls[0] - ls[1]).max())
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="(Re)create ensemble.onnx from the seed .pt files and check agreement")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data_v4/test.npz")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--opset", type=int, default=18)
    a = ap.parse_args(argv)
    export(a.model, opset=a.opset)
    from .bundle import write_sha256sums
    if os.path.exists(os.path.join(a.model, "SHA256SUMS")):
        write_sha256sums(a.model)
    r = check_agreement(a.model, a.data, a.n)
    print(r)
    assert max(r["max_abs_logpi"], r["max_abs_mu"], r["max_abs_sig"]) < 1e-4, "torch/onnx outputs disagree"
    assert r["median_abs_log_scale_raw"] < 1e-5, "torch/onnx log_scale disagree"


if __name__ == "__main__":
    main()
