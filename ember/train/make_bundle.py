# Author: Hengne Li <Hengne.Li@cern.ch>
"""Assemble a model bundle (docs/INTERFACES.md section 4) from three training-run directories.

  python3 -m ember.train.make_bundle --runs runs_v2/pf_mdn_reco runs_v2/pf_mdn_reco_s7 runs_v2/pf_mdn_reco_s123 \\
        --out models/EMBER-v1.0.0

Each run directory must contain best.pt, val_pred.npz, test_pred.npz and history.json (output of train_pf_mdn.py).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os

import numpy as np
import torch

from .. import calibration, mixture
from ..bundle import sha256_file
from ..model import DEFAULT_HPARAMS, load_seed, trim_type_emb

VERSION = "1.0.0"
SPEC_VERSION = "1.0"
AUTHOR = "Hengne Li <Hengne.Li@cern.ch>"


def s68(x) -> float:
    lo, hi = np.percentile(x, [16, 84])
    return float(0.5 * (hi - lo))


def _spec_hash():
    try:
        from ..featurespec import spec_hash
        return spec_hash()
    except ImportError:
        return "pending"


def _read_out(pred_npz):
    """(median, q16, q84) per electron from the stored raw mixture parameters, float64."""
    r = np.asarray(pred_npz["raw"], dtype=np.float64)
    q = mixture.quantiles(r[:, :4], r[:, 4:8], r[:, 8:])
    return q[:, 0], q[:, 1], q[:, 2]


def ensemble_log_scale(npzs):
    qs = [_read_out(z) for z in npzs]
    raw = np.mean([q[0] for q in qs], 0)
    width = np.mean([0.5 * (q[2] - q[1]) for q in qs], 0)
    return raw, width, qs


def build(runs, out, onnx=True):
    os.makedirs(out, exist_ok=True)
    cks = [torch.load(os.path.join(r, "best.pt"), map_location="cpu", weights_only=False) for r in runs]
    for r, ck in zip(runs, cks):
        a = ck["args"]
        assert a["anchor"] == "reco" and not a.get("hits") and not a.get("win") and not a.get("desat") and not a.get("seg"), r
        assert a["K"] == 4 and all(a[k] == DEFAULT_HPARAMS[k] for k in ("d_model", "n_heads", "n_layers", "d_ffn")), r
    stats0 = cks[0]["stats"]
    for ck in cks[1:]:       # all seeds share the same training set -> identical normalisation
        for k in stats0:
            assert np.array_equal(stats0[k], ck["stats"][k]), f"stats differ for {k}"
    np.savez(os.path.join(out, "stats.npz"), **{k: np.asarray(v, dtype=np.float32) for k, v in stats0.items()})

    seed_files = []
    for ck in cks:
        name = f"seed{ck['args']['seed']}.pt"
        state = {k: v.detach().cpu().clone().contiguous() for k, v in trim_type_emb(ck["state"]).items()}
        load_seed(state, stats0)                                    # strict check
        torch.save(state, os.path.join(out, name))
        seed_files.append(name)

    # ---- calibration from the validation sets of the three seeds ----
    val = [np.load(os.path.join(r, "val_pred.npz")) for r in runs]
    test = [np.load(os.path.join(r, "test_pred.npz")) for r in runs]
    raw_v, width_v, _ = ensemble_log_scale(val)
    y_val = val[0]["target"].astype(np.float64)
    edges, corr = calibration.make_table(raw_v, y_val, width_v, nb=10)
    with open(os.path.join(out, "calibration.json"), "w") as f:
        json.dump({"key": "mean_width", "edges": [float(e) for e in edges], "corr": [float(c) for c in corr],
                   "source": "val_pred of the 3 seeds (" + ", ".join(os.path.basename(r.rstrip("/")) for r in runs) + ")"},
                  f, indent=1)

    # ---- test-set metrics (recipe of docs/INTERFACES.md section 4) ----
    y = test[0]["target"].astype(np.float64)
    raw_t, width_t, qs_t = ensemble_log_scale(test)
    ls_cal = calibration.apply(raw_t, width_t, edges, corr)
    single = qs_t[0][0]
    metrics = {"n_test": int(len(y)),
               "sigma68_reco": s68(np.exp(-y)),
               "sigma68_single_seed": s68(np.exp(single - y)),
               "sigma68_ensemble": s68(np.exp(raw_t - y)),
               "sigma68_ensemble_calibrated": s68(np.exp(ls_cal - y)),
               "median_ratio_ensemble_calibrated": float(np.median(np.exp(ls_cal - y))),
               "definition": "sigma68 = 0.5 * (P84 - P16) of exp(log_scale - target) = p_corr / p_true on the test split"}

    # ---- provenance ----
    prov = {"runs": [], "test_data": None}
    for r in runs:
        files = {n: sha256_file(os.path.join(r, n)) for n in ("best.pt", "val_pred.npz", "test_pred.npz", "history.json")}
        h = json.load(open(os.path.join(r, "history.json")))
        prov["runs"].append({"run_dir": os.path.basename(r.rstrip("/")), "sha256": files,
                             "best_val": h["best_val"], "best_epoch": h["best_epoch"], "n_params": h["n_params"],
                             "train_time_s": h["train_time_s"], "seed": h["args"]["seed"], "args": h["args"]})
    with open(os.path.join(out, "provenance.json"), "w") as f:
        json.dump(prov, f, indent=1)

    manifest = {"name": "EMBER", "version": VERSION, "spec_version": SPEC_VERSION, "spec_hash": _spec_hash(),
                "anchor": "reco", "K": 4, "hparams": dict(DEFAULT_HPARAMS), "seeds": seed_files, "onnx": "ensemble.onnx",
                "calibration": "calibration.json", "readout": "median", "ensemble": "mean_of_log_scale",
                "training": {"target": "u = log(p_true / p_reco) of the default reconstruction, Gaussian mixture (K = 4)",
                             "data": "Z -> ee simulation, ECAL cells (96) + neighbour clusters (8) + 80 globals",
                             "loss": "mixture NLL + 5 * per-cell log-cosh supervision (training only)",
                             "n_params_per_seed": prov["runs"][0]["n_params"],
                             "epochs": cks[0]["args"]["epochs"], "batch": cks[0]["args"]["batch"],
                             "lr": cks[0]["args"]["lr"], "weight_decay": cks[0]["args"]["wd"],
                             "seeds": [r["seed"] for r in prov["runs"]],
                             "best_val_nll": [r["best_val"] for r in prov["runs"]]},
                "metrics_test": metrics, "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "author": AUTHOR}
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)

    if onnx:
        from .. import export_onnx
        export_onnx.export(out)
    write_sha256sums(out)
    return manifest


def write_sha256sums(out):
    names = sorted(n for n in os.listdir(out) if n != "SHA256SUMS" and os.path.isfile(os.path.join(out, n)))
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for n in names:
            f.write(f"{sha256_file(os.path.join(out, n))}  {n}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs=3, required=True, help="three run directories (first = reference seed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-onnx", action="store_true")
    a = ap.parse_args(argv)
    man = build(a.runs, a.out, onnx=not a.no_onnx)
    print(json.dumps(man["metrics_test"], indent=1))


if __name__ == "__main__":
    main()
