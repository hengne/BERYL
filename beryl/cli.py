# Author: Hengne Li <Hengne.Li@cern.ch>
"""Command-line entry points: ``beryl-correct``, ``beryl-validate``, ``beryl-export`` (docs/INTERFACES.md section 7)."""
from __future__ import annotations

import argparse
import json
import sys


def main_correct(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="beryl-correct", description="Write BERYL-corrected electron momenta for a ROOT file.")
    ap.add_argument("input", help="input ROOT file")
    ap.add_argument("output", help="output ROOT file")
    ap.add_argument("--tree", default="zee/DecayTree", help="tree path inside the file (default: %(default)s)")
    ap.add_argument("--particles", nargs="+", default=["ep", "em"], help="branch prefixes of the electrons (default: ep em)")
    ap.add_argument("--mode", choices=["friend", "merge"], default="friend",
                    help="friend: write only the new branches (use with TTree::AddFriend); "
                         "merge: write original + new branches (needs PyROOT)")
    ap.add_argument("--model", default=None, help="model bundle directory (default: $BERYL_MODEL_PATH or the shipped bundle)")
    ap.add_argument("--backend", choices=["auto", "onnx", "torch"], default="auto", help="inference backend")
    ap.add_argument("--chunk", type=int, default=5000, help="entries per processing chunk (default: %(default)s)")
    a = ap.parse_args(argv)
    try:
        from .corrector import Corrector
        from .io_root import correct_file
        cor = Corrector.from_bundle(a.model, backend=a.backend)
        s = correct_file(a.input, a.output, tree=a.tree, particles=tuple(a.particles), mode=a.mode, corrector=cor,
                         chunk=a.chunk)
    except Exception as e:  # noqa: BLE001
        print(f"beryl-correct: error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(s, indent=2))
    return 0


def main_validate(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="beryl-validate", description="Reproduce the test-set metric of a model bundle.")
    ap.add_argument("--model", default=None, help="model bundle directory (default: shipped bundle)")
    ap.add_argument("--data", default="data_v4/test.npz", help="data_v4-style npz file (default: %(default)s)")
    ap.add_argument("--preds", default=None, help="optional reference predictions npz (reserved)")
    ap.add_argument("--backend", choices=["auto", "onnx", "torch"], default="auto")
    ap.add_argument("-n", type=int, default=None, help="use only the first N rows")
    a = ap.parse_args(argv)
    try:
        from .validate import validate_bundle
        validate_bundle(a.model, a.data, backend=a.backend, n=a.n)
    except Exception as e:  # noqa: BLE001
        print(f"beryl-validate: error: {e}", file=sys.stderr)
        return 1
    return 0


def main_export(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="beryl-export",
                                 description="(Re)create ensemble.onnx from the seed .pt files and check torch/onnx agreement.")
    ap.add_argument("--model", required=True, help="model bundle directory")
    ap.add_argument("--data", default="data_v4/test.npz", help="npz used for the agreement check (default: %(default)s)")
    ap.add_argument("--n", type=int, default=2000, help="rows used for the check")
    ap.add_argument("--opset", type=int, default=18)
    a = ap.parse_args(argv)
    try:
        from .export_onnx import main as export_main
        export_main(["--model", a.model, "--data", a.data, "--n", str(a.n), "--opset", str(a.opset)])
    except Exception as e:  # noqa: BLE001
        print(f"beryl-export: error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main_correct())
