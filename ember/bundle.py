# Author: Hengne Li <Hengne.Li@cern.ch>
"""Reading and verifying EMBER model bundles (see docs/INTERFACES.md section 4). Torch is imported lazily."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np


def sha256_file(path, block=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def load_manifest(path) -> dict:
    with open(os.path.join(path, "manifest.json")) as f:
        return json.load(f)


def verify_checksums(path) -> bool:
    """Check every line of ``SHA256SUMS``; raises ``ValueError`` listing the mismatching/missing files."""
    bad = []
    with open(os.path.join(path, "SHA256SUMS")) as f:
        for line in f:
            if not line.strip():
                continue
            digest, name = line.rstrip("\n").split(None, 1)
            name = name.lstrip("*").strip()
            fp = os.path.join(path, name)
            if not os.path.isfile(fp) or sha256_file(fp) != digest:
                bad.append(name)
    if bad:
        raise ValueError(f"checksum mismatch or missing file(s) in {path}: {bad}")
    return True


@dataclass
class Bundle:
    path: str
    manifest: dict
    stats: dict
    hparams: dict
    calibration: dict
    seeds: list = field(default_factory=list)      # torch state_dicts, empty if load_seeds=False
    K: int = 4

    @property
    def edges(self):
        return np.asarray(self.calibration["edges"], dtype=np.float64)

    @property
    def corr(self):
        return np.asarray(self.calibration["corr"], dtype=np.float64)

    @property
    def onnx_path(self):
        return os.path.join(self.path, self.manifest["onnx"])


def load_bundle(path, load_seeds=True, verify=False) -> Bundle:
    path = os.path.abspath(path)
    if verify:
        verify_checksums(path)
    man = load_manifest(path)
    with np.load(os.path.join(path, "stats.npz")) as z:
        stats = {k: z[k] for k in z.files}
    with open(os.path.join(path, man["calibration"])) as f:
        cal = json.load(f)
    seeds = []
    if load_seeds:
        import torch
        seeds = [torch.load(os.path.join(path, s), map_location="cpu", weights_only=True) for s in man["seeds"]]
    return Bundle(path, man, stats, dict(man["hparams"]), cal, seeds, int(man.get("K", 4)))


def write_sha256sums(path):
    """(Re)write ``SHA256SUMS`` for every file of the bundle directory except itself."""
    names = sorted(n for n in os.listdir(path) if n != "SHA256SUMS" and os.path.isfile(os.path.join(path, n)))
    with open(os.path.join(path, "SHA256SUMS"), "w") as f:
        for n in names:
            f.write(f"{sha256_file(os.path.join(path, n))}  {n}\n")
