# Author: Hengne Li <Hengne.Li@cern.ch>
"""ROOT file I/O for BERYL (docs/INTERFACES.md section 6).

``correct_file`` reads a tree with uproot in chunks, computes the BERYL features of every requested particle, applies the
:class:`beryl.corrector.Corrector` and writes the new branches with uproot.

Output branches per particle ``<P>``: ``<P>_BERYL_PX, _PY, _PZ, _PE, _PT, _P, _Scale, _Sigma, _Q16, _Q84, _BremFrac``
(float64) and ``<P>_BERYL_Status`` (int32).  The version string is stored as a per-entry **string branch**
``BERYL_Version`` (``"BERYL-<version> spec <SPEC_VERSION> <spec_hash[:12]>"``); uproot 5 writes string branches
efficiently, so the TObjString fallback / ``BERYL_ModelId`` branch is not needed.

``mode="friend"`` writes only the new branches (same directory/tree name and entry count as the input), usable with
``TTree::AddFriend``.  ``mode="merge"`` additionally copies all original branches plus the new ones into ``output_path``
using PyROOT ``AddFriend`` + ``RDataFrame.Snapshot``; this step runs in a subprocess (``beryl._merge_root``) so ROOT never
shares a process with torch / onnxruntime.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np

from .featurespec import (SPEC_VERSION, STATUS_MISSING_INPUT, STATUS_OUT_OF_DOMAIN, STATUS_TRUNCATED, spec_hash)

_VARS = ("PX", "PY", "PZ", "PE", "PT", "P", "Scale", "Sigma", "Q16", "Q84", "BremFrac")
_SRC = {"Scale": "scale", "Sigma": "sigma", "Q16": "q16", "Q84": "q84", "BremFrac": "brem_frac"}


def _split_tree(tree: str):
    d, _, name = tree.rpartition("/")
    return d, name


def version_string(corrector) -> str:
    return f"BERYL-{corrector.version} spec {SPEC_VERSION} {spec_hash()[:12]}"


def correct_file(input_path, output_path, tree="zee/DecayTree", particles=("ep", "em"), mode="friend",
                 corrector=None, chunk=5000, branch_prefix="BERYL") -> dict:
    """Write BERYL-corrected electron momenta for ``particles`` of ``input_path:tree`` to ``output_path``.

    Returns a summary dict: ``n_entries``, ``status_counts`` (per particle: ``ok``, ``missing_input``, ``out_of_domain``,
    ``truncated`` counts of the individual status bits), ``output``, ``elapsed_s``.
    """
    import awkward as ak
    import uproot
    from .features import OPTIONAL_PARTICLE_BRANCHES, REQUIRED_EVENT_BRANCHES, REQUIRED_PARTICLE_BRANCHES, compute_features

    if mode not in ("friend", "merge"):
        raise ValueError("mode must be 'friend' or 'merge'")
    t0 = time.time()
    if corrector is None:
        from .corrector import Corrector
        corrector = Corrector.from_bundle()
    input_path, output_path = str(input_path), str(output_path)
    friend_path = output_path if mode == "friend" else output_path + ".friend.tmp.root"
    particles = tuple(particles)
    bp = branch_prefix

    with uproot.open(input_path) as fin:
        t = fin[tree]
        have = set(t.keys())
        n_entries = t.num_entries
        branches = list(REQUIRED_EVENT_BRANCHES)
        missing = [b for b in REQUIRED_EVENT_BRANCHES if b not in have]
        for p in particles:
            for b in REQUIRED_PARTICLE_BRANCHES:
                if f"{p}_{b}" not in have:
                    missing.append(f"{p}_{b}")
                else:
                    branches.append(f"{p}_{b}")
            branches += [f"{p}_{b}" for b in OPTIONAL_PARTICLE_BRANCHES if f"{p}_{b}" in have]
        if missing:
            raise KeyError(f"input tree {tree!r} lacks required branches: {missing[:8]}{' ...' if len(missing) > 8 else ''}")

        types = {}
        for p in particles:
            for v in _VARS:
                types[f"{p}_{bp}_{v}"] = np.float64
            types[f"{p}_{bp}_Status"] = np.int32
        types[f"{bp}_Version"] = "string"
        vstr = version_string(corrector)
        counts = {p: {"ok": 0, "missing_input": 0, "out_of_domain": 0, "truncated": 0} for p in particles}

        with uproot.recreate(friend_path) as fout:
            fout.mktree(tree, types)
            for ev in t.iterate(branches, step_size=chunk, library="np"):
                n = len(ev[f"{particles[0]}_PT"])
                out = {}
                for p in particles:
                    fb = compute_features(ev, p)
                    r = corrector.correct(fb)
                    for v in _VARS:
                        out[f"{p}_{bp}_{v}"] = np.asarray(r[_SRC.get(v, v)], dtype=np.float64)
                    st = np.asarray(r["status"], dtype=np.int32)
                    out[f"{p}_{bp}_Status"] = st
                    c = counts[p]
                    c["ok"] += int((st == 0).sum())
                    c["missing_input"] += int(((st & STATUS_MISSING_INPUT) != 0).sum())
                    c["out_of_domain"] += int(((st & STATUS_OUT_OF_DOMAIN) != 0).sum())
                    c["truncated"] += int(((st & STATUS_TRUNCATED) != 0).sum())
                out[f"{bp}_Version"] = ak.Array([vstr] * n)
                fout[tree].extend(out)

    if mode == "merge":
        try:
            proc = subprocess.run([sys.executable, "-m", "beryl._merge_root", input_path, tree, friend_path, output_path],
                                  capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
                if any("ModuleNotFoundError" in x and "ROOT" in x for x in tail):
                    raise RuntimeError("mode='merge' requires PyROOT (`import ROOT` failed); install ROOT or use mode='friend'")
                raise RuntimeError("merge step failed: " + " | ".join(tail))
        finally:
            if os.path.exists(friend_path):
                os.remove(friend_path)
    return {"n_entries": int(n_entries), "status_counts": counts, "output": output_path,
            "elapsed_s": time.time() - t0, "version": vstr, "mode": mode}
