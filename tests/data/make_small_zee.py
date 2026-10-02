# Author: Hengne Li <Hengne.Li@cern.ch>
"""Regenerate tests/data/small_zee.root: first 40 entries of zee_mc_subjob_0105.root, restricted to the branches used by
EMBER (features.REQUIRED_*/OPTIONAL_* for ep/em) plus Z0_M and the scalar bookkeeping branches (non-jagged).  All other
branches (truth, PF, per-cell truth, ...) are dropped to keep the file small.  Written with mktree+extend (uproot's plain
``f[name] = dict`` would create an RNTuple)."""
import sys

import awkward as ak
import uproot

from ember.features import OPTIONAL_PARTICLE_BRANCHES, REQUIRED_EVENT_BRANCHES, REQUIRED_PARTICLE_BRANCHES

SRC = "/Users/lihengne/local/ai/projects/20260929ElectronReco/zeeroot/zee_mc_subjob_0105.root"
OUT = sys.argv[1] if len(sys.argv) > 1 else "tests/data/small_zee.root"
t = uproot.open(SRC)["zee/DecayTree"]
want = list(REQUIRED_EVENT_BRANCHES) + ["Z0_M"]
for p in ("ep", "em"):
    want += [f"{p}_{b}" for b in REQUIRED_PARTICLE_BRANCHES + OPTIONAL_PARTICLE_BRANCHES]
want = [b for b in want if b in t.keys()]
arr = t.arrays(want, entry_stop=40, library="ak")
d = {k: arr[k] for k in arr.fields}
with uproot.recreate(OUT, compression=uproot.LZMA(6)) as f:
    f.mktree("zee/DecayTree", {k: ak.type(v) for k, v in d.items()})
    f["zee/DecayTree"].extend(d)
print(len(want), "branches written to", OUT)
