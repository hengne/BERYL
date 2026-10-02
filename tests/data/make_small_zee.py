# Author: Hengne Li <Hengne.Li@cern.ch>
"""Regenerate tests/data/small_zee.root: the first 40 entries of zee_mc_subjob_0105.root, restricted to the branches used by
ember.features (required event and particle branches, the optional *Truncated branches) plus Z0_M.

Uses PyROOT (TTree::CloneTree) so the output keeps ROOT's native branch types and compression; writing the same arrays
with uproot produced a file with large unused allocations.  Run from the repository root:
    PYTHONPATH=. python3 tests/data/make_small_zee.py [output.root]
"""
import sys
import ROOT
from ember.features import OPTIONAL_PARTICLE_BRANCHES, REQUIRED_EVENT_BRANCHES, REQUIRED_PARTICLE_BRANCHES

SRC = "/Users/lihengne/local/ai/projects/20260929ElectronReco/zeeroot/zee_mc_subjob_0105.root"
OUT = sys.argv[1] if len(sys.argv) > 1 else "tests/data/small_zee.root"
N = 40

fin = ROOT.TFile.Open(SRC)
t = fin.Get("zee/DecayTree")
have = {b.GetName() for b in t.GetListOfBranches()}
want = list(REQUIRED_EVENT_BRANCHES) + ["Z0_M"]
for p in ("ep", "em"):
    want += [f"{p}_{b}" for b in REQUIRED_PARTICLE_BRANCHES + OPTIONAL_PARTICLE_BRANCHES]
want = [b for b in want if b in have]
t.SetBranchStatus("*", 0)
for b in want:
    t.SetBranchStatus(b, 1)
    for leaf in t.GetBranch(b).GetListOfLeaves():          # keep the length branches of variable-size arrays
        lc = leaf.GetLeafCount()
        if lc:
            t.SetBranchStatus(lc.GetBranch().GetName(), 1)
fout = ROOT.TFile(OUT, "RECREATE")
fout.mkdir("zee").cd()
nt = t.CloneTree(0)
for i in range(N):
    t.GetEntry(i)
    nt.Fill()
nt.Write()
fout.Close()
print(f"{len(want)} branches, {N} entries written to {OUT}")
