# Author: Hengne Li <Hengne.Li@cern.ch>
"""PyROOT helper for ``ember.io_root.correct_file(mode="merge")``.

Run as a subprocess (``python -m ember._merge_root IN TREE FRIEND_FILE OUT``) so that ROOT never shares a process with
torch / onnxruntime / scipy.  Opens the input tree, adds the friend tree and snapshots all columns of both.
"""
from __future__ import annotations

import sys


def merge(input_path: str, tree: str, friend_path: str, output_path: str) -> int:
    import ROOT  # noqa: E402

    ROOT.gROOT.SetBatch(True)
    fin = ROOT.TFile.Open(input_path)
    ffr = ROOT.TFile.Open(friend_path)
    if not fin or fin.IsZombie() or not ffr or ffr.IsZombie():
        raise RuntimeError("cannot open input or friend file")
    t = fin.Get(tree)
    tf = ffr.Get(tree)
    if not t or not tf:
        raise RuntimeError(f"tree {tree!r} not found in input or friend file")
    if t.GetEntries() != tf.GetEntries():
        raise RuntimeError("input and friend trees have different numbers of entries")
    t.AddFriend(tf, "emberfriend")
    cols = [str(c) for c in ROOT.RDataFrame(t).GetColumnNames()]
    own = {b.GetName() for b in t.GetListOfBranches()}
    fr = [b.GetName() for b in tf.GetListOfBranches()]
    # friend branches are visible un-prefixed in the friended tree; snapshot original columns followed by the friend ones
    for c in fr:
        if c in own:
            raise RuntimeError(f"friend branch {c!r} already exists in the input tree")
    sel = [c for c in cols if c in own] + fr
    df = ROOT.RDataFrame(t)
    opts = ROOT.RDF.RSnapshotOptions()
    opts.fCompressionAlgorithm = ROOT.kZLIB
    opts.fCompressionLevel = 1
    vec = ROOT.std.vector("string")()
    for c in sel:
        vec.push_back(c)
    df.Snapshot(tree, output_path, vec, opts)
    n = t.GetEntries()
    fin.Close()
    ffr.Close()
    return int(n)


if __name__ == "__main__":
    inp, tree, friend, out = sys.argv[1:5]
    print(merge(inp, tree, friend, out))
