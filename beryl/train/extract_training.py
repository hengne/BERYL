# Author: Hengne Li <Hengne.Li@cern.ch>
"""Build the training arrays from simulated Z -> ee ntuples (port of the research ``extract_v4`` + ``extract_pf``).

  python3 -m beryl.train.extract_training --root-dir DIR_WITH_ROOT_FILES --out DATA_DIR [--workers 12] [--seed 42]

Output (same layout as the research ``data_v4/``):

  {train,val,test}.npz     cell_feats (N,96,23) cell_mask (N,96) clus_feats (N,8,12) clus_mask (N,8) glob_feats (N,80)
                           target = log(pT_true / pT_reco)  target_trk = log(pT_true / pT_track)  meta (N,14)
                           and the name lists cell_names / clus_names / glob_names / meta_names
  pf_{split}.npz           per-cell truth from the CaloMCTruth links: w_e, w_up (N,96) [GeV], scal (N,8), trkfit (N,14)
                           and the name lists scal_names / trk_names

The features come from ``beryl.features.compute_features`` (the same code as inference); the truth-based electron
selection of the research code is applied on top: TRUEID == -11 * charge, MC_MOTHER_ID == 23, pT > 20 GeV,
2 < eta < 4.5, E/p > 0.1, hasCalo, a main ECAL cluster, no missing input (STATUS_MISSING_INPUT) and pT_true > 0.
Files are split 80/10/10 with ``numpy.random.default_rng(seed).permutation`` over the sorted file list.
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import uproot

from .. import features as F
from ..featurespec import (CELL_NAMES, CLUS_NAMES, DOMAIN, GLOB_NAMES, MAX_CELLS, STATUS_MISSING_INPUT)

TREE = "zee/DecayTree"
META_NAMES = ["file_idx", "event_idx", "charge", "pt_reco", "pt_true", "eta", "phi", "z0_m", "true_px", "true_py",
              "true_pz", "true_e", "pt_trk", "p_trk"]
SCAL_NAMES = ["E_up", "E_mid", "E_down", "E_fsr_collinear", "sum_we_all", "n_up", "E_up_largest", "key_found"]
U_UP, KICK, U_DN = 0.12, 1.23, 0.25     # GeV: |u| < U_UP upstream of the magnet; |u - KICK| < U_DN downstream
TRUTH_PARTICLE = ["TRUEPT", "TRUEID", "MC_MOTHER_ID", "TRUEP_X", "TRUEP_Y", "TRUEP_Z", "TRUEP_E"]
TRUTH_EVENT = ["Z0_M", "CaloMCTruth_EcalDigit_Key", "CaloMCTruth_EcalDigit_LinkCount", "CaloMCTruth_EcalLink_MCKey",
               "CaloMCTruth_EcalLink_PID", "CaloMCTruth_EcalLink_Weight", "CaloMCTruth_EcalLink_MC_E",
               "CaloMCTruth_EcalLink_MC_PX", "CaloMCTruth_EcalLink_MC_PY", "CaloMCTruth_EcalLink_MC_PZ"]


def cell_ids_from_feats(cf):
    """LHCb cell ids (N, 96) of the cells of ``cell_feats`` (as ordered by compute_features).

    col = column 5, row = column 6, area from the cell size (column 21, in m): > 0.1 outer, > 0.05 middle, else inner.
    The calorimeter code is 2 (ECAL) in bits 14+.
    """
    area = np.where(cf[:, :, 21] > 0.1, 0, np.where(cf[:, :, 21] > 0.05, 1, 2)).astype(np.int64)
    return (2 << 14) | (area << 12) | (np.rint(cf[:, :, 6]).astype(np.int64) << 6) | np.rint(cf[:, :, 5]).astype(np.int64)


def _pf_truth(ev, prefix, i, q, cids, mask, cache):
    """Per-cell truth of one electron (port of ``extract_pf.process``): (w_e, w_up, scal, trkfit)."""
    if i not in cache:
        keys = ev["CaloMCTruth_EcalDigit_Key"][i].astype(np.int64)
        cnt = ev["CaloMCTruth_EcalDigit_LinkCount"][i].astype(np.int64)
        cache[i] = (keys, np.repeat(np.arange(len(keys)), cnt), ev["CaloMCTruth_EcalLink_MCKey"][i],
                    ev["CaloMCTruth_EcalLink_PID"][i], ev["CaloMCTruth_EcalLink_Weight"][i],
                    ev["CaloMCTruth_EcalLink_MC_E"][i], ev["CaloMCTruth_EcalLink_MC_PX"][i],
                    ev["CaloMCTruth_EcalLink_MC_PY"][i], ev["CaloMCTruth_EcalLink_MC_PZ"][i])
    keys, dol, mk, pid, w, me, px, py, pz = cache[i]
    g = lambda b: ev[f"{prefix}_{b}"][i]
    Et = float(g("TRUEP_E")); ptrk = float(g("Track_P"))
    we_c = np.zeros(len(cids), np.float32); wup_c = np.zeros(len(cids), np.float32)
    sc = np.zeros(len(SCAL_NAMES), np.float32)
    tf = F.trk_stats(np.asarray(g("Track_Meas_Detector")).astype(int), np.asarray(g("Track_Meas_Z"), dtype=np.float64),
                     np.asarray(g("Track_Meas_Residual"), dtype=np.float64),
                     np.asarray(g("Track_Meas_ResidualErr"), dtype=np.float64), q)
    ie = np.where((pid == -11 * q) & (np.abs(me - Et) < 1e-3 * Et))[0]
    if len(ie):
        nd = len(keys)
        We = np.zeros(nd); We[dol[ie]] = w[ie]
        iz = np.where(pid == 23)[0]; Wz = np.zeros(nd); has_z = len(iz) > 0
        if has_z:
            np.maximum.at(Wz, dol[iz], w[iz])
        tx0 = g("TRUEP_X") / g("TRUEP_Z"); ty0 = g("TRUEP_Y") / g("TRUEP_Z")
        inl = np.where((pid == 22) & (We[dol] > 0))[0]
        Wup = np.zeros(nd); E_up = E_mid = E_dn = E_fsr = 0.0; n_up = 0; E_up_max = 0.0
        if len(inl):
            pk, first = np.unique(mk[inl], return_index=True); idx = inl[first]
            u = (px[idx] / pz[idx] - tx0) * ptrk / 1000.0 * q; v = (py[idx] / pz[idx] - ty0) * ptrk / 1000.0
            Eg = me[idx] / 1000.0
            up = (np.abs(u) < U_UP) & (np.abs(v) < U_UP)
            mid = (np.abs(u) >= U_UP) & (u < KICK - U_DN) & (u > -U_UP) & (np.abs(v) < 0.2)
            dn = (np.abs(u - KICK) < U_DN) & (np.abs(v) < 0.2)
            E_mid = float(min(Eg[mid].sum(), Et / 1000.0)); E_dn = float(min(Eg[dn].sum(), Et / 1000.0))
            budget = Et / 1000.0
            for j in np.argsort(-Eg):
                if not up[j]:
                    continue
                lk = inl[mk[inl] == pk[j]]; cg = dol[lk]; wg = w[lk]
                if has_z and np.minimum(wg, np.maximum(Wz[cg] - We[cg], 0)).sum() > 0.5 * wg.sum():
                    E_fsr += float(Eg[j]); continue                      # collinear FSR photon from the Z
                if E_up + Eg[j] > budget:                                 # nested daughter of a counted photon
                    continue
                E_up += float(Eg[j]); n_up += 1; E_up_max = max(E_up_max, float(Eg[j]))
                np.maximum.at(Wup, cg, wg)
            Wup = np.minimum(Wup, We)
        pos = np.searchsorted(keys, cids); pos = np.clip(pos, 0, nd - 1); ok = mask & (keys[pos] == cids)
        we_c[ok] = We[pos[ok]] / 1000.0; wup_c[ok] = Wup[pos[ok]] / 1000.0
        sc[:] = [E_up, E_mid, E_dn, E_fsr, We.sum() / 1000.0, n_up, E_up_max, 1.0]
    return we_c, wup_c, sc, tf


def process_file(args):
    """One ntuple -> dict of arrays of the selected electrons (event order, e+ before e-) or None."""
    fpath, file_idx = args
    t = uproot.open(fpath)[TREE]
    br = list(F.REQUIRED_EVENT_BRANCHES) + TRUTH_EVENT
    for p in ("ep", "em"):
        br += [f"{p}_{b}" for b in F.REQUIRED_PARTICLE_BRANCHES + TRUTH_PARTICLE]
        br += [f"{p}_{b}" for b in F.OPTIONAL_PARTICLE_BRANCHES if f"{p}_{b}" in t]
    ev = t.arrays(br, library="np")
    ev_keys = list(F.REQUIRED_EVENT_BRANCHES)
    recs = []                                   # (event, order, dict of arrays)
    cache = {}                                  # event -> CaloMCTruth link arrays
    for order, (q, p) in enumerate(((+1, "ep"), (-1, "em"))):
        g = lambda b: ev[f"{p}_{b}"]
        sel = ((np.asarray(g("TRUEID")).astype(np.int64) == -11 * q) & (np.asarray(g("MC_MOTHER_ID")).astype(np.int64) == 23)
               & (np.asarray(g("PT"), dtype=np.float64) > DOMAIN["pt_min"])
               & (np.asarray(g("ETA"), dtype=np.float64) > DOMAIN["eta_min"])
               & (np.asarray(g("ETA"), dtype=np.float64) < DOMAIN["eta_max"])
               & (np.asarray(g("CaloEoverP"), dtype=np.float64) > DOMAIN["eop_min"])
               & np.asarray(g("hasCalo")).astype(bool) & (np.asarray(g("TRUEPT"), dtype=np.float64) > 0))
        idx = np.where(sel)[0]
        if not len(idx):
            continue
        sub = {k: ev[k][idx] for k in ev_keys}
        sub.update({k: v[idx] for k, v in ev.items() if k.startswith(p + "_")})
        fb = F.compute_features(sub, p)
        ok = (fb.status & STATUS_MISSING_INPUT) == 0
        if not ok.any():
            continue
        cid = cell_ids_from_feats(fb.cells)
        for j in np.where(ok)[0]:
            i = int(idx[j])
            gg = lambda b: ev[f"{p}_{b}"][i]
            pt = float(gg("PT")); pt_true = float(gg("TRUEPT")); pt_trk = float(fb.pt_trk[j]); p_trk = float(fb.p_trk[j])
            we, wup, sc, tf = _pf_truth(ev, p, i, q, cid[j], fb.mask[j], cache)
            recs.append((i, order, {
                "cell_feats": fb.cells[j], "cell_mask": fb.mask[j], "clus_feats": fb.clus[j], "clus_mask": fb.kmask[j],
                "glob_feats": fb.glob[j], "target": np.log(pt_true / pt), "target_trk": np.log(pt_true / pt_trk),
                "meta": [file_idx, i, q, pt / 1000, pt_true / 1000, float(gg("ETA")), float(gg("PHI")),
                         float(ev["Z0_M"][i]) / 1000, float(gg("TRUEP_X")) / 1000, float(gg("TRUEP_Y")) / 1000,
                         float(gg("TRUEP_Z")) / 1000, float(gg("TRUEP_E")) / 1000, pt_trk / 1000, p_trk / 1000],
                "w_e": we, "w_up": wup, "scal": sc, "trkfit": tf}))
    if not recs:
        return None
    recs.sort(key=lambda r: (r[0], r[1]))
    out = {k: np.stack([np.asarray(r[2][k]) for r in recs]) for k in recs[0][2]}
    out["target"] = out["target"].astype(np.float32); out["target_trk"] = out["target_trk"].astype(np.float32)
    out["meta"] = out["meta"].astype(np.float64)
    return out


def split_files(n_files, seed):
    """file index -> 'train' | 'val' | 'test' (80/10/10 of a seeded permutation, as in the research extraction)."""
    perm = np.random.default_rng(seed).permutation(n_files)
    n_tr, n_va = int(0.8 * n_files), int(0.1 * n_files)
    return {int(fi): ("train" if j < n_tr else ("val" if j < n_tr + n_va else "test")) for j, fi in enumerate(perm)}


MAIN_KEYS = ["cell_feats", "cell_mask", "clus_feats", "clus_mask", "glob_feats", "target", "target_trk", "meta"]
PF_KEYS = ["w_e", "w_up", "scal", "trkfit"]


def extract(root_dir, out, workers=12, seed=42, only_split=None, verbose=True):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(root_dir, "*.root")))
    if not files:
        raise SystemExit(f"no *.root files in {root_dir}")
    split_of = split_files(len(files), seed)
    splits = [only_split] if only_split else ["train", "val", "test"]
    jobs = [(f, i) for i, f in enumerate(files) if split_of[i] in splits]
    t0 = time.time()
    if workers > 1:
        with Pool(workers) as pool:
            results = pool.map(process_file, jobs, chunksize=1)
    else:
        results = [process_file(j) for j in jobs]
    if verbose:
        print(f"extracted {len(jobs)} of {len(files)} files in {time.time() - t0:.0f}s")
    for split in splits:
        rs = [r for (f, i), r in zip(jobs, results) if r is not None and split_of[i] == split]
        o = {k: np.concatenate([r[k] for r in rs]) for k in MAIN_KEYS + PF_KEYS}
        np.savez(os.path.join(out, f"{split}.npz"), **{k: o[k] for k in MAIN_KEYS}, cell_names=np.array(CELL_NAMES),
                 clus_names=np.array(CLUS_NAMES), glob_names=np.array(GLOB_NAMES), meta_names=np.array(META_NAMES))
        np.savez(os.path.join(out, f"pf_{split}.npz"), **{k: o[k] for k in PF_KEYS},
                 scal_names=np.array(SCAL_NAMES), trk_names=np.array(F.TRK_NAMES))
        if verbose:
            print(f"  {split}: {len(o['target']):7d} electrons | cells/e {o['cell_mask'].sum(1).mean():.1f} "
                  f"(max {o['cell_mask'].sum(1).max()}) | neighbour clusters/e {o['clus_mask'].sum(1).mean():.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root-dir", required=True, help="directory with the simulated Z->ee ntuples (*.root)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only-split", choices=["train", "val", "test"], default=None,
                    help="process only the files of this split (the split is still defined over all files)")
    a = ap.parse_args(argv)
    extract(a.root_dir, a.out, a.workers, a.seed, a.only_split)


if __name__ == "__main__":
    main()
