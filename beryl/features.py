# Author: Hengne Li <Hengne.Li@cern.ch>
"""Feature computation of BERYL: a pure-numpy port of the per-electron logic of the research extraction code
(``extract_v4.process_file`` and its helpers), without any truth information and without dropping rows.

``compute_features(ev, prefix)`` takes the dict of arrays returned by ``uproot`` ``TTree.arrays(..., library="np")``
for a chunk of entries and returns one row per entry.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .featurespec import (
    ADC_SAT, CELL_SIZE, CELL_Z, CLUS_R, DOMAIN, GRID_CENTER, MAX_CELLS, MAX_CLUS, N_CELL_F, N_CLUS_F, N_GLOB_F,
    STATUS_MISSING_INPUT, STATUS_OUT_OF_DOMAIN, STATUS_TRUNCATED, Z_ECAL,
)

REQUIRED_PARTICLE_BRANCHES = [
    "PT", "P", "PX", "PY", "PZ", "PE", "ETA", "PHI", "hasCalo", "CaloEoverP", "CaloEcalE",
    "CaloPrsE", "CaloSpdE", "CaloBremMatch", "CaloBremChi2", "InAccBrem",
    "Track_P", "Track_PT", "Track_PX", "Track_PY", "Track_PZ", "Track_Chi2PerDoF", "Track_NDoF",
    "Track_GhostProbability", "Track_FitVeloChi2", "Track_FitVeloNDoF", "Track_FitTChi2", "Track_FitTNDoF",
    "Track_FitMatchChi2", "Track_nLHCbID", "Track_FirstState_X", "Track_FirstState_Y", "Track_FirstState_Z",
    "Track_FirstState_TX", "Track_FirstState_TY",
    "Track_StoredState_Location", "Track_StoredState_TX", "Track_StoredState_TY",
    "Track_Meas_Detector", "Track_Meas_Z", "Track_Meas_Residual", "Track_Meas_ResidualErr",
    "EcalMatch_HasMainCluster", "EcalMatch_MainClusterIndex", "EcalMatch_MainClusterE",
    "EcalMatch_MainClusterX", "EcalMatch_MainClusterY", "EcalMatch_TrackX", "EcalMatch_TrackY", "EcalMatch_DeltaR",
    "nCaloCluster", "CaloCluster_Seed", "CaloCluster_E", "CaloCluster_ET",
    "CaloCluster_DigitOffset", "CaloCluster_DigitCount",
    "CaloDigit_CellID", "CaloDigit_E", "CaloDigit_ADC", "CaloDigit_Fraction",
]
# Optional particle branches: used for STATUS_TRUNCATED when present in ``ev``.
OPTIONAL_PARTICLE_BRANCHES = ["CaloDigitTruncated", "CaloClusterTruncated", "Track_MeasTruncated"]
REQUIRED_EVENT_BRANCHES = [
    "RecoEcalCluster_Seed", "RecoEcalCluster_Size", "RecoEcalCluster_E", "RecoEcalCluster_ET",
    "RecoEcalCluster_X", "RecoEcalCluster_Y", "RecoEcalCluster_ChargedAssocCount",
]

_CELL_SIZE = np.asarray(CELL_SIZE, dtype=np.float64)
_CELL_Z = np.asarray(CELL_Z, dtype=np.float64)
TRK_NAMES = ["pull_mean_velo", "pull_rms_velo", "pull_mean_tt_q", "pull_rms_tt", "pull_mean_t1_q", "pull_mean_t2_q",
             "pull_mean_t3_q", "pull_rms_t", "n_velo", "n_tt", "n_t", "pull_t3_minus_t1_q", "pull_max_abs", "chi2_tt_over_t"]


@dataclass
class FeatureBatch:
    cells: np.ndarray    # (N, 96, 23) float32
    mask: np.ndarray     # (N, 96) bool
    clus: np.ndarray     # (N, 8, 12) float32
    kmask: np.ndarray    # (N, 8) bool
    glob: np.ndarray     # (N, 80) float32
    status: np.ndarray   # (N,) int32
    p_reco: np.ndarray   # (N, 4) float64: PX, PY, PZ, PE of the default reconstruction [MeV]
    p_trk: np.ndarray    # (N,) float64 track momentum [MeV]
    pt_trk: np.ndarray   # (N,) float64


def decode(cid):
    """LHCb ECAL cell id -> (area, row, col): col = bits 0-5, row = bits 6-11, area = bits 12-13."""
    cid = np.asarray(cid).astype(np.int64)
    return (cid >> 12) & 3, (cid >> 6) & 63, cid & 63


def cell_xyz(area, row, col):
    size = _CELL_SIZE[area]
    return (col - GRID_CENTER) * size, (row - GRID_CENTER) * size, _CELL_Z[area]


def shower_sums(area, row, col, e, seed_area, seed_row, seed_col):
    """E1 / E4 / E9 around the seed cell (same area only)."""
    same = area == seed_area
    dc = col - seed_col
    dr = row - seed_row
    e1 = float(e[same & (dc == 0) & (dr == 0)].sum())
    e9 = float(e[same & (np.abs(dc) <= 1) & (np.abs(dr) <= 1)].sum())
    e4 = 0.0
    for c0 in (-1, 0):
        for r0 in (-1, 0):
            s = float(e[same & (dc >= c0) & (dc <= c0 + 1) & (dr >= r0) & (dr <= r0 + 1)].sum())
            e4 = max(e4, s)
    return e1, e4, e9


def seg_dist(px, py, ax, ay, bx, by):
    """Distance of points (px, py) to the segment A-B."""
    vx, vy = bx - ax, by - ay
    L2 = max(vx * vx + vy * vy, 1e-6)
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / L2, 0.0, 1.0)
    return np.hypot(px - (ax + t * vx), py - (ay + t * vy))


def trk_stats(det, z, res, err, q):
    """14 track-fit residual (pull) statistics."""
    out = np.zeros(len(TRK_NAMES), dtype=np.float32)
    if len(det) == 0:
        return out
    pull = res / np.maximum(err, 1e-4)
    v, tt, t = det == 1, det == 2, det >= 3
    m = lambda s: float(pull[s].mean()) if s.any() else 0.0
    r = lambda s: float(np.sqrt((pull[s] ** 2).mean())) if s.any() else 0.0
    t1, t2, t3 = t & (z < 8200), t & (z >= 8200) & (z < 8900), t & (z >= 8900)
    out[:] = [m(v), r(v), m(tt) * q, r(tt), m(t1) * q, m(t2) * q, m(t3) * q, r(t), v.sum(), tt.sum(), t.sum(),
              (m(t3) - m(t1)) * q, float(np.abs(pull).max()), (r(tt) ** 2) / max(r(t) ** 2, 1e-3)]
    return np.clip(out, -50, 50)


def _row(ev, prefix, i, charge, rS, rE, rET, rX, rY, rSz, rA):
    """Features of one electron candidate. Returns (cf, mk, kf, km, gf) or None if an input is missing."""
    g = lambda b: ev[f"{prefix}_{b}"][i]
    pt = float(g("PT")); eta = float(g("ETA")); eop = float(g("CaloEoverP"))
    if not bool(g("hasCalo")) or not bool(g("EcalMatch_HasMainCluster")):
        return None
    mci = int(g("EcalMatch_MainClusterIndex")); nclu = int(g("nCaloCluster"))
    if mci < 0 or mci >= nclu:
        return None
    cid = np.asarray(g("CaloDigit_CellID")).astype(np.int64)
    if cid.size == 0:
        return None
    ce = np.asarray(g("CaloDigit_E"), dtype=np.float64); adc = np.asarray(g("CaloDigit_ADC"), dtype=np.float64)
    frac = np.asarray(g("CaloDigit_Fraction"), dtype=np.float64)
    offs = np.asarray(g("CaloCluster_DigitOffset"), dtype=np.int64); cnts = np.asarray(g("CaloCluster_DigitCount"), dtype=np.int64)
    clu_of_digit = np.zeros(cid.size, dtype=np.int64)
    for k in range(nclu):
        clu_of_digit[offs[k]:offs[k] + cnts[k]] = k
    is_brem = (clu_of_digit != mci).astype(np.float64)
    order = np.lexsort((is_brem, cid)); cid_s = cid[order]
    keep = np.ones(cid_s.size, dtype=bool); keep[1:] = cid_s[1:] != cid_s[:-1]
    sel = order[keep]
    cid, ce, adc, frac, is_brem = cid[sel], ce[sel], adc[sel], frac[sel], is_brem[sel]
    area, row, col = decode(cid)
    x, y, z = cell_xyz(area, row, col)
    rho = np.sqrt(x * x + y * y)
    c_eta = np.arcsinh(z / np.maximum(rho, 1e-3)); c_phi = np.arctan2(y, x)
    et = ce * rho / np.sqrt(rho * rho + z * z)
    phi = float(g("PHI"))
    dphi = (c_phi - phi + np.pi) % (2 * np.pi) - np.pi
    dr = np.sqrt((c_eta - eta) ** 2 + dphi ** 2)
    hx = float(g("EcalMatch_MainClusterX")); hy = float(g("EcalMatch_MainClusterY"))
    seed = int(g("CaloCluster_Seed")[mci]); sa, sr, sc = decode(np.array([seed]))
    e1, e4, e9 = shower_sums(area, row, col, ce, sa[0], sr[0], sc[0])
    # ---------------- track quantities ----------------
    p_trk = float(g("Track_P")); pt_trk = float(g("Track_PT"))
    x_e = float(g("EcalMatch_TrackX")); y_e = float(g("EcalMatch_TrackY"))
    z0 = float(g("Track_FirstState_Z")); tx0 = float(g("Track_FirstState_TX")); ty0 = float(g("Track_FirstState_TY"))
    x_b = float(g("Track_FirstState_X")) + tx0 * (Z_ECAL - z0); y_b = float(g("Track_FirstState_Y")) + ty0 * (Z_ECAL - z0)
    size = _CELL_SIZE[area]; sat = adc >= ADC_SAT
    d_road = seg_dist(x, y, x_b, y_b, x_e, y_e)
    # ---------------- cells: sort by energy, up to MAX_CELLS ----------------
    if (dr < 0.2).sum() == 0:            # the reference drops such electrons -> treated as missing input
        return None
    idx = np.argsort(-ce)[:MAX_CELLS]; k = idx.size
    cf = np.zeros((MAX_CELLS, N_CELL_F), dtype=np.float32)
    cf[:k, 0] = ce[idx] / 1000.0; cf[:k, 1] = et[idx] / 1000.0
    cf[:k, 2] = x[idx] / 1000.0; cf[:k, 3] = y[idx] / 1000.0; cf[:k, 4] = z[idx] / 1000.0
    cf[:k, 5] = col[idx]; cf[:k, 6] = row[idx]; cf[:k, 7] = c_eta[idx]; cf[:k, 8] = c_phi[idx]
    cf[:k, 9] = (x[idx] - hx) / 100.0; cf[:k, 10] = (y[idx] - hy) / 100.0
    cf[:k, 11] = adc[idx] / 1000.0; cf[:k, 12] = sat[idx].astype(np.float32)
    cf[:k, 13] = is_brem[idx]; cf[:k, 14] = frac[idx]
    cf[:k, 15] = np.clip((x[idx] - x_e) / size[idx], -10, 10); cf[:k, 16] = np.clip((y[idx] - y_e) / size[idx], -10, 10)
    cf[:k, 17] = np.clip((x[idx] - x_b) / size[idx], -10, 10); cf[:k, 18] = np.clip((y[idx] - y_b) / size[idx], -10, 10)
    cf[:k, 19] = ce[idx] / p_trk; cf[:k, 20] = et[idx] / pt_trk; cf[:k, 21] = size[idx] / 1000.0
    cf[:k, 22] = np.clip(d_road[idx] / size[idx], 0, 10)
    mk = np.zeros(MAX_CELLS, dtype=bool); mk[:k] = True
    # ---------------- neighbouring reco clusters (not the electron's own) ----------------
    own = np.asarray(g("CaloCluster_Seed")).astype(np.int64)
    kf = np.zeros((MAX_CLUS, N_CLUS_F), dtype=np.float32); km = np.zeros(MAX_CLUS, dtype=bool)
    n_nei = n_neu = 0; e_neu_B = e_all = 0.0
    if len(rS):
        dro = seg_dist(rX, rY, x_b, y_b, x_e, y_e)
        cand = np.where((dro < CLUS_R) & ~np.isin(rS, own))[0]
        cand = cand[np.argsort(dro[cand])]
        n_nei = len(cand); neu = rA[cand] == 0; n_neu = int(neu.sum()); e_all = rE[cand].sum()
        e_neu_B = rE[cand][neu & (np.hypot(rX[cand] - x_b, rY[cand] - y_b) < 300)].sum()
        cand = cand[:MAX_CLUS]
        for j, c in enumerate(cand):
            ca = (int(rS[c]) >> 12) & 3
            kf[j] = [np.log1p(rE[c] / 1000.0), rET[c] / 1000.0, min(rE[c] / p_trk, 10.0), (rX[c] - x_b) / 100.0, (rY[c] - y_b) / 100.0,
                     (rX[c] - x_e) / 100.0, (rY[c] - y_e) / 100.0, dro[c] / 100.0, rSz[c], rA[c], float(rA[c] == 0), CELL_SIZE[ca] / 1000.0]
            km[j] = True
    # ---------------- track states: slope changes (fringe fields) ----------------
    loc = np.asarray(g("Track_StoredState_Location")).astype(int); stx = np.asarray(g("Track_StoredState_TX"), dtype=np.float64)
    sty = np.asarray(g("Track_StoredState_TY"), dtype=np.float64)
    st = {int(l): (float(a), float(b)) for l, a, b in zip(loc, stx, sty)}

    def dslope(l1, l2):
        if l1 in st and l2 in st:
            return (st[l2][0] - st[l1][0]) * p_trk / 1000.0 * charge, (st[l2][1] - st[l1][1]) * p_trk / 1000.0
        return 0.0, 0.0
    a1, b1 = dslope(3, 7); a2, b2 = dslope(5, 8)
    tv = st.get(3, (tx0, ty0))
    # ---------------- globals ----------------
    clu_e = np.asarray(g("CaloCluster_E"), dtype=np.float64); clu_et = np.asarray(g("CaloCluster_ET"), dtype=np.float64)
    brem = float(g("CaloBremMatch")); brem = 0.0 if brem < -900 else brem
    bchi2 = float(g("CaloBremChi2")); bchi2 = 0.0 if bchi2 < 0 else bchi2
    inacc = float(g("InAccBrem")); inacc = 0.0 if inacc < 0 else inacc
    seed_size = CELL_SIZE[sa[0]]
    vndf = max(float(g("Track_FitVeloNDoF")), 1.0); tndf = max(float(g("Track_FitTNDoF")), 1.0)
    ratio = lambda a: float(np.clip(a / p_trk, 0.0, 10.0))
    k64 = idx[np.isfinite(ce[idx])]
    tf = trk_stats(np.asarray(g("Track_Meas_Detector")).astype(int), np.asarray(g("Track_Meas_Z"), dtype=np.float64),
                   np.asarray(g("Track_Meas_Residual"), dtype=np.float64), np.asarray(g("Track_Meas_ResidualErr"), dtype=np.float64), charge)
    gf = np.array([
        float(g("P")) / 1000, pt / 1000, float(g("PX")) / 1000, float(g("PY")) / 1000, float(g("PZ")) / 1000, float(g("PE")) / 1000, eta, phi,
        e1 / 1000, e4 / 1000, e9 / 1000, hx / 1000, hy / 1000,
        float(g("EcalMatch_MainClusterE")) / 1000, clu_e.sum() / 1000, clu_et[mci] / 1000,
        max(float(g("CaloEcalE")), 0.0) / 1000, eop, max(float(g("CaloPrsE")), 0.0) / 1000, max(float(g("CaloSpdE")), 0.0) / 1000,
        brem / 1000, nclu, k, float(cf[:k, 12].sum()), pt_trk / 1000,
        p_trk / 1000, float(g("Track_PX")) / 1000, float(g("Track_PY")) / 1000, float(g("Track_PZ")) / 1000, charge,
        min(float(g("Track_Chi2PerDoF")), 10.0), float(g("Track_NDoF")), float(g("Track_GhostProbability")),
        min(float(g("Track_FitVeloChi2")) / vndf, 10.0), min(float(g("Track_FitTChi2")) / tndf, 10.0),
        np.log1p(max(float(g("Track_FitMatchChi2")), 0.0)), float(g("Track_nLHCbID")),
        tx0, ty0, x_e / 1000, y_e / 1000, x_b / 1000, y_b / 1000, (x_e - x_b) / 100.0, min(abs(x_e - x_b) / seed_size, 10.0),
        min(float(g("EcalMatch_DeltaR")), 300.0) / 100.0, np.log1p(bchi2), inacc,
        float(np.clip(float(g("P")) / p_trk, 0.0, 10.0)), ratio(float(g("EcalMatch_MainClusterE"))), ratio(clu_e.sum()),
        ratio(ce[k64].sum()), ratio(e1), ratio(e9), ratio(ce[k64][~sat[k64]].sum()), seed_size / 1000.0,
        *tf, a1, b1, a2, b2, tv[0], tv[1],
        n_nei, n_neu, min(e_neu_B / p_trk, 10.0), min(e_all / p_trk, 10.0),
    ], dtype=np.float32)
    return cf, mk, kf, km, gf


def _trunc(ev, prefix, i):
    for b in OPTIONAL_PARTICLE_BRANCHES:
        key = f"{prefix}_{b}"
        if key in ev and bool(ev[key][i]):
            return True
    return False


def compute_features(ev: dict, prefix: str) -> FeatureBatch:
    """Compute the BERYL input features for every entry of the chunk ``ev`` for particle ``prefix`` ("ep" or "em")."""
    n = len(ev[f"{prefix}_PT"])
    charge = +1 if prefix == "ep" else -1
    cells = np.zeros((n, MAX_CELLS, N_CELL_F), dtype=np.float32)
    mask = np.zeros((n, MAX_CELLS), dtype=bool)
    clus = np.zeros((n, MAX_CLUS, N_CLUS_F), dtype=np.float32)
    kmask = np.zeros((n, MAX_CLUS), dtype=bool)
    glob = np.zeros((n, N_GLOB_F), dtype=np.float32)
    status = np.zeros(n, dtype=np.int32)
    p_reco = np.zeros((n, 4), dtype=np.float64)
    p_trk = np.zeros(n, dtype=np.float64)
    pt_trk = np.zeros(n, dtype=np.float64)
    for j, b in enumerate(("PX", "PY", "PZ", "PE")):
        p_reco[:, j] = np.asarray(ev[f"{prefix}_{b}"], dtype=np.float64)
    p_trk[:] = np.asarray(ev[f"{prefix}_Track_P"], dtype=np.float64)
    pt_trk[:] = np.asarray(ev[f"{prefix}_Track_PT"], dtype=np.float64)
    pt = np.asarray(ev[f"{prefix}_PT"], dtype=np.float64); eta = np.asarray(ev[f"{prefix}_ETA"], dtype=np.float64)
    eop = np.asarray(ev[f"{prefix}_CaloEoverP"], dtype=np.float64)

    for i in range(n):
        rS = np.asarray(ev["RecoEcalCluster_Seed"][i], dtype=np.int64); rE = np.asarray(ev["RecoEcalCluster_E"][i], dtype=np.float64)
        rET = np.asarray(ev["RecoEcalCluster_ET"][i], dtype=np.float64); rX = np.asarray(ev["RecoEcalCluster_X"][i], dtype=np.float64)
        rY = np.asarray(ev["RecoEcalCluster_Y"][i], dtype=np.float64); rSz = np.asarray(ev["RecoEcalCluster_Size"][i], dtype=np.float64)
        rA = np.asarray(ev["RecoEcalCluster_ChargedAssocCount"][i], dtype=np.float64)
        res = _row(ev, prefix, i, charge, rS, rE, rET, rX, rY, rSz, rA)
        if res is None:
            status[i] |= STATUS_MISSING_INPUT
        else:
            cells[i], mask[i], clus[i], kmask[i], glob[i] = res
            if not (pt[i] > DOMAIN["pt_min"] and DOMAIN["eta_min"] < eta[i] < DOMAIN["eta_max"] and eop[i] > DOMAIN["eop_min"]):
                status[i] |= STATUS_OUT_OF_DOMAIN
        if _trunc(ev, prefix, i):
            status[i] |= STATUS_TRUNCATED
    return FeatureBatch(cells, mask, clus, kmask, glob, status, p_reco, p_trk, pt_trk)
