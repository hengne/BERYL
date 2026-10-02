# Author: Hengne Li <Hengne.Li@cern.ch>
"""Feature specification of EMBER: geometry constants, feature names, status bits and the spec hash.

The name lists are copied verbatim from the research extraction code (extract_v4 / extract_trk / extract.py).
"""
from __future__ import annotations

import hashlib
import json

SPEC_VERSION = "1.0"
MAX_CELLS, MAX_CLUS = 96, 8
CLUS_R = 600.0                     # mm, neighbouring clusters within this distance of the photon road
CELL_SIZE = (122.1, 61.24, 40.9)   # mm, area 0/1/2 = Outer/Middle/Inner
CELL_Z = (12650.0, 12650.0, 12658.0)
GRID_CENTER = 31.5
Z_ECAL = 12650.0
ADC_SAT = 3839.0
DOMAIN = {"pt_min": 20000.0, "eta_min": 2.0, "eta_max": 4.5, "eop_min": 0.1}   # training selection (MeV)

CELL_NAMES = [
    'e', 'et', 'x', 'y', 'z', 'col',
    'row', 'eta', 'phi', 'dx', 'dy', 'adc',
    'saturated', 'is_brem', 'fraction', 'dxe_cell', 'dye_cell', 'dxb_cell',
    'dyb_cell', 'e_over_ptrk', 'et_over_pttrk', 'cell_size', 'd_road_cell',
]

CLUS_NAMES = [
    'log1pE', 'ET', 'E_over_ptrk', 'dxB', 'dyB', 'dxE',
    'dyE', 'd_road', 'size', 'charged_assoc', 'is_neutral', 'seed_cell_size',
]

GLOB_NAMES = [
    'P', 'PT', 'PX', 'PY', 'PZ', 'PE',
    'ETA', 'PHI', 'E1', 'E4', 'E9', 'HypoX',
    'HypoY', 'ClusterE', 'HypoE', 'HypoEt', 'CaloChargedEcal', 'CaloEoverP',
    'PrsE', 'SpdE', 'BremMatch', 'nCluster', 'nCells', 'nSat',
    'TrackPT', 'TrkP', 'TrkPX', 'TrkPY', 'TrkPZ', 'charge',
    'TrkChi2Dof', 'TrkNDoF', 'TrkGhostProb', 'TrkVeloChi2Dof', 'TrkTChi2Dof', 'TrkMatchChi2',
    'TrkNLHCbID', 'tx0', 'ty0', 'x_e', 'y_e', 'x_b',
    'y_b', 'dx_bend', 'abs_dx_bend_cells', 'EcalMatchDeltaR', 'CaloBremChi2', 'InAccBrem',
    'Preco_over_Ptrk', 'MainCluE_over_Ptrk', 'SumCluE_over_Ptrk', 'SumCellE_over_Ptrk', 'E1_over_Ptrk', 'E9_over_Ptrk',
    'UnsatE_over_Ptrk', 'seed_cell_size', 'pull_mean_velo', 'pull_rms_velo', 'pull_mean_tt_q', 'pull_rms_tt',
    'pull_mean_t1_q', 'pull_mean_t2_q', 'pull_mean_t3_q', 'pull_rms_t', 'n_velo', 'n_tt',
    'n_t', 'pull_t3_minus_t1_q', 'pull_max_abs', 'chi2_tt_over_t', 'dtx_velo_tt_pq', 'dty_velo_tt_p',
    'dtx_t_pq', 'dty_t_p', 'tx_velo', 'ty_velo', 'n_nei', 'n_nei_neutral',
    'E_nei_neutral_near_B_over_ptrk', 'E_nei_all_over_ptrk',
]

N_CELL_F, N_CLUS_F, N_GLOB_F = len(CELL_NAMES), len(CLUS_NAMES), len(GLOB_NAMES)

# Status bits (int32, OR-ed)
STATUS_OK = 0
STATUS_MISSING_INPUT = 1     # no calo / no main cluster / invalid cluster index / no digits -> no prediction, scale = 1
STATUS_OUT_OF_DOMAIN = 2     # predicted, but pT / eta / E/p outside the training selection
STATUS_TRUNCATED = 4         # CaloDigitTruncated or CaloClusterTruncated or Track_MeasTruncated was true


def spec_hash() -> str:
    """sha256 hex digest of the JSON dump (sorted keys) of every constant of this specification."""
    payload = {
        "SPEC_VERSION": SPEC_VERSION, "MAX_CELLS": MAX_CELLS, "MAX_CLUS": MAX_CLUS, "CLUS_R": CLUS_R,
        "CELL_SIZE": list(CELL_SIZE), "CELL_Z": list(CELL_Z), "GRID_CENTER": GRID_CENTER, "Z_ECAL": Z_ECAL,
        "ADC_SAT": ADC_SAT, "DOMAIN": DOMAIN, "CELL_NAMES": CELL_NAMES, "CLUS_NAMES": CLUS_NAMES,
        "GLOB_NAMES": GLOB_NAMES,
        "STATUS": [STATUS_OK, STATUS_MISSING_INPUT, STATUS_OUT_OF_DOMAIN, STATUS_TRUNCATED],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
