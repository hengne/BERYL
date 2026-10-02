# BERYL interface contract (v1.0)

This file is the binding contract between the modules of the `beryl` package. Implementations must follow it exactly;
change it only together with the code and the tests. Author: Hengne Li <Hengne.Li@cern.ch>.

Reference implementation of the feature definitions (research code, read-only, used only to verify parity):
`/Users/lihengne/local/ai/projects/20260929ElectronReco/pipeline/extract_v4.py` (+ `extract.py`, `extract_trk.py`, `extract_pf.py`)
and of the network / read-out: `/Users/lihengne/local/ai/projects/20260929ElectronReco/pipeline/train_pf_mdn.py` (class `PFMDN`, `points`).
Trained checkpoints: `/Users/lihengne/local/ai/projects/20260929ElectronReco/runs_v2/pf_mdn_reco{,_s7,_s123}/{best.pt,val_pred.npz,test_pred.npz,history.json}`.
Parity data: `/Users/lihengne/local/ai/projects/20260929ElectronReco/data_v4/{train,val,test}.npz` (keys cell_feats, cell_mask,
clus_feats, clus_mask, glob_feats, target, target_trk, meta, *_names). `meta[:, 0]` = index into the sorted list of
`/Users/lihengne/local/ai/projects/20260929ElectronReco/zeeroot/*.root`, `meta[:, 1]` = entry index in `zee/DecayTree`, `meta[:, 2]` = charge (+1 -> `ep_`, -1 -> `em_`).

## 1. `beryl.featurespec`

Pure constants, no numpy arrays of data.

```python
SPEC_VERSION = "1.0"
MAX_CELLS, MAX_CLUS = 96, 8
CLUS_R = 600.0                     # mm, neighbouring clusters within this distance of the photon road
CELL_SIZE = (122.1, 61.24, 40.9)   # mm, area 0/1/2 = Outer/Middle/Inner
CELL_Z = (12650.0, 12650.0, 12658.0)
GRID_CENTER = 31.5
Z_ECAL = 12650.0
ADC_SAT = 3839.0
DOMAIN = {"pt_min": 20000.0, "eta_min": 2.0, "eta_max": 4.5, "eop_min": 0.1}   # training selection (MeV)
CELL_NAMES: list[str]   # 23, identical to extract_v4.CELL_NAMES
CLUS_NAMES: list[str]   # 12, identical to extract_v4.CLUS_NAMES
GLOB_NAMES: list[str]   # 80, identical to extract_v4.GLOB_NAMES
def spec_hash() -> str   # sha256 hex of json.dumps of all of the above (sorted keys); stored in the bundle manifest
```

Status bits (int32, OR-ed):
```python
STATUS_OK = 0
STATUS_MISSING_INPUT = 1     # no calo / no main cluster / invalid cluster index / no digits -> no prediction, scale = 1
STATUS_OUT_OF_DOMAIN = 2     # predicted, but pT / eta / E/p outside the training selection
STATUS_TRUNCATED = 4         # CaloDigitTruncated or CaloClusterTruncated or Track_MeasTruncated was true
```

## 2. `beryl.features`

```python
REQUIRED_PARTICLE_BRANCHES: list[str]   # suffixes without the "ep_" prefix, e.g. "P", "CaloDigit_CellID", ...
REQUIRED_EVENT_BRANCHES: list[str]      # "RecoEcalCluster_Seed", ... (7 branches)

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

def compute_features(ev: dict, prefix: str) -> FeatureBatch
```
`ev` is the dict returned by `uproot` `TTree.arrays(branches, library="np")` for a chunk of entries, containing every
event branch and every particle branch `f"{prefix}_{b}"`. One row per entry (N = chunk length); a particle with
`STATUS_MISSING_INPUT` gets all-zero features and `mask.any() == False`. Units and scalings are exactly those of
`extract_v4.process_file`; no truth is read and no row is dropped.

Parity requirement (test `tests/test_feature_parity.py`): for every electron of `data_v4/test.npz` (and a 20k sample of
train), `compute_features` on the same file/entry/charge reproduces `cell_feats`, `cell_mask`, `clus_feats`, `clus_mask`,
`glob_feats` with `np.allclose(atol=1e-6, rtol=1e-5)` (float32 round-off only) and `status == 0` for all of them.

## 3. `beryl.model`, `beryl.mixture`, `beryl.calibration`

```python
class PFMDN(torch.nn.Module)   # same architecture as train_pf_mdn.PFMDN with nh = nw = 0, pin = False (reco anchor),
                               # forward(cells, mask, clus, kmask, glob) -> (logpi, mu, sig) each (N, K)
def load_seed(path, stats, hparams) -> PFMDN   # state_dict from the bundle's seedNN.pt

# mixture.py (numpy only)
def quantiles(logpi, mu, sig, ps=(0.5, 0.16, 0.84), grid=np.linspace(-1.0, 3.4, 1761)) -> np.ndarray (N, len(ps))
    # identical algorithm to train_pf_mdn.points (linear interpolation on the CDF grid)

# calibration.py
def apply(log_scale, key, edges, corr) -> np.ndarray    # log_scale - corr[np.digitize(key, edges)]
```

## 4. Model bundle `models/BERYL-v1.0.0/`

```
manifest.json      {"name": "BERYL", "version": "1.0.0", "spec_version": "1.0", "spec_hash": "...", "anchor": "reco",
                    "K": 4, "hparams": {"d_model": 64, "n_heads": 4, "n_layers": 3, "d_ffn": 64, "d_global": 32, "d_head": 48},
                    "seeds": ["seed42.pt", "seed7.pt", "seed123.pt"], "onnx": "ensemble.onnx",
                    "calibration": "calibration.json", "readout": "median", "ensemble": "mean_of_log_scale",
                    "training": {...free text/dicts...}, "metrics_test": {...}, "created": "...", "author": "Hengne Li <Hengne.Li@cern.ch>"}
stats.npz          cell_mean, cell_std (23), clus_mean, clus_std (12), glob_mean, glob_std (80)  float32
seed42.pt seed7.pt seed123.pt    torch state_dicts (CPU tensors) of PFMDN
ensemble.onnx      inputs cells(N,96,23) f32, mask(N,96) bool, clus(N,8,12) f32, kmask(N,8) bool, glob(N,80) f32
                   outputs logpi(S,N,K), mu(S,N,K), sig(S,N,K) f32 with S = number of seeds  (read-out stays in numpy)
calibration.json   {"key": "mean_width", "edges": [9 floats], "corr": [10 floats], "source": "val_pred of the 3 seeds"}
provenance.json    sha256 of every source file used, run directory names, history.json summaries
SHA256SUMS
```

Prediction recipe (must reproduce `eval_v2/p6_study` "p5ec": test-set sigma68 = 0.0445):
1. per seed s: `(logpi, mu, sig)` -> `q = quantiles(...)`; `median_s = q[:,0]`; `width_s = 0.5 * (q[:,2] - q[:,1])`
2. `log_scale_raw = mean_s(median_s)`; `width = mean_s(width_s)`
3. `log_scale = calibration.apply(log_scale_raw, width, edges, corr)`
4. `scale = exp(log_scale)`; `q16/q84` scale factors = `exp(mean_s(q[:,1]) - (log_scale_raw - log_scale))`, `exp(mean_s(q[:,2]) - ...)`
5. `brem_frac = 1 - p_trk / (|p_reco| * scale)`
Calibration table: `edges = np.quantile(width_val, linspace(0,1,11)[1:-1])`, `corr[b] = median(log_scale_raw_val - y_val)` per bin
(bins with <= 30 entries get 0), computed on the validation set of the three seeds exactly as `pipeline/p6_page.py::calib_table`.

## 5. `beryl.corrector`

```python
class Corrector:
    @classmethod
    def from_bundle(cls, path: str | None = None, backend: str = "auto") -> "Corrector"
        # path None -> $BERYL_MODEL_PATH or the models/BERYL-<latest> directory shipped with the package
        # backend "onnx" | "torch" | "auto" (onnx if onnxruntime importable, else torch)
    def predict(self, fb: FeatureBatch) -> dict[str, np.ndarray]
        # keys: log_scale, scale, sigma (= width), q16, q84, brem_frac, status  (all (N,), float64 except status int32)
        # rows with STATUS_MISSING_INPUT: scale = 1, log_scale = 0, sigma = q16 = q84 = nan, brem_frac = nan
    def correct(self, fb: FeatureBatch) -> dict[str, np.ndarray]
        # predict() plus PX, PY, PZ, PE, PT, P = p_reco * scale  [MeV]
    version: str; spec_hash: str
```

## 6. `beryl.io_root`

```python
def correct_file(input_path, output_path, tree="zee/DecayTree", particles=("ep", "em"), mode="friend",
                 corrector=None, chunk=5000, branch_prefix="BERYL") -> dict   # summary: n_entries, per-particle status counts
```
* `mode="friend"`: writes `output_path` with a tree of the same name (directory + tree) and the same number of entries,
  containing only the new branches, so that `TTree::AddFriend` works, plus a `BERYL_Version` string branch
  (`"BERYL-1.0.0 spec 1.0 <spec_hash[:12]>"`). Written with uproot in chunks.
* `mode="merge"`: writes the friend tree to a temporary file, then with PyROOT `TFile/TTree::AddFriend` + `RDataFrame.Snapshot`
  writes all original branches plus the new ones to `output_path`. Raises a clear error if `import ROOT` fails.
New branches per particle `<P>`: `<P>_BERYL_PX, _PY, _PZ, _PE, _PT, _P, _Scale, _Sigma, _Q16, _Q84, _BremFrac` (float64) and
`<P>_BERYL_Status` (int32).

## 7. CLI (`beryl.cli`)

```
beryl-correct  INPUT.root OUTPUT.root [--tree zee/DecayTree] [--particles ep em] [--mode friend|merge]
               [--model PATH] [--backend auto|onnx|torch] [--chunk 5000]
beryl-validate --model PATH [--data data_v4/test.npz --preds runs_v2/...]   # reproduce the test-set metrics of the bundle
beryl-export   --model PATH          # (re)create ensemble.onnx from the seed .pt files and check torch/onnx agreement
```

## 8. `beryl.train` (optional extra)

`extract_training.py` (uses `beryl.features.compute_features` + truth branches + the per-cell truth of `extract_pf.process`),
`train.py` (port of `train_pf_mdn.py` using `beryl.model.PFMDN`), `make_bundle.py` (3 run directories -> bundle, computing the
calibration table and provenance). The research `pipeline/` directory is never imported by the package at run time.
