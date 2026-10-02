# BERYL — Bremsstrahlung-aware Electron Regression Yielding Likelihoods

A learned correction of the reconstructed electron momentum for LHCb, trained on Z → ee simulation.
Given the ECAL cells of the electron's clusters, the neighbouring reconstructed clusters and a set of track and
calorimeter summary quantities, a small Transformer with a Gaussian-mixture output predicts the distribution of
log(p_true / p_reco). BERYL adds, for every electron in an ntuple, the corrected four-momentum, a per-electron
uncertainty and an estimated bremsstrahlung fraction as new branches.

Author: Hengne Li <Hengne.Li@cern.ch> · License: Apache-2.0 · Model bundle shipped: `models/BERYL-v1.0.0`

| Test split (46 901 Z electrons) | Default reconstruction | BERYL v1.0.0 | Z→μμ muons (reference) |
|---|---|---|---|
| σ68 of p_T / truth | 0.1375 | **0.0445** | 0.0144 |
| Fraction within ±2 % | 25.2 % | **41.6 %** | — |
| m_ll double-sided Crystal Ball σ [GeV] | 3.71 (peak not CB-shaped) | **3.33** | 2.37 |
| m_ll σ68 [GeV] | 10.53 | **4.58** | 3.55 |

Full validation report: [docs/validation/REPORT.html](docs/validation/REPORT.html). Design and algorithm: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Integration into the LHCb software stack: [docs/INTEGRATION_LHCB.md](docs/INTEGRATION_LHCB.md). Module contract: [docs/INTERFACES.md](docs/INTERFACES.md).

## Why "BERYL"?

BERYL is named after beryllium, the element LHCb uses for its beam pipe and for the RF foil of the vertex detector,
chosen precisely because its low atomic number minimises bremsstrahlung. BERYL does for the reconstructed electron what
beryllium does for the detector: it takes bremsstrahlung out of the measurement. It cannot prevent the radiation, but it
learns, from the calorimeter cells around the electron and from the track, how much momentum was radiated before the
magnet and puts it back into the four-momentum. Beryl is also the mineral (emerald and aquamarine are varieties of it)
whose clarity gave the element its name, a reminder that a correction should be transparent and understood, not a black box.

If an acronym is preferred: **B**remsstrahlung-aware **E**lectron **R**egression **Y**ielding **L**ikelihoods. The network
does not return a single number but a full probability density for the correction, from which the central value, the
per-electron uncertainty and the estimated radiated fraction are all read off.

## Installation

```bash
git clone ssh://git@gitlab.cern.ch:7999/SCNU/BERYL.git    # CERN GitLab (primary)
# git clone https://github.com/hengne/BERYL.git            # GitHub mirror
cd BERYL
pip install -e ".[onnx]"          # inference with ONNX Runtime (no torch needed)
# pip install -e ".[torch]"       # torch backend
# pip install -e ".[train]"       # training and bundle creation (torch, onnx, onnxscript)
```

Requirements: Python ≥ 3.10, numpy, uproot ≥ 5, awkward ≥ 2, and either onnxruntime or torch. `--mode merge` additionally needs PyROOT (ROOT ≥ 6.26).

## Usage

### Command line

```bash
# default: write a friend tree with only the new branches (safe, fast, does not touch the input)
beryl-correct input.root output_beryl.root --tree zee/DecayTree --particles ep em

# write a merged copy with all original branches plus the new ones (needs PyROOT)
beryl-correct input.root output_merged.root --mode merge

# reproduce the bundle's test-set metric on a research npz, re-export ONNX from the seed weights
beryl-validate --model models/BERYL-v1.0.0 --data /path/to/data_v4/test.npz
beryl-export   --model models/BERYL-v1.0.0
```

`beryl-correct` prints a JSON summary (entries, status-bit counts per particle, elapsed time). On a laptop CPU with the
ONNX backend a 1 400-entry Z → ee file (two electron candidates per entry) takes about 3 s.

Using the friend tree in ROOT:
```cpp
TFile f("input.root"); auto t = (TTree*) f.Get("zee/DecayTree");
t->AddFriend("zee/DecayTree", "output_beryl.root");
t->Draw("ep_BERYL_PT - ep_PT");
```
and with uproot: read `ep_BERYL_*` from the friend file; it has the same number of entries and the same order as the input.

### Python API

```python
import uproot
from beryl.corrector import Corrector
from beryl.features import compute_features, REQUIRED_PARTICLE_BRANCHES, REQUIRED_EVENT_BRANCHES

corr = Corrector.from_bundle()                        # $BERYL_MODEL_PATH or the shipped bundle; backend auto
tree = uproot.open("input.root")["zee/DecayTree"]
branches = list(REQUIRED_EVENT_BRANCHES) + [f"ep_{b}" for b in REQUIRED_PARTICLE_BRANCHES]
for ev in tree.iterate(branches, step_size=5000, library="np"):
    fb = compute_features(ev, "ep")                   # FeatureBatch: cells, mask, clus, kmask, glob, status, p_reco, ...
    out = corr.correct(fb)                            # dict: PX PY PZ PE PT P [MeV], scale, log_scale, sigma, q16, q84, brem_frac, status
```
`beryl.io_root.correct_file(input, output, mode="friend" | "merge")` does the full loop.

## Output branches

For every particle prefix `<P>` (e.g. `ep`, `em`):

| Branch | Type | Meaning |
|---|---|---|
| `<P>_BERYL_PX`, `_PY`, `_PZ`, `_PE` | double | Corrected four-momentum = default four-momentum × Scale [MeV]; the direction is unchanged |
| `<P>_BERYL_PT`, `_P` | double | Convenience quantities |
| `<P>_BERYL_Scale` | double | Multiplicative correction F = exp(calibrated ensemble median of log(p_true/p_reco)) |
| `<P>_BERYL_Sigma` | double | Half of the 16–84 % interval of the predicted mixture in log space: per-electron uncertainty |
| `<P>_BERYL_Q16`, `_Q84` | double | 16 % and 84 % quantiles of the scale factor (asymmetric errors) |
| `<P>_BERYL_BremFrac` | double | Estimated fraction of the momentum radiated before the magnet, 1 − p_track / p_corrected |
| `<P>_BERYL_Status` | int32 | Bit flags: 0 ok; 1 missing input (no prediction, Scale = 1, Sigma/Q16/Q84/BremFrac = NaN); 2 outside the training domain (p_T > 20 GeV, 2 < η < 4.5, E/p > 0.1) but corrected; 4 truncated input arrays |
| `BERYL_Version` | string | e.g. `BERYL-1.0.0 spec 1.0 d332edbe7dd0` (bundle version, feature-spec version and hash) |

## Required input branches

The ntuple must contain, per particle, the kinematics (`P PT PX PY PZ PE ETA PHI`), the calorimeter summary
(`hasCalo CaloEoverP CaloEcalE CaloPrsE CaloSpdE CaloBremMatch CaloBremChi2 InAccBrem`), the track quantities
(`Track_P/PT/PX/PY/PZ`, fit χ², ghost probability, first state, stored states, measurement residuals), the ECAL match
(`EcalMatch_*`), the electron's own clusters (`nCaloCluster`, `CaloCluster_{Seed,E,ET,DigitOffset,DigitCount}`) and
digits (`CaloDigit_{CellID,E,ADC,Fraction}`), and per event all reconstructed ECAL clusters
(`RecoEcalCluster_{Seed,Size,E,ET,X,Y,ChargedAssocCount}`). The exact lists are `beryl.features.REQUIRED_PARTICLE_BRANCHES`
and `REQUIRED_EVENT_BRANCHES`. Cell-level digit information is a hard requirement: without it the algorithm cannot run
(see docs/INTEGRATION_LHCB.md for where that information exists in the LHCb data tiers).

## Model bundle

```
models/BERYL-v1.0.0/
  manifest.json      name, version, feature-spec version and hash, hyper-parameters, test metrics, author
  stats.npz          feature normalisation statistics (training set)
  seed42.pt seed7.pt seed123.pt    weights of the three seeds (96 174 parameters each)
  ensemble.onnx      the three seeds in one graph, dynamic batch axis (inputs cells/mask/clus/kmask/glob, outputs logpi/mu/sig)
  calibration.json   width-binned post-calibration table (10 quantile bins, validation set)
  provenance.json    checksums of the training runs, training history summaries
  SHA256SUMS
```
Prediction recipe: per seed the median and the 16–84 % half width of the mixture; mean of the three medians; subtract
the calibration offset of the width bin; scale = exp(·). The bundle is self-describing: the feature-spec hash in the
manifest must match `beryl.featurespec.spec_hash()` of the installed code, otherwise loading is refused.

Versioning: a change of the feature specification bumps the major version; a retrain, new seeds or a new calibration
table bump the minor version; documentation-only changes bump the patch version. Point `BERYL_MODEL_PATH` at a bundle
directory to override the shipped one (for production the bundle is meant to live in an LHCb data package on CVMFS).

## Training (optional)

```bash
python3 -m beryl.train.extract_training --root-dir /path/to/zee_ntuples --out data/      # features + truth, 80/10/10 split
python3 -m beryl.train.train --data data/ --out runs/seed42  --seed 42                   # repeat for seeds 7 and 123
python3 -m beryl.train.make_bundle --runs runs/seed42 runs/seed7 runs/seed123 --out models/BERYL-v1.1.0
beryl-export --model models/BERYL-v1.1.0
```
Training and inference share `beryl.features`, so the features cannot diverge. See docs/ARCHITECTURE.md.

## Tests

```bash
python3 -m pytest tests -q
```
`test_feature_parity.py` reproduces the research features bit-exactly on 46 901 test electrons; `test_recipe.py` reproduces
the research resolution (σ68 0.0445) with the torch and ONNX backends; `test_io_root.py` exercises friend and merge mode on
a 40-entry ntuple shipped in `tests/data/`. `scripts/validate_e2e.py` regenerates the validation report from the full test split.

## Limitations

* Trained on Run 2 Z → ee simulation; the domain is p_T > 20 GeV, 2 < η < 4.5. Other electrons are corrected but flagged (status bit 2).
* Two of the 80 global inputs are Preshower and SPD energies, which do not exist in Run 3; a Run 3 model needs a new feature specification and retraining.
* The correction is MC-trained. Validation on Z → ee data (peak position and width, data/MC scale and resolution corrections) is outside the scope of this package.

## Citation

Hengne Li, *BERYL: Bremsstrahlung-aware Electron Regression Yielding Likelihoods*, 2026, https://gitlab.cern.ch/SCNU/BERYL (mirror: https://github.com/hengne/BERYL)
