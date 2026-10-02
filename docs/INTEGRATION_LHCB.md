# EMBER integration into the LHCb software stack

Author: Hengne Li <Hengne.Li@cern.ch>

Terminology, branch names and the bundle format follow `docs/ARCHITECTURE.md` and `docs/INTERFACES.md`. Only tier A is implemented; tiers B and C are interface descriptions.

## 1. Where the required information exists

| Information | Run 2 DST | Run 2 µDST (Stripping) | Run 3 Turbo | Run 3 FULL / Sprucing | This ntuple |
|---|---|---|---|---|---|
| CaloDigit of the electron cluster (energy, ADC, saturation) | yes | usually no | must be persisted explicitly | can be present | yes |
| All reconstructed clusters of the event | yes | no | must be persisted explicitly | yes | yes |
| Track measurement residuals (Kalman nodes) | yes (fit result) | no | no | fit result must be persisted | yes |
| Prs/Spd energy | yes | yes | detector removed | does not exist | yes |

Conclusions:

* **Can it run at "DST level"?** Yes, but only on the full DST, or on streams where digits and fit results are persisted. On µDST and default Turbo inputs are missing. This is why the TupleTool writes the digits into the ntuple itself.
* Run 3 needs retraining. Two of the 80 global quantities are Prs/Spd energies, and the training MC has Run 2 geometry and L0 trigger. The feature spec must drop these two (major version +1) and the model must be retrained on Run 3 MC. The network architecture itself is not tied to a data-taking period.

## 2. Integration tiers

| Tier | Form | What changes | When |
|---|---|---|---|
| A. Ntuple post-processing (delivered) | Python package + CLI reading the existing ntuple, writing a friend tree or merged copy | Nothing in the LHCb framework | Now |
| B. DaVinci algorithm | C++ `TupleToolEmber` (or ThOr functor) with onnxruntime | C++ port of the feature computation inside Gaudi; onnxruntime linkage; per-electron parity test against Python | Medium term |
| C. Reconstruction level (Rec) | Replace or complement the brem recovery of the electron hypothesis so that the corrected momentum becomes the ProtoParticle/Particle momentum | Collaboration review, Run 3 retraining without Prs/Spd, CPU-budget evaluation | Long term |

### 2.1 Tier A

See `docs/ARCHITECTURE.md`: `ember-correct INPUT.root OUTPUT.root`, default `--mode friend`.

### 2.2 Tier B: C++ interface specification

Documented here as an interface only; no implementation is delivered.

Inputs (per electron candidate, obtained from the Gaudi event model):

| Input | Source | Features it feeds |
|---|---|---|
| Track quantities: P, PT, PX, PY, PZ, Chi2/NDoF, NDoF, ghost probability, Velo/T/match fit chi2 and NDoF, nLHCbID, first state (X, Y, Z, TX, TY), stored states (location, TX, TY), measurement detector / z / residual / residual error | ProtoParticle -> Track, including the fit result | Global quantities, 6 slope-change quantities, 14 fit-residual statistics, track entry point (x_b, y_b) |
| Electron cluster digits: CellID, E, ADC, fraction; cluster seed, E, ET, digit offset and count | CaloHypo -> CaloCluster -> CaloDigit | 96 cell tokens x 23 features, main/brem cluster membership |
| ECAL match quantities: has main cluster, main cluster index, main cluster E/X/Y, track X/Y, delta R; CaloEoverP, CaloEcalE, CaloPrsE, CaloSpdE, CaloBremMatch, CaloBremChi2, InAccBrem | Existing Calo/brem matching tools | Global quantities, track exit point (x_e, y_e), photon corridor |
| Event cluster container: seed, size, E, ET, X, Y, charged association count of every reconstructed cluster | Event-level CaloCluster container | Up to 8 neighbouring-cluster tokens (12 features each) |
| Particle four-momentum (default reconstruction) | Particle | Global quantities 1-8; base of the corrected four-momentum |

Requirements:

1. **Feature computation.** The C++ code must be a line-by-line port of `ember/features.py` (with constants from `ember/featurespec.py`), producing `cells (96,23)`, `mask (96)`, `clus (8,12)`, `kmask (8)`, `glob (80)`, the status bits and `p_trk`. Normalisation uses `stats.npz` of the bundle. The port must be validated by a **per-electron parity test on the same events**: run the Python package on the ntuple and the C++ tool on the same input, and compare every feature of every electron (float32 round-off tolerance, as in the Python parity test).
2. **Model loading.** Load `ensemble.onnx` from the bundle (located by `EMBER_MODEL_PATH` or a data-package path) with onnxruntime; check the bundle's `spec_hash` against the one compiled into the C++ feature code and refuse to run on mismatch.
3. **Inference and read-out.** Inputs `cells, mask, clus, kmask, glob`; outputs `logpi, mu, sig` of shape `(S,N,K)`. The C++ code reproduces the read-out of `ember.mixture.quantiles` (median, 16%, 84% on the CDF grid with linear interpolation), the mean over seeds, and `calibration.json` (`log_scale - corr[digitize(width, edges)]`).
4. **Outputs.** The same branches as the Python package: `<P>_EMBER_PX/PY/PZ/PE/PT/P/Scale/Sigma/Q16/Q84/BremFrac/Status` and a version string, with the same status bits.

Known differences to resolve before tier B: the research features use a straight-line extrapolation of the first state to the ECAL for (x_b, y_b). In C++ the official extrapolator would normally be used, which changes the features slightly; either the Python side is changed in step (new spec version, retraining or revalidation) or the C++ port keeps the straight-line rule.

### 2.3 Tier C

Replaces or complements the brem recovery of the electron hypothesis in Rec. It requires collaboration review, Run 3 MC retraining without Prs/Spd, a CPU-budget evaluation, and a decision on how the corrected momentum and its uncertainty are stored in the event model.

## 3. Reusable official components (tier B)

| Need | Component | Remark |
|---|---|---|
| Track extrapolation to the ECAL entry/exit | `ITrackExtrapolator` | The current (x_b, y_b) is a straight-line extrapolation of the first state; switching changes the features (see above) |
| Access to digits and clusters, cell-ID decoding | `LHCb::Detector::Calo::CellID` | |
| Calorimeter geometry | `DeCalorimeter` | Instead of the hard-coded idealised grid |
| Brem matching quantities | Existing quantities behind `CaloBremMatch`, `CaloBremChi2`, `InAccBrem` | Already taken from the official Calo tools; can be used directly |
| Neural-network inference | onnxruntime from the LCG stack | Availability in LCG as stated in the source discussion |
| An existing ONNX wrapper inside the LHCb stack | **To be verified.** Whether the LHCb stack already provides a common ONNX wrapper has not been checked; inspect the Rec repository before tier B starts | |
| TupleTool skeleton | The existing TupleTool already retrieves digits, clusters and track measurements | Tier B adds one inference step after the features are computed |

## 4. System diagram

```
        Training side (research area, not distributed)            Production side (distributed)
 +-------------------------------------+        +----------------------------------------------+
 | Z->ee MC ntuple (with truth)        |        | Analysis ntuple (Run 2, digits/clusters/trk) |
 |  - ember.train.extract_training     |        |  - ember.features (same code as training)    |
 |  - ember.train.train x 3 seeds      |        |  - Corrector: 3 seeds -> mean -> calibration |
 |  - ember.train.make_bundle ---------+--------+->- io_root: friend tree / merged copy         |
 +-------------------------------------+ EMBER- |  - branches <P>_EMBER_*                      |
                                         vX.Y.Z +----------------------------------------------+
                                  (in repo during development;
                                   CVMFS data package in production)

 Tier B: same bundle -> onnxruntime -> DaVinci TupleToolEmber (C++ feature port + per-electron parity test)
 Tier C: Run 3 retraining (no Prs/Spd) -> Rec electron hypothesis
```

## 5. Open questions

1. Whether the LHCb stack already contains an ONNX wrapper to reuse (to be verified in Rec).
2. Extrapolator choice for (x_b, y_b): keep the straight-line rule or move to `ITrackExtrapolator` (feature-spec change).
3. Whether tier B is in scope for a later round, and for which data streams digits and fit results can be persisted.
4. Run 3: availability of Run 3 MC for retraining and the exact feature list without Prs/Spd.
5. Data/MC validation on Z->ee data (peak position and width, possible scale and resolution correction), which is outside the package.
6. Whether the corrected momentum may be adopted at reconstruction level (tier C) and how its uncertainty is stored.
