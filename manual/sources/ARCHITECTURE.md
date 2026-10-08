# BERYL architecture

Author: Hengne Li <Hengne.Li@cern.ch>

## 1. Purpose

BERYL (Bremsstrahlung-aware Electron Regression Yielding Likelihoods) corrects the reconstructed momentum of electrons in LHCb. It reads an existing ntuple and adds, for each electron, a corrected four-momentum together with a per-electron uncertainty estimate. The corrected four-momentum is the default-reconstruction four-momentum multiplied by a scale factor F predicted by a neural network. The direction is unchanged.

The algorithm is the research model called P5 (three-seed ensemble with width-binned post-calibration, "P5-EC"). BERYL packages it as a standalone software package. The exact binding interface of each module is in `docs/INTERFACES.md`; the LHCb framework integration is described in `docs/INTEGRATION_LHCB.md`.

Design decisions fixed for v1.0:

| Item | Decision |
|---|---|
| Package name | BERYL (Python package `beryl`, branch prefix `BERYL_`, model version `BERYL-v1.0.0`, entry point `beryl-correct`) |
| Default output mode | friend tree |
| ONNX | delivered (`ensemble.onnx` in the model bundle) |
| Training code | lives in the package, in `beryl/train` (optional extra) |
| DaVinci integration | documented as an interface only (`docs/INTEGRATION_LHCB.md`), not implemented |

## 2. Glossary of algorithm code names

sigma68 is the test-set resolution figure of merit of the research study (`eval_v2/p6_study/metrics.json`), measured on the response variable y = log(p_true/p_reco).

| Code name | Meaning | Run directory | Test-set sigma68 |
|---|---|---|---|
| P5 | Particle-flow input (the electron's own ECAL cluster with at most 96 cells, at most 8 neighbouring reconstructed clusters, 80 global quantities), a three-layer Transformer encoder and a mixture-density output (K = 4 Gaussians, target y = log(p_true/p_reco), median read-out). Single seed 42. | `runs_v2/pf_mdn_reco` | 0.0458 |
| P5 seed 7 / 123 | Same network and data, different random seed | `pf_mdn_reco_s7` / `_s123` | 0.0468 / 0.0473 |
| P5-E | Ensemble: mean of the log predictions of the three seeds | the three directories together | 0.0447 |
| P5-C | Post-calibration: the predicted width is split into 10 quantile bins and the median residual of each bin, measured on the validation set, is subtracted by look-up | table from `val_pred.npz` | 0.0450 |
| **P5-EC** | Ensemble plus post-calibration; best result so far. 41.6% of electrons within +-2%; m_ee DSCB sigma 3.33 GeV | as above | **0.0445** |
| Default reconstruction | The ntuple branches `*_P/PT/PX/PY/PZ/PE` (standard LHCb electron, including brem recovery) | n/a | 0.0634 and above (earlier study pages) |
| Width | Half-width between the 16% and 84% quantiles of the predicted mixture distribution (in log space); a per-electron uncertainty estimate | n/a | n/a |
| Estimated brem fraction f̂ | f̂ = 1 - p_trk / p̂, with p̂ the corrected momentum; a reconstructible quantity usable for analysis-side selection | n/a | n/a |

BERYL-v1.0.0 delivers P5-EC.

## 3. Algorithm summary

### 3.1 Inputs

All inputs are branches of the existing ntuple; no truth is used at inference.

Per particle (prefix `ep_` and `em_`, one set each):

| Group | Branches | Use |
|---|---|---|
| Particle kinematics | `P PT PX PY PZ PE ETA PHI` | Global quantities 1-8; the corrected four-momentum is this set times the scale factor |
| Calorimeter summary | `hasCalo CaloEoverP CaloEcalE CaloPrsE CaloSpdE CaloBremMatch CaloBremChi2 InAccBrem` | Global quantities |
| Track | `Track_P/PT/PX/PY/PZ, Track_Chi2PerDoF, Track_NDoF, Track_GhostProbability, Track_FitVeloChi2/NDoF, Track_FitTChi2/NDoF, Track_FitMatchChi2, Track_nLHCbID, Track_FirstState_{X,Y,Z,TX,TY}` | Global quantities; entry point (x_b, y_b) of the track extrapolation to the ECAL |
| Track states and measurements | `Track_StoredState_{Location,TX,TY}`, `Track_Meas_{Detector,Z,Residual,ResidualErr}` | 6 slope-change quantities, 14 fit-residual statistics |
| ECAL match | `EcalMatch_HasMainCluster, MainClusterIndex, MainClusterE/X/Y, TrackX/Y, DeltaR` | Main cluster, track exit point (x_e, y_e), photon "corridor" |
| The electron's own clusters | `nCaloCluster, CaloCluster_{Seed,E,ET,DigitOffset,DigitCount}` | Which digits belong to the main or bremsstrahlung cluster |
| The electron's own digits | `CaloDigit_{CellID,E,ADC,Fraction}` | 23 features for each of the 96 cell tokens (including the saturation flag ADC >= 3839) |

Per event:

| Branches | Use |
|---|---|
| `RecoEcalCluster_{Seed,Size,E,ET,X,Y,ChargedAssocCount}` | All reconstructed clusters of the event, used to select the (at most) 8 neighbouring clusters |

Three truncation flags, `CaloDigitTruncated`, `CaloClusterTruncated`, `Track_MeasTruncated`, feed the status bits. Geometry constants (cell sizes 122.1 / 61.24 / 40.9 mm, z = 12650 / 12658 mm, grid centre 31.5) are held in `beryl.featurespec`; they describe the idealised Run 2 ECAL grid.

### 3.2 Feature groups

| Token type | Count | Features per token |
|---|---|---|
| Cell tokens | at most 96 | 23 |
| Neighbouring-cluster tokens | at most 8 | 12 |
| Global token | 1 | 80 quantities |

### 3.3 Network and read-out

* Three kinds of tokens (1 global + at most 96 cell + at most 8 cluster) go through a 3-layer Transformer (d = 64, 4 heads) and a mixture-density head with K = 4 components.
* 96 174 parameters per seed; `best.pt` is 396 KB; three seeds are about 1.2 MB in total.
* Inference: each of the 3 seeds gives the median of its mixture distribution; the three medians are averaged to the log scale ŷ (median read-out, mean-of-log-scale ensemble). The width-binned calibration then subtracts the median residual of the width bin from ŷ. The scale factor is F = exp(ŷ_cal).
* Other read-outs (16% / 84% quantiles, mode, mean) can be computed from the mixture.

### 3.4 Training-selection domain

pT > 20 GeV, 2 < eta < 4.5, E/p > 0.1, hasCalo, a valid main-cluster index, non-empty digits. Training additionally requires truth matching to a Z electron. At inference these conditions become status flags rather than cuts: electrons outside the domain still get a prediction, marked as extrapolated.

## 4. Output branch dictionary

Written for each particle `<P>` in {`ep`, `em`}:

| Branch | Type | Meaning |
|---|---|---|
| `<P>_BERYL_PX/PY/PZ/PE` | double | Corrected four-momentum = default-reconstruction four-momentum x F (direction unchanged) |
| `<P>_BERYL_PT/P` | double | Convenience quantities |
| `<P>_BERYL_Scale` | double | F |
| `<P>_BERYL_Sigma` | double | Width (half-width in log space); per-electron uncertainty |
| `<P>_BERYL_Q16/Q84` | double | Scale factors at the 16% / 84% quantiles, for asymmetric errors on the analysis side |
| `<P>_BERYL_BremFrac` | double | f̂ = 1 - p_trk / p̂ |
| `<P>_BERYL_Status` | int32 | Bit field, see below |
| `BERYL_Version` | string | Model bundle version, feature-spec version and hash, e.g. `BERYL-1.0.0 spec 1.0 <spec_hash[:12]>` |

Status bits (OR-ed):

| Value | Name | Meaning |
|---|---|---|
| 0 | `STATUS_OK` | Normal |
| 1 | `STATUS_MISSING_INPUT` | No calo, no main cluster, invalid cluster index or no digits; not corrected, F = 1 (Sigma, Q16, Q84, BremFrac are NaN) |
| 2 | `STATUS_OUT_OF_DOMAIN` | Corrected, but pT / eta / E/p outside the training selection (extrapolation) |
| 4 | `STATUS_TRUNCATED` | `CaloDigitTruncated`, `CaloClusterTruncated` or `Track_MeasTruncated` was true |

The direction is taken from the default reconstruction (which is the track direction). Only scaling is applied: decoupling the direction from the track would fail when brem recovery fails.

## 5. Software design

### 5.1 Package layout

```
beryl/                        Python package (inference + tools); depends on numpy / uproot / awkward / onnxruntime (or torch)
  features.py                 ntuple branches -> (cells 96x23, mask, clus 8x12, kmask, glob 80); pure numpy, shared with training
  featurespec.py              feature names, geometry constants, selection thresholds, version and hash
  model.py                    PFMDN definition (no training code), load_seed()
  mixture.py                  median / quantiles / mode / mean
  calibration.py              look-up calibration
  corrector.py                Corrector class: from_bundle(path) -> predict / correct
  io_root.py                  read tree, write friend tree / merged copy (uproot, RDataFrame)
  cli.py                      beryl-correct / beryl-validate / beryl-export
  train/                      training and packaging (optional install)
    extract_training.py       truth-bearing training-sample extraction
    train.py                  training loop (port of train_pf_mdn.py)
    make_bundle.py            three run directories -> model bundle
models/BERYL-v1.0.0/          model bundle (section 6)
tests/                        parity tests (section 11)
docs/                         ARCHITECTURE.md, INTERFACES.md, INTEGRATION_LHCB.md
```

### 5.2 Separation of training and inference

**Training produces a model bundle; the package only consumes bundles.** The inference package contains no path dependence on research directories (`data_v4/`, `runs_v2/`, `pipeline/`). The only code shared between the two sides is `features.py` + `featurespec.py`; training must use it as well, so that the feature definition cannot diverge. The bundle manifest stores a hash of the feature spec (`spec_hash()`), which is checked at load time; a mismatch is rejected.

## 6. Model bundle specification

```
BERYL-v1.0.0/
  manifest.json      name, version, spec version and hash, anchor, K, hyper-parameters, seeds, calibration file, read-out, ensemble rule, training description, test metrics, creation date, author
  stats.npz          cell/clus/glob normalisation mean and std (training-set statistics)
  seed42.pt  seed7.pt  seed123.pt     three state_dicts (396 KB each)
  ensemble.onnx      three seeds exported as one graph for C++ / onnxruntime
  calibration.json   10-bin edges (9 values) and corrections (10 values), plus the val_pred they were derived from
  provenance.json    sha256 of every source file used, run-directory names, history.json summaries
  SHA256SUMS
```

`ensemble.onnx`: inputs `cells (N,96,23)`, `mask (N,96)`, `clus (N,8,12)`, `kmask (N,8)`, `glob (N,80)`; outputs `logpi, mu, sig` each `(S,N,K)` with S the number of seeds. The read-out stays outside the graph, in numpy (and, for the DaVinci tier, in C++).

Versioning rules:

| Change | Version part |
|---|---|
| Feature-spec change | major |
| Retraining, new seeds, new calibration table | minor |
| Documentation only | patch |

Storage:

| Phase | Location | Reason |
|---|---|---|
| Development / local | `models/` inside the repository, under version control (about 2 MB in total) | Small enough not to need separate management; reproducible |
| Collaboration / production | LHCb data package (ParamFiles or a dedicated `BerylModels` package) distributed via CVMFS, one directory per version | Standard LHCb practice for weight files; identical on all machines |

The bundle is located through the `BERYL_MODEL_PATH` environment variable or the `--model` argument; if neither is given, the `models/BERYL-<latest>` directory shipped with the package is used.

## 7. Training inputs and outputs

* Inputs: the same branches as inference, plus truth branches (`TRUEID, MC_MOTHER_ID, TRUEP_*, TRUEPT`) and the event-level calorimeter truth links used for the per-cell supervision (t_up / t_tot) that the research extraction reads.
* Outputs: three `best.pt`, `val_pred.npz`, `test_pred.npz`, `history.json`; `make_bundle.py` freezes them into a model bundle and computes the calibration table (`edges = quantile(width_val, 10 bins)`, `corr` = per-bin median of `log_scale_raw_val - y_val`; bins with 30 or fewer entries get 0).
* Storage: bundles as in section 6. Training samples (multi-GB npz files) are not distributed; only their source file list and hashes are recorded in `provenance.json`.

## 8. Writing branches

| Mode | Method | Advantages | Drawbacks |
|---|---|---|---|
| `friend` (default) | New file `xxx_beryl.root` with a tree of the same name and the same entry order, containing only the new branches; use `TTree::AddFriend` in the analysis | Original file untouched; fast; uproot suffices | Two files to keep paired |
| `merge` | PyROOT `AddFriend` + RDataFrame `Snapshot` of all original plus new columns into one file | Single file; no change downstream | All branches are rewritten (one file is of the order of 56 GB, slow); needs PyROOT |

ROOT cannot add branches to an existing tree in place without rewriting the file, so "adding in the original file" is in practice the merge mode. Selected with `--mode friend|merge` in `beryl-correct`.

## 9. Runtime

* ONNX Runtime first: no torch dependency, available in the LCG software stack, and the same graph is usable from C++. Exporting requires `onnx` and `onnxscript` once.
* The torch path is kept as the reference implementation and for training.
* Backend selection: `auto` uses onnxruntime if importable, otherwise torch.

## 10. Command line

```
beryl-correct  INPUT.root OUTPUT.root [--tree zee/DecayTree] [--particles ep em] [--mode friend|merge]
               [--model PATH] [--backend auto|onnx|torch] [--chunk 5000]
beryl-validate --model PATH [--data data_v4/test.npz --preds runs_v2/...]
beryl-export   --model PATH
```

## 11. Validation and parity tests

| Test | Requirement |
|---|---|
| Feature parity | For every electron of the research test set (and a 20k sample of train), `compute_features` reproduces `cell_feats`, `cell_mask`, `clus_feats`, `clus_mask`, `glob_feats` with `np.allclose(atol=1e-6, rtol=1e-5)` and status 0 |
| ONNX vs torch | Difference of the predicted log scale ŷ below 1e-5 on the same electrons |
| Metric reproduction | Test-set sigma68 of the full recipe reproduces 0.0445 |
| End to end | `beryl-correct` on the Z->ee MC file; output branches agree with P5-EC |

## 12. Limitations

* The correction is learned on simulation. Before use on data, the m_ee peak position and width must be checked on Z->ee data; a data/MC scale and resolution correction may be needed. This is out of scope for the package; `Sigma/Q16/Q84` are provided to support systematic uncertainties.
* The domain is Z electrons with pT > 20 GeV. Lower-pT electrons are extrapolation and carry the out-of-domain status bit.
* Run 2 geometry and Prs/Spd features: 2 of the 80 global quantities are Prs/Spd energies and the training MC has Run 2 geometry and L0 trigger. Run 3 use needs a spec change (major version) and retraining.
* Branch names and geometry are those of the existing TupleTool; the branch-name mapping is meant to be configurable, but digit-level information is a hard requirement.
* Data/MC validation is out of scope.
