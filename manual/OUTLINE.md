# BERYL Technical Manual — master outline (both languages share this structure exactly)

Title (en): "BERYL — Bremsstrahlung-aware Electron Regression Yielding Likelihoods. Technical Manual, version 1.0"
Title (zh): 《BERYL：轫致辐射感知的电子动量回归——技术手册（1.0 版）》
Author: Hengne Li <Hengne.Li@cern.ch>. Date: October 2026. Software version 1.0.0, model bundle BERYL-v1.0.0.

Target length of the printed A4 PDF: 120–150 pages including figures. Page targets below are for text + tables + figures.
Chapter files: chapters/<lang>/chNN.html (NN two digits). Appendices chapters/<lang>/appA.html … appF.html.

## Part I — Foundations
ch01 Introduction and how to read this manual (5 p)
  purpose; who should read which chapter; one-page summary of results (table: RECO, CT, T9, P5, P5-EC/BERYL, MU);
  what BERYL adds to an ntuple in one paragraph; conventions (units GeV unless stated, log = natural log, σ68, codes);
  THE MASTER DEFINITIONS TABLE of every code in registry.json (code | what it is | inputs | output/read-out | run directory | test σ68) —
  this table must appear here in full; later chapters repeat a short definitions table of the codes they use.
ch02 Physics background (9 p)
  LHCb detector along the electron path (VELO, TT, dipole magnet ~4 Tm, T stations, RICH, SPD/PS, ECAL shashlik Pb/scintillator
  with three areas of cell size 40.9/61.24/122.1 mm, HCAL, muon); electron bremsstrahlung (radiation length, material budget,
  before / inside / after the magnet and why only before-magnet radiation biases the track momentum, the B and E impact points,
  |x_E − x_B| ≈ 9440 mm·GeV/p); default electron reconstruction (track momentum + BremAdder adding photon clusters), its failure modes;
  ECAL readout and saturation (12-bit ADC, saturation at ADC = 3839 ≈ 10 GeV transverse energy, 99 % of electrons have a saturated cell);
  Z→ee as calibration channel and Z→μμ as the resolution reference; why a learned correction; Molière radius vs cell size.
ch03 Data samples and preprocessing (10 p)
  the Z→ee MC ntuples (207 files, 276,696 events, event type 42122001, MagDown, preselection 60<Z0_M<120 GeV); branches used
  (tables); truth matching; CaloCellID decoding and geometry (bit layout, cell centres, fitted sizes and z); digit de-duplication;
  per-cell truth (CaloMCTruth/EcalLink, w_e, w_up, saturated cells keep unsaturated truth); electron selection; file-level split
  165/20/22 files → 355,587 / 43,362 / 46,901 electrons; data_v2 → v3 → v4 → v5 evolution (what each adds); Z→μμ sample (selection
  flow 789 → 704 → 573 events, 1146 muons; spectra comparison); the full-event ECAL digit file zee_mc_ecal_digits_merged.root
  (what it contains, no preshower per cell, no time samples); pitfalls found in earlier attempts (test leakage, swapped areas,
  wrong cell size, double-counted cells) and how the pipeline avoids them. Figures: geom_ecal, data_kin, data_ncells, data_split,
  data_reco_vs_trk, brem_frac_dist.
ch04 Evaluation methodology (7 p)
  response R, σ68 and why (robust to tails), ±2 % fraction, no-brem subset, m_ee from four-vectors, DSCB fit, Breit–Wigner ⊗ Gauss
  with Γ_Z fixed, the two different m_ee σ68 quantities, de-biased σ68 (bias / resolution decomposition by true radiated fraction),
  PIT and coverage, paired bootstrap and seed spread (stat error ≈ 0.0003, seed spread ≈ 0.0008), the standard comparison figure
  (how to read the 7-variable set), area normalisation. Equations in MathML.

## Part II — The research path to BERYL (each chapter: motivation → method → results with figures/tables → interpretation → lesson)
ch05 Reproducing the slides: the calorimeter-only Cell Transformer (7 p) — cell tokens, 15 features, 25 globals, small/large,
  log-cosh loss, results (m_ee peak 84.0 → 90.61 GeV, σ68 0.138 → 0.069 / 0.063), set "repro".
ch06 Adding the track: T1–T9 (10 p) — features added, anchors, single-value vs gate vs mixture density, the strict T6/T8/T9 control,
  why the mixture wins (bias decomposition, regression to the mean), capacity (T7 vs T9), set "trk", train curves, summary bars.
ch07 Particle flow: P1–P3 and the saturation control P1c (9 p) — formula p = p_trk + Σ t_up + δ, dense per-cell supervision,
  P2 ablation, P3, P1c control showing the saturation ceiling, ideal upper limit 0.0151, set "pf", set "control".
ch08 Two-stage refinement S1–S4 (6 p) — architecture, ablations (no stage B, ΔR cut, no neighbour clusters), why stage B does nothing,
  bias at large radiation.
ch09 P4 and P5: particle-flow inputs with a mixture-density output (11 p) — architecture in full detail (token types, encoder, heads,
  loss with λ = 5 dense term), P4's pinned no-brem component (μ0, σ0, π0), P5 reco anchor, read-out choice, results, bias vs brem,
  MDN examples, PIT/coverage, keep-best, set "best".
ch10 Closure tests and the final recipe (9 p) — track hits and segments (T10–T12 and P6: no gain, why), seeds, ensemble,
  width-binned calibration (P5-E, P5-C, P5-EC = BERYL), bootstrap significance, no-brem bias, sets "closure" and "seeds".
ch11 The saturation problem (10 p) — saturation physics and numbers, hidden energy, neighbourhood digits (data_v5, 7×7 window,
  P7a worse and why: duplicated tokens and pooling dilution), classical shower-profile desaturation (template, fit, ~50 % error,
  P7b worse), lateral profile spread, what information would be needed (per-cell preshower, time samples), figures sat_*, desat_*, win_tokens.
ch12 Selections and alternative uses (7 p) — R1 (select no-brem electrons with calorimeter+track information and use the track
  momentum; never better than P5 on the same electrons), estimated brem-fraction cuts with P5 (f̂ ≤ 50 %, ≤ 10 %), working points,
  pair efficiency, Z-mass-constrained pair fit Z1 and the mass / χ² shape-constraint trainings of the other session (appendix-level),
  direction corrections not needed (10–20 MeV), track-residual AUC study.
ch13 Research conclusions (4 p) — the seven conclusions, what limits further gains, recommended next steps.

## Part III — The BERYL software
ch14 Architecture and design (8 p) — name and meaning (beryllium, acronym), design principles, package layout, responsibility split
  (training produces bundles, package consumes bundles), feature-spec hash, model bundle specification and versioning, storage
  (repository / CVMFS data package, BERYL_MODEL_PATH), runtime backends (ONNX Runtime / torch), the diagram.
ch15 The algorithm inside BERYL (10 p) — every input feature (full tables of the 23 cell, 12 cluster and 80 global features with
  definition, unit/scaling and source branches), status bits, network equations (normalisation, embeddings, type embeddings,
  pre-norm Transformer, pooling, heads), mixture read-out (quantile algorithm, median, width), ensemble and calibration formulas,
  output definitions (Scale, Sigma, Q16/Q84, BremFrac), numerical details (erf approximation, bisection), performance.
ch16 Installation and quick start (5 p) — requirements, pip extras, verifying the installation (tests), first correction in 3 commands.
ch17 User guide and analysis tutorial (10 p) — beryl-correct options; friend vs merge; using the friend tree in ROOT C++, PyROOT,
  RDataFrame and uproot (complete code examples); Python API; computing m_ee with corrected electrons; using Sigma for per-event
  weights or categories; using BremFrac for low-brem categories (with the selection-study numbers); status-bit handling;
  processing many files (shell loop, parallelism, batch systems); reproducibility (EMBER→BERYL version string in files).
ch18 Reference: command line, Python API and output branches (6 p) — every CLI option, every public function/class with signature,
  branch dictionary, status bits, manifest fields, environment variables.
ch19 Training a new model (7 p) — extract_training, train (hyper-parameters, devices, runtime), three seeds, make_bundle,
  export ONNX, validation checklist, what to change for new conditions (Run 3, other channels), versioning a new bundle.
ch20 Validation and testing (7 p) — unit/parity tests (feature parity bit-exact, extraction parity, recipe reproduction,
  ONNX vs torch, I/O tests), end-to-end validation on the 22 test files with figures beryl_*, performance numbers.
ch21 Integration into the LHCb software (6 p) — where the inputs exist in data tiers, tiers A/B/C, C++ TupleTool interface sketch,
  reusable LHCb components, known differences (straight-line vs official extrapolator), Run 3 considerations.
ch22 Limitations, systematic uncertainties and FAQ (5 p) — domain, MC-only training, data/MC, saturation ceiling, known biases,
  troubleshooting (common errors and fixes), FAQ.

## Appendices
appA Complete feature lists (23 cell, 12 cluster, 80 global) with source branches and formulas (from beryl/featurespec.py,
     beryl/features.py) (5 p)
appB Full results table of every run, including the other session's runs (from facts_A.json) (4 p)
appC Hyper-parameters and training configurations of every run (3 p)
appD Code map of the research pipeline (pipeline/*.py) and of the BERYL package (3 p)
appE Reproducing everything: commands (3 p)
appF Glossary and list of abbreviations; document history (2 p)
