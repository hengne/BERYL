# Figure and fact conventions for the BERYL technical manual

Project root: /Users/lihengne/local/ai/projects/20260929ElectronReco (abbreviated ROOT below).
Build directory: ROOT/BERYL_manual_build_2026-10-02 (abbreviated BUILD).

* Every figure is produced TWICE from the same numbers: BUILD/figures/zh/<id>.png (all text Chinese, font family
  ["PingFang HK", "Heiti TC", "STHeiti"], set `plt.rcParams["axes.unicode_minus"] = False`) and BUILD/figures/en/<id>.png
  (all text English). Never mix languages inside one figure (except symbols like p_T, σ68, m_ee, Z→μμ).
  Avoid glyphs missing in PingFang (e.g. "⊗"): write words instead.
* PNG, dpi 130, width 12–14 inches for two-panel figures, 7 inches for single panels. White background.
* Algorithm codes and descriptions come from BUILD/registry.json; use the code in legends (e.g. "P5-EC", "T9"), and
  "MC truth"/"MC 真值", "Default reco"/"默认重建", "Z→μμ muons (reco)"/"Z→μμ 缪子（重建）". Keep a fixed colour per code
  across all figures: define the colour map once in BUILD/scripts/style.py (create it if it does not exist; if it exists,
  import it and add missing codes) — truth grey fill #bbbbbb, RECO #1f77b4, CT #2ca02c, T6 #9467bd, T8 #8c564b, T9 #ff7f0e,
  P3 #17becf, S1 #e377c2, P4 #7f7f7f, P5 #d62728, P5-EC #8b0000, P6 #bcbd22, P7a #0e7c86, P7b #6b4c9a, MU black dashed.
* Data: ROOT/data_v4/test.npz (meta columns: file_idx, event_idx, charge, pt_reco, pt_true, eta, phi, z0_m, true_px,
  true_py, true_pz, true_e, pt_trk, p_trk; glob_feats columns 0..5 = P, PT, PX, PY, PZ, PE of the default reco in GeV;
  target y = log(pT_true/pT_reco)); predictions ROOT/runs_v2/<run>/test_pred.npz key "pred" (log(pT_corr/pT_reco)).
  Assert alignment: np.allclose(pred_file["meta"][:, :12], test["meta"][:, :12]).
* Metrics (definitions — must be exactly these): response R = pT_corr/pT_true = exp(pred − y); σ68 = half of the
  16–84 % inter-quantile range; "within ±2 %" = mean(|R−1| < 0.02); no-brem subset = |pt_trk/pt_true − 1| < 0.03;
  m_ee from the four-vectors (default reco four-vector × exp(pred)); pairs = two electrons with the same (file_idx, event_idx);
  DSCB fit of m_ee as in ROOT/pipeline/evaluate.py fit_peak; standard metrics function ROOT/pipeline/pf_page.py metrics().
  Reuse these helpers by importing from ROOT/pipeline (sys.path.insert) instead of re-implementing them.
* scipy and torch must NOT be imported in the same process (libomp crash). Figure scripts use numpy/scipy/matplotlib only.
* Z→μμ muons: ROOT/pipeline/pf2_mu_page.py load_mu() (573 events, 1146 muons); in comparison plots draw only the muon
  RECO curve (black dashed), never muon truth, scaled to the electron count (or area-normalised in normalised figures).
* "Standard comparison set" = 7 figures (pT, px, py, pz, p, E, m_ee), each two panels: left distributions (MC truth grey
  fill + algorithms as steps + muon reco dashed), right residual (reco − truth) with median and σ68 in the legend. Use the
  existing ROOT/pipeline/t9_explain_page.py fig_mu() as the reference implementation (copy and translate it into a
  language-parametrised function in BUILD/scripts/style.py or your own script).
* Every figure gets an entry in a manifest JSON (one per agent: BUILD/figures/manifest_<agent>.json) with fields:
  id, file_zh, file_en, caption_zh, caption_en (2–4 sentences each, stating what is shown and the key numbers),
  numbers (dict of the key numbers shown), source (script + inputs).
* Numbers you print in captions must be computed in your script, not copied. Put all computed numbers of your agent in
  BUILD/facts_<agent>.json as well.
* Write scripts to BUILD/scripts/ (English comments, header "# Author: Hengne Li <Hengne.Li@cern.ch>"), make them runnable
  as `python3 BUILD/scripts/<name>.py`, and run them. Do not modify anything outside BUILD.
