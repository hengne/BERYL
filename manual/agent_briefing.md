# BERYL Technical Manual — chapter-writer briefing (binding)

You are writing chapters of the BERYL technical manual, in BOTH English and Chinese, as HTML fragments.
Read this whole file before writing anything. Also read OUTLINE.md (structure + page targets),
WRITING_GUIDE.md, and the figure list agent_figures.md in this directory.

BUILD = /Users/lihengne/local/ai/projects/20260929ElectronReco/BERYL_manual_build_2026-10-02
ROOT = /Users/lihengne/local/ai/projects/20260929ElectronReco

## 0. What exists already (do NOT recreate)

- Figures: BUILD/figures/zh/<id>.png and BUILD/figures/en/<id>.png — 103 files each, DONE. Use them via the
  ids in agent_figures.md. VERIFY each file you reference exists (ls).
- Facts (numbers): BUILD/facts_A.json (all algorithm metrics, calibration, bootstrap, seed spread, MU),
  BUILD/facts_B.json (brem bins, by-bin medians/σ68, coverage, keep-best), BUILD/agent_facts_C.json
  (data/detector/saturation numbers). Quote numbers from these files. NEVER invent numbers.
- Sources (text extracts of all earlier result pages + handoff docs + BERYL docs): BUILD/sources/. Read the
  ones listed for your chapters. The BERYL package source is ROOT/BERYL; the research pipeline is ROOT/pipeline.
- Assembler: BUILD/scripts/assemble.py — will number everything and render TeX. Your fragments must match its
  expectations exactly, or it prints PROBLEM lines.

## 1. Output files

For each assigned chapter chNN write BOTH:
- BUILD/chapters/zh/chNN.html
- BUILD/chapters/en/chNN.html
Same sections, same tables, same figures, same numbers in both. Chinese: natural technical Chinese
(not translationese). Terms: 径迹 track, 量能器 calorimeter, 轫致辐射 bremsstrahlung, 簇 cluster,
饱和 saturation, 混合密度 mixture density, 分辨率 resolution, 响应 response, 默认重建 default reconstruction.
On FIRST use of a technical term in a chapter, give the English in parentheses, e.g. 轫致辐射 (bremsstrahlung).

## 2. HTML fragment format (STRICT — fragments only, NO <html>/<head>/<body>)

Root element, exactly:
```html
<section class="chapter" id="chNN" data-title="Short running-header title">
<h1>Chapter title without any number</h1>
...
</section>
```
- Sections: <h2>, subsections <h3>. Nothing deeper. The assembler auto-numbers chapters/h2.
- Figures (id must be the manifest id; path is figures/<lang>/<id>.png where <lang> is zh or en):
```html
<figure id="fig-<id>"><img src="figures/zh/<id>.png" alt="..."><figcaption>caption text</figcaption></figure>
```
  Reference in prose as <a href="#fig-<id>" class="xref"></a> (assembler fills "图 N" / "Figure N").
  The caption: adapt the manifest caption to the text; state the key numbers.
- Tables:
```html
<table class="data" id="tab-x"><caption>caption</caption><thead><tr><th>..</th></tr></thead><tbody><tr><td>..</td></tr></tbody></table>
```
  Reference as <a href="#tab-x" class="xref"></a>.
- Equations (matplotlib mathtext subset ONLY: \frac, \sqrt, \sum, \log, \exp, \mathrm, \sigma, \mu, \pi, ^, _,
  \left( \right), \cdot, \times, \approx, \leq, \geq, \mathcal; NO \begin{...}, NO \text, NO \operatorname,
  NO \tfrac, NO \displaystyle, NO Chinese inside TeX; escape " as &quot; in the attribute):
  display: <div class="eq" id="eq-x" data-tex="TeX here"></div>  — reference as <a href="#eq-x" class="xref"></a>;
  inline: <span class="m" data-tex="TeX here"></span>.
  Simple quantities may use <sub>/<sup> (p<sub>T</sub>) instead.
- Code blocks: <pre class="code"><code>escaped code (&lt; &gt; &amp;)</code></pre>. Shell commands one per line.
- Boxes: <div class="note">…</div>, <div class="warn">…</div>,
  lessons: <div class="lessons"><h3>Lessons / 本章要点</h3><ul><li>…</li></ul></div>.
- Cross-chapter refs: <a href="#chNN" class="xref"></a>.
- Inline SVG diagrams are allowed (text in the chapter's language, width ≤ 170 mm, font-size ≥ 11).
- NO external resources, NO JavaScript.

## 3. Content rules

1. Tutorial style, very detailed: explain WHY, not only WHAT. A physicist new to the project must be able to
   follow and reproduce. Meet the OUTLINE.md page target for your chapter
   (≈450 English words or ≈800 Chinese characters per text-only page; a two-panel figure ≈ 0.45 page).
2. Every chapter starts with a short definitions table of the algorithm codes it uses
   (<table class="data">: code | meaning), even though ch01 defines them globally. Never use a code before
   defining it in that chapter. In prose, first mention of a code describes what it does,
   e.g. "T9 (the track-aware mixture-density model)".
3. Part II chapters (ch05–ch13) must end with the lessons box (3–6 bullets) and must include the
   standard 7-variable comparison set for their algorithm family (the 7 figures listed in the manifest).
4. NO mention of AI models, Claude, sessions, or "the user". Write as the author's manual.
   Earlier parallel work is described neutrally as "a parallel study".
5. Statements about the LHCb software stack that are not in the sources get marked "(to be verified)".
6. BERYL package facts (CLI options, API signatures, branch names, status bits) come from the package source
   (ROOT/BERYL/beryl/*.py, ROOT/BERYL/docs/*.md, ROOT/BERYL/README.md,
   ROOT/BERYL/models/BERYL-v1.0.0/manifest.json). Read them, do not guess.

## 4. Algorithm registry (codes, run directory, test σ68 — full table also required in ch01)

RECO default reco 0.1375 · CT-S calo-only CT small 0.0689 · CT calo-only CT large 0.0633 ·
T1 0.0576 · T2 0.0600 · T3 0.0604 · T4 0.0602 · T5 0.0570 · T6 0.0521 · T7 0.0575 · T8 0.0534 ·
T9 0.0485 · T10 0.0481 · T11 0.0486 · T12 0.0490 · P1 0.0566 · P2 0.0580 · P3 0.0501 · P1c 0.0261 ·
S1 0.0528 · S2 0.0595 · S3 0.0734 · S4 0.0584 · P4 0.0467 · P5 0.0458 · P5-s7 0.0468 · P5-s123 0.0473 ·
P5-E 0.0447 · P5-C 0.0450 · P5-EC 0.0445 · P6 0.0456 · P7a 0.0523 · P7b 0.0498 · Z1 0.0428 · MU 0.0144.
Runs live in ROOT/runs_v2/<run>/; σ68 statistical error ≈ 0.0003; seed spread of P5 ≈ 0.0008.
Full meanings: registry.json. Detailed per-code metrics (in2, m_mu, m_sig, n_params): facts_A.json.

## 5. Key physics numbers (quote from facts files; the ones below are the most used)

- Test set: 46,901 electrons / 18,600 pairs; train 355,587 (165 files); val 43,362 (20); test (22).
- Split is BY FILE so one event never crosses splits. No-brem fraction (|p_trk/p_true − 1| < 0.03): 31.3 %.
- ECAL: three areas, cell sizes Outer 122.1 / Middle 61.24 / Inner 40.9 mm, z ≈ 12 650 mm;
  CaloCellID bits: col 0–5, row 6–11, area 12–13 (0=Outer 1=Middle 2=Inner), calo 14–15 = 2;
  cell centre = (index − 31.5) × size.
- Saturation: ADC saturates at exactly 3839 (≈10 GeV E_T); 99.1 % of electrons have ≥ 1 saturated cell
  (mean 1.27); leading cell saturated in 98.4 %; median true deposit share of saturated cells 79.8 %;
  median hidden-over-p_true 46.3 %; mean 44.9 %; median hidden over readout cell sum 88.9 %.
- Brem: median radiated fraction f_b = 6.8 %, mean 15.5 %; 22.2 % of electrons have f_b < 0.5 %.
- By-brem-bin medians of response (facts_B): RECO falls to 0.595 in the >40 % bin;
  P5-EC stays ≥ 0.971. By-bin σ68 of every code ≈ 0.10–0.115 in the >40 % bin.
- MU (Z→μμ): 573 events / 1146 muons; σ68 = 0.01438; m_μμ DSCB μ = 90.76 GeV, σ = 2.37 GeV.
- Ideal upper limit (track + true pre-magnet photon energy): σ68 0.0151. P1c (saturated cells given truth
  energy, NOT a usable algorithm): 0.0261, m_ee DSCB σ 2.40.
- P4 pinned component learned μ₀ = +0.0070, σ₀ = 0.0111 (the track resolution).
- P5-E seeds: 0.04576 / 0.04679 / 0.04734 (spread 0.0008). Calibration: 10 width quantile bins, corrections
  +0.0020 … +0.0103 … +0.0079 in log space (facts_A calibration).
- Bootstrap (n=400): T9−T6 = −0.00363 ± 0.00032 (11.5 σ); T9−T8 = −0.00486 ± 0.00030 (16.3 σ); P5−T9 significant.
- BERYL v1.0.0 end-to-end: 22 test files, 29 171 entries, 58 342 candidates; status ok 48 679,
  missing input 6 887, out-of-domain 2 776, truncated 0; ROOT-path vs research recipe |Δ log scale| ≤ 2.66e-07
  (median 1.9e-08), |Δ width| ≤ 1.4e-07; σ68 = 0.0445, median ratio 1.0002.
- Network (P5/BERYL): 3 token types (≤96 cells × 23, ≤8 clusters × 12, 1 global × 80) + type embeddings →
  3-layer pre-norm Transformer (d=64, 4 heads, FFN 64) → masked pooling → heads; mixture K=4; per-seed
  96 174 params; training loss = mixture NLL + 5 × per-cell log-cosh supervision; readout median;
  ensemble = mean of log-scale; calibration subtracts width-binned median residual.
- Training config (all large runs): AdamW lr 3e-4, wd 1e-4, batch 1024, 50 epochs, 3 % warmup + cosine,
  grad clip 1.0, dropout 0.1, seed 42, best epoch by val loss, Apple M3 Max MPS.
- Feature batch shapes: cells (N,96,23), clus (N,8,12), glob (N,80). Status bits: 1 missing input, 2 out of
  domain, 4 truncated.
- Direction: track direction error maps to 10–20 MeV on p_x/p_y ≈ 1/200 of the momentum error — no direction
  correction, scale only.

## 6. Sources index (read the ones your chapters need; all in BUILD/sources/ unless noted)

Foundations/data: 交接文件_LHCb-Zee电子能量修正_从PPT复现到P5粒子流混合密度最佳_..._2310.md (THE master handoff:
§2 data, §3 detector facts, §4 code, §5 algorithm table, §6 details, §7 conclusions, §8 metrics, §11 pitfalls),
交接文档_LHCb电子能量修正研究_..._2305.md (companion), 复现报告_PPT复现_CellTransformer基线_2026-09-30_1235.txt.
Physics/repro: 复现报告..., 运动学对比_..._1447.txt.
T series: 径迹融合研究_T1到T8方案对比与门控_2026-09-30_2007.txt, 参考对比图_..._2252.txt (small/large).
PF: 粒子流算法讲解_径迹+光子_含只用CellTransformer对比_..._0923.txt.
Two-stage: 两级粒子流算法讲解_PF加二级修正Transformer_含Zmumu缪子对比_..._1450.txt.
T9 deep dive: 最佳算法详解_CellTransformer加径迹混合密度输出_..._1533.txt.
P4/P5: P4P5粒子流混合密度输出_结果页_..._2040.txt.
Six-algo: 六算法对比讲解_..._1629.txt.
Idea2/T10: 想法2结果_径迹击中token与分段拟合加入T9_T10与消融_..._2355.txt.
Closure/P6/seeds: 了断与组合_P6径迹击中分段_P5多种子集成与后校准_结果页_..._0527.txt.
Saturation: 饱和cell一轮_P7a周边digit_P7b先补偿再训练_经典轮廓法极限_结果页_..._0851.txt.
R1: R1筛选后只用径迹动量_与P5同批电子对比_保留比例扫描_结果页_..._1302.txt.
Brem cuts: P5按估计辐射比例截断_..._1320.txt.
Mass/chi2 constraints: 质量约束实验报告 (in ROOT), 算法讲解_chi2形状约束版_..._0841.txt.
BERYL software: ROOT/BERYL/README.md, docs/ARCHITECTURE.md, docs/INTERFACES.md, docs/INTEGRATION_LHCB.md,
models/BERYL-v1.0.0/manifest.json, docs/validation/{REPORT.html,summary.json}, beryl/*.py source.
Validation: BERYL_v1.0.0_end_to_end_validation_report_..._1526_selfcontained.txt.
Package design: 算法包设计讨论_P5独立算法包_..._1358.md.
Reproduction prompts: 复现提示词_LHCb-Zee电子能量修正_..._0911.md.

## 7. Workflow for you

1. Read this file fully. Read OUTLINE.md and your chapters' entries. Read WRITING_GUIDE.md HTML rules again.
2. Read the source files your chapters need (they are large; read selectively but cover the substance).
3. Look at 1–2 of your figures with the read_image tool so your captions match what is actually drawn.
4. Write zh and en fragments for each assigned chapter. Keep tables identical in structure.
5. Verify: every referenced figure exists in both languages; every xref target exists (fig-, tab-, eq-, chNN ids);
   every code used is defined in the chapter's definitions table; numbers match facts files.
6. Report per chapter: file paths written, figure ids used, any problems/uncertainties.
