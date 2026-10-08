# Writing guide for the BERYL technical manual (binding for every chapter writer)

Read OUTLINE.md (structure, page targets), registry.json (codes), FIGURE_CONVENTIONS.md, and the figure manifests
figures/manifest_A.json, manifest_B.json, manifest_C.json (ids, captions, numbers) and facts_A.json, facts_B.json, facts_C.json.
Source material (text extracts of all earlier result pages, handoff documents, BERYL docs): sources/. The BERYL package source is
/Users/lihengne/local/ai/projects/20260929ElectronReco/BERYL (read code for exact signatures, options, branch names). The research
pipeline is /Users/lihengne/local/ai/projects/20260929ElectronReco/pipeline.

## Two languages, one structure
For each chapter you own, write BOTH chapters/zh/chNN.html and chapters/en/chNN.html. Same sections, same tables, same figures,
same numbers. Chinese: natural technical Chinese (not translated-sounding), terms: 径迹 (track), 量能器 (calorimeter), 轫致辐射
(bremsstrahlung), 簇 (cluster), 饱和 (saturation), 混合密度 (mixture density), 分辨率, 响应, 默认重建. On first use in a chapter give the
English term in parentheses. English: plain, precise technical English.

## Content rules
1. Very detailed, tutorial style: explain WHY, not only WHAT. A physicist new to the project must be able to follow and reproduce.
   Meet the page targets of OUTLINE.md (A4, 11 pt; roughly 450 English words or 800 Chinese characters per text-only page; a
   two-panel figure is ~0.45 page).
2. Every number must come from facts_*.json, the manifests, BERYL/models/BERYL-v1.0.0/manifest.json, BERYL/docs/validation/summary.json
   or the source documents. Never invent numbers. If sources disagree, prefer facts_*.json (recomputed) and say so in a footnote.
3. Each chapter starts with a short definitions table of the algorithm codes it uses (code | meaning), even if defined in ch01.
   Never use a code before it is defined. Describe algorithms by what they do on first mention in prose ("T9 (track-aware mixture-density model)").
4. Include the figures listed for the chapter in OUTLINE.md and any other relevant figure from the manifests. Every result chapter in
   Part II must include its standard comparison set (all 7 variables) — the user requires these.
5. Each Part II chapter ends with a box "Lessons" / "本章要点" (3–6 bullets).
6. Do not mention AI models, Claude, sessions or "the user". Write as the author's manual. Earlier work done "in another session" is
   described neutrally as part of the study ("a parallel study added track hits…").
7. Do not invent LHCb software facts. When a statement about the LHCb stack is not verified in the sources, mark it "(to be verified)".

## HTML rules (fragments only, no <html>/<head>/<body>)
* Root element: <section class="chapter" id="chNN" data-title="Short title for the running header">
  then <h1>Chapter title</h1> (no number — numbering is automatic), <h2> sections, <h3> subsections. No <h4> deeper.
* Figures: <figure id="fig-<figure id>"><img src="figures/<lang>/<figure id>.png" alt="..."><figcaption>caption</figcaption></figure>
  (numbering is automatic; refer to figures as <a href="#fig-<id>" class="xref"></a> which the assembler fills with "Figure N"/"图 N").
  Use the manifest caption as a starting point but adapt it to the text. Paths must exist: check that the PNG exists.
  For seven-variable sets put the seven figures one after another, each its own <figure>.
* Tables: <table class="data"><caption>…</caption><thead>…</thead><tbody>…</tbody></table>; refer as <a href="#tab-x" class="xref"></a> with id="tab-x" on the table.
* Equations: write TeX (matplotlib mathtext subset: \frac, \sqrt, \sum, \log, \exp, \mathrm, \sigma, \mu, \pi, ^, _,
  \left( \right), \cdot, \times, \approx, \leq, \geq, \mathcal; NO \begin{...}, NO \text, NO \operatorname, NO \tfrac,
  NO \displaystyle, NO Chinese characters inside TeX). Display: <div class="eq" id="eq-x" data-tex="TeX here"></div> (one line of TeX;
  for multi-line derivations use several eq divs). Inline: <span class="m" data-tex="TeX here"></span>. The assembler renders them to
  SVG. Escape " as &quot; inside the attribute. Simple quantities may also be written with HTML <sub>/<sup> (p<sub>T</sub>).
* Code: <pre class="code"><code>…</code></pre> (escape <, >, &). Shell commands one per line.
* Notes: <div class="note">…</div>, warnings <div class="warn">…</div>, lessons <div class="lessons"><h3>Lessons</h3><ul>…</ul></div>.
* Diagrams: inline <svg> allowed (keep text in the chapter's language, width ≤ 170 mm, viewBox set, font-size ≥ 11).
* Cross-references to chapters: <a href="#chNN" class="xref"></a>.
* No external resources (no CDN, no web fonts). No JavaScript.
