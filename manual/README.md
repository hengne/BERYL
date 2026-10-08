# BERYL Technical Manual — source and build

Author: Hengne Li <Hengne.Li@cern.ch> · Version 1.0 · October 2026

This directory contains the full source of the BERYL technical manual (English + Chinese)
and the assembled products.

## Layout

- `chapters/<lang>/chNN.html`, `chapters/<lang>/appX.html` — chapter fragments (zh + en), the manual text.
- `figures/<lang>/*.png` — all figures, produced twice from the same numbers (zh / en); `figures/manifest_*.json`
  list id, caption and the key numbers of every figure.
- `scripts/` — figure scripts and `assemble.py`, which numbers chapters/figures/tables/equations, renders
  TeX to SVG and builds the HTML and PDF.
- `sources/` — text extracts of the earlier result pages and handoff documents the manual is written from.
- `facts_*.json`, `agent_facts_C.json`, `registry.json` — every number quoted in the manual (recomputed on the
  test sample) and the algorithm-code registry.
- `OUTLINE.md`, `WRITING_GUIDE.md`, `FIGURE_CONVENTIONS.md`, `agent_briefing.md` — the binding structure and
  writing conventions of the manual.
- `products/` — the assembled manual:
  `BERYL_Technical_Manual_v1.0_zh.{html,pdf}` (200 pages) and
  `BERYL_Technical_Manual_v1.0_en.{html,pdf}` (227 pages).

## Rebuild

```bash
python3 scripts/assemble.py --lang zh --pdf   # writes build/zh/BERYL_Technical_Manual_v1.0_zh.{html,pdf}
python3 scripts/assemble.py --lang en --pdf   # writes build/en/BERYL_Technical_Manual_v1.0_en.{html,pdf}
```

Requirements: Python ≥ 3.10, numpy, matplotlib, beautifulsoup4, weasyprint, pypdf.
To edit a chapter, change `chapters/<lang>/chNN.html` and re-run the assembler.
