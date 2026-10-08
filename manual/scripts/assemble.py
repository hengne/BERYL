# Author: Hengne Li <Hengne.Li@cern.ch>
"""Assemble the BERYL technical manual from chapter fragments and render it to HTML and PDF.

    python3 scripts/assemble.py --lang en [--pdf]
    python3 scripts/assemble.py --lang zh [--pdf]

* chapters/<lang>/chNN.html and appX.html are read in order; missing ones are reported.
* Chapters, figures, tables and equations are numbered automatically; <a class="xref" href="#id"></a> is filled in.
* TeX in data-tex attributes is rendered to inline SVG with matplotlib mathtext (cached in build/tex_cache).
* The table of contents uses CSS target-counter for page numbers (WeasyPrint).
Output: build/<lang>/BERYL_Technical_Manual_v1.0_<lang>.html (+ figures copied next to it) and .pdf.
"""
from __future__ import annotations
import argparse, glob, hashlib, html, io, os, re, shutil, subprocess, sys, datetime
from bs4 import BeautifulSoup
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUILD = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ORDER = [f"ch{i:02d}" for i in range(1, 23)] + [f"app{c}" for c in "ABCDEF"]
PARTS = {"ch01": ("Part I — Foundations", "第一部分　基础"), "ch05": ("Part II — The research path to BERYL", "第二部分　通向 BERYL 的研究"),
         "ch14": ("Part III — The BERYL software", "第三部分　BERYL 软件"), "appA": ("Appendices", "附录")}
L = {"en": {"fig": "Figure", "tab": "Table", "eq": "Eq.", "ch": "Chapter", "app": "Appendix", "toc": "Contents", "lof": "List of figures",
            "title": "BERYL", "subtitle": "Bremsstrahlung-aware Electron Regression Yielding Likelihoods", "kind": "Technical Manual",
            "ver": "Version 1.0 — software 1.0.0, model bundle BERYL-v1.0.0", "date": "October 2026"},
     "zh": {"fig": "图", "tab": "表", "eq": "式", "ch": "第 {} 章", "app": "附录", "toc": "目录", "lof": "图目录",
            "title": "BERYL", "subtitle": "轫致辐射感知的电子动量回归", "kind": "技术手册",
            "ver": "1.0 版 —— 软件 1.0.0，模型包 BERYL-v1.0.0", "date": "2026 年 10 月"}}

CSS = """
@page { size: A4; margin: 22mm 20mm 22mm 20mm;
  @top-left { content: string(booktitle); font-size: 8.5pt; color: #777; }
  @top-right { content: string(chtitle); font-size: 8.5pt; color: #777; }
  @bottom-center { content: counter(page); font-size: 9pt; color: #555; } }
@page cover { margin: 0; @top-left { content: none } @top-right { content: none } @bottom-center { content: none } }
@page front { @top-right { content: none } @bottom-center { content: counter(page, lower-roman); } }
html { font-size: 10.5pt; }
body { font-family: BODYFONT; line-height: 1.55; color: #1b1b1b; text-align: justify; hyphens: auto; }
h1, h2, h3, .part, .toc, figcaption, caption, th { font-family: HEADFONT; }
.cover { page: cover; height: 297mm; width: 210mm; position: relative; background: linear-gradient(160deg, #0f3d3e 0%, #1f6f62 55%, #c9e4d6 100%); color: white; }
.cover .inner { position: absolute; left: 22mm; right: 22mm; top: 70mm; text-align: left; hyphens: none; }
.cover .t1 { font-family: HEADFONT; font-size: 54pt; font-weight: 700; letter-spacing: 3pt; margin: 0; }
.cover .t2 { font-family: HEADFONT; font-size: 17pt; margin: 6mm 0 0 0; }
.cover .t3 { font-family: HEADFONT; font-size: 26pt; margin: 22mm 0 0 0; font-weight: 300; }
.cover .t4 { font-size: 12pt; margin-top: 8mm; }
.cover .au { position: absolute; left: 22mm; bottom: 30mm; font-size: 13pt; font-family: HEADFONT; }
.front { page: front; }
.booktitle { string-set: booktitle content(); display: none; }
.part { page-break-before: always; font-size: 26pt; color: #0f3d3e; padding-top: 80mm; text-align: center; font-weight: 700; }
section.chapter { page-break-before: always; }
section.chapter > h1 { string-set: chtitle content(); font-size: 21pt; color: #0f3d3e; border-bottom: 2.5pt solid #1f6f62; padding-bottom: 3mm; margin: 0 0 6mm 0; }
section.chapter > h1 .num { color: #1f6f62; margin-right: 4mm; }
h2 { font-size: 14.5pt; color: #164f50; margin: 7mm 0 2.5mm 0; page-break-after: avoid; }
h3 { font-size: 12pt; color: #1f6f62; margin: 5mm 0 2mm 0; page-break-after: avoid; }
p { margin: 0 0 2.6mm 0; orphans: 3; widows: 3; }
figure { margin: 4mm 0 5mm 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; max-height: 120mm; }
figcaption { font-size: 9pt; color: #333; text-align: left; margin-top: 1.5mm; line-height: 1.4; }
figcaption .lbl, caption .lbl { font-weight: 700; color: #0f3d3e; }
table.data { border-collapse: collapse; width: 100%; font-size: 8.8pt; margin: 3mm 0 5mm 0; page-break-inside: auto; }
table.data caption { caption-side: top; text-align: left; font-size: 9pt; margin-bottom: 1.5mm; }
table.data th, table.data td { border: 0.5pt solid #b9c7c3; padding: 1.2mm 1.8mm; vertical-align: top; text-align: left; }
table.data th { background: #e3efe9; }
table.data tr { page-break-inside: avoid; }
table.data tbody tr:nth-child(even) td { background: #f6faf8; }
pre.code { font-family: Menlo, monospace; font-size: 8.2pt; background: #f3f5f4; border-left: 2.5pt solid #1f6f62; padding: 2.5mm 3mm; white-space: pre-wrap; word-break: break-all; text-align: left; page-break-inside: avoid; line-height: 1.35; }
code { font-family: Menlo, monospace; font-size: 0.88em; }
.note, .warn, .lessons { border-radius: 2mm; padding: 2.5mm 4mm; margin: 4mm 0; page-break-inside: avoid; }
.note { background: #eaf4fb; border-left: 3pt solid #3b82b6; }
.warn { background: #fff4e5; border-left: 3pt solid #e08a1e; }
.lessons { background: #edf7f0; border: 0.8pt solid #1f6f62; }
.lessons h3 { margin-top: 0; }
.eq { text-align: center; margin: 3mm 0; page-break-inside: avoid; position: relative; }
.eq .eqn { position: absolute; right: 0; top: 35%; font-size: 9.5pt; color: #333; }
.eq svg { max-width: 92%; }
span.m svg { vertical-align: middle; }
a { color: #164f50; text-decoration: none; }
.toc h1 { font-size: 21pt; color: #0f3d3e; }
.toc ul { list-style: none; padding-left: 0; margin: 0; }
.toc li { margin: 0.6mm 0; }
.toc li.l1 { font-weight: 700; margin-top: 2.2mm; }
.toc li.l2 { padding-left: 8mm; font-size: 9.6pt; }
.toc li.lp { font-size: 12pt; color: #0f3d3e; margin-top: 4mm; font-weight: 700; }
.toc a::after { content: leader('.') target-counter(attr(href), page); }
.toc li.lp a::after { content: none; }
.lof li { font-size: 9pt; }
svg { font-family: HEADFONT; }
"""
FONTS = {"en": ('"Charter", "Georgia", serif', '"Helvetica Neue", "Arial", sans-serif'),
         "zh": ('"Charter", "Songti SC", serif', '"Helvetica Neue", "Heiti SC", sans-serif')}


def tex_svg(tex, display, cache):
    """Render TeX with matplotlib mathtext to an SVG string (glyphs as paths)."""
    key = hashlib.sha1((tex + str(display)).encode()).hexdigest()[:16]; path = os.path.join(cache, key + ".svg")
    if not os.path.exists(path):
        plt.rcParams["svg.fonttype"] = "path"; plt.rcParams["mathtext.fontset"] = "stix"
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${tex}$", fontsize=15 if display else 12)
        buf = io.StringIO()
        try:
            fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.03, transparent=True)
        except Exception as ex:                                                                            # noqa: BLE001
            plt.close(fig); return None, str(ex)
        plt.close(fig); s = buf.getvalue()
        s = s[s.index("<svg"):]
        open(path, "w").write(s)
    return open(path).read(), None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--lang", required=True, choices=["en", "zh"]); ap.add_argument("--pdf", action="store_true")
    a = ap.parse_args(); lg = a.lang; T = L[lg]
    out_dir = os.path.join(BUILD, "build", lg); os.makedirs(out_dir, exist_ok=True); cache = os.path.join(BUILD, "build", "tex_cache"); os.makedirs(cache, exist_ok=True)
    body, missing, problems = [], [], []
    toc, lof = [], []
    nch = 0
    for name in ORDER:
        f = os.path.join(BUILD, "chapters", lg, name + ".html")
        if name in PARTS:
            pid = "part-" + name; body.append(f'<div class="part" id="{pid}">{PARTS[name][0 if lg == "en" else 1]}</div>'); toc.append(("lp", pid, PARTS[name][0 if lg == "en" else 1]))
        if not os.path.exists(f):
            missing.append(name); continue
        soup = BeautifulSoup(open(f, encoding="utf-8").read(), "html.parser")
        sec = soup.find("section")
        if sec is None:
            problems.append(f"{name}: no <section>"); continue
        sec["id"] = name
        is_app = name.startswith("app")
        if is_app:
            num = name[3:]
        else:
            nch += 1; num = str(nch)
        h1 = sec.find("h1"); title = h1.get_text(" ", strip=True) if h1 else name
        label = (f"{T['app']} {num}" if is_app else (T["ch"].format(num) if lg == "zh" else f"{T['ch']} {num}"))
        if h1:
            h1.clear(); n = soup.new_tag("span", attrs={"class": "num"}); n.string = label; h1.append(n); h1.append(title)
        toc.append(("l1", name, f"{label}　{title}"))
        for k, h2 in enumerate(sec.find_all("h2"), 1):
            hid = h2.get("id") or f"{name}-s{k}"; h2["id"] = hid
            t2 = h2.get_text(" ", strip=True); h2.clear(); h2.append(f"{num}.{k}　{t2}"); toc.append(("l2", hid, f"{num}.{k}　{t2}"))
        for k, h3 in enumerate(sec.find_all("h3"), 1):
            if h3.find_parent("div", class_="lessons"):
                continue
        # figures / tables / equations numbering
        refs = {}
        for k, fig in enumerate(sec.find_all("figure"), 1):
            fid = fig.get("id") or f"{name}-fig{k}"; fig["id"] = fid; refs[fid] = f"{T['fig']} {num}.{k}"
            img = fig.find("img")
            if img is not None:
                src = img.get("src", ""); p = os.path.join(BUILD, src)
                if not os.path.exists(p):
                    problems.append(f"{name}: missing image {src}")
            cap = fig.find("figcaption")
            if cap is not None:
                lbl = soup.new_tag("span", attrs={"class": "lbl"}); lbl.string = refs[fid] + ("　" if lg == "zh" else ". "); cap.insert(0, lbl)
                lof.append((fid, refs[fid], cap.get_text(" ", strip=True)[len(refs[fid]) + 1:][:110]))
        for k, tab in enumerate(sec.find_all("table"), 1):
            tid = tab.get("id") or f"{name}-tab{k}"; tab["id"] = tid; refs[tid] = f"{T['tab']} {num}.{k}"
            cap = tab.find("caption")
            if cap is not None:
                lbl = soup.new_tag("span", attrs={"class": "lbl"}); lbl.string = refs[tid] + ("　" if lg == "zh" else ". "); cap.insert(0, lbl)
        for k, eq in enumerate(sec.find_all("div", class_="eq"), 1):
            eid = eq.get("id") or f"{name}-eq{k}"; eq["id"] = eid; refs[eid] = f"({num}.{k})"
            svg, err = tex_svg(eq.get("data-tex", ""), True, cache)
            if svg is None:
                problems.append(f"{name}: TeX error in {eid}: {err[:120]} :: {eq.get('data-tex','')[:80]}"); eq.string = eq.get("data-tex", "")
            else:
                eq.clear(); eq.append(BeautifulSoup(svg, "html.parser")); tag = soup.new_tag("span", attrs={"class": "eqn"}); tag.string = refs[eid]; eq.append(tag)
        for sp in sec.find_all("span", class_="m"):
            svg, err = tex_svg(sp.get("data-tex", ""), False, cache)
            if svg is None:
                problems.append(f"{name}: inline TeX error: {sp.get('data-tex','')[:80]}"); sp.string = sp.get("data-tex", "")
            else:
                sp.clear(); sp.append(BeautifulSoup(svg, "html.parser"))
        body.append((name, sec, refs, label))
    # global reference map (figures/tables/eqs across chapters + chapter labels)
    allrefs = {}
    for item in body:
        if isinstance(item, tuple):
            name, sec, refs, label = item; allrefs.update(refs); allrefs[name] = label
    html_parts = []
    for item in body:
        if isinstance(item, str):
            html_parts.append(item); continue
        name, sec, refs, label = item
        for x in sec.find_all("a", class_="xref"):
            tgt = x.get("href", "#")[1:]
            if tgt in allrefs:
                x.string = allrefs[tgt]
            else:
                problems.append(f"{name}: unresolved xref #{tgt}"); x.string = "??"
        html_parts.append(str(sec))
    # front matter
    now = datetime.date.today()
    cover = f"""<div class="cover"><div class="inner"><p class="t1">{T['title']}</p><p class="t2">{T['subtitle']}</p><p class="t3">{T['kind']}</p><p class="t4">{T['ver']}</p></div>
<div class="au">Hengne Li &lt;Hengne.Li@cern.ch&gt;<br>{T['date']}</div></div><div class="booktitle">BERYL — {T['kind']}</div>"""
    toc_html = '<div class="toc front"><h1>' + T["toc"] + "</h1><ul>" + "".join(f'<li class="{c}"><a href="#{i}">{html.escape(t)}</a></li>' for c, i, t in toc) + "</ul></div>"
    lof_html = '<div class="toc lof front" style="page-break-before:always"><h1>' + T["lof"] + "</h1><ul>" + "".join(f'<li class="l2"><a href="#{i}">{html.escape(n)}　{html.escape(t)}</a></li>' for i, n, t in lof) + "</ul></div>"
    bf, hf = FONTS[lg]; css = CSS.replace("BODYFONT", bf).replace("HEADFONT", hf)
    doc = f"""<!doctype html><html lang="{'zh-CN' if lg == 'zh' else 'en'}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BERYL {T['kind']}</title><meta name="author" content="Hengne Li"><style>{css}
@media screen {{ body {{ max-width: 190mm; margin: 0 auto; padding: 8mm; background: #fff; }} .cover {{ width: auto; height: 160mm; }} .part {{ padding-top: 20mm; }} }}
</style></head><body>{cover}{toc_html}{lof_html}{''.join(html_parts)}</body></html>"""
    fname = f"BERYL_Technical_Manual_v1.0_{lg}"
    hp = os.path.join(out_dir, fname + ".html"); open(hp, "w", encoding="utf-8").write(doc)
    if os.path.isdir(os.path.join(out_dir, "figures")):
        shutil.rmtree(os.path.join(out_dir, "figures"))
    shutil.copytree(os.path.join(BUILD, "figures", lg), os.path.join(out_dir, "figures", lg))
    print(f"[{lg}] chapters {nch} + appendices; figures {len(lof)}; missing {missing}")
    for p in problems:
        print("  PROBLEM:", p)
    if a.pdf:
        pp = os.path.join(out_dir, fname + ".pdf")
        r = subprocess.run(["weasyprint", "-q", "--base-url", BUILD + "/", hp, pp], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr[-3000:]); sys.exit(1)
        from pypdf import PdfReader
        print(f"[{lg}] PDF {pp}: {len(PdfReader(pp).pages)} pages, {os.path.getsize(pp) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
