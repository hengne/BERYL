# Author: Hengne Li <Hengne.Li@cern.ch>
"""Agent B figures for the BERYL manual: radiated-fraction studies, MDN illustrations, uncertainty quality,
calibration, seeds, P4 specifics, T8 gate.   python3 BUILD/scripts/figs_B.py
Outputs: BUILD/figures/{zh,en}/<id>.png, BUILD/figures/manifest_B.json, BUILD/facts_B.json.  numpy/scipy/matplotlib only (no torch)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
from style import plt, COL, T, lab, ROOT, BUILD
from scipy.special import ndtr
from matplotlib.colors import LogNorm
from t9_explain_page import mixture, quantiles, FB_BINS, FB_LAB
from pf_page import metrics

t0 = time.time()
RUNS = os.path.join(ROOT, "runs_v2")
s68 = lambda x: 0.5 * (np.percentile(x, 84) - np.percentile(x, 16))
RUN = {"CT": "cellT_big_seed42", "T6": "trk_T6_feat_big", "T8": "trk_T8_gate_big", "T9": "trk_T9_mdn_big", "P3": "pf_big", "S1": "pf2_full",
       "P4": "pf_mdn_trk", "P5": "pf_mdn_reco"}
SEEDS = ["pf_mdn_reco", "pf_mdn_reco_s7", "pf_mdn_reco_s123"]
Ld = lambda r, s="test": np.load(os.path.join(RUNS, r, f"{s}_pred.npz"))

# ------------------------------------------------------------------ data
d4 = np.load(os.path.join(ROOT, "data_v4", "test.npz")); meta, y = d4["meta"], d4["target"].astype(np.float64)
pt_true, pt_trk, eta = meta[:, 4], meta[:, 12], meta[:, 5]
p_true = np.sqrt(meta[:, 8] ** 2 + meta[:, 9] ** 2 + meta[:, 10] ** 2)
spike = np.abs(pt_trk / pt_true - 1) < 0.03
X = {k: Ld(r) for k, r in RUN.items()}; SD = [Ld(r) for r in SEEDS]; SDv = [Ld(r, "val") for r in SEEDS]
for x in list(X.values()) + SD:
    assert np.allclose(x["meta"][:, :12], meta[:, :12])
assert np.allclose(X["P3"]["E_up_true"], X["P4"]["E_up_true"])
fb = X["P3"]["E_up_true"].astype(np.float64) / p_true          # true radiated fraction before the magnet (as in p4_page / p6_page)
N = len(y); nbins = len(FB_LAB); idx = np.digitize(fb, FB_BINS[1:-1])
cf, cm = d4["cell_feats"], d4["cell_mask"]
seed_i = np.argmax(np.where(cm, cf[:, :, 0], -1e9), 1); seed_size = cf[np.arange(N), seed_i, 21]
nsat = (cf[:, :, 12] * cm).sum(1)
assert np.allclose(nsat, X["P5"]["nsat"])

# P5 variants, as p6_page.py: ensemble = mean of log predictions, calibration = per-bin median validation residual in bins of predicted width
def width_of(d):
    if "width" in d.files:
        return d["width"].astype(np.float64)
    pi, mu, sg = mixture(d["raw"]); q = quantiles(pi, mu, sg, [0.16, 0.84]); return 0.5 * (q[:, 1] - q[:, 0])
def calib_table(v_pred, v_y, v_key, nb=10):
    edges = np.quantile(v_key, np.linspace(0, 1, nb + 1)[1:-1]); ib = np.digitize(v_key, edges); r = v_pred - v_y
    corr = np.array([np.median(r[ib == b]) if (ib == b).sum() > 30 else 0.0 for b in range(nb)]); return edges, corr
def apply_calib(pred, key, edges, corr):
    return pred - corr[np.digitize(key, edges)]
vy = SDv[0]["target"].astype(np.float64)
pred = {k: X[k]["pred"].astype(np.float64) for k in X}; pred["RECO"] = np.zeros(N)
pred["P5-E"] = np.mean([s["pred"] for s in SD], 0).astype(np.float64)
pv_E = np.mean([s["pred"] for s in SDv], 0).astype(np.float64)
wt1, wv1 = width_of(SD[0]), width_of(SDv[0])
wtE, wvE = np.mean([width_of(s) for s in SD], 0), np.mean([width_of(s) for s in SDv], 0)
e1, c1 = calib_table(SDv[0]["pred"].astype(np.float64), vy, wv1); pred["P5-C"] = apply_calib(pred["P5"], wt1, e1, c1)
eE, cE = calib_table(pv_E, vy, wvE); pred["P5-EC"] = apply_calib(pred["P5-E"], wtE, eE, cE)
R = {k: np.exp(v - y) for k, v in pred.items()}; R["RECO"] = np.exp(-y)
for i_, s in enumerate(SD):
    R[f"P5-s{[42, 7, 123][i_]}"] = np.exp(s["pred"].astype(np.float64) - y)
CODES_BR = ["RECO", "CT", "T6", "T8", "T9", "P3", "S1", "P4", "P5", "P5-EC"]
facts, man = {}, []
facts["s68_overall"] = {k: float(s68(R[k])) for k in R}; facts["median_overall"] = {k: float(np.median(R[k])) for k in R}
print("overall s68", {k: round(v, 4) for k, v in facts["s68_overall"].items()}, "prep", round(time.time() - t0), "s", flush=True)

# mixtures and PIT
def mix_direct(d):     # P4 / P5 "raw" is already [log pi, mu, sigma]
    K = d["raw"].shape[1] // 3; return np.exp(d["raw"][:, :K].astype(np.float64)), d["raw"][:, K:2 * K].astype(np.float64), d["raw"][:, 2 * K:].astype(np.float64)
MIX = {"P5": mix_direct(X["P5"]), "P4": mix_direct(X["P4"]), "T9": mixture(X["T9"]["raw"])}
assert np.allclose(MIX["P5"][0].sum(1), 1, atol=1e-4)
TG = {"P5": y, "P4": X["P4"]["target_trk"].astype(np.float64), "T9": y}
PIT = {k: (MIX[k][0] * ndtr((TG[k][:, None] - MIX[k][1]) / MIX[k][2])).sum(1) for k in MIX}
Wd = {"P5": X["P5"]["width"].astype(np.float64), "P4": X["P4"]["width"].astype(np.float64)}
q9 = quantiles(*MIX["T9"], [0.16, 0.84]); Wd["T9"] = 0.5 * (q9[:, 1] - q9[:, 0]); Wd["P5-EC"] = wtE
print("mixtures done", round(time.time() - t0), "s", flush=True)

def save(fig, fid, lang):
    fig.tight_layout(); os.makedirs(style.FIG[lang], exist_ok=True); fig.savefig(os.path.join(style.FIG[lang], fid + ".png"), dpi=130, facecolor="white"); plt.close(fig)
def add(fid, cz, ce, numbers, source):
    man.append({"id": fid, "file_zh": f"figures/zh/{fid}.png", "file_en": f"figures/en/{fid}.png", "caption_zh": cz, "caption_en": ce, "numbers": numbers, "source": source})
SRC = "scripts/figs_B.py; data_v4/test.npz; runs_v2/*/test_pred.npz"
XL_FB = lambda L: T(L, "磁铁前真实辐射动量比例", "True radiated momentum fraction before the magnet")
BIN_LAB = FB_LAB
def f3(v): return f"{v:.3f}"
def f4(v): return f"{v:.4f}"

# ------------------------------------------------------------------ 1. brem_frac_dist
cnt_bin = np.bincount(idx, minlength=nbins); frac_bin = cnt_bin / N
facts["brem_bins"] = {"edges": FB_BINS, "labels": FB_LAB, "count": cnt_bin.tolist(), "fraction": frac_bin.tolist(), "n": int(N),
                      "fb_min": float(fb.min()), "fb_max": float(fb.max()), "frac_below_1e-4": float((fb < 1e-4).mean()), "fb_median": float(np.median(fb)), "fb_mean": float(fb.mean())}
for L in ("zh", "en"):
    style.setup(L); fig, ax = plt.subplots(figsize=(7.5, 4.8))
    lo = 1e-4; bins = np.logspace(-4, 0, 81); ax.hist(np.clip(fb, lo * 1.0001, None), bins=bins, color="#bbbbbb", edgecolor="k", lw=0.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    top = ax.get_ylim()[1]
    for e in FB_BINS[1:-1]:
        ax.axvline(e, color="k", ls="--", lw=0.8)
    edges = [lo] + FB_BINS[1:-1] + [1.0]
    for b in range(nbins):
        xc = np.sqrt(edges[b] * edges[b + 1]); ax.text(xc, top * 0.55, f"{BIN_LAB[b]}\n{frac_bin[b]:.1%}", ha="center", va="top", fontsize=8.5, bbox=dict(fc="white", ec="none", alpha=0.8))
    ax.set_xlim(lo, 1.0); ax.set_xlabel(XL_FB(L) + T(L, "（≤0.01% 并入最左格）", " (values ≤0.01% in the first bin)")); ax.set_ylabel(T(L, "电子数", "Electrons"))
    ax.set_title(T(L, "辐射比例分布与 6 个分档", "Radiated-fraction distribution and the 6 bins")); save(fig, "brem_frac_dist", L)
fl = facts["brem_bins"]["fraction"]
add("brem_frac_dist",
    f"测试集 {N:,} 个电子在磁铁前真实辐射掉的动量比例（MC 真值，对数横轴），虚线为 6 个分档的边界，格内标出各档电子占比：" + "、".join(f"{FB_LAB[b]} {fl[b]:.1%}" for b in range(nbins)) + f"。中位数仅 {np.median(fb):.2%}，但有 {fl[4] + fl[5]:.1%} 的电子辐射超过 20%。",
    f"True fraction of momentum radiated before the magnet for the {N:,} test electrons (MC truth, logarithmic x axis). Dashed lines are the six bin edges; the share of electrons per bin is printed in each: " + ", ".join(f"{FB_LAB[b]} {fl[b]:.1%}" for b in range(nbins)) + f". The median is only {np.median(fb):.2%}, yet {fl[4] + fl[5]:.1%} of electrons radiate more than 20%.",
    {"fractions": dict(zip(FB_LAB, fl)), "median": float(np.median(fb))}, SRC)

# ------------------------------------------------------------------ 2. bias_vs_brem / res_vs_brem
medb = {k: [float(np.median(R[k][idx == b])) for b in range(nbins)] for k in CODES_BR}
resb = {k: [float(s68(R[k][idx == b])) for b in range(nbins)] for k in CODES_BR}
facts["by_bin_median"] = medb; facts["by_bin_s68"] = resb
for L in ("zh", "en"):
    style.setup(L)
    for fid, D, yl, hl in (("bias_vs_brem", medb, T(L, "响应中位数 pT_修正 / pT_真", "Median response pT_corr / pT_true"), 1.0), ("res_vs_brem", resb, T(L, "该档内 σ68", "σ68 within the bin"), None)):
        fig, ax = plt.subplots(figsize=(7.5, 5.2)); xx = np.arange(nbins)
        for k in CODES_BR:
            ax.plot(xx, D[k], "o-", color=COL[k], lw=2.4 if k == "P5-EC" else 1.4, ms=4, label=lab(k, L))
        if hl:
            ax.axhline(hl, color="k", ls=":", lw=0.9)
        else:
            ax.set_yscale("log")
        ax.set_xticks(xx); ax.set_xticklabels(FB_LAB, fontsize=8.5); ax.set_xlabel(XL_FB(L)); ax.set_ylabel(yl)
        ax.legend(fontsize=7.5, ncol=2); ax.grid(alpha=0.3); save(fig, fid, L)
j0, j5 = 0, nbins - 1
add("bias_vs_brem",
    f"各算法的响应中位数（pT_修正/pT_真）随真实辐射比例分档的变化。默认重建在“>40%”档只有 {medb['RECO'][5]:.3f}，P5-EC 为 {medb['P5-EC'][5]:.3f}；在“<0.5%”档默认重建 {medb['RECO'][0]:.4f}，P5-EC {medb['P5-EC'][0]:.4f}、P5 {medb['P5'][0]:.4f}。",
    f"Median response (pT_corr/pT_true) of each algorithm per bin of the true radiated fraction. In the '>40%' bin the default reco reaches only {medb['RECO'][5]:.3f} while P5-EC reaches {medb['P5-EC'][5]:.3f}; in the '<0.5%' bin the default reco gives {medb['RECO'][0]:.4f}, P5-EC {medb['P5-EC'][0]:.4f} and P5 {medb['P5'][0]:.4f}.",
    {"median_by_bin": medb}, SRC)
add("res_vs_brem",
    f"各算法在每个辐射比例档内部的 σ68（对数纵轴）。无辐射档（<0.5%）P5-EC 为 {resb['P5-EC'][0]:.4f}，默认重建 {resb['RECO'][0]:.4f}；大辐射档（>40%）P5-EC {resb['P5-EC'][5]:.3f}，默认重建 {resb['RECO'][5]:.3f}。",
    f"σ68 of the response inside each radiated-fraction bin (logarithmic y axis). In the no-radiation bin (<0.5%) P5-EC reaches {resb['P5-EC'][0]:.4f} versus {resb['RECO'][0]:.4f} for the default reco; in the largest-radiation bin (>40%) P5-EC gives {resb['P5-EC'][5]:.3f} versus {resb['RECO'][5]:.3f}.",
    {"s68_by_bin": resb}, SRC)

# ------------------------------------------------------------------ 3. resp_by_bin_k
C3 = ["RECO", "T6", "T9", "P5", "P5-EC"]; rb = np.linspace(0.7, 1.3, 121)
facts["resp_by_bin"] = {}
for b in range(nbins):
    m = idx == b; facts["resp_by_bin"][FB_LAB[b]] = {k: {"median": float(np.median(R[k][m])), "s68": float(s68(R[k][m])), "frac_outside_0.7_1.3": float(((R[k][m] < 0.7) | (R[k][m] > 1.3)).mean())} for k in C3}
    facts["resp_by_bin"][FB_LAB[b]]["n"] = int(m.sum())
    for L in ("zh", "en"):
        style.setup(L); fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for k in C3:
            r = R[k][m]; ax.hist(r, bins=rb, weights=np.ones(m.sum()) / m.sum(), histtype="step", color=COL[k], lw=2.2 if k == "P5-EC" else 1.5,
                                 label=f"{lab(k, L)}: " + T(L, "中位数", "median") + f" {np.median(r):.3f}, σ68 {s68(r):.3f}")
        ax.axvline(1, color="k", ls=":", lw=0.9); ax.set_xlim(0.7, 1.3); ax.set_xlabel(T(L, "响应 pT_修正 / pT_真", "Response pT_corr / pT_true")); ax.set_ylabel(T(L, "该档电子占比 / 格", "Fraction of the bin's electrons / bin"))
        ax.set_title(T(L, f"真实辐射比例 {FB_LAB[b]}（{m.sum():,} 个电子）", f"True radiated fraction {FB_LAB[b]} ({m.sum():,} electrons)")); ax.legend(fontsize=8); save(fig, f"resp_by_bin_{b}", L)
    fr_ = facts["resp_by_bin"][FB_LAB[b]]
    add(f"resp_by_bin_{b}",
        f"真实辐射比例 {FB_LAB[b]} 的 {m.sum():,} 个电子（占 {frac_bin[b]:.1%}）的响应分布（范围 0.7–1.3）。默认重建中位数 {fr_['RECO']['median']:.3f}、σ68 {fr_['RECO']['s68']:.3f}；P5-EC 中位数 {fr_['P5-EC']['median']:.3f}、σ68 {fr_['P5-EC']['s68']:.3f}；T9 {fr_['T9']['median']:.3f}/{fr_['T9']['s68']:.3f}。范围外的电子（默认重建 {fr_['RECO']['frac_outside_0.7_1.3']:.1%}）不在图内。",
        f"Response distributions (range 0.7–1.3) for the {m.sum():,} electrons ({frac_bin[b]:.1%} of the sample) whose true radiated fraction is {FB_LAB[b]}. Default reco: median {fr_['RECO']['median']:.3f}, σ68 {fr_['RECO']['s68']:.3f}; P5-EC: median {fr_['P5-EC']['median']:.3f}, σ68 {fr_['P5-EC']['s68']:.3f}; T9: {fr_['T9']['median']:.3f}/{fr_['T9']['s68']:.3f}. Electrons outside the range ({fr_['RECO']['frac_outside_0.7_1.3']:.1%} for the default reco) are not drawn.",
        fr_, SRC)

# ------------------------------------------------------------------ 4. response vs pt / eta / area / nsat
C4 = ["RECO", "T9", "P5", "P5-EC"]
area = np.where(seed_size > 0.1, 2, np.where(seed_size > 0.05, 1, 0))      # 0 Inner (0.0409 m), 1 Middle (0.06124 m), 2 Outer (0.1221 m)
nsb = np.minimum(nsat, 3).astype(int)
def qbins(v, n):
    e = np.quantile(v, np.linspace(0, 1, n + 1)); e[-1] += 1e-9; return np.clip(np.digitize(v, e[1:-1]), 0, n - 1), e
VS = {}
bi, ept = qbins(pt_true, 10); VS["resp_vs_pt"] = (bi, 10, None, "pt_true [GeV]", "p_T(MC) [GeV]", pt_true, ept)
bi, eeta = qbins(eta, 8); VS["resp_vs_eta"] = (bi, 8, None, "eta", "η", eta, eeta)
VS["resp_vs_area"] = (area, 3, [T("zh", "内区", "Inner"), T("zh", "中区", "Middle"), T("zh", "外区", "Outer")], "area", None, None, None)
VS["resp_vs_nsat"] = (nsb, 4, ["0", "1", "2", "≥3"], "nsat", None, None, None)
for fid, (bi, nb, cats, key, xl, xv, edg) in VS.items():
    st = {k: {"median": [float(np.median(R[k][bi == b])) for b in range(nb)], "s68": [float(s68(R[k][bi == b])) for b in range(nb)]} for k in C4}
    cnt = np.bincount(bi, minlength=nb); facts[fid] = {"n_per_bin": cnt.tolist(), "stats": st}
    if xv is not None:
        xc = [float(np.median(xv[bi == b])) for b in range(nb)]; facts[fid]["x_centre"] = xc; facts[fid]["edges"] = edg.tolist()
    for L in ("zh", "en"):
        style.setup(L); fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
        for pi_, (what, yl) in enumerate((("median", T(L, "响应中位数", "Median response")), ("s68", "σ68"))):
            ax = axs[pi_]
            if xv is not None:
                xx = np.array(xc)
            else:
                xx = np.arange(nb)
            for k in C4:
                ax.plot(xx, st[k][what], "o-", color=COL[k], lw=2.4 if k == "P5-EC" else 1.5, ms=4, label=lab(k, L))
            if what == "median":
                ax.axhline(1, color="k", ls=":", lw=0.9)
            if xv is None:
                lbl = cats if fid == "resp_vs_nsat" else [T(L, "内区", "Inner"), T(L, "中区", "Middle"), T(L, "外区", "Outer")]
                if fid == "resp_vs_area":
                    lbl = [f"{l}\n{['0.0409', '0.0612', '0.1221'][i_]} m\n(n={cnt[i_]:,})" for i_, l in enumerate(lbl)]
                else:
                    lbl = [f"{l}\n(n={cnt[i_]:,})" for i_, l in enumerate(lbl)]
                ax.set_xticks(xx); ax.set_xticklabels(lbl, fontsize=8.5)
            ax.set_xlabel({"resp_vs_pt": "pT(MC truth) [GeV]" if L == "en" else "pT（MC 真值）[GeV]", "resp_vs_eta": T(L, "赝快度 η", "Pseudorapidity η"),
                           "resp_vs_area": T(L, "种子 cell（能量最高的 cell）所在 ECAL 区", "ECAL section of the seed cell (highest-energy cell)"),
                           "resp_vs_nsat": T(L, "饱和 cell 个数", "Number of saturated cells")}[fid])
            ax.set_ylabel(yl); ax.grid(alpha=0.3)
            if what == "s68":
                ax.set_yscale("log")
            ax.legend(fontsize=8.5); ax.set_title(T(L, "响应中位数", "Median response") if what == "median" else T(L, "响应 σ68", "Response σ68"))
        save(fig, fid, L)
def rng(a): return f"{min(a):.4f}–{max(a):.4f}"
cap4 = {
 "resp_vs_pt": (f"响应的中位数（左）与 σ68（右）随电子真实 pT 的变化（10 个等统计量分档，pT 约 {ept[0]:.0f}–{ept[-1]:.0f} GeV）。P5-EC 的中位数在 {rng(facts['resp_vs_pt']['stats']['P5-EC']['median'])} 之间，σ68 在 {rng(facts['resp_vs_pt']['stats']['P5-EC']['s68'])} 之间；默认重建 σ68 在 {rng(facts['resp_vs_pt']['stats']['RECO']['s68'])}。",
                f"Median response (left) and σ68 (right) versus true electron pT (10 equal-population bins, pT about {ept[0]:.0f}–{ept[-1]:.0f} GeV). The P5-EC median stays within {rng(facts['resp_vs_pt']['stats']['P5-EC']['median'])} and its σ68 within {rng(facts['resp_vs_pt']['stats']['P5-EC']['s68'])}; the default reco σ68 spans {rng(facts['resp_vs_pt']['stats']['RECO']['s68'])}."),
 "resp_vs_eta": (f"响应的中位数（左）与 σ68（右）随赝快度 η 的变化（8 个等统计量分档）。P5-EC 的 σ68 为 {rng(facts['resp_vs_eta']['stats']['P5-EC']['s68'])}，默认重建为 {rng(facts['resp_vs_eta']['stats']['RECO']['s68'])}。",
                 f"Median response (left) and σ68 (right) versus pseudorapidity η (8 equal-population bins). The P5-EC σ68 is {rng(facts['resp_vs_eta']['stats']['P5-EC']['s68'])}, the default reco {rng(facts['resp_vs_eta']['stats']['RECO']['s68'])}."),
 "resp_vs_area": (f"按种子 cell（能量最高的 cell）所在 ECAL 区分类的响应中位数与 σ68；cell 边长 0.0409/0.0612/0.1221 m 分别对应内区/中区/外区。P5-EC σ68：内区 {facts['resp_vs_area']['stats']['P5-EC']['s68'][0]:.4f}，中区 {facts['resp_vs_area']['stats']['P5-EC']['s68'][1]:.4f}，外区 {facts['resp_vs_area']['stats']['P5-EC']['s68'][2]:.4f}；电子数 {cnt_a if (cnt_a:=facts['resp_vs_area']['n_per_bin']) else ''}。",
                  f"Response median and σ68 by ECAL section of the seed cell (highest-energy cell); cell sizes 0.0409/0.0612/0.1221 m correspond to the inner/middle/outer sections. P5-EC σ68: inner {facts['resp_vs_area']['stats']['P5-EC']['s68'][0]:.4f}, middle {facts['resp_vs_area']['stats']['P5-EC']['s68'][1]:.4f}, outer {facts['resp_vs_area']['stats']['P5-EC']['s68'][2]:.4f}; electrons per section {facts['resp_vs_area']['n_per_bin']}."),
 "resp_vs_nsat": (f"按饱和 cell 个数分类的响应中位数与 σ68（电子数 {facts['resp_vs_nsat']['n_per_bin']}）。P5-EC σ68：{' / '.join(f'{v:.4f}' for v in facts['resp_vs_nsat']['stats']['P5-EC']['s68'])}（0、1、2、≥3 个饱和 cell）；默认重建 {' / '.join(f'{v:.4f}' for v in facts['resp_vs_nsat']['stats']['RECO']['s68'])}。",
                  f"Response median and σ68 by number of saturated cells (electrons per class {facts['resp_vs_nsat']['n_per_bin']}). P5-EC σ68: {' / '.join(f'{v:.4f}' for v in facts['resp_vs_nsat']['stats']['P5-EC']['s68'])} for 0, 1, 2, ≥3 saturated cells; default reco {' / '.join(f'{v:.4f}' for v in facts['resp_vs_nsat']['stats']['RECO']['s68'])}.")}
for fid, (cz, ce) in cap4.items():
    add(fid, cz, ce, facts[fid]["stats"], SRC + "; cell_feats columns 0,12,21")

# ------------------------------------------------------------------ 5. mdn_examples / mdn_components
rs = np.random.default_rng(20261002)
pick = {"nb": np.where(fb < 0.005)[0], "mid": np.where((fb > 0.05) & (fb < 0.15))[0], "big": np.where(fb > 0.30)[0]}
ex = [int(i) for g in ("nb", "mid", "big") for i in rs.choice(pick[g], 3, replace=False)]
pi5, mu5, sg5 = MIX["P5"]; med5 = X["P5"]["pred_median"].astype(np.float64)
facts["mdn_examples"] = [{"idx": i, "fb": float(fb[i]), "y_true": float(y[i]), "P5_median": float(med5[i]), "T6": float(pred["T6"][i]), "pi": pi5[i].tolist(), "mu": mu5[i].tolist(), "sigma": sg5[i].tolist()} for i in ex]
for L in ("zh", "en"):
    style.setup(L); fig, axs = plt.subplots(3, 3, figsize=(13, 10))
    for a, i in zip(axs.ravel(), ex):
        lo = min(y[i], pred["T6"][i], (mu5[i] - 3 * sg5[i]).min()) ; hi = max(y[i], pred["T6"][i], (mu5[i] + 3 * sg5[i]).max()); pad = 0.05 * (hi - lo); xs = np.linspace(lo - pad, hi + pad, 1500)
        comp = pi5[i][:, None] * np.exp(-0.5 * ((xs[None] - mu5[i][:, None]) / sg5[i][:, None]) ** 2) / (sg5[i][:, None] * np.sqrt(2 * np.pi))
        for c_ in range(4):
            a.plot(xs, comp[c_], "--", lw=1.1, color=plt.cm.tab10(c_ + 1))
        a.plot(xs, comp.sum(0), "-", color=COL["P5"], lw=2.2, label=T(L, "P5 混合密度（总和）", "P5 mixture (sum)") if i == ex[0] else None)
        a.axvline(y[i], color="#555555", lw=2.0, label=lab("TRUE", L) if i == ex[0] else None)
        a.axvline(med5[i], color=COL["P5"], ls="-.", lw=1.4, label=T(L, "P5 读出（中位数）", "P5 read-out (median)") if i == ex[0] else None)
        a.axvline(pred["T6"][i], color=COL["T6"], ls=":", lw=2.0, label="T6" + T(L, " 单值预测", " single value") if i == ex[0] else None)
        a.set_title(T(L, f"真实辐射 {fb[i]:.2%}", f"true radiated fraction {fb[i]:.2%}"), fontsize=10); a.set_xlabel("log(pT_true / pT_reco)" if L == "en" else "log(pT_真 / pT_重建)"); a.set_ylabel(T(L, "概率密度", "Density"))
    axs[0, 0].plot([], [], "--", color=plt.cm.tab10(1), label=T(L, "各高斯分量（虚线）", "Components (dashed)")); axs[0, 0].legend(fontsize=7.5)
    save(fig, "mdn_examples", L)
add("mdn_examples",
    f"9 个测试电子（固定种子随机抽取）的 P5 混合密度：第一行无辐射（真实辐射 {', '.join(f'{fb[i]:.1%}' for i in ex[:3])}），第二行中等辐射（{', '.join(f'{fb[i]:.1%}' for i in ex[3:6])}），第三行大辐射（{', '.join(f'{fb[i]:.0%}' for i in ex[6:])}）。虚线为 4 个高斯分量，实线为总和；灰线是真值，点划线是 P5 读出（中位数），紫色点线是 T6 的单值预测。无辐射时分布窄而集中，大辐射时出现宽的多峰结构。",
    f"P5 mixture densities for nine test electrons drawn with a fixed seed: first row without radiation (true radiated fraction {', '.join(f'{fb[i]:.1%}' for i in ex[:3])}), second row moderate ({', '.join(f'{fb[i]:.1%}' for i in ex[3:6])}), third row large ({', '.join(f'{fb[i]:.0%}' for i in ex[6:])}). Dashed lines are the four Gaussian components, the solid line is their sum; the grey line is the truth, the dash-dotted line the P5 read-out (median) and the purple dotted line the single-value T6 prediction. Without radiation the density is narrow and compact; with large radiation it becomes broad and multi-peaked.",
    {"examples": facts["mdn_examples"]}, SRC)

o = np.argsort(mu5, 1); pis = np.take_along_axis(pi5, o, 1); mus = np.take_along_axis(mu5, o, 1); sgs = np.take_along_axis(sg5, o, 1)
facts["mdn_components"] = {"rank_by_mu": {"mean_weight": pis.mean(0).tolist(), "median_mu": np.median(mus, 0).tolist(), "median_sigma": np.median(sgs, 0).tolist(),
                           "frac_weight_gt_0.5": (pis > 0.5).mean(0).tolist()}, "dominant_component_mu_median": float(np.median(mus[np.arange(N), pis.argmax(1)])),
                           "dominant_weight_median": float(np.median(pis.max(1)))}
for L in ("zh", "en"):
    style.setup(L); fig, axs = plt.subplots(1, 3, figsize=(14, 4.6)); cc = plt.cm.viridis(np.linspace(0.05, 0.9, 4))
    for r in range(4):
        axs[0].hist(pis[:, r], bins=np.linspace(0, 1, 51), histtype="step", lw=1.8, color=cc[r], label=T(L, f"第 {r + 1} 个分量（按 μ 升序）", f"component {r + 1} (sorted by μ)"))
        axs[1].hist(mus[:, r], bins=np.linspace(-0.1, 1.0, 111), histtype="step", lw=1.8, color=cc[r], label=T(L, f"第 {r + 1} 个分量", f"component {r + 1}"))
    axs[0].set_yscale("log"); axs[0].set_xlabel(T(L, "分量权重 π", "Component weight π")); axs[0].set_ylabel(T(L, "电子数", "Electrons")); axs[0].legend(fontsize=8)
    axs[1].set_yscale("log"); axs[1].set_xlabel(T(L, "分量中心 μ（log 单位）", "Component mean μ (log units)")); axs[1].set_ylabel(T(L, "电子数", "Electrons")); axs[1].legend(fontsize=8)
    h = axs[2].hist2d(np.clip(mus.ravel(), -0.05, 1.0), np.clip(np.log10(sgs.ravel()), -2.5, 0.0), bins=[80, 80], weights=pis.ravel(), norm=LogNorm(), cmap="viridis")
    axs[2].set_xlabel(T(L, "分量中心 μ（log 单位）", "Component mean μ (log units)")); axs[2].set_ylabel("log10 σ"); plt.colorbar(h[3], ax=axs[2], label=T(L, "权重之和", "Sum of weights"))
    axs[0].set_title(T(L, "权重", "Weights")); axs[1].set_title(T(L, "中心", "Means")); axs[2].set_title(T(L, "中心与宽度（按权重加权）", "Mean vs width (weight-weighted)")); save(fig, "mdn_components", L)
mc = facts["mdn_components"]["rank_by_mu"]
add("mdn_components",
    f"P5 全部 {N:,} 个电子的混合密度参数：权重 π（左）、中心 μ（中）以及按权重加权的 μ–σ 平面（右）；每个电子的 4 个分量按 μ 升序编号。平均权重依次为 {', '.join(f'{v:.3f}' for v in mc['mean_weight'])}，μ 中位数 {', '.join(f'{v:.3f}' for v in mc['median_mu'])}。权重最大的分量的中位权重为 {facts['mdn_components']['dominant_weight_median']:.2f}。",
    f"Mixture parameters of P5 over all {N:,} electrons: weights π (left), means μ (middle) and the weight-weighted μ–σ plane (right); the four components of each electron are numbered by increasing μ. Mean weights are {', '.join(f'{v:.3f}' for v in mc['mean_weight'])} and median means {', '.join(f'{v:.3f}' for v in mc['median_mu'])}. The dominant component has a median weight of {facts['mdn_components']['dominant_weight_median']:.2f}.",
    facts["mdn_components"], SRC)

# ------------------------------------------------------------------ 6. PIT, coverage, keep-best, width-vs-error
CP = ["T9", "P4", "P5"]; lv = np.arange(0.10, 0.9501, 0.05)
cov = {k: [float((np.abs(PIT[k] - 0.5) < l / 2).mean()) for l in lv] for k in CP}
cov68 = {k: float(((PIT[k] > 0.16) & (PIT[k] < 0.84)).mean()) for k in CP}; cov95 = {k: float((np.abs(PIT[k] - 0.5) < 0.475).mean()) for k in CP}
facts["coverage"] = {"levels": lv.tolist(), "actual": cov, "cov68": cov68, "cov95": cov95}
pit_hist = {k: np.histogram(PIT[k], bins=np.linspace(0, 1, 21))[0] / N * 20 for k in CP}; facts["pit_hist_flatness_rms"] = {k: float(np.sqrt(np.mean((pit_hist[k] - 1) ** 2))) for k in CP}
for L in ("zh", "en"):
    style.setup(L); fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for k in ("T9", "P5"):
        ax.stairs(pit_hist[k], np.linspace(0, 1, 21), color=COL[k], lw=2.2, label=f"{k}: " + T(L, "68% 区间覆盖", "68% interval coverage") + f" {cov68[k]:.1%}")
    ax.axhline(1, color="k", ls="--", lw=1); ax.set_xlabel(T(L, "真值在预测分布中的累积概率（PIT）", "Probability integral transform (PIT) of the truth")); ax.set_ylabel(T(L, "相对密度（平坦 = 1）", "Relative density (flat = 1)"))
    ax.set_ylim(0, max(pit_hist["T9"].max(), pit_hist["P5"].max()) * 1.15); ax.legend(fontsize=9); ax.grid(alpha=0.3); save(fig, "pit_P5", L)
add("pit_P5",
    f"P5 与 T9 的 PIT 直方图（真值在各自预测混合分布中的累积概率，20 格）；校准良好的分布应是平坦的（=1）。68% 中心区间的实际覆盖率：P5 {cov68['P5']:.1%}，T9 {cov68['T9']:.1%}；与平坦的 rms 偏差：P5 {facts['pit_hist_flatness_rms']['P5']:.3f}，T9 {facts['pit_hist_flatness_rms']['T9']:.3f}。名义覆盖率以上说明预测区间略偏保守（偏宽）。",
    f"PIT histogram (cumulative probability of the truth in each predicted mixture, 20 bins) for P5 and T9; a calibrated density gives a flat histogram (=1). Actual coverage of the central 68% interval: P5 {cov68['P5']:.1%}, T9 {cov68['T9']:.1%}; rms deviation from flat: P5 {facts['pit_hist_flatness_rms']['P5']:.3f}, T9 {facts['pit_hist_flatness_rms']['T9']:.3f}. Coverage above the nominal value means the predicted intervals are slightly conservative (too wide).",
    {"coverage68": cov68, "pit_rms_from_flat": facts["pit_hist_flatness_rms"]}, SRC)
for L in ("zh", "en"):
    style.setup(L); fig, ax = plt.subplots(figsize=(6.5, 5.2)); ax.plot([0, 1], [0, 1], "k--", lw=1, label=T(L, "理想", "Ideal"))
    for k in CP:
        ax.plot(lv, cov[k], "o-", color=COL[k], ms=4, lw=1.8, label=k)
    ax.set_xlabel(T(L, "名义覆盖率（中心区间）", "Nominal coverage (central interval)")); ax.set_ylabel(T(L, "实际覆盖率", "Actual coverage")); ax.set_xlim(0.05, 1); ax.set_ylim(0.05, 1); ax.legend(fontsize=9); ax.grid(alpha=0.3); save(fig, "coverage", L)
i68 = int(np.argmin(np.abs(lv - 0.70))); i50 = int(np.argmin(np.abs(lv - 0.50)))
add("coverage",
    f"中心预测区间的名义覆盖率（10%–95%）与实际覆盖率。68% 区间（PIT 在 0.16–0.84）的实际覆盖：P5 {cov68['P5']:.1%}、T9 {cov68['T9']:.1%}、P4 {cov68['P4']:.1%}；名义 95% 区间：P5 {cov95['P5']:.1%}、T9 {cov95['T9']:.1%}、P4 {cov95['P4']:.1%}；名义 70%：P5 {cov['P5'][i68]:.1%}。P4 的分布以径迹动量为锚，PIT 相对 log(p_真/p_径迹) 计算。",
    f"Nominal (10%–95%) versus actual coverage of the central predicted intervals. Actual coverage of the 68% interval (PIT in 0.16–0.84): P5 {cov68['P5']:.1%}, T9 {cov68['T9']:.1%}, P4 {cov68['P4']:.1%}; of the nominal 95% interval: P5 {cov95['P5']:.1%}, T9 {cov95['T9']:.1%}, P4 {cov95['P4']:.1%}; nominal 70%: P5 {cov['P5'][i68]:.1%}. P4 is anchored on the track momentum, so its PIT refers to log(p_true/p_trk).",
    facts["coverage"], SRC)

fr = np.arange(0.05, 1.0001, 0.05); KB = ["P5", "P5-EC", "T9"]
srt = {k: np.argsort(Wd[k], kind="stable") for k in KB}
kb = {k: [float(s68(R[k][srt[k][:max(int(round(f * N)), 50)]])) for f in fr] for k in KB}
kb_half = {k: float(s68(R[k][srt[k][:N // 2]])) for k in KB}
rr = np.random.default_rng(1); perm = rr.permutation(N)
kb_rand = [float(s68(R["P5-EC"][perm[:max(int(round(f * N)), 50)]])) for f in fr]
# reference independent of the model width: ranking by the RECO-based |log RECO response| is not available at run time; use the oracle ranking by true |log R| of P5-EC (best possible) as lower bound
orc = np.argsort(np.abs(np.log(R["P5-EC"])), kind="stable"); kb_orc = [float(s68(R["P5-EC"][orc[:max(int(round(f * N)), 50)]])) for f in fr]
facts["keep_best"] = {"fractions": fr.tolist(), "s68": kb, "half": kb_half, "random_P5-EC": kb_rand, "oracle_P5-EC": kb_orc, "RECO_overall": facts["s68_overall"]["RECO"]}
for L in ("zh", "en"):
    style.setup(L); fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for k in KB:
        ax.plot(fr, kb[k], "o-", color=COL[k], ms=3.5, lw=2.2 if k == "P5-EC" else 1.5, label=k + T(L, "：按预测宽度保留最窄的", ": keep the narrowest predicted width"))
    ax.plot(fr, kb_rand, ":", color="0.4", lw=1.6, label=T(L, "参照：随机保留（P5-EC，与预测宽度无关）", "Reference: random keep (P5-EC, independent of the width)"))
    ax.axhline(facts["s68_overall"]["RECO"], color=COL["RECO"], ls="--", lw=1.2, label=T(L, "默认重建（全部电子）", "Default reco (all electrons)"))
    ax.axvline(0.5, color="k", ls=":", lw=0.8); ax.set_yscale("log"); ax.set_xlabel(T(L, "保留的电子比例", "Fraction of electrons kept")); ax.set_ylabel(T(L, "响应 σ68", "Response σ68")); ax.legend(fontsize=7.5); ax.grid(alpha=0.3, which="both"); save(fig, "keep_best", L)
add("keep_best",
    f"按预测不确定度（16–84% 半宽）从小到大保留电子时的响应 σ68。保留最窄的一半电子：T9 {kb_half['T9']:.4f}、P5 {kb_half['P5']:.4f}、P5-EC {kb_half['P5-EC']:.4f}；全部电子分别为 {facts['s68_overall']['T9']:.4f}、{facts['s68_overall']['P5']:.4f}、{facts['s68_overall']['P5-EC']:.4f}。灰色点线是随机保留的参照（与预测宽度无关），蓝色虚线是默认重建的整体 σ68 {facts['s68_overall']['RECO']:.4f}。",
    f"Response σ68 when electrons are kept in order of increasing predicted uncertainty (half of the 16–84% interval). Keeping the narrowest half: T9 {kb_half['T9']:.4f}, P5 {kb_half['P5']:.4f}, P5-EC {kb_half['P5-EC']:.4f}; for all electrons {facts['s68_overall']['T9']:.4f}, {facts['s68_overall']['P5']:.4f}, {facts['s68_overall']['P5-EC']:.4f}. The grey dotted line is the random-keep reference (independent of the predicted width) and the blue dashed line the overall σ68 of the default reco, {facts['s68_overall']['RECO']:.4f}.",
    {"keep_half_s68": kb_half}, SRC)

WE = ["T9", "P5", "P5-EC"]; nbw = 12; wve = {}
for k in WE:
    bi, _ = qbins(Wd[k], nbw); lr = np.log(R[k])
    wve[k] = {"width": [float(np.median(Wd[k][bi == b])) for b in range(nbw)], "err68": [float(np.percentile(np.abs(lr[bi == b]), 68)) for b in range(nbw)], "median_abs": [float(np.median(np.abs(lr[bi == b]))) for b in range(nbw)]}
facts["width_vs_error"] = wve
for L in ("zh", "en"):
    style.setup(L); fig, ax = plt.subplots(figsize=(6.5, 5.2))
    allv = [v for k in WE for v in wve[k]["width"] + wve[k]["err68"]]; lo_, hi_ = min(allv) * 0.8, max(allv) * 1.2; ax.plot([lo_, hi_], [lo_, hi_], "k--", lw=1, label=T(L, "误差 = 预测宽度", "error = predicted width"))
    for k in WE:
        ax.plot(wve[k]["width"], wve[k]["err68"], "o-", color=COL[k], ms=4, lw=1.8, label=k)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(T(L, "预测宽度（16–84% 半宽，log 单位；各档中位数）", "Predicted width (half 16–84% interval, log units; bin median)")); ax.set_ylabel(T(L, "实际 |log R| 的 68% 分位数", "Actual 68th percentile of |log R|")); ax.legend(fontsize=9); ax.grid(alpha=0.3, which="both"); save(fig, "width_vs_error", L)
add("width_vs_error",
    f"预测宽度（12 个等统计量分档，各档中位数）与实际误差 |log R| 的 68% 分位数。虚线为“误差等于预测宽度”。P5 在最窄一档预测宽度 {wve['P5']['width'][0]:.4f}、实际误差 {wve['P5']['err68'][0]:.4f}，最宽一档 {wve['P5']['width'][-1]:.3f} 对 {wve['P5']['err68'][-1]:.3f}；T9 最窄一档 {wve['T9']['width'][0]:.4f} 对 {wve['T9']['err68'][0]:.4f}。",
    f"Predicted width (12 equal-population bins, bin median) versus the actual 68th percentile of |log R|. The dashed line is 'error equals predicted width'. For P5 the narrowest bin has predicted width {wve['P5']['width'][0]:.4f} and actual error {wve['P5']['err68'][0]:.4f}, the widest bin {wve['P5']['width'][-1]:.3f} versus {wve['P5']['err68'][-1]:.3f}; T9 narrowest bin {wve['T9']['width'][0]:.4f} versus {wve['T9']['err68'][0]:.4f}.",
    wve, SRC)

# ------------------------------------------------------------------ 7. calibration
cen = np.r_[wvE.min(), eE, wvE.max()]; cen = 0.5 * (cen[1:] + cen[:-1]); fac = np.exp(cE)
facts["calib_table"] = {"edges_width": eE.tolist(), "offsets_log": cE.tolist(), "factors": fac.tolist(), "bin_centre": cen.tolist(), "n_val": [int(((np.digitize(wvE, eE)) == b).sum()) for b in range(10)], "key": "mean width of the 3 P5 seeds (validation)"}
for L in ("zh", "en"):
    style.setup(L); fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for e in eE:
        ax.axvline(e, color="0.85", lw=0.7)
    ax.plot(cen, fac, "o-", color=COL["P5-EC"], lw=2); ax.axhline(1, color="k", ls=":", lw=0.9); ax.set_xscale("log")
    ax.set_xlabel(T(L, "预测宽度（三种子平均，log 单位；灰线 = 分档边界）", "Predicted width (3-seed mean, log units; grey lines = bin edges)")); ax.set_ylabel(T(L, "乘法因子 exp(−偏移)... 验证集残差中位数的 exp", "Multiplicative factor exp(median validation residual)") if False else T(L, "验证集残差中位数 exp(c)（乘法因子）", "Validation median residual exp(c) (multiplicative factor)"))
    ax.grid(alpha=0.3, which="both"); save(fig, "calib_table", L)
add("calib_table",
    f"P5-EC 的校准表：在验证集上按三种子平均预测宽度的 10 个分位数档，每档取 log 残差中位数 c，图中画 exp(c)；校准时从预测中减去 c。最窄档（宽度 < {eE[0]:.4f}）因子 {fac[0]:.4f}，最宽档（> {eE[-1]:.4f}）因子 {fac[-1]:.4f}；10 档的因子范围 {fac.min():.4f}–{fac.max():.4f}。",
    f"P5-EC calibration table: on the validation set, in 10 quantile bins of the 3-seed mean predicted width, the median log residual c is taken per bin and exp(c) is plotted; calibration subtracts c from the prediction. The narrowest bin (width < {eE[0]:.4f}) has factor {fac[0]:.4f}, the widest (> {eE[-1]:.4f}) {fac[-1]:.4f}; the ten factors span {fac.min():.4f}–{fac.max():.4f}.",
    facts["calib_table"], SRC + "; val_pred.npz")

ib_t = np.digitize(wtE, eE); ce_before = [float(np.median(R["P5-E"][ib_t == b])) for b in range(10)]; ce_after = [float(np.median(R["P5-EC"][ib_t == b])) for b in range(10)]
ce_x = [float(np.median(wtE[ib_t == b])) for b in range(10)]; s_before = [float(s68(R["P5-E"][ib_t == b])) for b in range(10)]; s_after = [float(s68(R["P5-EC"][ib_t == b])) for b in range(10)]
facts["calib_effect"] = {"width_centre": ce_x, "median_before": ce_before, "median_after": ce_after, "s68_before": s_before, "s68_after": s_after, "overall_median_before": float(np.median(R["P5-E"])), "overall_median_after": float(np.median(R["P5-EC"]))}
for L in ("zh", "en"):
    style.setup(L); fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(ce_x, ce_before, "o-", color=COL["P5-E"], label=T(L, "校准前（P5-E，三种子集成）", "Before (P5-E, 3-seed ensemble)")); ax.plot(ce_x, ce_after, "s-", color=COL["P5-EC"], lw=2.2, label=T(L, "校准后（P5-EC）", "After (P5-EC)"))
    ax.axhline(1, color="k", ls=":", lw=0.9); ax.set_xscale("log"); ax.set_xlabel(T(L, "预测宽度（测试集各档中位数，log 单位）", "Predicted width (test-set bin median, log units)")); ax.set_ylabel(T(L, "响应中位数", "Median response")); ax.legend(fontsize=9); ax.grid(alpha=0.3, which="both"); save(fig, "calib_effect", L)
add("calib_effect",
    f"测试集上按（验证集定下的）预测宽度分档的响应中位数，校准前（P5-E）与校准后（P5-EC）。校准前最窄一档为 {ce_before[0]:.4f}，校准后 {ce_after[0]:.4f}；10 档与 1 的最大偏差从 {max(abs(np.array(ce_before) - 1)):.4f} 降到 {max(abs(np.array(ce_after) - 1)):.4f}；总体中位数 {np.median(R['P5-E']):.4f} → {np.median(R['P5-EC']):.4f}。",
    f"Median response in the (validation-defined) predicted-width bins on the test set, before (P5-E) and after (P5-EC) calibration. The narrowest bin goes from {ce_before[0]:.4f} to {ce_after[0]:.4f}; the largest deviation from 1 over the ten bins falls from {max(abs(np.array(ce_before) - 1)):.4f} to {max(abs(np.array(ce_after) - 1)):.4f}; the overall median goes {np.median(R['P5-E']):.4f} → {np.median(R['P5-EC']):.4f}.",
    facts["calib_effect"], SRC)

CN = ["P5", "P5-E", "P5-EC"]; nbr = np.linspace(0.9, 1.1, 101)
facts["nobrem"] = {"n": int(spike.sum()), "fraction": float(spike.mean()), **{k: {"median": float(np.median(R[k][spike])), "s68": float(s68(R[k][spike]))} for k in CN + ["RECO"]}}
for L in ("zh", "en"):
    style.setup(L); fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for k in CN:
        r = R[k][spike]; ax.hist(r, bins=nbr, histtype="step", color=COL[k], lw=2.2 if k == "P5-EC" else 1.5, label=f"{k}: " + T(L, "中位数", "median") + f" {np.median(r):.4f}, σ68 {s68(r):.4f}")
    ax.axvline(1, color="k", ls=":", lw=0.9); ax.set_xlim(0.9, 1.1); ax.set_xlabel(T(L, "响应 pT_修正 / pT_真", "Response pT_corr / pT_true")); ax.set_ylabel(T(L, "电子数", "Electrons"))
    ax.set_title(T(L, f"无辐射子集（|pT_径迹/pT_真 − 1| < 0.03，{spike.sum():,} 个电子）", f"No-brem subset (|pT_trk/pT_true − 1| < 0.03, {spike.sum():,} electrons)"), fontsize=10); ax.legend(fontsize=8.5); save(fig, "nobrem_bias", L)
nb_ = facts["nobrem"]
add("nobrem_bias",
    f"无辐射子集（|pT_径迹/pT_真−1|<0.03，{spike.sum():,} 个电子，占 {spike.mean():.1%}）的响应分布。中位数：P5 {nb_['P5']['median']:.4f}、P5-E {nb_['P5-E']['median']:.4f}、P5-EC {nb_['P5-EC']['median']:.4f}（默认重建 {nb_['RECO']['median']:.4f}）；σ68 依次 {nb_['P5']['s68']:.4f}、{nb_['P5-E']['s68']:.4f}、{nb_['P5-EC']['s68']:.4f}。集成与校准只能消掉一部分残余偏高。",
    f"Response distributions of the no-brem subset (|pT_trk/pT_true−1|<0.03, {spike.sum():,} electrons, {spike.mean():.1%} of the sample). Medians: P5 {nb_['P5']['median']:.4f}, P5-E {nb_['P5-E']['median']:.4f}, P5-EC {nb_['P5-EC']['median']:.4f} (default reco {nb_['RECO']['median']:.4f}); σ68 {nb_['P5']['s68']:.4f}, {nb_['P5-E']['s68']:.4f}, {nb_['P5-EC']['s68']:.4f}. Ensemble and calibration remove only part of the residual offset.",
    nb_, SRC)

# ------------------------------------------------------------------ 8. seeds
sd_pred = [s["pred"].astype(np.float64) for s in SD]; sd_names = ["seed 42", "seed 7", "seed 123"]
corr = {"7_vs_42": float(np.corrcoef(sd_pred[1], sd_pred[0])[0, 1]), "123_vs_42": float(np.corrcoef(sd_pred[2], sd_pred[0])[0, 1]), "7_vs_123": float(np.corrcoef(sd_pred[1], sd_pred[2])[0, 1])}
corr_res = {"7_vs_42": float(np.corrcoef(sd_pred[1] - y, sd_pred[0] - y)[0, 1]), "123_vs_42": float(np.corrcoef(sd_pred[2] - y, sd_pred[0] - y)[0, 1])}
facts["seeds_corr_pred"] = corr; facts["seeds_corr_residual"] = corr_res
lim = np.percentile(sd_pred[0], [0.2, 99.8])
for L in ("zh", "en"):
    style.setup(L); fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    for a, (j, nm) in zip(axs, ((1, "7"), (2, "123"))):
        h = a.hist2d(sd_pred[0], sd_pred[j], bins=120, range=[lim, lim], norm=LogNorm(), cmap="viridis"); a.plot(lim, lim, "w--", lw=0.8)
        a.set_xlabel(T(L, "种子 42 的 log 预测 log(pT_修正/pT_重建)", "Seed-42 log prediction log(pT_corr/pT_reco)")); a.set_ylabel(T(L, f"种子 {nm} 的 log 预测", f"Seed-{nm} log prediction")); a.set_title(T(L, f"种子 {nm} 对种子 42：相关系数 ρ = {corr[nm + '_vs_42']:.4f}", f"Seed {nm} vs seed 42: correlation ρ = {corr[nm + '_vs_42']:.4f}"), fontsize=10)
        plt.colorbar(h[3], ax=a, label=T(L, "电子数", "Electrons"))
    save(fig, "seeds_scatter", L)
add("seeds_scatter",
    f"P5 不同种子的逐电子 log 预测对比（二维直方图，对数色标）：种子 7 对种子 42 的相关系数 {corr['7_vs_42']:.4f}，种子 123 对种子 42 为 {corr['123_vs_42']:.4f}。因预测本身随辐射量变化范围很大，相关系数很高；预测的残差（预测−真值）之间的相关系数只有 {corr_res['7_vs_42']:.3f} 和 {corr_res['123_vs_42']:.3f}，所以平均三个种子可以降低噪声。",
    f"Per-electron log predictions of different P5 seeds (2D histogram, logarithmic colour scale): seed 7 against seed 42 has correlation {corr['7_vs_42']:.4f}, seed 123 against seed 42 {corr['123_vs_42']:.4f}. Because the predictions span a large range with the radiated amount, the correlation is very high; the correlation between the residuals (prediction − truth) is only {corr_res['7_vs_42']:.3f} and {corr_res['123_vs_42']:.3f}, which is why averaging the three seeds reduces noise.",
    {"corr_pred": corr, "corr_residual": corr_res}, SRC)

SS = [("P5 (seed 42)", "P5-s42", "P5"), ("P5 (seed 7)", "P5-s7", "P5-s7"), ("P5 (seed 123)", "P5-s123", "P5-s123"), ("P5-E", "P5-E", "P5-E"), ("P5-EC", "P5-EC", "P5-EC")]
rb_ = np.random.default_rng(0); bidx = [rb_.integers(0, N, N) for _ in range(400)]
s68_val = {k: float(s68(R[k])) for _, k, _ in SS}; s68_err = {k: float(np.std([s68(R[k][i]) for i in bidx])) for _, k, _ in SS}
facts["seeds_s68"] = {"s68": s68_val, "bootstrap_err_n400": s68_err, "seed_std": float(np.std([s68_val["P5-s42"], s68_val["P5-s7"], s68_val["P5-s123"]], ddof=1))}
for L in ("zh", "en"):
    style.setup(L); fig, ax = plt.subplots(figsize=(7.5, 4.8)); xs = np.arange(len(SS)); cols = [COL[c] for _, _, c in SS]
    ax.bar(xs, [s68_val[k] for _, k, _ in SS], yerr=[s68_err[k] for _, k, _ in SS], color=cols, capsize=4, edgecolor="k", lw=0.6)
    for xi, (_, k, _) in zip(xs, SS):
        ax.text(xi, s68_val[k] + s68_err[k] + 0.0003, f"{s68_val[k]:.4f}", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels([T(L, "种子 42 (P5)", "seed 42 (P5)"), T(L, "种子 7", "seed 7"), T(L, "种子 123", "seed 123"), T(L, "三种子集成\nP5-E", "3-seed ensemble\nP5-E"), T(L, "集成 + 校准\nP5-EC", "ensemble + calibr.\nP5-EC")], fontsize=8.5)
    ax.set_ylim(min(s68_val.values()) * 0.9, max(s68_val.values()) * 1.04); ax.set_ylabel(T(L, "响应 σ68（误差棒：自助法 n=400）", "Response σ68 (error bars: bootstrap n=400)")); ax.grid(alpha=0.3, axis="y"); save(fig, "seeds_s68", L)
ss = facts["seeds_s68"]
add("seeds_s68",
    f"P5 三个种子、三种子集成（P5-E）以及集成加校准（P5-EC）的响应 σ68，误差棒为 400 次自助法重采样的标准差。种子 42/7/123：{ss['s68']['P5-s42']:.4f}/{ss['s68']['P5-s7']:.4f}/{ss['s68']['P5-s123']:.4f}（种子间标准差 {ss['seed_std']:.4f}），P5-E {ss['s68']['P5-E']:.4f}，P5-EC {ss['s68']['P5-EC']:.4f}（统计误差约 {ss['bootstrap_err_n400']['P5-EC']:.4f}）。",
    f"Response σ68 of the three P5 seeds, the three-seed ensemble (P5-E) and the ensemble with calibration (P5-EC); error bars are the standard deviation of 400 bootstrap resamplings. Seeds 42/7/123: {ss['s68']['P5-s42']:.4f}/{ss['s68']['P5-s7']:.4f}/{ss['s68']['P5-s123']:.4f} (seed-to-seed standard deviation {ss['seed_std']:.4f}), P5-E {ss['s68']['P5-E']:.4f}, P5-EC {ss['s68']['P5-EC']:.4f} (statistical error about {ss['bootstrap_err_n400']['P5-EC']:.4f}).",
    ss, SRC)

# ------------------------------------------------------------------ 9. P4 specifics
h4 = json.load(open(os.path.join(RUNS, "pf_mdn_trk", "history.json"))); mu0, sig0 = h4["mu0"], h4["sig0"]
pi0 = X["P4"]["pi0"].astype(np.float64); pnb4 = X["P4"]["prob_nobrem"].astype(np.float64)
def roc(s, lab_):
    o = np.argsort(-s, kind="stable"); l = lab_[o]; tp = np.cumsum(l); fp = np.cumsum(~l); return np.r_[0, fp / fp[-1]], np.r_[0, tp / tp[-1]]
def auc(s, lab_):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = lab_.sum(); n0 = len(s) - n1; return float((r[lab_].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
auc_pi0, auc_pnb = auc(pi0, spike), auc(pnb4, spike); fpr, tpr = roc(pi0, spike); fpr2, tpr2 = roc(pnb4, spike)
ut = X["P4"]["target_trk"].astype(np.float64)
facts["p4"] = {"mu0": mu0, "sigma0": sig0, "auc_pi0": auc_pi0, "auc_prob_nobrem": auc_pnb, "pi0_median_nobrem": float(np.median(pi0[spike])), "pi0_median_brem": float(np.median(pi0[~spike])),
               "pi0_mean_nobrem": float(pi0[spike].mean()), "pi0_mean_brem": float(pi0[~spike].mean()), "nobrem_fraction": float(spike.mean()), "u_trk_nobrem_median": float(np.median(ut[spike])), "u_trk_nobrem_s68": float(s68(ut[spike])),
               "eff_at_pi0_gt_0.5": float((pi0[spike] > 0.5).mean()), "mistag_at_pi0_gt_0.5": float((pi0[~spike] > 0.5).mean())}
for L in ("zh", "en"):
    style.setup(L); fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.6)); b = np.linspace(0, 1, 41)
    ax = axs[0]; ax.hist(pi0[spike], bins=b, histtype="step", lw=2, color="#2ca02c", label=T(L, f"真无辐射（{spike.mean():.0%}）", f"true no-brem ({spike.mean():.0%})")); ax.hist(pi0[~spike], bins=b, histtype="step", lw=2, color="#d62728", label=T(L, "有辐射", "brem"))
    ax.set_yscale("log"); ax.set_xlabel(T(L, "P4 固定分量权重 π0 = P(无辐射)", "P4 pinned-component weight π0 = P(no brem)")); ax.set_ylabel(T(L, "电子数", "Electrons")); ax.legend(fontsize=9)
    ax = axs[1]; ax.plot(fpr, tpr, color=COL["P4"], lw=2, label=f"π0: AUC = {auc_pi0:.4f}"); ax.plot(fpr2, tpr2, color="k", ls="--", lw=1.3, label=T(L, f"窗内概率质量: AUC = {auc_pnb:.4f}", f"window mass: AUC = {auc_pnb:.4f}")); ax.plot([0, 1], [0, 1], ":", color="0.6")
    ax.set_xlabel(T(L, "误判率（有辐射被判为无辐射）", "False-positive rate (brem tagged as no-brem)")); ax.set_ylabel(T(L, "效率（无辐射被判为无辐射）", "Efficiency (no-brem tagged as no-brem)")); ax.legend(fontsize=9, loc="lower right"); ax.grid(alpha=0.3)
    ax = axs[2]; bb = np.linspace(-0.08, 0.1, 120); ax.hist(ut[spike], bins=bb, color="#bbbbbb", edgecolor="k", lw=0.4, label=T(L, "无辐射电子", "no-brem electrons"))
    xg = 0.5 * (bb[1:] + bb[:-1]); ax.plot(xg, pi0[spike].sum() * (bb[1] - bb[0]) * np.exp(-0.5 * ((xg - mu0) / sig0) ** 2) / (sig0 * np.sqrt(2 * np.pi)), color=COL["P4"], lw=2, label=T(L, f"固定分量 μ0 = {mu0:+.4f}, σ0 = {sig0:.4f}", f"pinned component μ0 = {mu0:+.4f}, σ0 = {sig0:.4f}"))
    ax.set_xlabel("u = log(p_true / p_trk)" if L == "en" else "u = log(p_真 / p_径迹)"); ax.set_ylabel(T(L, "电子数", "Electrons")); ax.legend(fontsize=8.5); save(fig, "p4_pi0", L)
f4_ = facts["p4"]
add("p4_pi0",
    f"P4 的“无辐射”固定分量。左：π0 的分布，真无辐射电子的中位数 {f4_['pi0_median_nobrem']:.3f}，有辐射电子 {f4_['pi0_median_brem']:.3f}。中：以 π0 为判别量的 ROC，AUC = {auc_pi0:.4f}（用分布落在径迹窗内的概率质量为 {auc_pnb:.4f}）。右：无辐射电子的 u = log(p_真/p_径迹) 与固定高斯，μ0 = {mu0:+.4f}、σ0 = {sig0:.4f}（即径迹动量分辨率约 {sig0:.1%}）。",
    f"The pinned 'no radiation' component of P4. Left: distribution of π0, with median {f4_['pi0_median_nobrem']:.3f} for true no-brem electrons and {f4_['pi0_median_brem']:.3f} for radiating ones. Middle: ROC curve using π0 as the discriminant, AUC = {auc_pi0:.4f} ({auc_pnb:.4f} with the mixture mass inside the track window). Right: u = log(p_true/p_trk) of no-brem electrons with the pinned Gaussian, μ0 = {mu0:+.4f}, σ0 = {sig0:.4f} (a track momentum resolution of about {sig0:.1%}).",
    f4_, SRC + "; runs_v2/pf_mdn_trk/history.json (mu0, sig0)")

# ------------------------------------------------------------------ 10. gate_T8
t8 = X["T8"]; pg = t8["prob_nobrem"].astype(np.float64); gc = json.load(open(os.path.join(RUNS, "trk_T8_gate_big", "history.json")))["gate_choice"]; thr = gc["thr"]; gated = pg > thr
auc_t8 = auc(pg, spike)
facts["gate_T8"] = {"thr": thr, "gated_fraction": float(gated.mean()), "purity": float(spike[gated].mean()), "efficiency_of_nobrem": float(gated[spike].mean()), "auc": auc_t8, "gate_choice_val": gc,
                    "s68_gated_T8": float(s68(R["T8"][gated])), "s68_gated_RECO": float(s68(R["RECO"][gated])), "median_gated_T8": float(np.median(R["T8"][gated])), "median_gated_RECO": float(np.median(R["RECO"][gated])),
                    "s68_notgated_T8": float(s68(R["T8"][~gated])), "s68_notgated_RECO": float(s68(R["RECO"][~gated])), "s68_all_T8": float(s68(R["T8"]))}
g = facts["gate_T8"]
for L in ("zh", "en"):
    style.setup(L); fig, axs = plt.subplots(1, 2, figsize=(13, 4.8)); b = np.linspace(0, 1, 41)
    ax = axs[0]; ax.hist(pg[spike], bins=b, histtype="step", lw=2, color="#2ca02c", label=T(L, f"真无辐射（{spike.mean():.0%}）", f"true no-brem ({spike.mean():.0%})")); ax.hist(pg[~spike], bins=b, histtype="step", lw=2, color="#d62728", label=T(L, "有辐射", "brem"))
    ax.axvline(thr, color="k", ls="--", lw=1.2, label=T(L, f"阈值 {thr}：分流 {g['gated_fraction']:.1%}，纯度 {g['purity']:.1%}", f"threshold {thr}: routed {g['gated_fraction']:.1%}, purity {g['purity']:.1%}"))
    ax.set_yscale("log"); ax.set_xlabel(T(L, "T8 分类头 P(无辐射)", "T8 classifier P(no brem)")); ax.set_ylabel(T(L, "电子数", "Electrons")); ax.legend(fontsize=9)
    ax = axs[1]; rb2 = np.linspace(0.8, 1.2, 121)
    for k in ("RECO", "T8"):
        r = R[k][gated]; ax.hist(r, bins=rb2, histtype="step", lw=2, color=COL[k], label=f"{lab(k, L)}: " + T(L, "中位数", "median") + f" {np.median(r):.4f}, σ68 {s68(r):.4f}")
    ax.axvline(1, color="k", ls=":", lw=0.9); ax.set_xlabel(T(L, "响应 pT_修正 / pT_真", "Response pT_corr / pT_true")); ax.set_ylabel(T(L, "电子数", "Electrons")); ax.set_title(T(L, f"被分流到径迹的电子（{gated.sum():,} 个）", f"Electrons routed to the track ({gated.sum():,})"), fontsize=10); ax.legend(fontsize=9); save(fig, "gate_T8", L)
add("gate_T8",
    f"T8 门控分类头的 P(无辐射) 分布（左，对数纵轴）与被分流到径迹的电子的响应（右）。验证集上选定的阈值 {thr}；测试集上 {g['gated_fraction']:.1%} 的电子被分流，其中真无辐射的占 {g['purity']:.1%}（无辐射电子的分流效率 {g['efficiency_of_nobrem']:.1%}，AUC {auc_t8:.4f}）。被分流电子的 σ68：T8 {g['s68_gated_T8']:.4f}，默认重建 {g['s68_gated_RECO']:.4f}。",
    f"Distribution of the T8 gate classifier P(no brem) (left, logarithmic y axis) and the response of the electrons routed to the track (right). The threshold {thr} is the one chosen on the validation set; on the test set {g['gated_fraction']:.1%} of the electrons are routed, of which {g['purity']:.1%} are truly without radiation (routing efficiency of no-brem electrons {g['efficiency_of_nobrem']:.1%}, AUC {auc_t8:.4f}). σ68 of the routed electrons: T8 {g['s68_gated_T8']:.4f}, default reco {g['s68_gated_RECO']:.4f}.",
    g, SRC + "; runs_v2/trk_T8_gate_big/history.json (gate_choice)")

# ------------------------------------------------------------------ write
json.dump(man, open(os.path.join(BUILD, "figures", "manifest_B.json"), "w"), indent=1, ensure_ascii=False)
facts["cross_checks"] = {"T9_keep_best_half_s68": kb_half["T9"], "P5_cov68": cov68["P5"], "P5-EC_s68": facts["s68_overall"]["P5-EC"], "P4_mu0": mu0, "P4_sigma0": sig0}
json.dump(facts, open(os.path.join(BUILD, "facts_B.json"), "w"), indent=1, ensure_ascii=False, default=float)
print("figures:", len(man) * 2, "entries", len(man)); print(facts["cross_checks"]); print("runtime", round(time.time() - t0), "s")
