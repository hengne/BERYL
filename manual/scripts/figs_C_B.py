# Author: Hengne Li <Hengne.Li@cern.ch>
"""Agent C, group B: ADC saturation figures (sat_adc, sat_frac_energy, sat_hidden, sat_control, desat_cell, desat_lateral, win_tokens)."""
import time
from figs_C_common import *
from evaluate import mee, fit_peak
from pf_page import metrics
SRC = "figs_C_B.py; ROOT/data_v4/{test,pf_test}.npz, ROOT/data_v5/{win_test,desat_test}.npz, ROOT/data_v3/{test,pf_test}.npz, ROOT/runs_v2/{pf_big,pf_small,pf_small_unsat}/test_pred.npz"
ADC_SAT = 3839.0
GREY = "#7f7f7f"


def med_s(a):
    return float(np.median(a)), float(s68(a))


def main():
    t = load_test(); d = t["d"]; meta = t["meta"]; y = t["y"]
    cf, cm = d["cell_feats"].astype(np.float64), d["cell_mask"]
    pf = np.load(os.path.join(D4, "pf_test.npz")); we, wu = pf["w_e"].astype(np.float64), pf["w_up"].astype(np.float64)
    e_ = cf[:, :, 0]; adc = cf[:, :, 11] * 1000; sat = (cf[:, :, 12] > 0.5) & cm
    p3 = load_run("pf_big", meta); E_up = p3["E_up_true"].astype(np.float64); p_true = t["p_true"]
    F = {}
    # ------------------------------------------------------------------ sat_adc
    a = adc[cm]; nsat_cells = int((a >= ADC_SAT).sum())
    F["sat_adc"] = {"n_cells": int(cm.sum()), "n_saturated_cells": nsat_cells, "frac_saturated": float(nsat_cells / cm.sum()), "adc_max": float(a.max()), "adc_min": float(a.min()),
                    "n_cells_above_3839": int((a > ADC_SAT).sum()), "electrons_with_sat_cell": float((sat.sum(1) > 0).mean()), "mean_sat_cells_per_electron": float(sat.sum(1).mean()),
                    "leading_cell_saturated_frac": float(sat[:, 0].mean()), "adc_median": float(np.median(a))}

    def f_adc(lang):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.8)); ax = axs[0]
        b = np.arange(-10, 3880, 20); ax.hist(a, bins=b, color="#4c72b0"); ax.set_yscale("log"); ax.axvline(ADC_SAT, color="#d62728", ls="--", lw=1)
        ax.text(ADC_SAT - 60, ax.get_ylim()[1] * 0.35, T(lang, f"饱和值 {ADC_SAT:.0f}", f"saturation {ADC_SAT:.0f}"), color="#d62728", ha="right", fontsize=10)
        ax.set_xlabel("ADC"); ax.set_ylabel(T(lang, "cell 数（对数）", "Cells (log scale)")); ax.set_title(T(lang, "全部 cell 的 ADC 分布", "ADC of all cells")); ax.grid(alpha=0.25)
        ax = axs[1]; b = np.arange(3700, 3845, 5); ax.hist(a[a >= 3700], bins=b, color="#4c72b0"); ax.set_yscale("log"); ax.axvline(ADC_SAT, color="#d62728", ls="--", lw=1)
        ax.set_xlabel("ADC"); ax.set_ylabel(T(lang, "cell 数（对数）", "Cells (log scale)")); ax.grid(alpha=0.25)
        ax.set_title(T(lang, f"放大：所有 {nsat_cells:,} 个饱和 cell 的读数都恰为 {ADC_SAT:.0f}", f"Zoom: all {nsat_cells:,} saturated cells read exactly {ADC_SAT:.0f}"), fontsize=10.5)
        save(fig, "sat_adc", lang)
    per_lang(f_adc); q = F["sat_adc"]
    register("sat_adc",
             f"测试电子全部 {q['n_cells']:,} 个 cell 的 ADC 分布（左，对数纵轴）和 3839 附近的放大（右）。ADC 在 {ADC_SAT:.0f} 处截断，{q['frac_saturated']:.1%} 的 cell（{q['n_saturated_cells']:,} 个）落在这个尖峰上；{q['electrons_with_sat_cell']:.1%} 的电子至少有一个饱和 cell，最亮 cell 饱和的电子占 {q['leading_cell_saturated_frac']:.1%}。",
             f"ADC distribution of all {q['n_cells']:,} cells of the test electrons (left, log scale) and a zoom around 3839 (right). The ADC is clipped at {ADC_SAT:.0f}: {q['frac_saturated']:.1%} of the cells ({q['n_saturated_cells']:,}) sit exactly on this spike; {q['electrons_with_sat_cell']:.1%} of the electrons have at least one saturated cell and for {q['leading_cell_saturated_frac']:.1%} the brightest cell is saturated.",
             F["sat_adc"], SRC)
    # ------------------------------------------------------------------ sat_frac_energy / sat_hidden
    tot = (we * cm).sum(1); in_sat = (we * sat).sum(1); ok = tot > 0; fr_e = in_sat[ok] / tot[ok]
    hidden = (np.maximum(we - e_, 0) * sat).sum(1); hid_pt = hidden / p_true; readsum = (e_ * cm).sum(1); hid_rd = hidden / np.maximum(readsum, 1e-6)
    hasb = (E_up > 0.03 * p_true) & (wu.sum(1) > 0.5); tu = wu.sum(1); fr_g = ((wu * sat).sum(1) / np.maximum(tu, 1e-6))[hasb]
    ok_up = tu > 0; fr_g_all = ((wu * sat).sum(1))[ok_up] / tu[ok_up]
    F["sat_energy"] = {"n_electrons": int(cm.shape[0]), "median_true_deposit_share_in_sat_cells": float(np.median(fr_e)), "median_true_in_sat_over_ptrue": float(np.median(in_sat / p_true)),
                       "median_hidden_over_ptrue": float(np.median(hid_pt)), "mean_hidden_over_ptrue": float(hid_pt.mean()), "median_hidden_over_readout_cellsum": float(np.median(hid_rd)),
                       "p16_p84_hidden_over_readout": [float(np.percentile(hid_rd, 16)), float(np.percentile(hid_rd, 84))],
                       "median_readout_cellsum_over_ptrue": float(np.median(readsum / p_true)), "median_true_cellsum_over_ptrue": float(np.median(tot / p_true)),
                       "photon_share_in_sat_median_brem_gt3pct": float(np.median(fr_g)), "n_electrons_brem_gt3pct": int(hasb.sum()), "frac_electrons_brem_gt3pct": float(hasb.mean()),
                       "photon_share_in_sat_median_all_with_photon_deposit": float(np.median(fr_g_all)), "frac_electrons_with_photon_deposit_in_cells": float(ok_up.mean()),
                       "note": "the 46 % check value is hidden energy / p_true; the share of the true deposit sitting in saturated cells is larger (second field)"}
    G = F["sat_energy"]

    def f_frac(lang):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.8)); b = np.linspace(0, 1.0001, 51)
        ax = axs[0]
        ax.hist(fr_e, bins=b, color="#4c72b0", alpha=0.85, label=T(lang, f"电子真值沉积落在饱和 cell 的份额（中位数 {np.median(fr_e):.0%}）", f"share of the electron's true deposit in saturated cells (median {np.median(fr_e):.0%})"))
        ax.set_xlabel(T(lang, "饱和 cell 中的能量份额", "Energy share in saturated cells")); ax.set_ylabel(T(lang, "电子数", "Electrons")); ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.25)
        ax.set_title(T(lang, "电子自身能量", "Electron energy"))
        ax = axs[1]
        ax.hist(fr_g, bins=b, color=COL["P5"], alpha=0.8, label=T(lang, f"磁铁前光子能量落在饱和 cell 的份额（中位数 {np.median(fr_g):.0%}）", f"share of the before-magnet photon energy in saturated cells (median {np.median(fr_g):.0%})"))
        ax.set_xlabel(T(lang, "饱和 cell 中的能量份额", "Energy share in saturated cells")); ax.set_ylabel(T(lang, "电子数", "Electrons")); ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.25)
        ax.set_title(T(lang, f"磁铁前辐射 > 3 % p 的电子（{hasb.sum():,} 个）", f"Electrons with before-magnet radiation > 3 % of p ({hasb.sum():,})"))
        save(fig, "sat_frac_energy", lang)
    per_lang(f_frac)
    register("sat_frac_energy",
             f"左：每个电子的真值能量沉积中落在饱和 cell 的份额，中位数 {G['median_true_deposit_share_in_sat_cells']:.0%}。右：磁铁前辐射超过 3 % p 的 {G['n_electrons_brem_gt3pct']:,} 个电子中，光子能量落在饱和 cell 的份额，中位数 {G['photon_share_in_sat_median_brem_gt3pct']:.0%}。无论电子自身还是辐射光子，大部分能量都在被截断的 cell 里。",
             f"Left: share of each electron's true energy deposit that lies in saturated cells, median {G['median_true_deposit_share_in_sat_cells']:.0%}. Right: for the {G['n_electrons_brem_gt3pct']:,} electrons that radiate more than 3 % of p before the magnet, the share of the photon energy that lies in saturated cells, median {G['photon_share_in_sat_median_brem_gt3pct']:.0%}. For both the electron and its photons most of the energy sits in clipped cells.",
             {k: G[k] for k in ("median_true_deposit_share_in_sat_cells", "photon_share_in_sat_median_brem_gt3pct", "n_electrons_brem_gt3pct")}, SRC)

    def f_hid(lang):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.8)); ax = axs[0]
        ax.hist(np.clip(hid_rd, 0, 3), bins=np.linspace(0, 3, 61), color="#4c72b0", alpha=0.9)
        ax.axvline(np.median(hid_rd), color="#d62728", ls="--", lw=1.2, label=T(lang, f"中位数 {np.median(hid_rd):.2f}", f"median {np.median(hid_rd):.2f}"))
        ax.set_xlabel(T(lang, "隐藏能量 / cell 读数之和", "Hidden energy / sum of cell read-outs")); ax.set_ylabel(T(lang, "电子数", "Electrons")); ax.legend(fontsize=9); ax.grid(alpha=0.25)
        ax.set_title(T(lang, "隐藏能量 = 饱和 cell 中（真值 − 截断读数）", "Hidden energy = (truth − clipped read-out) in saturated cells"), fontsize=10.5)
        ax = axs[1]
        ax.hist(np.clip(hid_pt, 0, 1.5), bins=np.linspace(0, 1.5, 61), color="#55a868", alpha=0.9)
        ax.axvline(np.median(hid_pt), color="#d62728", ls="--", lw=1.2, label=T(lang, f"中位数 {np.median(hid_pt):.0%}", f"median {np.median(hid_pt):.0%}"))
        ax.set_xlabel(T(lang, "隐藏能量 / 电子真值动量 p", "Hidden energy / true electron momentum p")); ax.set_ylabel(T(lang, "电子数", "Electrons")); ax.legend(fontsize=9); ax.grid(alpha=0.25)
        ax.set_title(T(lang, "相对真值动量", "Relative to the true momentum"), fontsize=10.5)
        save(fig, "sat_hidden", lang)
    per_lang(f_hid)
    register("sat_hidden",
             f"饱和造成的隐藏能量（饱和 cell 里真值减截断读数）。左：相对该电子所有 cell 读数之和，中位数 {G['median_hidden_over_readout_cellsum']:.2f}（16–84 % 范围 {G['p16_p84_hidden_over_readout'][0]:.2f}–{G['p16_p84_hidden_over_readout'][1]:.2f}）；右：相对真值动量 p，中位数 {G['median_hidden_over_ptrue']:.0%}。也就是说读数之和平均只看到一半多一点的能量。",
             f"Energy hidden by saturation (truth minus clipped read-out in the saturated cells). Left: relative to the sum of the electron's cell read-outs, median {G['median_hidden_over_readout_cellsum']:.2f} (16–84 % range {G['p16_p84_hidden_over_readout'][0]:.2f}–{G['p16_p84_hidden_over_readout'][1]:.2f}); right: relative to the true momentum p, median {G['median_hidden_over_ptrue']:.0%}. The sum of the read-outs sees only a little over half of the energy.",
             {k: G[k] for k in ("median_hidden_over_readout_cellsum", "median_hidden_over_ptrue", "p16_p84_hidden_over_readout")}, SRC)
    # ------------------------------------------------------------------ sat_control (P1 vs P1c)
    p1 = load_run("pf_small", meta); p1c = load_run("pf_small_unsat", meta)
    i, j = t["i"], t["j"]
    ms = {"RECO": np.zeros(len(y)), "P1": p1["pred"].astype(np.float64), "P1c": p1c["pred"].astype(np.float64)}
    R = {k: np.exp(v - y) for k, v in ms.items()}
    met = {k: metrics(v, y, t["spike"], meta) for k, v in ms.items()}
    mass = {k: mee((t["pt_reco"] * np.exp(v))[i], meta[i, 5], meta[i, 6], (t["pt_reco"] * np.exp(v))[j], meta[j, 5], meta[j, 6]) for k, v in ms.items()}
    m_true = m4(*[t["true"][c if c != "E" else "E"][i] + t["true"][c][j] for c in ("px", "py", "pz", "E")])
    F["sat_control"] = {k: {"sigma68": met[k]["s68"], "median": met[k]["med"], "within_2pct": met[k]["in2"], "mee_dscb_sigma": met[k]["m_sig"], "mee_dscb_mu": met[k]["m_mu"], "mee_sigma68": met[k]["m_s68"]} for k in met}
    F["sat_control"]["MC_truth_mee_dscb"] = fit_peak(m_true)["sig"]; F["sat_control"]["improvement_sigma68_P1_to_P1c"] = 1 - met["P1c"]["s68"] / met["P1"]["s68"]
    F["sat_control"]["n_pairs"] = int(len(i))

    def f_ctl(lang):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.8)); ax = axs[0]; b = np.linspace(0.6, 1.4, 101)
        for k in ("RECO", "P1", "P1c"):
            ax.stairs(np.histogram(R[k], bins=b)[0], b, color=COL[k], lw=1.8, label=f"{style.lab(k, lang)}: σ68 {met[k]['s68']:.4f}")
        ax.axvline(1, color="k", ls=":", lw=0.9); ax.set_xlabel(r"$p_\mathrm{T}^{\mathrm{corr}}/p_\mathrm{T}^{\mathrm{true}}$"); ax.set_ylabel(T(lang, "电子数", "Electrons")); ax.legend(fontsize=9); ax.grid(alpha=0.25)
        ax.set_title(T(lang, "响应分布", "Response distribution"))
        ax = axs[1]; b = np.linspace(60, 120, 61)
        ax.stairs(np.histogram(m_true, bins=b)[0], b, fill=True, color="#bbbbbb", alpha=0.85, label=style.NAMES["TRUE"][lang]); ax.stairs(np.histogram(m_true, bins=b)[0], b, color="k", lw=1)
        for k in ("RECO", "P1", "P1c"):
            ax.stairs(np.histogram(mass[k], bins=b)[0], b, color=COL[k], lw=1.8, label=f"{style.lab(k, lang)}: DSCB σ {met[k]['m_sig']:.2f} GeV")
        ax.axvline(MZ, color="k", ls=":", lw=0.9); ax.set_xlabel(r"$m_{ee}$ [GeV]"); ax.set_ylabel(T(lang, "电子对数", "Pairs")); ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.25)
        ax.set_title(T(lang, "不变质量", "Invariant mass"))
        save(fig, "sat_control", lang)
    per_lang(f_ctl); c = F["sat_control"]
    register("sat_control",
             f"饱和的代价（对照实验）。P1 是粒子流小网络，P1c 是同一网络但饱和 cell 用 MC 真值能量（不是可用算法）。响应 σ68 从 P1 的 {c['P1']['sigma68']:.4f} 降到 P1c 的 {c['P1c']['sigma68']:.4f}（改善 {c['improvement_sigma68_P1_to_P1c']:.0%}），m_ee 的 DSCB σ 从 {c['P1']['mee_dscb_sigma']:.2f} 降到 {c['P1c']['mee_dscb_sigma']:.2f} GeV；默认重建分别为 {c['RECO']['sigma68']:.4f} 和 {c['RECO']['mee_dscb_sigma']:.2f} GeV。这是饱和造成的分辨率上限。",
             f"The cost of saturation (control experiment). P1 is the small particle-flow network; P1c is the same network with MC-truth energies in the saturated cells (not a usable algorithm). The response σ68 falls from {c['P1']['sigma68']:.4f} (P1) to {c['P1c']['sigma68']:.4f} (P1c), an improvement of {c['improvement_sigma68_P1_to_P1c']:.0%}, and the DSCB σ of m_ee from {c['P1']['mee_dscb_sigma']:.2f} to {c['P1c']['mee_dscb_sigma']:.2f} GeV; the default reconstruction gives {c['RECO']['sigma68']:.4f} and {c['RECO']['mee_dscb_sigma']:.2f} GeV. This is the resolution ceiling set by saturation.",
             {k: c[k] for k in ("P1", "P1c", "RECO", "improvement_sigma68_P1_to_P1c")}, SRC)
    # ------------------------------------------------------------------ desat_cell
    W = np.load(os.path.join(D5, "win_test.npz")); wf = W["win_feats"].astype(np.float64); wm = W["win_mask"]; wwe = W["w_e"].astype(np.float64)
    we_, sat_w, inc_w = wf[:, :, 0], wf[:, :, 3] > 0.5, wf[:, :, 4] > 0.5
    ds = np.load(os.path.join(D5, "desat_test.npz")); e_des, ok_d = ds["e_desat"].astype(np.float64), ds["ok"]
    sm = sat_w & wm & inc_w & (wwe > 0.5) & ok_d[:, None]
    lr_clip = np.log(np.maximum(we_[sm], 1e-3) / wwe[sm]); lr_cls = np.log(np.maximum(e_des[sm], 1e-3) / wwe[sm])
    ht = (wwe * (sat_w & wm & inc_w)).sum(1); sel_e = ok_d & (ht > 1)
    el = lambda pred: np.log(np.maximum((pred * (sat_w & wm & inc_w)).sum(1)[sel_e], 1e-3) / ht[sel_e])
    el_clip, el_cls = el(we_), el(e_des)
    # network head of P3 (t_tot * P) on the data_v3 64-cell lists of the same electrons
    d3 = np.load(os.path.join(ROOT, "data_v3", "test.npz")); assert np.allclose(d3["meta"][:, :12], meta[:, :12]); pf3 = np.load(os.path.join(ROOT, "data_v3", "pf_test.npz"))
    cf3, mk3 = d3["cell_feats"].astype(np.float64), d3["cell_mask"]; sat3 = (cf3[:, :, 12] > 0.5) & mk3
    tt = p3["t_tot"].astype(np.float64) * p3["glob"][:, 0].astype(np.float64)[:, None]; we3 = pf3["w_e"].astype(np.float64)
    sm3 = sat3 & (we3 > 0.5); lr_net = np.log(np.maximum(tt[sm3], 1e-3) / we3[sm3]); lr_clip3 = np.log(np.maximum(cf3[:, :, 0][sm3], 1e-3) / we3[sm3])
    ht3 = (we3 * sat3).sum(1); sel3 = ht3 > 1
    el_net = np.log(np.maximum((tt * sat3).sum(1)[sel3], 1e-3) / ht3[sel3]); el_clip3 = np.log(np.maximum((cf3[:, :, 0] * sat3).sum(1)[sel3], 1e-3) / ht3[sel3])
    info = json.load(open(os.path.join(D5, "desat_info.json")))
    F["desat_cell"] = {"classical": {"n_cells": int(sm.sum()), "cell_log_median": med_s(lr_cls)[0], "cell_log_s68": med_s(lr_cls)[1], "electron_hidden_log_median": med_s(el_cls)[0], "electron_hidden_log_s68": med_s(el_cls)[1], "n_electrons": int(sel_e.sum())},
                       "clipped_readout_same_cells": {"cell_log_median": med_s(lr_clip)[0], "cell_log_s68": med_s(lr_clip)[1], "electron_hidden_log_median": med_s(el_clip)[0], "electron_hidden_log_s68": med_s(el_clip)[1]},
                       "network_P3_t_tot": {"n_cells": int(sm3.sum()), "cell_log_median": med_s(lr_net)[0], "cell_log_s68": med_s(lr_net)[1], "electron_hidden_log_median": med_s(el_net)[0], "electron_hidden_log_s68": med_s(el_net)[1], "n_electrons": int(sel3.sum())},
                       "clipped_readout_data_v3_cells": {"cell_log_median": med_s(lr_clip3)[0], "cell_log_s68": med_s(lr_clip3)[1]},
                       "desat_info_json_test_cell_log_s68": info["results"]["test"]["cell_log_s68"], "template_lambda_mm": info["lam"],
                       "corr_log_classical_vs_truth": float(np.corrcoef(np.log1p(e_des[sm]), np.log1p(wwe[sm]))[0, 1])}
    D = F["desat_cell"]

    def f_dc(lang):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.8)); b = np.linspace(-3, 2, 101); ctl = {"clip": (GREY, T(lang, "截断读数", "Clipped read-out")), "cls": (COL["P7b"], T(lang, "经典轮廓法去饱和", "Classical profile desaturation")), "net": (COL["P3"], T(lang, "P3 网络逐 cell 头 t_tot", "P3 network per-cell head t_tot"))}
        for ax, data, ttl in ((axs[0], {"clip": lr_clip, "cls": lr_cls, "net": lr_net}, T(lang, "逐个饱和 cell：log(预测 / 真值)", "Per saturated cell: log(prediction / truth)")),
                              (axs[1], {"clip": el_clip, "cls": el_cls, "net": el_net}, T(lang, "逐电子：饱和 cell 能量之和的 log(预测 / 真值)", "Per electron: log(prediction / truth) of the summed saturated-cell energy"))):
            for k in ("clip", "cls", "net"):
                v = data[k]; ax.stairs(np.histogram(np.clip(v, -2.99, 1.99), bins=b)[0], b, color=ctl[k][0], lw=1.8, label=f"{ctl[k][1]}: " + T(lang, "中位数", "median") + f" {np.median(v):+.2f}, σ68 {s68(v):.2f}")
            ax.axvline(0, color="k", ls=":", lw=0.9); ax.set_xlabel("log(pred / true)"); ax.set_ylabel(T(lang, "条目数", "Entries")); ax.set_title(ttl, fontsize=10); ax.legend(fontsize=8.5, loc="upper left"); ax.grid(alpha=0.25)
        save(fig, "desat_cell", lang)
    per_lang(f_dc)
    register("desat_cell",
             f"饱和 cell 的能量恢复：log(预测/真值)。经典簇射轮廓去饱和（用未饱和 cell 拟合）逐 cell 的中位数 {D['classical']['cell_log_median']:+.2f}、σ68 {D['classical']['cell_log_s68']:.2f}，只比截断读数（中位数 {D['clipped_readout_same_cells']['cell_log_median']:+.2f}）略好，系统性偏低；P3 网络的逐 cell 头 t_tot 为 {D['network_P3_t_tot']['cell_log_median']:+.2f} / {D['network_P3_t_tot']['cell_log_s68']:.2f}。右为每个电子饱和 cell 能量之和的同样比较。",
             f"Energy recovery in saturated cells: log(prediction / truth). The classical shower-profile desaturation (fitted on the unsaturated cells) has per-cell median {D['classical']['cell_log_median']:+.2f} and σ68 {D['classical']['cell_log_s68']:.2f}, only slightly better than the clipped read-out (median {D['clipped_readout_same_cells']['cell_log_median']:+.2f}) and systematically low; the per-cell head t_tot of the P3 network gives {D['network_P3_t_tot']['cell_log_median']:+.2f} / {D['network_P3_t_tot']['cell_log_s68']:.2f}. The right panel makes the same comparison for the summed saturated-cell energy of each electron.",
             {k: D[k] for k in ("classical", "clipped_readout_same_cells", "network_P3_t_tot")}, SRC)
    # ------------------------------------------------------------------ desat_lateral
    xe, ye = t["glob"][:, list(d["glob_names"]).index("x_e")] * 1000, t["glob"][:, list(d["glob_names"]).index("y_e")] * 1000
    xw, yw, szw, arw = wf[:, :, 5] * 1000, wf[:, :, 6] * 1000, wf[:, :, 7] * 1000, wf[:, :, 12].astype(int)
    dxs, dys = wf[:, :, 8], wf[:, :, 9]; cheb = np.maximum(np.abs(dxs), np.abs(dys)); found = W["found"]
    AN = {0: ("外区", "Outer"), 1: ("中区", "Middle"), 2: ("内区", "Inner")}; SIZ = {0: 122.1, 1: 61.24, 2: 40.9}
    seedfr, ringfr, ringrat = {}, {}, {}
    for a_ in (0, 1, 2):
        rr = np.where(t["spike"] & (arw[:, 0] == a_) & found)[0]          # no-brem electrons whose seed cell is in area a_
        dx = np.abs(xw[rr] - xe[rr][:, None]) / szw[rr, 0][:, None]; dy = np.abs(yw[rr] - ye[rr][:, None]) / szw[rr, 0][:, None]; mx = np.maximum(dx, dy)
        tot_ = (wwe[rr] * wm[rr]).sum(1); frac = wwe[rr] / np.maximum(tot_, 1e-3)[:, None]; ok_ = tot_ > 20
        seedfr[a_] = (frac * (wm[rr] & (mx < 0.5))).sum(1)[ok_]; ringfr[a_] = (frac * (wm[rr] & (mx >= 0.5) & (mx < 1.5))).sum(1)[ok_]
        rs = np.where(found & (arw[:, 0] == a_) & sat_w[:, 0] & wm[:, 0] & (wwe[:, 0] > 5))[0]
        ring_e = (we_[rs] * (wm[rs] & (cheb[rs] > 0.5) & (cheb[rs] < 1.5))).sum(1); ringrat[a_] = ring_e / wwe[rs, 0]
    pct = lambda v: [float(x) for x in np.percentile(v, [16, 50, 84])]
    F["desat_lateral"] = {"truth_seed_cell_fraction_p16_p50_p84": {AN[a][1]: pct(seedfr[a]) for a in AN}, "truth_first_ring_fraction_p16_p50_p84": {AN[a][1]: pct(ringfr[a]) for a in AN},
                          "readout_ring_over_true_seed_energy_p16_p50_p84": {AN[a][1]: pct(ringrat[a]) for a in AN}, "n_saturated_seed_electrons": {AN[a][1]: int(len(ringrat[a])) for a in AN},
                          "n_nobrem_electrons": {AN[a][1]: int(len(seedfr[a])) for a in AN}, "cell_size_mm": {AN[a][1]: SIZ[a] for a in AN}, "moliere_radius_mm": 35.0,
                          "cell_size_over_moliere": {AN[a][1]: SIZ[a] / 35.0 for a in AN},
                          "ring_over_seed_spread_ratio_p84_over_p16": {AN[a][1]: float(pct(ringrat[a])[2] / pct(ringrat[a])[0]) for a in AN}}
    L_ = F["desat_lateral"]; ac = {0: "#4c72b0", 1: "#dd8452", 2: "#55a868"}

    def f_lat(lang):
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.6)); b = np.linspace(0, 1, 51)
        ax = axs[0]
        for a_ in (2, 1, 0):
            ax.stairs(np.histogram(seedfr[a_], bins=b)[0] / len(seedfr[a_]), b, color=ac[a_], lw=1.8, label=f"{AN[a_][0 if lang == 'zh' else 1]} ({SIZ[a_]} mm)")
        ax.set_xlabel(T(lang, "中心 cell 含有的真值能量份额（无辐射电子）", "True energy share in the central cell (no-brem electrons)")); ax.set_ylabel(T(lang, "电子份额", "Fraction of electrons")); ax.legend(fontsize=9); ax.grid(alpha=0.25)
        ax.set_title(T(lang, "簇射在 cell 内的位置决定份额", "Shower position inside the cell sets the share"), fontsize=10)
        ax = axs[1]; bl = np.linspace(-2.5, 1.5, 61)
        for a_ in (2, 1, 0):
            v = np.log10(np.maximum(ringrat[a_], 1e-3)); p = pct(ringrat[a_])
            ax.stairs(np.histogram(np.clip(v, -2.49, 1.49), bins=bl)[0] / len(v), bl, color=ac[a_], lw=1.8, label=f"{AN[a_][0 if lang == 'zh' else 1]}: " + T(lang, f"16–84 % 范围 {p[0]:.2f}–{p[2]:.2f}", f"16–84 % range {p[0]:.2f}–{p[2]:.2f}"))
        ax.set_xlabel(T(lang, "log10（周围一圈读数之和 / 饱和中心 cell 的真值）", "log10 (read-out sum of the ring / true energy of the saturated central cell)")); ax.set_ylabel(T(lang, "电子份额", "Fraction of electrons")); ax.legend(fontsize=8.5); ax.grid(alpha=0.25)
        ax.set_title(T(lang, "邻居读数几乎不能约束中心 cell 的真值", "The neighbours barely constrain the central truth"), fontsize=10)
        ax = axs[2]; xs = np.arange(3); vals = [SIZ[a_] for a_ in (2, 1, 0)]
        ax.bar(xs, vals, color=[ac[2], ac[1], ac[0]]); ax.axhline(35, color="#d62728", ls="--", lw=1.6, label=T(lang, "Molière 半径 ≈ 35 mm", "Molière radius ≈ 35 mm"))
        for x_, v in zip(xs, vals):
            ax.text(x_, v + 2, f"{v} mm\n({v / 35:.1f} " + T(lang, "倍", "×") + ")", ha="center", fontsize=9)
        ax.set_xticks(xs); ax.set_xticklabels([AN[a_][0 if lang == "zh" else 1] for a_ in (2, 1, 0)]); ax.set_ylabel(T(lang, "cell 边长 [mm]", "Cell size [mm]")); ax.set_ylim(0, 150); ax.legend(fontsize=9, loc="upper left"); ax.grid(axis="y", alpha=0.25)
        ax.set_title(T(lang, "cell 大小 对 Molière 半径", "Cell size versus Molière radius"), fontsize=10)
        save(fig, "desat_lateral", lang)
    per_lang(f_lat)
    register("desat_lateral",
             f"为什么基于形状的去饱和失败。左：无辐射电子的真值能量落在中心 cell 的份额，三个区域的中位数 {L_['truth_seed_cell_fraction_p16_p50_p84']['Inner'][1]:.2f}（内）/ {L_['truth_seed_cell_fraction_p16_p50_p84']['Middle'][1]:.2f}（中）/ {L_['truth_seed_cell_fraction_p16_p50_p84']['Outer'][1]:.2f}（外），分布很宽。中：饱和中心 cell 周围一圈读数之和与中心真值之比，16–84 % 范围的比值（84 %/16 %）内区 {L_['ring_over_seed_spread_ratio_p84_over_p16']['Inner']:.0f} 倍、外区 {L_['ring_over_seed_spread_ratio_p84_over_p16']['Outer']:.0f} 倍。右：cell 边长 40.9–122.1 mm 远大于 Molière 半径（约 35 mm），簇射大部分落在中心 cell 里，周围一圈几乎没有信息。",
             f"Why shape-based desaturation fails. Left: share of the true energy that falls into the central cell for no-brem electrons; medians {L_['truth_seed_cell_fraction_p16_p50_p84']['Inner'][1]:.2f} (Inner) / {L_['truth_seed_cell_fraction_p16_p50_p84']['Middle'][1]:.2f} (Middle) / {L_['truth_seed_cell_fraction_p16_p50_p84']['Outer'][1]:.2f} (Outer), with a wide spread. Middle: ratio of the read-out sum of the ring around a saturated central cell to the true central energy; the 84 %/16 % quantile ratio is {L_['ring_over_seed_spread_ratio_p84_over_p16']['Inner']:.0f} (Inner) and {L_['ring_over_seed_spread_ratio_p84_over_p16']['Outer']:.0f} (Outer). Right: the cell size of 40.9–122.1 mm is much larger than the Molière radius (about 35 mm), so most of the shower sits in the central cell and the ring carries little information.",
             {k: L_[k] for k in ("truth_seed_cell_fraction_p16_p50_p84", "truth_first_ring_fraction_p16_p50_p84", "readout_ring_over_true_seed_energy_p16_p50_p84", "cell_size_over_moliere")}, SRC)
    # ------------------------------------------------------------------ win_tokens
    nwin = wm.sum(1); nown = (wm & inc_w).sum(1); nextra = nwin - nown
    # cross-check with the cell ids of the electron's own digit list in data_v4
    nm4 = list(d["cell_names"]); c4 = d["cell_feats"]; ar4 = np.argmin(np.abs(c4[:, :, nm4.index("cell_size")][..., None] * 1000 - np.array([122.1, 61.24, 40.9])), axis=-1)
    cid4 = np.where(cm, (2 << 14) | (ar4 << 12) | (c4[:, :, nm4.index("row")].astype(np.int64) << 6) | c4[:, :, nm4.index("col")].astype(np.int64), -1)
    inown = np.zeros(wm.shape, bool); cw = W["cids"]
    for s0 in range(0, len(cw), 4000):
        inown[s0:s0 + 4000] = (cw[s0:s0 + 4000, :, None] == cid4[s0:s0 + 4000, None, :]).any(2)
    inown &= wm
    ring = np.rint(cheb)
    F["win_tokens"] = {"window_cells_mean": float(nwin.mean()), "window_cells_max": int(nwin.max()), "own_in_window_mean": float(nown.mean()), "extra_digits_mean": float(nextra.mean()), "extra_digits_median": float(np.median(nextra)),
                       "own_list_cells_mean_v4": float(cm.sum(1).mean()), "frac_window_cells_in_own_digit_list_by_cid": float(inown.sum() / wm.sum()), "frac_window_cells_in_cluster_flag": float(nown.sum() / nwin.sum()),
                       "agreement_cid_vs_flag": float(((inown == (wm & inc_w))[wm]).mean()),
                       "frac_in_own_list_by_chebyshev_ring": {f"ring_{r}": float(inown[wm & (ring == r)].mean()) for r in range(0, 5) if (wm & (ring == r)).any()},
                       "frac_in_own_list_3x3": float(inown[wm & (cheb < 1.5)].mean()), "frac_in_own_list_5x5": float(inown[wm & (cheb < 2.5)].mean()), "frac_in_own_list_7x7": float(inown[wm & (cheb < 3.5)].mean()),
                       "frac_extra_digits_with_energy_gt_0": float(((we_ > 0) & wm & ~inown).sum() / (wm & ~inown).sum()), "frac_electrons_found_window": float(found.mean())}
    X = F["win_tokens"]

    def f_win(lang):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.8)); ax = axs[0]; b = np.arange(0, 98) - 0.5
        ax.hist(nwin, bins=b, color="#4c72b0", alpha=0.85, label=T(lang, f"窗口内全部 digit（平均 {nwin.mean():.1f}）", f"all digits in the window (mean {nwin.mean():.1f})"))
        ax.hist(nown, bins=b, color="#55a868", alpha=0.85, label=T(lang, f"其中属于电子自己的簇（平均 {nown.mean():.1f}）", f"of which in the electron's own clusters (mean {nown.mean():.1f})"))
        ax.hist(nextra, bins=b, color="#dd8452", alpha=0.85, label=T(lang, f"额外 digit（平均 {nextra.mean():.1f}）", f"extra digits (mean {nextra.mean():.1f})"))
        ax.set_xlabel(T(lang, "每个电子的 digit 数", "Digits per electron")); ax.set_ylabel(T(lang, "电子数", "Electrons")); ax.legend(fontsize=9); ax.grid(alpha=0.25)
        ax.set_title(T(lang, "7×7 邻域窗口（data_v5）", "7×7 neighbourhood window (data_v5)"), fontsize=10.5)
        ax = axs[1]; rs_ = [0, 1, 2, 3]; fr = [X["frac_in_own_list_by_chebyshev_ring"][f"ring_{r}"] for r in rs_]
        ax.bar([str(r) for r in rs_], fr, color="#55a868"); ax.set_ylim(0, 1.1)
        for r, v in zip(rs_, fr):
            ax.text(r, v + 0.02, f"{v:.0%}", ha="center", fontsize=10)
        ax.set_xlabel(T(lang, "到中心 cell 的距离（cell 数，切比雪夫）", "Distance from the central cell (cells, Chebyshev)")); ax.set_ylabel(T(lang, "已在电子自己 digit 列表中的比例", "Fraction already in the electron's own digit list")); ax.grid(axis="y", alpha=0.25)
        ax.set_title(T(lang, f"3×3: {X['frac_in_own_list_3x3']:.0%}，5×5: {X['frac_in_own_list_5x5']:.0%}，7×7: {X['frac_in_own_list_7x7']:.0%}", f"3×3: {X['frac_in_own_list_3x3']:.0%}, 5×5: {X['frac_in_own_list_5x5']:.0%}, 7×7: {X['frac_in_own_list_7x7']:.0%}"), fontsize=10.5)
        save(fig, "win_tokens", lang)
    per_lang(f_win)
    register("win_tokens",
             f"P7a 使用的 7×7 邻域窗口：每个电子平均 {nwin.mean():.1f} 个 digit，其中 {nown.mean():.1f} 个已经在电子自己的 digit 列表里，额外增加的只有 {nextra.mean():.1f} 个（中位数 {np.median(nextra):.0f}）。右图按到中心 cell 的距离给出已在列表中的比例：3×3 为 {X['frac_in_own_list_3x3']:.0%}，5×5 为 {X['frac_in_own_list_5x5']:.0%}，整个 7×7 为 {X['frac_in_own_list_7x7']:.0%}，因此窗口几乎没有提供新信息。",
             f"The 7×7 neighbourhood window used by P7a: on average {nwin.mean():.1f} digits per electron, of which {nown.mean():.1f} are already in the electron's own digit list; only {nextra.mean():.1f} are new (median {np.median(nextra):.0f}). The right panel gives the fraction already in the list by distance from the central cell: {X['frac_in_own_list_3x3']:.0%} for 3×3, {X['frac_in_own_list_5x5']:.0%} for 5×5 and {X['frac_in_own_list_7x7']:.0%} for the full 7×7, so the window adds little new information.",
             {k: X[k] for k in ("window_cells_mean", "own_in_window_mean", "extra_digits_mean", "frac_in_own_list_3x3", "frac_in_own_list_5x5", "frac_in_own_list_7x7")}, SRC)
    facts("B_saturation", F)
    print(json.dumps(jclean({k: F[k] for k in ("sat_energy", "sat_control", "desat_cell", "desat_lateral", "win_tokens")}), indent=0, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    t0 = time.time(); main(); print(f"runtime {time.time() - t0:.1f}s")
