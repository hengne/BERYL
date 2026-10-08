# Author: Hengne Li <Hengne.Li@cern.ch>
"""Agent C, group A: data and detector figures (geom_ecal, data_kin, data_ncells, data_split, data_reco_vs_trk)."""
import time
from figs_C_common import *
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
SRC = "figs_C_A.py; ROOT/data_v4/{train,val,test}.npz"
SIZES = {0: 122.1, 1: 61.24, 2: 40.9}                 # mm, area 0/1/2 = Outer/Middle/Inner (pipeline/extract.py CELL_SIZE)
ANAME = {0: ("外区 Outer", "Outer"), 1: ("中区 Middle", "Middle"), 2: ("内区 Inner", "Inner")}
ACOL = {0: "#4c72b0", 1: "#dd8452", 2: "#55a868"}


def area_of(size_m):
    return np.argmin(np.abs(size_m[..., None] * 1000 - np.array([SIZES[0], SIZES[1], SIZES[2]])), axis=-1)


def main():
    t = load_test(); d = t["d"]; meta = t["meta"]; glob = t["glob"]; F = {}
    cf, cm = d["cell_feats"], d["cell_mask"]
    names = list(d["cell_names"]); ix = {n: names.index(n) for n in names}
    # ------------------------------------------------------------------ geom_ecal
    n20 = 20000; c = cf[:n20][cm[:n20]]
    x, y, sz = c[:, ix["x"]] * 1000, c[:, ix["y"]] * 1000, c[:, ix["cell_size"]]
    ar = area_of(sz); col, row = c[:, ix["col"]].astype(int), c[:, ix["row"]].astype(int)
    uid = (ar.astype(np.int64) << 16) | (row << 8) | col; _, first = np.unique(uid, return_index=True)
    nhit = np.bincount(np.unique(uid, return_inverse=True)[1]); x, y, ar = x[first], y[first], ar[first]
    ncell = {a: int((ar == a).sum()) for a in (0, 1, 2)}
    seed_area = area_of(cf[:, 0, ix["cell_size"]])           # largest-energy cell of each electron
    F["geom_ecal"] = {"n_electrons": n20, "n_unique_cells": int(len(x)), "unique_cells_by_area": {ANAME[a][1]: ncell[a] for a in ncell},
                      "cell_size_mm": {ANAME[a][1]: SIZES[a] for a in SIZES}, "x_range_mm": [float(x.min()), float(x.max())], "y_range_mm": [float(y.min()), float(y.max())],
                      "frac_electrons_leading_cell_in_area": {ANAME[a][1]: float((seed_area == a).mean()) for a in SIZES}}

    def geom(lang):
        fig, ax = plt.subplots(figsize=(8.2, 7.6)); import matplotlib.patches as mp
        from matplotlib.colors import to_rgb
        for a in (0, 1, 2):
            m = np.where(ar == a)[0]; h = SIZES[a] / 2
            polys = [[(x[k] - h, y[k] - h), (x[k] + h, y[k] - h), (x[k] + h, y[k] + h), (x[k] - h, y[k] + h)] for k in m]
            al = 0.3 + 0.7 * np.log1p(nhit[m]) / np.log1p(nhit.max())          # darker = more electrons hit this cell
            ax.add_collection(PolyCollection(polys, facecolors=[(*to_rgb(ACOL[a]), v) for v in al], edgecolors="white", linewidths=0.12))
        handles = [mp.Patch(color=ACOL[a], label=f"{ANAME[a][0] if lang == 'zh' else ANAME[a][1]}: " + T(lang, f"cell 边长 {SIZES[a]} mm（{ncell[a]} 个被击中）", f"cell size {SIZES[a]} mm ({ncell[a]} cells hit)")) for a in (2, 1, 0)]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9, framealpha=0.95)
        ax.set_xlim(-4000, 4000); ax.set_ylim(-3300, 3300); ax.set_aspect("equal")
        ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_title(T(lang, f"ECAL 上被前 {n20:,} 个测试电子击中的 cell（每个 cell 画一次）", f"ECAL cells hit by the first {n20:,} test electrons (each cell drawn once)"), fontsize=10.5)
        ax.grid(alpha=0.25); save(fig, "geom_ecal", lang)
    per_lang(geom)
    nu = F["geom_ecal"]["unique_cells_by_area"]
    register("geom_ecal",
             f"ECAL 的 x–y 平面上被前 {n20:,} 个测试电子击中的 cell，按区域着色：内区（Inner）cell 边长 {SIZES[2]} mm，中区（Middle）{SIZES[1]} mm，外区（Outer）{SIZES[0]} mm。共 {len(x):,} 个不同的 cell（内 {nu['Inner']}、中 {nu['Middle']}、外 {nu['Outer']}），中心的束流管孔洞清晰可见。",
             f"x–y map of the ECAL cells hit by the first {n20:,} test electrons, coloured by area: Inner cells are {SIZES[2]} mm wide, Middle {SIZES[1]} mm, Outer {SIZES[0]} mm. {len(x):,} distinct cells are hit (Inner {nu['Inner']}, Middle {nu['Middle']}, Outer {nu['Outer']}); the beam-pipe hole at the centre is clearly visible.",
             F["geom_ecal"], SRC)
    # ------------------------------------------------------------------ data_kin
    pT_t, pT_r = t["pt_true"], t["pt_reco"]
    eta_t = np.arcsinh(meta[:, 10] / np.hypot(meta[:, 8], meta[:, 9])); phi_t = np.arctan2(meta[:, 9], meta[:, 8])
    pan = [("pT", pT_t, pT_r, (0, 100), r"$p_\mathrm{T}$ [GeV]"), ("eta", eta_t, meta[:, 5], (1.9, 4.6), r"$\eta$"),
           ("phi", phi_t, meta[:, 6], (-np.pi, np.pi), r"$\phi$ [rad]"), ("p", t["p_true"], glob[:, 0], (0, 1000), r"$p$ [GeV]")]
    F["data_kin"] = {k: {"true_median": float(np.median(a)), "reco_median": float(np.median(b)), "true_mean": float(np.mean(a)), "reco_mean": float(np.mean(b))} for k, a, b, _, _ in pan}
    F["data_kin"]["n_electrons"] = len(pT_t); F["data_kin"]["frac_pT_true_above_20GeV"] = float((pT_t > 20).mean())
    F["data_kin"]["frac_pT_reco_above_20GeV"] = float((pT_r > 20).mean()); F["data_kin"]["eta_true_min"] = float(eta_t.min()); F["data_kin"]["eta_true_max"] = float(eta_t.max())

    def kin(lang):
        fig, axs = plt.subplots(2, 2, figsize=(12, 8.6))
        for ax, (k, a, b, r, xl) in zip(axs.ravel(), pan):
            bins = np.linspace(*r, 71)
            ax.stairs(np.histogram(a, bins=bins)[0], bins, fill=True, color="#bbbbbb", alpha=0.9, label=style.NAMES["TRUE"][lang]); ax.stairs(np.histogram(a, bins=bins)[0], bins, color="k", lw=1)
            ax.stairs(np.histogram(b, bins=bins)[0], bins, color=COL["RECO"], lw=1.8, label=style.NAMES["RECO"][lang])
            ax.set_xlabel(xl); ax.set_ylabel(T(lang, "电子数", "Electrons")); ax.legend(fontsize=9); ax.grid(alpha=0.25)
        fig.suptitle(T(lang, f"测试集 {len(pT_t):,} 个电子的运动学分布（MC 真值与默认重建）", f"Kinematics of the {len(pT_t):,} test electrons (MC truth and default reconstruction)"), fontsize=12)
        save(fig, "data_kin", lang)
    per_lang(kin)
    k = F["data_kin"]
    register("data_kin",
             f"测试集 {len(pT_t):,} 个电子的 pT、η、φ 和 p 分布（灰色：MC 真值，蓝线：默认重建）。pT 的真值中位数为 {k['pT']['true_median']:.1f} GeV，重建为 {k['pT']['reco_median']:.1f} GeV；p 的中位数分别为 {k['p']['true_median']:.0f} 与 {k['p']['reco_median']:.0f} GeV。重建 pT 向低端偏移是轫致辐射损失，η 取 2–4.5，φ 均匀。",
             f"Distributions of pT, η, φ and p for the {len(pT_t):,} test electrons (grey: MC truth, blue: default reconstruction). The median pT is {k['pT']['true_median']:.1f} GeV for truth and {k['pT']['reco_median']:.1f} GeV for the reconstruction; the median p is {k['p']['true_median']:.0f} and {k['p']['reco_median']:.0f} GeV. The downward shift of the reconstructed pT is the bremsstrahlung loss; η covers 2–4.5 and φ is flat.",
             F["data_kin"], SRC)
    # ------------------------------------------------------------------ data_ncells
    nc = cm.sum(1); nn = d["clus_mask"].sum(1); sat = ((cf[:, :, ix["saturated"]] > 0.5) & cm).sum(1)
    F["data_ncells"] = {"cells_mean": float(nc.mean()), "cells_median": float(np.median(nc)), "cells_max": int(nc.max()), "frac_at_cap_96": float((nc == 96).mean()),
                        "clusters_mean": float(nn.mean()), "clusters_frac_zero": float((nn == 0).mean()), "clusters_max": int(nn.max()), "clusters_frac_at_cap_8": float((nn == 8).mean()),
                        "sat_mean": float(sat.mean()), "sat_frac_zero": float((sat == 0).mean()), "sat_median": float(np.median(sat)), "sat_max": int(sat.max()),
                        "frac_cells_saturated": float(sat.sum() / nc.sum())}

    def ncl(lang):
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
        for ax, v, bins, xl, nm in ((axs[0], nc, np.arange(0, 92) - 0.5, T(lang, "每个电子的 cell 数", "Cells per electron"), "cells"),
                                    (axs[1], nn, np.arange(0, 10) - 0.5, T(lang, "每个电子的邻近簇数", "Neighbouring clusters per electron"), "clusters"),
                                    (axs[2], sat, np.arange(0, 7) - 0.5, T(lang, "每个电子的饱和 cell 数", "Saturated cells per electron"), "sat")):
            ax.hist(v, bins=bins, color="#4c72b0", alpha=0.9); ax.set_xlabel(xl); ax.set_ylabel(T(lang, "电子数", "Electrons")); ax.grid(alpha=0.25)
            ax.set_title(T(lang, f"平均 {v.mean():.2f}", f"mean {v.mean():.2f}"), fontsize=10)
        save(fig, "data_ncells", lang)
    per_lang(ncl)
    q = F["data_ncells"]
    register("data_ncells",
             f"测试电子的 cell 数（平均 {q['cells_mean']:.1f}，最多 {q['cells_max']}，远低于 96 的上限）、邻近簇数（平均 {q['clusters_mean']:.2f}，上限 8，{q['clusters_frac_at_cap_8']:.0%} 的电子触顶）和饱和 cell 数（平均 {q['sat_mean']:.2f}，{1 - q['sat_frac_zero']:.1%} 的电子至少有一个饱和 cell）。饱和 cell 约占所有 cell 的 {q['frac_cells_saturated']:.1%}，却集中了电子最亮的 cell。",
             f"Number of cells per test electron (mean {q['cells_mean']:.1f}, at most {q['cells_max']}, well below the cap of 96), neighbouring clusters (mean {q['clusters_mean']:.2f}, capped at 8; {q['clusters_frac_at_cap_8']:.0%} of electrons reach the cap) and saturated cells (mean {q['sat_mean']:.2f}; {1 - q['sat_frac_zero']:.1%} of electrons have at least one). Saturated cells are only {q['frac_cells_saturated']:.1%} of all cells but include the brightest cell of the electron.",
             F["data_ncells"], SRC)
    # ------------------------------------------------------------------ data_split
    sp = {}
    for s in ("train", "val", "test"):
        m = np.load(os.path.join(D4, f"{s}.npz"))["meta"]; sp[s] = {"files": int(len(np.unique(m[:, 0]))), "electrons": int(len(m))}
    F["data_split"] = sp
    spc = {"train": "#4c72b0", "val": "#dd8452", "test": "#55a868"}
    nm = {"train": ("训练", "Train"), "val": ("验证", "Validation"), "test": ("测试", "Test")}

    def split(lang):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.6)); ks = list(sp)
        for ax, fld, ttl in ((axs[0], "files", T(lang, "ntuple 文件数", "Number of ntuple files")), (axs[1], "electrons", T(lang, "电子数", "Number of electrons"))):
            vals = [sp[k][fld] for k in ks]; b = ax.bar([nm[k][0 if lang == "zh" else 1] for k in ks], vals, color=[spc[k] for k in ks])
            for r, v in zip(b, vals):
                ax.text(r.get_x() + r.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=10)
            ax.set_ylabel(ttl); ax.set_ylim(0, max(vals) * 1.12); ax.grid(axis="y", alpha=0.25)
        fig.suptitle(T(lang, "按文件划分训练 / 验证 / 测试（同一事件的两个电子总在同一子集）", "File-level train / validation / test split (both electrons of an event always stay together)"), fontsize=11)
        save(fig, "data_split", lang)
    per_lang(split)
    register("data_split",
             f"数据按 ntuple 文件划分：训练 {sp['train']['files']} 个文件 / {sp['train']['electrons']:,} 个电子，验证 {sp['val']['files']} / {sp['val']['electrons']:,}，测试 {sp['test']['files']} / {sp['test']['electrons']:,}。按文件而非按电子划分，保证同一事件的 e⁺ 与 e⁻ 不会跨子集。",
             f"The data are split by ntuple file: train {sp['train']['files']} files / {sp['train']['electrons']:,} electrons, validation {sp['val']['files']} / {sp['val']['electrons']:,}, test {sp['test']['files']} / {sp['test']['electrons']:,}. Splitting by file rather than by electron keeps the e⁺ and e⁻ of one event in the same subset.",
             sp, SRC)
    # ------------------------------------------------------------------ data_reco_vs_trk
    a = t["pt_trk"] / t["pt_true"]; b = t["pt_reco"] / t["pt_true"]
    ident = np.isclose(t["pt_reco"], t["pt_trk"], rtol=1e-4, atol=0)
    ident2 = np.abs(t["pt_reco"] / t["pt_trk"] - 1) < 1e-3
    ratio = t["pt_reco"] / t["pt_trk"]
    F["data_reco_vs_trk"] = {"frac_identical_rtol1e-4": float(ident.mean()), "frac_identical_rtol1e-3": float(ident2.mean()), "n": int(len(a)), "frac_reco_above_trk": float((ratio > 1.001).mean()),
                             "median_ratio_when_different": float(np.median(ratio[~ident])), "median_pTtrk_over_true": float(np.median(a)), "median_pTreco_over_true": float(np.median(b)),
                             "frac_brem_added_but_no_truth_brem": float(((~ident) & t["spike"]).sum() / max((~ident).sum(), 1))}

    def rvt(lang):
        fig, axs = plt.subplots(1, 2, figsize=(13, 5.2)); ax = axs[0]
        bn = np.linspace(0.2, 1.6, 141); h = ax.hist2d(a, b, bins=[bn, bn], cmin=1, cmap="viridis", norm=LogNorm())
        ax.plot([0.2, 1.6], [0.2, 1.6], "w--", lw=1); fig.colorbar(h[3], ax=ax, label=T(lang, "电子数", "Electrons"))
        ax.set_xlabel(r"$p_\mathrm{T}^{\mathrm{trk}}/p_\mathrm{T}^{\mathrm{true}}$"); ax.set_ylabel(r"$p_\mathrm{T}^{\mathrm{reco}}/p_\mathrm{T}^{\mathrm{true}}$")
        ax.set_title(T(lang, f"{ident.mean():.1%} 的电子落在对角线上（重建 = 径迹）", f"{ident.mean():.1%} of the electrons lie on the diagonal (reco = track)"), fontsize=10.5)
        ax = axs[1]; bins = np.logspace(np.log10(0.98), np.log10(20), 90)
        ax.hist(np.clip(ratio, 0.98, 19.9), bins=bins, color="#4c72b0"); ax.set_yscale("log"); ax.set_xscale("log"); ax.grid(alpha=0.25)
        ax.set_xlabel(r"$p_\mathrm{T}^{\mathrm{reco}}/p_\mathrm{T}^{\mathrm{trk}}$"); ax.set_ylabel(T(lang, "电子数（对数）", "Electrons (log scale)"))
        ax.set_title(T(lang, "重建相对径迹的 pT 比值：多数恰为 1", "Reco / track pT: most are exactly 1"), fontsize=10.5)
        save(fig, "data_reco_vs_trk", lang)
    per_lang(rvt)
    r_ = F["data_reco_vs_trk"]
    register("data_reco_vs_trk",
             f"左：默认重建 pT 与径迹 pT（均除以 MC 真值 pT）的二维分布；{r_['frac_identical_rtol1e-4']:.1%} 的电子两者完全相同（对角线），说明默认重建在绝大多数电子上没有把辐射光子加回来。右：pT(重建)/pT(径迹) 的分布，其余约 {1 - r_['frac_identical_rtol1e-4']:.1%} 的电子被 BremAdder 加上了光子能量（该部分比值的中位数 {r_['median_ratio_when_different']:.2f}）。",
             f"Left: 2D distribution of the default-reco pT against the track pT, both divided by the MC-truth pT; for {r_['frac_identical_rtol1e-4']:.1%} of the electrons the two are identical (the diagonal), i.e. the default reconstruction does not add back any radiated photon for the vast majority. Right: distribution of pT(reco)/pT(track); the remaining {1 - r_['frac_identical_rtol1e-4']:.1%} of the electrons received photon energy from the BremAdder (median ratio {r_['median_ratio_when_different']:.2f} for those).",
             F["data_reco_vs_trk"], SRC)
    facts("A_data_and_detector", F)
    print("A done", {k: (list(v)[:3] if isinstance(v, dict) else v) for k, v in F.items()})


if __name__ == "__main__":
    t0 = time.time(); main(); print(f"runtime {time.time() - t0:.1f}s")
