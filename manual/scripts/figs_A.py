# Author: Hengne Li <Hengne.Li@cern.ch>
"""Agent A of the BERYL manual build: fact table (facts_A.json), standard comparison sets, summary bar charts,
training curves.  Run:  python3 BUILD/scripts/figs_A.py
Outputs: BUILD/facts_A.json, BUILD/figures/manifest_A.json, BUILD/figures/{zh,en}/<id>.png
numpy / scipy / matplotlib only (no torch).  All numbers in captions are computed here."""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style
from style import COL, ROOT, BUILD, FIG, T
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

T0 = time.time()
# ---- reference code (imported, not modified; none of these import torch) ----
from pf_page import metrics
from evaluate import fit_peak, sigma68, MZ
from reference_plots import m4
from t9_explain_page import FB_BINS, FB_LAB
from pf2_mu_page import load_mu
from p6_page import width_of, calib_table, apply_calib, boot_diff
assert "torch" not in sys.modules

RUNS = os.path.join(ROOT, "runs_v2")
for l in ("zh", "en"):
    os.makedirs(FIG[l], exist_ok=True)

# ---------------------------------------------------------------- data
d4 = np.load(os.path.join(ROOT, "data_v4", "test.npz"))
meta, glob_, y = d4["meta"], d4["glob_feats"], d4["target"]
pt_true, pt_trk = meta[:, 4], meta[:, 12]
p_true = np.sqrt(meta[:, 8] ** 2 + meta[:, 9] ** 2 + meta[:, 10] ** 2)
spike = np.abs(pt_trk / pt_true - 1) < 0.03          # no-brem subset
N = len(y)
kk = meta[:, 0].astype(np.int64) * 10 ** 7 + meta[:, 1].astype(np.int64)
o = np.argsort(kk, kind="stable"); same = kk[o][:-1] == kk[o][1:]
PI, PJ = o[:-1][same], o[1:][same]                   # electron pairs of one event


def L(run, split="test"):
    d = np.load(os.path.join(RUNS, run, f"{split}_pred.npz"))
    if split == "test":
        assert np.allclose(d["meta"][:, :12], meta[:, :12]), run
    return d


def H(run):
    return json.load(open(os.path.join(RUNS, run, "history.json")))


reg = json.load(open(os.path.join(BUILD, "registry.json")))
ALG = reg["algorithms"]
CODES = [a["code"] for a in ALG]
RUN_OF = {a["code"]: a["run"] for a in ALG}
APPX = reg["other_session_runs_appendix_only"]

# ---------------------------------------------------------------- predictions (log pT_corr/pT_reco) for every code
pred = {"RECO": np.zeros(N)}
for c, r in RUN_OF.items():
    if r:
        pred[c] = L(r)["pred"].astype(np.float64)
# P5 variants, recipe of pipeline/p6_page.py main()
S_RUNS = ["pf_mdn_reco", "pf_mdn_reco_s7", "pf_mdn_reco_s123"]
seeds = [L(r) for r in S_RUNS]; seeds_v = [L(r, "val") for r in S_RUNS]
vy = seeds_v[0]["target"]
Pe = np.mean([s["pred"] for s in seeds], 0).astype(np.float64)
Pev = np.mean([s["pred"] for s in seeds_v], 0).astype(np.float64)
wt5, wv5 = width_of(seeds[0]), width_of(seeds_v[0])
wte = np.mean([width_of(s) for s in seeds], 0); wve = np.mean([width_of(s) for s in seeds_v], 0)
e1, c1 = calib_table(seeds_v[0]["pred"].astype(np.float64), vy, wv5, 10)
e2, c2 = calib_table(Pev, vy, wve, 10)
pred["P5-E"] = Pe
pred["P5-C"] = apply_calib(pred["P5"], wt5, e1, c1)
pred["P5-EC"] = apply_calib(Pe, wte, e2, c2)
R = {c: np.exp(p - y) for c, p in pred.items()}      # response pT_corr / pT_true
R["RECO"] = np.exp(-y)

# ---------------------------------------------------------------- muons
mu_leg, mu_pair, mu_info = load_mu()
mu_R = mu_leg["reco"]["pT"] / mu_leg["true"]["pT"]
mu_fit = fit_peak(mu_pair["reco"])
mm = mu_pair["reco"]
MU = {"med": float(np.median(mu_R)), "s68": float(sigma68(mu_R)), "in2": float((np.abs(mu_R - 1) < 0.02).mean()),
      "in5": float((np.abs(mu_R - 1) < 0.05).mean()), "m_mu": mu_fit["mu"], "m_sig": mu_fit["sig"],
      "m_s68": float(sigma68(mm[(mm > 60) & (mm < 120)])),
      "m_in3": float((np.abs(mm - MZ) < 3).mean()), "n_muons": int(len(mu_R)), "n_events": int(mu_info["n_ev"])}
print("MU", MU, flush=True)

# ---------------------------------------------------------------- facts: metrics per code
facts = {"_doc": "Facts of agent A. metrics = pf_page.metrics on data_v4/test.npz (response R = pT_corr/pT_true).",
         "n_test_electrons": int(N), "n_test_pairs": int(len(PI)), "no_brem_fraction": float(spike.mean())}
M = {}
for c in CODES:
    if c != "MU":
        M[c] = metrics(pred[c], y, spike, meta)


def hist_info(run):
    h = H(run); hh = h["history"]; be = h.get("best_epoch")
    return {"n_params": h.get("n_params"), "best_epoch": be, "best_epoch_1based": (be + 1) if be is not None else None,
            "train_time_s": h.get("train_time_s"), "epochs": h.get("args", {}).get("epochs"), "epochs_run": len(hh["train"])}


codes_f = {}
for c in CODES:
    if c == "MU":
        codes_f[c] = {"metrics": MU, "run": None, "note": "Z->mumu muons: R = pT_reco/pT_true of muons; m = m_mumu"}
        continue
    ent = {"run": RUN_OF[c], "metrics": M[c]}
    if RUN_OF[c]:
        ent.update(hist_info(RUN_OF[c]))
    codes_f[c] = ent
hs = [hist_info(r) for r in S_RUNS]
codes_f["P5-E"].update({"n_params": sum(h["n_params"] for h in hs), "train_time_s": sum(h["train_time_s"] for h in hs), "best_epoch": None, "epochs": 50,
                        "note": "n_params and train_time_s are sums over the three P5 seeds (ensemble cost)", "seeds": S_RUNS})
codes_f["P5-EC"].update({"n_params": sum(h["n_params"] for h in hs), "train_time_s": sum(h["train_time_s"] for h in hs), "best_epoch": None, "epochs": 50,
                         "note": "n_params and train_time_s are sums over the three P5 seeds; calibration uses 10 width bins of the mean seed width on val",
                         "seeds": S_RUNS})
codes_f["P5-C"].update({k: hs[0][k] for k in ("n_params", "best_epoch", "best_epoch_1based", "train_time_s", "epochs", "epochs_run")})
codes_f["P5-C"].update({"note": "P5 seed 42 + width-binned calibration; cost = P5", "seeds": S_RUNS[:1]})
codes_f["RECO"].update({"n_params": None, "note": "default LHCb reconstruction, no training"})
facts["codes"] = codes_f
facts["calibration"] = {"P5-C": {"edges": e1.tolist(), "log_corr": c1.tolist()}, "P5-EC": {"edges": e2.tolist(), "log_corr": c2.tolist()}}

# ---------------------------------------------------------------- appendix runs (other sessions)
appx = {}
for r in APPX:
    d = L(r)
    appx[r] = {"metrics": metrics(d["pred"].astype(np.float64), y, spike, meta), **hist_info(r)}
facts["other_session_runs"] = appx

# ---------------------------------------------------------------- bootstrap differences
pairs = [("T9", "T6"), ("T9", "T8"), ("P5", "T9"), ("P4", "P5"), ("P5-EC", "P5"), ("P5-E", "P5"), ("P5-C", "P5"), ("P6", "P5"),
         ("P7a", "P5"), ("P7b", "P5"), ("T10", "T9")]
boot = {}
for a, b in pairs:
    m_, s_ = boot_diff(pred[a], pred[b], y, n=400)
    boot[f"{a}-{b}"] = {"diff": m_, "err": s_, "signif": abs(m_) / s_ if s_ > 0 else None, "point_diff": M[a]["s68"] - M[b]["s68"]}
facts["bootstrap_s68_diff"] = {"_doc": "paired bootstrap (n=400, seed 0, p6_page.boot_diff) of s68(a)-s68(b); negative = a better", **boot}
sp = [metrics(s["pred"], y, spike, meta)["s68"] for s in seeds]
facts["p5_seed_spread"] = {"runs": S_RUNS, "seed_values": [42, 7, 123], "s68": sp, "std_ddof1": float(np.std(sp, ddof=1)), "std_ddof0": float(np.std(sp)),
                           "mean": float(np.mean(sp))}

# ---------------------------------------------------------------- de-biased s68 (divide R by the median of its true-brem-fraction bin)
fb = L("pf_big")["E_up_true"] / p_true
idx = np.digitize(fb, FB_BINS[1:-1]); NB = len(FB_LAB)
DEB = ["RECO", "CT", "T6", "T8", "T9", "P3", "S1", "P4", "P5", "P5-EC"]
deb = {}
for c in DEB:
    r = R[c].copy()
    meds = [float(np.median(r[idx == b])) for b in range(NB)]
    for b in range(NB):
        r[idx == b] /= meds[b]
    deb[c] = {"s68": float(sigma68(R[c])), "s68_debiased": float(sigma68(r)), "bias_contribution": float(sigma68(R[c]) - sigma68(r)),
              "bin_medians": meds, "bin_s68": [float(sigma68(R[c][idx == b])) for b in range(NB)]}
facts["debias"] = {"_doc": "true radiated fraction fb = pf_big.E_up_true / p_true; bins FB_BINS of t9_explain_page (also used by p4_page): " + str(FB_BINS) +
                   "; R divided by the median of its bin; bias_contribution = s68 - s68_debiased", "bins": FB_LAB, "fb_edges": FB_BINS,
                   "bin_counts": [int((idx == b).sum()) for b in range(NB)], "codes": deb}
facts["MU"] = {**MU, "dscb_fit": {k: v for k, v in mu_fit.items() if k != "popt"}}

# ---------------------------------------------------------------- sanity values
SANITY = {"RECO": 0.1375, "CT": 0.0633, "T9": 0.0485, "P5": 0.0458, "P4": 0.0467, "P5-EC": 0.0445, "P5-E": 0.0447, "P5-C": 0.0450,
          "P6": 0.0456, "P7a": 0.0523, "P7b": 0.0498}
san = {}
for c, v in SANITY.items():
    san[c] = {"expected": v, "got": round(M[c]["s68"], 6), "match4": round(M[c]["s68"], 4) == v}
san["MU"] = {"expected": 0.0144, "got": round(MU["s68"], 6), "match4": round(MU["s68"], 4) == 0.0144}
facts["sanity"] = san
for c, s in san.items():
    print("sanity", c, s, flush=True)

# ---------------------------------------------------------------- comparison figures
GEV = "GeV"
reco = {"pT": glob_[:, 1], "px": glob_[:, 2], "py": glob_[:, 3], "pz": glob_[:, 4], "p": glob_[:, 0], "E": glob_[:, 5]}
true = {"pT": pt_true, "px": meta[:, 8], "py": meta[:, 9], "pz": meta[:, 10], "E": meta[:, 11], "p": p_true}
SPEC = [("pT", "p_T", (15, 100), (-15, 15), 80), ("px", "p_x", (-90, 90), (-12, 12), 80), ("py", "p_y", (-90, 90), (-12, 12), 80),
        ("pz", "p_z", (0, 1000), (-150, 150), 80), ("p", "p", (0, 1000), (-150, 150), 80), ("E", "E", (0, 1000), (-150, 150), 80),
        ("mee", "m_ee", (60, 120), (-25, 25), 60)]
SETS = {"repro": ["RECO", "CT-S", "CT", "MU"], "trk": ["RECO", "CT", "T6", "T8", "T9", "MU"], "pf": ["RECO", "T9", "P1", "P3", "S1", "MU"],
        "best": ["RECO", "CT", "T9", "P5", "P5-EC", "MU"], "closure": ["RECO", "P5", "P6", "T10", "P7a", "P7b", "MU"],
        "seeds": ["RECO", "P5", "P5-s7", "P5-s123", "P5-E", "P5-EC", "MU"], "control": ["RECO", "P1", "P1c", "MU"]}
SET_DESC = {
    "repro": ("复现幻灯片：默认重建与只用量能器的 Cell Transformer（CT-S 小网络约 3 万参数，CT 大网络约 8 万参数）", "slide reproduction: default reconstruction versus the calorimeter-only Cell Transformer (CT-S small, ~31k parameters; CT large, ~81k)"),
    "trk": ("加入径迹后的几种读出方式：CT 只用量能器，T6 单值回归，T8 门控双头，T9 混合密度输出", "the readouts after adding the track: CT calorimeter only, T6 single-value regression, T8 gated two-head, T9 mixture-density output"),
    "pf": ("粒子流家族：T9 与粒子流 P1（小网络）、P3（大网络）和两级算法 S1", "the particle-flow family: T9 versus particle flow P1 (small), P3 (large) and the two-stage algorithm S1"),
    "best": ("最佳算法一览：T9、P5（粒子流输入 + 混合密度输出）与 BERYL v1.0.0（P5-EC，三种子集成加后校准）", "the best algorithms: T9, P5 (particle-flow inputs + mixture-density output) and BERYL v1.0.0 (P5-EC, three-seed ensemble + post-calibration)"),
    "closure": ("“了断”实验：给 P5 再加径迹击中 token 和分段拟合量（P6）、给 T9 加同样的东西（T10）、给 P5 加 7×7 ECAL digit（P7a）及经典去饱和输入（P7b）", "the closure tests: P5 plus track-hit tokens and segment refit quantities (P6), the same additions to T9 (T10), P5 plus 7x7 ECAL digits (P7a) and classical desaturation inputs (P7b)"),
    "seeds": ("P5 的三个种子（42、7、123）、三种子集成 P5-E 以及集成加后校准 P5-EC", "the three seeds of P5 (42, 7, 123), the three-seed ensemble P5-E and the ensemble with post-calibration P5-EC"),
    "control": ("对照：P1 与 P1c；P1c 把饱和 cell 换成 MC 真值能量，不是可用算法，只用来衡量饱和造成的损失", "control: P1 versus P1c; P1c uses MC-truth energies in saturated cells, is not a usable algorithm, and only measures the cost of saturation")}


def clab(code, lang):
    if code == "P1c":
        return T(lang, "P1c（对照，非可用算法）", "P1c (control, not usable)")
    return style.lab(code, lang)


def comp_fig(lang, name, v, rng, res_rng, nb, path, mu_reco, mu_true, vline=None):
    """Language-parametrised copy of t9_explain_page.fig_mu.  v: dict code->array plus 'TRUE'.  Muons: reco only, scaled to electron count."""
    style.setup(lang)
    keys = [k for k in v if k != "TRUE"]
    w = np.full(len(mu_reco), len(v["TRUE"]) / len(mu_reco))
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    ax = axs[0]; bins = np.linspace(rng[0], rng[1], nb + 1)
    ax.hist(v["TRUE"], bins=bins, histtype="stepfilled", color=COL["TRUE"], edgecolor="k", lw=1.3, alpha=0.8, label=style.lab("TRUE", lang) + T(lang, "（电子）", " (electrons)"))
    for k in keys:
        ax.stairs(np.histogram(v[k], bins=bins)[0], bins, color=COL[k], lw=1.9, label=clab(k, lang))
    ax.stairs(np.histogram(mu_reco, bins=bins, weights=w)[0], bins, color="k", lw=2.2, ls="--",
              label=style.lab("MU", lang) + T(lang, "，按电子条目数归一", ", scaled to the electron count"))
    if vline is not None:
        ax.axvline(vline, color="k", ls=":", lw=0.9)
    xl = f"{name} [{GEV}]" if name != "m_ee" else T(lang, "m_ee（缪子：m_μμ） [GeV]", "m_ee (muons: m_μμ) [GeV]")
    ax.set_xlabel(xl); ax.set_ylabel(T(lang, "条目数", "Entries")); ax.set_title(T(lang, f"{name}：分布叠加", f"{name}: distributions"))
    ax.legend(loc="best", fontsize=8.5)
    ax = axs[1]; bins = np.linspace(res_rng[0], res_rng[1], 101); st = {}
    for k in keys:
        dd = v[k] - v["TRUE"]; st[k] = {"median": float(np.median(dd)), "sigma68": float(sigma68(dd))}
        ax.stairs(np.histogram(dd, bins=bins)[0], bins, color=COL[k], lw=1.9,
                  label=f"{clab(k, lang)}: " + T(lang, "中位数", "median") + f" {st[k]['median']:+.2f}, σ68 = {st[k]['sigma68']:.2f} {GEV}")
    dd = mu_reco - mu_true; st["MU"] = {"median": float(np.median(dd)), "sigma68": float(sigma68(dd))}
    ax.stairs(np.histogram(dd, bins=bins, weights=w)[0], bins, color="k", lw=2.2, ls="--",
              label=f"{style.lab('MU', lang)}: " + T(lang, "中位数", "median") + f" {st['MU']['median']:+.2f}, σ68 = {st['MU']['sigma68']:.2f} {GEV}")
    ax.axvline(0, color="k", ls=":", lw=0.9)
    ref = name if name != "m_ee" else "m"
    ax.set_xlabel(T(lang, f"{ref} − {ref}（MC 真值） [GeV]", f"{ref} − {ref}(MC truth) [GeV]") + (T(lang, "；缪子：m_μμ − m_μμ（真值）", "; muons: m_μμ − m_μμ(truth)") if name == "m_ee" else ""))
    ax.set_ylabel(T(lang, "条目数", "Entries")); ax.set_title(T(lang, f"{name}：与 MC 真值之差（越窄越好）", f"{name}: residual to MC truth (narrower is better)"))
    ax.legend(loc="upper left", fontsize=8.5); ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    fig.tight_layout(); fig.savefig(path, facecolor="white"); plt.close(fig)
    return st


manifest = []
facts["comparison_sets"] = {}
for sname, codes in SETS.items():
    algs = [c for c in codes if c != "MU"]
    facts["comparison_sets"][sname] = {"codes": codes, "per_variable": {}}
    for var, sym, rng, rr, nb in SPEC:
        if var == "mee":
            v = {"TRUE": m4(*[true[c][PI] + true[c][PJ] for c in ("px", "py", "pz", "E")])}
            for c in algs:
                F = np.exp(pred[c])
                v[c] = m4(*[(reco[q] * F)[PI] + (reco[q] * F)[PJ] for q in ("px", "py", "pz", "E")])
            mu_r, mu_t = mu_pair["reco"], mu_pair["true"]; vl = MZ
        else:
            v = {"TRUE": true[var]}
            for c in algs:
                v[c] = reco[var] * np.exp(pred[c])
            mu_r, mu_t = mu_leg["reco"][var], mu_leg["true"][var]; vl = None
        st = None
        for lang in ("zh", "en"):
            st = comp_fig(lang, sym, v, rng, rr, nb, os.path.join(FIG[lang], f"cmp_{sname}_{var}.png"), mu_r, mu_t, vline=vl)
        facts["comparison_sets"][sname]["per_variable"][var] = st
        sig = ", ".join(f"{c} {st[c]['sigma68']:.2f}" for c in algs) + f", muons {st['MU']['sigma68']:.2f}"
        sigz = "、".join(f"{c} {st[c]['sigma68']:.2f}" for c in algs) + f"、缪子 {st['MU']['sigma68']:.2f}"
        sig = sig.replace("P1c ", "P1c (control) "); sigz = sigz.replace("P1c ", "P1c（对照） ")
        if var == "mee":
            tail_en = " The m_ee panel uses electron pairs of one event; the muon curve is m_μμ of Z→μμ events and its residual is m_μμ − m_μμ,true."
            tail_zh = " m_ee 来自同一事件的两个电子；缪子曲线为 Z→μμ 的 m_μμ，右图为 m_μμ − m_μμ,真值。"
        else:
            tail_en = " The muon curve is the default muon reconstruction (Z→μμ MC), scaled to the electron entry count; it is a resolution reference, not an electron result."
            tail_zh = " 缪子曲线是 Z→μμ MC 的默认缪子重建，按电子条目数归一，只作分辨率参考而不是电子结果。"
        ctl_en = " P1c is a control (saturated cells filled with MC-truth energy), not a usable algorithm." if "P1c" in algs else ""
        ctl_zh = " P1c 是对照（饱和 cell 用 MC 真值能量），不是可用算法。" if "P1c" in algs else ""
        cap_en = (f"Standard comparison '{sname}' for {sym}: {SET_DESC[sname][1]}. Left: distributions with MC truth (grey fill); right: residual reco − truth, "
                  f"σ68 [GeV] of the curves: {sig}.{tail_en}{ctl_en}")
        cap_zh = (f"标准对比图“{sname}”，变量 {sym}：{SET_DESC[sname][0]}。左：分布叠加（灰色填充为 MC 真值）；右：重建与真值之差，各曲线 σ68 [GeV]：{sigz}。{tail_zh}{ctl_zh}")
        manifest.append({"id": f"cmp_{sname}_{var}", "file_zh": f"figures/zh/cmp_{sname}_{var}.png", "file_en": f"figures/en/cmp_{sname}_{var}.png",
                         "caption_zh": cap_zh, "caption_en": cap_en,
                         "numbers": {"sigma68_GeV": {c: st[c]["sigma68"] for c in st}, "median_GeV": {c: st[c]["median"] for c in st}},
                         "source": "scripts/figs_A.py; data_v4/test.npz, runs_v2/{" + ",".join(RUN_OF[c] for c in algs if RUN_OF.get(c)) + "}/test_pred.npz; zmumu_mc_cell_tracker_subjob_0000.root via load_mu()"})
    print("set", sname, "done", round(time.time() - T0), "s", flush=True)

# ---------------------------------------------------------------- summary bar charts
ALLC = [c for c in CODES if c != "MU"]
HATCH = {"P1c", "Z1"}


def bar_chart(lang, key, fname, xlab_zh, xlab_en, ref, ref_lab_zh, ref_lab_en, fmt, higher_better=False, xlim=None):
    style.setup(lang)
    vals = sorted(ALLC, key=lambda c: M[c][key], reverse=higher_better)
    fig, ax = plt.subplots(figsize=(12, 0.27 * len(vals) + 1.6))
    ypos = np.arange(len(vals))[::-1]
    for yy, c in zip(ypos, vals):
        ax.barh(yy, M[c][key], color=COL[c], edgecolor="k" if c in HATCH else COL[c], hatch="///" if c in HATCH else None, lw=0.8)
        note = (T(lang, "  不可比较（对照）", "  not comparable (control)") if c == "P1c" else
                T(lang, "  不可比较（Z 质量约束）", "  not comparable (Z-mass constrained)") if c == "Z1" else "")
        ax.text(M[c][key], yy, " " + fmt(M[c][key]) + note, va="center", fontsize=8)
    ax.set_yticks(ypos); ax.set_yticklabels(vals, fontsize=9)
    ax.axvline(ref, color="k", ls="--", lw=1.6, label=T(lang, ref_lab_zh, ref_lab_en) + f" = {fmt(ref)}")
    ax.set_xlabel(T(lang, xlab_zh, xlab_en)); ax.legend(loc="lower right" if not higher_better else "lower left", fontsize=9)
    ax.set_xlim(*(xlim if xlim else (0, max(max(M[c][key] for c in vals), ref) * 1.45)))
    ax.grid(axis="x", alpha=0.3); ax.set_axisbelow(True)
    ax.set_title(T(lang, "（斜线填充：P1c 为对照、Z1 的 m_ee 被约束，均不能与其他算法直接比较）", "(hatched: P1c is a control and Z1 is Z-mass constrained; neither is directly comparable)"), fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG[lang], fname + ".png"), facecolor="white"); plt.close(fig)
    return vals


f4 = lambda v: f"{v:.4f}"
f3p = lambda v: f"{100 * v:.1f}%"
f2 = lambda v: f"{v:.2f}"
for lang in ("zh", "en"):
    order_s68 = bar_chart(lang, "s68", "summary_s68_bar", "响应 σ68（越小越好）", "Response σ68 (smaller is better)", MU["s68"], "缪子参考 σ68", "muon reference σ68", f4)
    bar_chart(lang, "in2", "summary_in2_bar", "响应落在 ±2% 内的比例（越大越好）", "Fraction with |R−1| < 2% (larger is better)", MU["in2"], "缪子参考", "muon reference", f3p, higher_better=True, xlim=(0, 1.0))
    bar_chart(lang, "m_sig", "summary_mee_sigma_bar", "m_ee 的 DSCB σ [GeV]（越小越好）", "DSCB σ of m_ee [GeV] (smaller is better)", MU["m_sig"], "缪子 m_μμ 参考 σ", "muon m_μμ reference σ", f2)
bc = [c for c in order_s68 if c not in HATCH]
cap = {"summary_s68_bar": (
    f"全部算法的响应 σ68，按从好到坏排序，虚线为 Z→μμ 缪子的参考值 {MU['s68']:.4f}。默认重建 RECO 为 {M['RECO']['s68']:.4f}；可用算法中最好的是 {bc[0]}（{M[bc[0]]['s68']:.4f}），其次 {bc[1]}（{M[bc[1]]['s68']:.4f}）；最好的算法仍是缪子参考的 {M[bc[0]]['s68'] / MU['s68']:.1f} 倍。"
    f"斜线填充的 P1c（{M['P1c']['s68']:.4f}，把饱和 cell 换成真值的对照）和 Z1（{M['Z1']['s68']:.4f}，用了 Z 质量约束）不能与其他算法直接比较。",
    f"Response σ68 of all algorithms, sorted from best to worst; the dashed line is the Z→μμ muon reference, {MU['s68']:.4f}. The default reconstruction RECO has {M['RECO']['s68']:.4f}; among usable algorithms the best is {bc[0]} ({M[bc[0]]['s68']:.4f}) followed by {bc[1]} ({M[bc[1]]['s68']:.4f}), still {M[bc[0]]['s68'] / MU['s68']:.1f} times the muon reference. "
    f"The hatched bars P1c ({M['P1c']['s68']:.4f}, control with MC-truth energies in saturated cells) and Z1 ({M['Z1']['s68']:.4f}, Z-mass constrained) are not comparable with the others."),
    "summary_in2_bar": (
    f"落在真值 ±2% 以内的电子比例（越大越好），按从好到坏排序，虚线为缪子参考 {100 * MU['in2']:.1f}%。RECO 为 {100 * M['RECO']['in2']:.1f}%，T9 为 {100 * M['T9']['in2']:.1f}%，P5 为 {100 * M['P5']['in2']:.1f}%，P5-EC 为 {100 * M['P5-EC']['in2']:.1f}%。P1c 与 Z1 用斜线标出，不可直接比较。",
    f"Fraction of electrons within ±2% of the true pT (larger is better), sorted from best to worst; the dashed line is the muon reference, {100 * MU['in2']:.1f}%. RECO reaches {100 * M['RECO']['in2']:.1f}%, T9 {100 * M['T9']['in2']:.1f}%, P5 {100 * M['P5']['in2']:.1f}% and P5-EC {100 * M['P5-EC']['in2']:.1f}%. P1c and Z1 are hatched and not directly comparable."),
    "summary_mee_sigma_bar": (
    f"m_ee 双侧 Crystal Ball（DSCB）拟合的 σ [GeV]，按从小到大排序，虚线为缪子 m_μμ 的参考值 {MU['m_sig']:.2f} GeV。RECO 为 {M['RECO']['m_sig']:.2f} GeV，T9 为 {M['T9']['m_sig']:.2f} GeV，P5 为 {M['P5']['m_sig']:.2f} GeV，P5-EC 为 {M['P5-EC']['m_sig']:.2f} GeV。Z1 的 m_ee 被质量约束，P1c 是对照，均用斜线标出且不能比较。",
    f"σ of the double-sided Crystal Ball (DSCB) fit of m_ee in GeV, sorted from smallest to largest; the dashed line is the muon m_μμ reference, {MU['m_sig']:.2f} GeV. RECO has {M['RECO']['m_sig']:.2f} GeV, T9 {M['T9']['m_sig']:.2f} GeV, P5 {M['P5']['m_sig']:.2f} GeV and P5-EC {M['P5-EC']['m_sig']:.2f} GeV. Z1 constrains m_ee and P1c is a control; both are hatched and not comparable.")}
for fid, key in (("summary_s68_bar", "s68"), ("summary_in2_bar", "in2"), ("summary_mee_sigma_bar", "m_sig")):
    manifest.append({"id": fid, "file_zh": f"figures/zh/{fid}.png", "file_en": f"figures/en/{fid}.png", "caption_zh": cap[fid][0], "caption_en": cap[fid][1],
                     "numbers": {**{c: M[c][key] for c in ALLC}, "MU": MU[key]}, "source": "scripts/figs_A.py; facts_A.json codes.*.metrics"})

# params vs s68
pn = {c: codes_f[c]["n_params"] for c in ALLC if c != "RECO"}
OFF = {"P5": (6, 6), "P5-s7": (6, -9), "P5-s123": (-34, -10), "P5-E": (6, 6), "P5-EC": (6, -10), "P5-C": (-26, 6), "P6": (6, 6), "P7a": (6, -10), "P7b": (6, 6),
       "T10": (-26, 6), "T11": (6, -10), "T12": (6, 5), "P4": (-22, -10), "T1": (-22, 5), "T2": (-22, -10), "T3": (6, 6), "T5": (6, -10), "T4": (6, 6), "T7": (-22, 6),
       "P2": (6, -10), "S2": (6, 6), "S3": (-22, 6), "S4": (6, -10)}
for lang in ("zh", "en"):
    style.setup(lang)
    fig, ax = plt.subplots(figsize=(12, 7))
    for c, n_ in pn.items():
        hol = c in HATCH
        ax.scatter(n_, M[c]["s68"], s=55, facecolor="white" if hol else COL[c], edgecolor=COL[c] if hol else "k", lw=1.6 if hol else 0.6, zorder=3)
        ax.annotate(c, (n_, M[c]["s68"]), xytext=OFF.get(c, (5, 4)), textcoords="offset points", fontsize=8)
    ax.axhline(MU["s68"], color="k", ls="--", lw=1.4, label=T(lang, f"缪子参考 {MU['s68']:.4f}", f"muon reference {MU['s68']:.4f}"))
    ax.set_xscale("log"); ax.set_xlabel(T(lang, "可训练参数数（P5-E、P5-EC 为三个种子之和）", "Trainable parameters (P5-E and P5-EC: sum over the three seeds)"))
    ax.set_ylabel(T(lang, "响应 σ68", "Response σ68")); ax.set_ylim(0.0, 0.075); ax.grid(alpha=0.3)
    ax.set_title(T(lang, f"（空心点：P1c 为对照，Z1 用了 Z 质量约束，不可直接比较；RECO 的 σ68 = {M['RECO']['s68']:.4f} 在图外，且无参数）",
                   f"(open markers: P1c control and Z1 Z-mass constrained, not comparable; RECO, σ68 = {M['RECO']['s68']:.4f}, is off scale and has no parameters)"), fontsize=9)
    ax.legend(loc="upper right"); fig.tight_layout(); fig.savefig(os.path.join(FIG[lang], "summary_params_vs_s68.png"), facecolor="white"); plt.close(fig)
n_big = codes_f["T9"]["n_params"]
manifest.append({"id": "summary_params_vs_s68", "file_zh": "figures/zh/summary_params_vs_s68.png", "file_en": "figures/en/summary_params_vs_s68.png",
                 "caption_zh": (f"各算法的可训练参数数与响应 σ68 的关系（横轴对数，纵轴截在 0.075，RECO 的 {M['RECO']['s68']:.4f} 在图外；P1c 与 Z1 为空心点）。参数数在 {codes_f['CT-S']['n_params']:,}（CT-S）到 {codes_f['S1']['n_params']:,}（S1）之间（P5-E、P5-EC 按三个种子之和计），"
                                f"但 σ68 主要由输入信息与输出方式决定而不是参数数：约 {n_big:,} 参数的 T9 为 {M['T9']['s68']:.4f}，约 {codes_f['P5']['n_params']:,} 参数的 P5 为 {M['P5']['s68']:.4f}，参数最多的单模型 S1 为 {M['S1']['s68']:.4f}。"),
                 "caption_en": (f"Trainable parameters versus response σ68 for all algorithms (log x axis; the y axis stops at 0.075, so RECO at {M['RECO']['s68']:.4f} is off scale; P1c and Z1 are open markers). Parameter counts run from {codes_f['CT-S']['n_params']:,} (CT-S) to {codes_f['S1']['n_params']:,} (S1) (P5-E and P5-EC count the three seeds), "
                                f"but σ68 is set mainly by the input information and the output form rather than by size: T9 with ~{n_big:,} parameters gives {M['T9']['s68']:.4f}, P5 with ~{codes_f['P5']['n_params']:,} gives {M['P5']['s68']:.4f}, and S1, the largest single model, gives {M['S1']['s68']:.4f}."),
                 "numbers": {c: {"n_params": pn[c], "s68": M[c]["s68"]} for c in pn}, "source": "scripts/figs_A.py; runs_v2/*/history.json n_params, facts_A.json"})

# de-biased stacked bar
for lang in ("zh", "en"):
    style.setup(lang)
    fig, ax = plt.subplots(figsize=(12, 5.6))
    for i, c in enumerate(DEB):
        a, b = deb[c]["s68_debiased"], deb[c]["bias_contribution"]
        ax.bar(i, a, color=COL[c], edgecolor="k", lw=0.6)
        ax.bar(i, b, bottom=a, color="white", edgecolor=COL[c], hatch="//", lw=1.0)
        ax.text(i, a + b, f"{a + b:.4f}\n({a:.4f})", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(DEB))); ax.set_xticklabels(DEB); ax.set_ylabel(T(lang, "响应 σ68", "Response σ68")); ax.set_ylim(0, deb["RECO"]["s68"] * 1.18)
    ax.axhline(MU["s68"], color="k", ls="--", lw=1.3)
    ax.legend(handles=[Patch(fc="0.6", ec="k", label=T(lang, "去偏后的 σ68（实心）", "de-biased σ68 (solid)")),
                       Patch(fc="white", ec="0.3", hatch="//", label=T(lang, "偏差贡献 = σ68 − 去偏后 σ68（斜线）", "bias contribution = σ68 − de-biased σ68 (hatched)")),
                       plt.Line2D([], [], color="k", ls="--", label=T(lang, f"缪子参考 {MU['s68']:.4f}", f"muon reference {MU['s68']:.4f}"))], loc="upper right", fontsize=9)
    ax.set_title(T(lang, "柱顶标注：总 σ68（括号内为去偏后的值）；去偏 = 每个真实辐射量分档内的响应除以该档中位数", "Labels: total σ68 (de-biased value in brackets); de-biasing divides the response by the median of its true-radiation bin"), fontsize=9)
    ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(FIG[lang], "summary_debias.png"), facecolor="white"); plt.close(fig)
dd = deb
manifest.append({"id": "summary_debias", "file_zh": "figures/zh/summary_debias.png", "file_en": "figures/en/summary_debias.png",
                 "caption_zh": (f"去偏分析：把每个电子的响应除以其所在“真实辐射量”分档（{', '.join(FB_LAB)}）的响应中位数后再算 σ68，实心部分是去偏后的 σ68，斜线部分是偏差的贡献。"
                                f"RECO 从 {dd['RECO']['s68']:.4f} 降到 {dd['RECO']['s68_debiased']:.4f}，T9 从 {dd['T9']['s68']:.4f} 到 {dd['T9']['s68_debiased']:.4f}，P5 从 {dd['P5']['s68']:.4f} 到 {dd['P5']['s68_debiased']:.4f}，P5-EC 从 {dd['P5-EC']['s68']:.4f} 到 {dd['P5-EC']['s68_debiased']:.4f}；"
                                f"P5 的偏差贡献（{dd['P5']['bias_contribution']:.4f}）与 RECO（{dd['RECO']['bias_contribution']:.4f}）相比见图。真实辐射量取自 P3 测试文件中的真值 E_up_true / p。"),
                 "caption_en": (f"De-biasing analysis: each electron's response is divided by the median response of its true-radiation bin ({', '.join(FB_LAB)}) before σ68 is computed; the solid part is the de-biased σ68 and the hatched part is the contribution of the bias. "
                                f"RECO falls from {dd['RECO']['s68']:.4f} to {dd['RECO']['s68_debiased']:.4f}, T9 from {dd['T9']['s68']:.4f} to {dd['T9']['s68_debiased']:.4f}, P5 from {dd['P5']['s68']:.4f} to {dd['P5']['s68_debiased']:.4f} and P5-EC from {dd['P5-EC']['s68']:.4f} to {dd['P5-EC']['s68_debiased']:.4f}; "
                                f"the bias contributions are {dd['P5']['bias_contribution']:.4f} for P5 and {dd['RECO']['bias_contribution']:.4f} for RECO. The true radiated fraction is E_up_true / p from the P3 test file."),
                 "numbers": {c: {k: dd[c][k] for k in ("s68", "s68_debiased", "bias_contribution")} for c in DEB}, "source": "scripts/figs_A.py; runs_v2/pf_big/test_pred.npz E_up_true; FB_BINS of t9_explain_page"})

# ---------------------------------------------------------------- training curves
CURVE = ["CT", "T6", "T8", "T9", "P3", "S1", "P4", "P5", "P6", "P7a"]
SEL = {"P3": "val_p", "S1": "val_final", "P4": "val_nll", "P5": "val_nll", "P6": "val_nll", "P7a": "val_nll"}
SEL_DESC = {"val_p": ("动量项验证损失 val_p", "momentum-term validation loss val_p"), "val_final": ("最终四动量项验证损失 val_final", "final four-momentum validation loss val_final"),
            "val_nll": ("混合密度负对数似然 val_nll", "mixture-density NLL val_nll")}
for c in CURVE:
    h = H(RUN_OF[c]); hh = h["history"]; ep = np.arange(1, len(hh["train"]) + 1); be = h["best_epoch"] + 1
    sel = SEL.get(c)
    for lang in ("zh", "en"):
        style.setup(lang)
        two = sel is not None
        fig, axs = plt.subplots(1, 2 if two else 1, figsize=(12 if two else 7, 4.4))
        axs = np.atleast_1d(axs)
        ax = axs[0]
        ax.plot(ep, hh["train"], color=COL[c], lw=1.8, label=T(lang, "训练损失", "train loss"))
        ax.plot(ep, hh["val"], color=COL[c], lw=1.8, ls="--", label=T(lang, "验证损失", "validation loss"))
        ax.axvline(be, color="k", ls=":", lw=1.2, label=T(lang, f"最优 epoch = {be}", f"best epoch = {be}"))
        ax.plot([be], [hh["val"][be - 1]], "ko", ms=6)
        ax.set_xlabel("epoch"); ax.set_ylabel(T(lang, "损失（总）", "loss (total)")); ax.set_title(f"{c}: " + T(lang, "训练 / 验证损失", "train / validation loss")); ax.grid(alpha=0.3); ax.legend(fontsize=9)
        if two:
            ax = axs[1]
            ax.plot(ep, hh[sel], color=COL[c], lw=1.8, label=T(lang, SEL_DESC[sel][0], SEL_DESC[sel][1]))
            ax.axvline(be, color="k", ls=":", lw=1.2, label=T(lang, f"最优 epoch = {be}（据此选取）", f"best epoch = {be} (selected on this)"))
            ax.plot([be], [hh[sel][be - 1]], "ko", ms=6)
            ax.set_xlabel("epoch"); ax.set_ylabel(T(lang, "选模指标", "selection metric")); ax.set_title(f"{c}: " + T(lang, "用于选最优 epoch 的验证指标", "validation metric used to pick the best epoch")); ax.grid(alpha=0.3); ax.legend(fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(FIG[lang], f"train_curves_{c}.png"), facecolor="white"); plt.close(fig)
    tr, va = hh["train"], hh["val"]
    selnote_zh = f" 右图是选最优 epoch 所依据的指标（{SEL_DESC[sel][0]}），其最小值与总验证损失的最小值不一定在同一个 epoch。" if sel else ""
    selnote_en = f" The right panel shows the metric on which the best epoch was selected ({SEL_DESC[sel][1]}); its minimum need not coincide with the minimum of the total validation loss." if sel else ""
    manifest.append({"id": f"train_curves_{c}", "file_zh": f"figures/zh/train_curves_{c}.png", "file_en": f"figures/en/train_curves_{c}.png",
                     "caption_zh": (f"{c}（运行 {RUN_OF[c]}）的训练与验证损失随 epoch 的变化，共训练 {len(tr)} 个 epoch，最优 epoch 为第 {be} 个（竖虚线），该处验证损失 {va[be - 1]:.4f}；最后一个 epoch 的训练 / 验证损失为 {tr[-1]:.4f} / {va[-1]:.4f}，参数 {h['n_params']:,} 个，训练耗时 {h['train_time_s'] / 3600:.1f} 小时。"
                                    f"损失的定义随训练器而异，绝对值不能跨算法直接比较。{selnote_zh}"),
                     "caption_en": (f"Training and validation loss of {c} (run {RUN_OF[c]}) versus epoch: {len(tr)} epochs were trained and the best epoch is {be} (dotted line) with validation loss {va[be - 1]:.4f}; at the last epoch the train / validation loss is {tr[-1]:.4f} / {va[-1]:.4f}. The model has {h['n_params']:,} parameters and trained for {h['train_time_s'] / 3600:.1f} h. "
                                    f"The loss definition differs between trainers, so absolute values are not comparable across algorithms.{selnote_en}"),
                     "numbers": {"epochs_run": len(tr), "best_epoch_1based": be, "val_at_best": va[be - 1], "train_last": tr[-1], "val_last": va[-1], "n_params": h["n_params"], "train_time_s": h["train_time_s"]},
                     "source": f"scripts/figs_A.py; runs_v2/{RUN_OF[c]}/history.json"})

# overlay: validation loss normalised to its minimum: 1 + (v - vmin)/|vmin| (equals v/vmin for positive losses, monotone for negative NLL)
OV = ["T9", "P4", "P5", "P6", "P7a", "P7b"]
ovh = {c: H(RUN_OF[c]) for c in OV}
amin = [int(np.argmin(ovh[c]["history"]["val"])) + 1 for c in OV]
for lang in ("zh", "en"):
    style.setup(lang)
    fig, ax = plt.subplots(figsize=(8, 5))
    for c in OV:
        v = np.array(ovh[c]["history"]["val"]); vn = 1 + (v - v.min()) / abs(v.min())
        ax.plot(np.arange(1, len(v) + 1), vn, color=COL[c], lw=1.8, label=f"{c} ({T(lang, '最优', 'best')} {ovh[c]['best_epoch'] + 1})")
        ax.plot([int(np.argmin(v)) + 1], [1.0], "o", color=COL[c], ms=5)
    ax.set_ylim(0.98, 1.5); ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    ax.set_ylabel(T(lang, "验证损失 / 其最小值（1 + (v − v_min)/|v_min|）", "validation loss / its minimum (1 + (v − v_min)/|v_min|)"))
    ax.set_title(T(lang, "验证损失（归一到各自最小值）", "Validation loss normalised to its minimum")); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG[lang], "train_curves_val_overlay.png"), facecolor="white"); plt.close(fig)
last_over = {c: float(1 + (ovh[c]["history"]["val"][-1] - min(ovh[c]["history"]["val"])) / abs(min(ovh[c]["history"]["val"]))) for c in OV}
lo_, hi_ = min(last_over.values()), max(last_over.values())
manifest.append({"id": "train_curves_val_overlay", "file_zh": "figures/zh/train_curves_val_overlay.png", "file_en": "figures/en/train_curves_val_overlay.png",
                 "caption_zh": ("T9、P4、P5、P6、P7a、P7b 的验证损失归一到各自最小值（1 + (v − v_min)/|v_min|，对负的负对数似然也适用），圆点为各自的最小值位置。"
                                f"六者的最小值出现在第 {min(amin)}–{max(amin)} 个 epoch，最后一个 epoch 的归一值在 {lo_:.3f}–{hi_:.3f} 之间，即回升很小，没有明显的过拟合发散；"
                                f"各自的 σ68 为 T9 {M['T9']['s68']:.4f}、P4 {M['P4']['s68']:.4f}、P5 {M['P5']['s68']:.4f}、P6 {M['P6']['s68']:.4f}、P7a {M['P7a']['s68']:.4f}、P7b {M['P7b']['s68']:.4f}。"),
                 "caption_en": ("Validation loss of T9, P4, P5, P6, P7a and P7b, normalised to each run's minimum (1 + (v − v_min)/|v_min|, which also works for the negative NLL); dots mark the minima. "
                                f"The minima occur at epochs {min(amin)}–{max(amin)} and the normalised value at the last epoch lies between {lo_:.3f} and {hi_:.3f}, i.e. the rise afterwards is small and there is no strong overfitting divergence; "
                                f"the σ68 values are T9 {M['T9']['s68']:.4f}, P4 {M['P4']['s68']:.4f}, P5 {M['P5']['s68']:.4f}, P6 {M['P6']['s68']:.4f}, P7a {M['P7a']['s68']:.4f}, P7b {M['P7b']['s68']:.4f}."),
                 "numbers": {c: {"best_epoch_1based": ovh[c]["best_epoch"] + 1, "argmin_val_epoch_1based": a, "min_val": float(min(ovh[c]["history"]["val"])), "last_over_min": last_over[c]} for c, a in zip(OV, amin)},
                 "source": "scripts/figs_A.py; runs_v2/<run>/history.json (val)"})

# ---------------------------------------------------------------- write
facts["runtime_s"] = round(time.time() - T0, 1)
facts["figure_counts"] = {l: len(manifest) for l in ("zh", "en")}
json.dump(facts, open(os.path.join(BUILD, "facts_A.json"), "w"), indent=1, ensure_ascii=False, default=float)
json.dump(manifest, open(os.path.join(BUILD, "figures", "manifest_A.json"), "w"), indent=1, ensure_ascii=False, default=float)
print("figures per language:", len(manifest), "runtime", round(time.time() - T0), "s")
