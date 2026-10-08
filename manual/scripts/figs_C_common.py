# Author: Hengne Li <Hengne.Li@cern.ch>
"""Common helpers for the figure scripts of agent C (figs_C_*.py): paths, data loading, manifest/facts bookkeeping and the
language-parametrised standard comparison figure (distributions + residual to MC truth, with the Z->mumu muon curve)."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style                                   # noqa: E402  (also puts ROOT/pipeline on sys.path)
import matplotlib.pyplot as plt                # noqa: E402
from style import ROOT, BUILD, COL, T          # noqa: E402

D4 = os.path.join(ROOT, "data_v4"); D5 = os.path.join(ROOT, "data_v5"); RUNS = os.path.join(ROOT, "runs_v2")
MANIFEST = os.path.join(BUILD, "figures", "manifest_C.json"); FACTS = os.path.join(BUILD, "facts_C.json")
LANGS = ("zh", "en")
MZ = 91.1876
SYM = {"pT": r"$p_\mathrm{T}$", "px": r"$p_x$", "py": r"$p_y$", "pz": r"$p_z$", "p": r"$p$", "E": r"$E$", "mee": r"$m_{ee}$"}
SPEC = [("pT", (15, 100), (-15, 15)), ("px", (-90, 90), (-12, 12)), ("py", (-90, 90), (-12, 12)),
        ("pz", (0, 1000), (-150, 150)), ("p", (0, 1000), (-150, 150)), ("E", (0, 1000), (-150, 150)), ("mee", (60, 120), (-25, 25))]


def s68(x):
    lo, hi = np.percentile(x, [16, 84]); return 0.5 * (hi - lo)


def m4(px, py, pz, e):
    return np.sqrt(np.maximum(e * e - px * px - py * py - pz * pz, 0.0))


def jclean(o):
    if isinstance(o, dict):
        return {str(k): jclean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jclean(v) for v in o]
    if isinstance(o, np.ndarray):
        return jclean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _update(path, fn):
    d = json.load(open(path)) if os.path.exists(path) else {}
    fn(d); json.dump(jclean(d), open(path, "w"), indent=1, ensure_ascii=False)


def register(fid, cap_zh, cap_en, numbers, source):
    """Add / replace the manifest entry of one figure (one manifest per agent, keyed by id)."""
    def f(d):
        lst = [e for e in d.get("figures", []) if e["id"] != fid]
        lst.append({"id": fid, "file_zh": f"figures/zh/{fid}.png", "file_en": f"figures/en/{fid}.png", "caption_zh": cap_zh, "caption_en": cap_en,
                    "numbers": numbers, "source": source})
        d["agent"] = "C"; d["figures"] = lst
    _update(MANIFEST, f)


def facts(section, dct):
    _update(FACTS, lambda d: d.__setitem__(section, dct))


def save(fig, fid, lang):
    fig.tight_layout(); os.makedirs(style.FIG[lang], exist_ok=True)
    fig.savefig(os.path.join(style.FIG[lang], f"{fid}.png"), dpi=130, facecolor="white"); plt.close(fig)


def per_lang(fn):
    """Run fn(lang) for both languages after resetting matplotlib to the language style."""
    for lang in LANGS:
        style.setup(lang); fn(lang)


def load_test():
    d = np.load(os.path.join(D4, "test.npz")); meta = d["meta"]; glob = d["glob_feats"]
    o = dict(d=d, meta=meta, glob=glob, y=d["target"].astype(np.float64), pt_reco=meta[:, 3], pt_true=meta[:, 4], pt_trk=meta[:, 12],
             p_true=np.sqrt(meta[:, 8] ** 2 + meta[:, 9] ** 2 + meta[:, 10] ** 2))
    o["spike"] = np.abs(o["pt_trk"] / o["pt_true"] - 1) < 0.03
    o["reco"] = {"pT": glob[:, 1], "px": glob[:, 2], "py": glob[:, 3], "pz": glob[:, 4], "p": glob[:, 0], "E": glob[:, 5]}
    o["true"] = {"pT": o["pt_true"], "px": meta[:, 8], "py": meta[:, 9], "pz": meta[:, 10], "E": meta[:, 11], "p": o["p_true"]}
    key = meta[:, 0].astype(np.int64) * 10 ** 7 + meta[:, 1].astype(np.int64)
    ordr = np.argsort(key, kind="stable"); same = key[ordr][:-1] == key[ordr][1:]
    o["i"], o["j"] = ordr[:-1][same], ordr[1:][same]
    return o


def load_run(run, meta):
    x = np.load(os.path.join(RUNS, run, "test_pred.npz")); assert np.allclose(x["meta"][:, :12], meta[:, :12]); return x


def cmp_figure(lang, key, truth, curves, mu_reco, mu_true, fid, normalize=False, nb=None, extra_title=""):
    """Standard comparison figure for variable `key` (pT, px, py, pz, p, E, mee).
    truth: values of the MC-truth curve; curves: list of dict(code, label, v, t) (algorithm values, truth of the same entries).
    Left: distributions (MC truth grey fill, algorithms as steps, muon reco dashed); right: residual (value - truth) with median / sigma68.
    Returns {code: {median, sigma68, n}} and the muon entry under "MU"."""
    rng, rr = {k: (a, b) for k, a, b in SPEC}[key]
    sym = SYM[key]; unit = "GeV"; nb = nb or (60 if key == "mee" else 80)
    fig, axs = plt.subplots(1, 2, figsize=(14, 5)); bins = np.linspace(rng[0], rng[1], nb + 1)
    ne = len(truth); wmu = np.full(len(mu_reco), 1.0 if normalize else ne / len(mu_reco))
    def dens(v, b, w=None):
        return np.histogram(v, bins=b, density=True)[0] if normalize else np.histogram(v, bins=b, weights=w)[0]
    ax = axs[0]
    ax.stairs(dens(truth, bins), bins, fill=True, color="#bbbbbb", alpha=0.85, label=style.NAMES["TRUE"][lang])
    ax.stairs(dens(truth, bins), bins, color="k", lw=1.1)
    for c in curves:
        ax.stairs(dens(c["v"], bins), bins, color=COL[c["code"]], lw=1.8, label=c["label"])
    mu_lab = style.lab("MU", lang) + T(lang, "（面积归一）", " (area-normalised)") if normalize else style.lab("MU", lang) + T(lang, "（按电子数缩放）", " (scaled to electron count)")
    ax.stairs(dens(mu_reco, bins, wmu), bins, color="k", lw=2.0, ls="--", label=mu_lab)
    if key == "mee":
        ax.axvline(MZ, color="k", ls=":", lw=0.9)
    ax.set_xlabel(f"{sym} [{unit}]"); ax.set_ylabel(T(lang, "概率密度 [1/GeV]", "Probability density [1/GeV]") if normalize else T(lang, "条目数", "Entries"))
    ax.set_title(f"{sym}: " + T(lang, "分布", "distributions") + extra_title); ax.legend(fontsize=8.3, loc="best")
    ax = axs[1]; br = np.linspace(rr[0], rr[1], 101); st = {}
    for c in curves:
        d = c["v"] - c["t"]; st[c["code"]] = {"median": float(np.median(d)), "sigma68": float(s68(d)), "n": int(len(d))}
        ax.stairs(dens(d, br), br, color=COL[c["code"]], lw=1.8, label=f"{c['label']}: " + T(lang, "中位数", "median") + f" {np.median(d):+.2f}, σ68 {s68(d):.2f}")
    d = mu_reco - mu_true; st["MU"] = {"median": float(np.median(d)), "sigma68": float(s68(d)), "n": int(len(d))}
    ax.stairs(dens(d, br, wmu), br, color="k", lw=2.0, ls="--", label=style.lab("MU", lang) + T(lang, "：中位数", ": median") + f" {np.median(d):+.2f}, σ68 {s68(d):.2f}")
    ax.axvline(0, color="k", ls=":", lw=0.9)
    ax.set_xlabel(f"{sym} − {sym}({style.NAMES['TRUE'][lang]}) [{unit}]"); ax.set_ylabel(T(lang, "概率密度 [1/GeV]", "Probability density [1/GeV]") if normalize else T(lang, "条目数", "Entries"))
    ax.set_title(f"{sym}: " + T(lang, "与 MC 真值之差（越窄越好）", "residual to MC truth (narrower is better)")); ax.legend(fontsize=8.3, loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    save(fig, fid, lang)
    return st
