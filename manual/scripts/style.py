# Author: Hengne Li <Hengne.Li@cern.ch>
"""Shared plotting style for the BERYL manual: fixed colours per algorithm code, language set-up, paths.

    import sys; sys.path.insert(0, "<BUILD>/scripts"); import style
    style.setup("zh")            # or "en"
    c = style.COL["P5"]; label = style.lab("RECO", "en")
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/Users/lihengne/local/ai/projects/20260929ElectronReco"
BUILD = os.path.join(ROOT, "BERYL_manual_build_2026-10-02")
PIPE = os.path.join(ROOT, "pipeline")
if PIPE not in sys.path:
    sys.path.insert(0, PIPE)
FIG = {l: os.path.join(BUILD, "figures", l) for l in ("zh", "en")}
REG = {a["code"]: a for a in json.load(open(os.path.join(BUILD, "registry.json")))["algorithms"]}

COL = {"TRUE": "#bbbbbb", "RECO": "#1f77b4", "CT-S": "#98df8a", "CT": "#2ca02c", "T1": "#c5b0d5", "T2": "#aec7e8", "T3": "#c49c94",
       "T4": "#f7b6d2", "T5": "#dbdb8d", "T6": "#9467bd", "T7": "#ffbb78", "T8": "#8c564b", "T9": "#ff7f0e", "T10": "#ad494a",
       "T11": "#e7969c", "T12": "#7b4173", "P1": "#9edae5", "P2": "#c7c7c7", "P3": "#17becf", "P1c": "#393b79", "S1": "#e377c2",
       "S2": "#f7b6d2", "S3": "#843c39", "S4": "#d6616b", "P4": "#7f7f7f", "P5": "#d62728", "P5-s7": "#ff9896", "P5-s123": "#e7969c",
       "P5-E": "#b5172b", "P5-C": "#c0392b", "P5-EC": "#8b0000", "P6": "#bcbd22", "P7a": "#0e7c86", "P7b": "#6b4c9a", "Z1": "#637939",
       "MU": "#000000"}
NAMES = {"TRUE": {"zh": "MC 真值", "en": "MC truth"}, "RECO": {"zh": "默认重建", "en": "Default reco"},
         "MU": {"zh": "Z→μμ 缪子（重建）", "en": "Z→μμ muons (reco)"}}


def lab(code, lang):
    """Legend label: special names for truth / reco / muons, otherwise the code itself."""
    return NAMES[code][lang] if code in NAMES else code


def desc(code, lang):
    return REG[code][lang]


def setup(lang):
    plt.rcdefaults()
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "STHeiti", "Arial Unicode MS"]
        plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["savefig.dpi"] = 130
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.grid"] = False


def T(lang, zh, en):
    """Pick the string for the current language."""
    return zh if lang == "zh" else en

# --- appended by agent C (extra codes used in the selection studies) ---
COL.update({"P5-f50": "#c2185b", "P5-f10": "#003f5c"})
