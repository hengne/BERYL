# Author: Hengne Li <Hengne.Li@cern.ch>
"""sat_pulse figure (zh + en): ECAL electronics pulse shape vs ADC saturation, 25 ns sampling.
Illustrative (not from data): a Landau-like true pulse peaking ~6200 counts clipped at ADC 3839.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUILD = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SAT = 3839.0

def pulse(t):
    rise = np.exp(-((33.0 - t) / 9.0) ** 2)
    fall = np.exp(-(t - 33.0) / 30.0)
    return 6200.0 * np.where(t < 33.0, rise, fall)

t = np.linspace(0, 100, 2001)
y = pulse(t)
ts = np.array([12.5, 37.5, 62.5, 87.5])          # 25 ns samples (half-BX offset)
ys = pulse(ts)
sat_mask = ys > SAT

TXT = {
 "zh": dict(
   title="LHCb ECAL 电子学脉冲形状与 ADC 饱和截断（每 25 ns 采样一次）",
   x="时间 [ns]", y="ADC 计数",
   true="真实模拟脉冲（类 Landau 形状，我们看不到）",
   readout="实际读出（被饱和截断）",
   satline="ADC 饱和值 = 3839 counts（12-bit）",
   satsmp="饱和采样点（读数钉死在 3839）",
   edge="未饱和采样点（边沿信息存活）",
   green="真实峰值 ≈ 6200：信号本身并没有丢——\n但读数里看不到它；要靠未饱和的边沿\n采样点 + 已知脉冲模板反推",
   red="丢失的信息：峰值区被读成\n一个平台（3839），真实峰值\n是多少再也看不出来",
 ),
 "en": dict(
   title="LHCb ECAL electronics pulse shape vs ADC saturation (one sample every 25 ns)",
   x="time [ns]", y="ADC counts",
   true="True analog pulse (Landau-like, invisible to us)",
   readout="Readout (clipped at saturation)",
   satline="ADC saturation = 3839 counts (12-bit)",
   satsmp="Saturated sample (reads exactly 3839)",
   edge="Unsaturated samples (edge information survives)",
   green="True peak ~6200: the signal itself is not lost —\nbut the readout never shows it; recoverable only\nfrom the unsaturated edge samples + pulse template",
   red="LOST information: the peak region reads as\na flat plateau (3839); the true peak value\ncan no longer be seen",
 ),
}

plt.rcParams["axes.unicode_minus"] = False
for lang, T in TXT.items():
    if lang == "zh":
        plt.rcParams["font.family"] = ["PingFang HK", "Heiti TC", "STHeiti"]
    else:
        plt.rcParams["font.family"] = ["Helvetica Neue", "Arial"]
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=130)
    ax.fill_between(t, SAT, y, where=(y > SAT), color="#f4c7c3", alpha=0.75, zorder=1)
    ax.plot(t, y, color="#4a6fa5", lw=2.2, label=T["true"], zorder=2)
    ax.plot(t, np.minimum(y, SAT), color="#d62728", lw=3.2, label=T["readout"], zorder=3)
    ax.axhline(SAT, color="#d62728", ls="--", lw=1.4, label=T["satline"], zorder=4)
    ax.plot(ts[sat_mask], np.full(sat_mask.sum(), SAT), "s", ms=11, mfc="none", mec="#d62728", mew=2.2, label=T["satsmp"], zorder=5)
    ax.plot(ts[~sat_mask], ys[~sat_mask], "o", ms=10, mfc="none", mec="#1e7e34", mew=2.2, label=T["edge"], zorder=5)
    ax.annotate(T["green"], xy=(33, 6250), xytext=(2.5, 6650), fontsize=11.5, color="#1e7e34", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1e7e34", lw=1.6), va="top")
    ax.annotate(T["red"], xy=(44, 4100), xytext=(52, 5300), fontsize=11.5, color="#d62728", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.6), va="top")
    ax.set_xlim(0, 100); ax.set_ylim(0, 7700)
    ax.set_xlabel(T["x"]); ax.set_ylabel(T["y"])
    ax.set_title(T["title"], fontsize=13)
    ax.legend(loc="center right", fontsize=9.5, framealpha=0.95)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(BUILD, "figures", lang, "sat_pulse.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("saved", out)
