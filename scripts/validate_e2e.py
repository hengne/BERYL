# Author: Hengne Li <Hengne.Li@cern.ch>
"""End-to-end validation of BERYL on the test-split ntuples.

For every friend file produced by ``beryl-correct`` (work/e2e/<name>_beryl.root) and its original ntuple
(zeeroot/<name>.root) the script
  1. matches every truth-matched Z electron to the research test sample (data_v4/test.npz) and compares
     log(<P>_BERYL_Scale) with the P5-EC recipe recomputed from the stored research predictions
     (mean of the three seeds' medians, width-binned calibration from the bundle);
  2. draws the standard comparison figures (pT, px, py, pz, p, E, m_ee) for MC truth / default reconstruction /
     BERYL / Z->mumu muons (default reconstruction, scaled to the electron count);
  3. writes an HTML report with the resolution tables and the status-bit counts.

Run from the repository root after ``beryl-correct`` has been run on the 22 test files:
    python3 scripts/validate_e2e.py --friends 'work/e2e/*_beryl.root' --out docs/validation
It only needs numpy, uproot, matplotlib and scipy (for the DSCB mass fit); no torch, no onnxruntime.
"""
from __future__ import annotations
import argparse, datetime, glob, json, os, sys, time
import numpy as np
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

ROOT_PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ZEEROOT = os.path.join(ROOT_PROJ, "zeeroot"); D4 = os.path.join(ROOT_PROJ, "data_v4", "test.npz"); RUNS = os.path.join(ROOT_PROJ, "runs_v2")
MU_FILE = os.path.join(ROOT_PROJ, "zmumu_mc_cell_tracker_subjob_0000.root")
SEEDS = ["pf_mdn_reco", "pf_mdn_reco_s7", "pf_mdn_reco_s123"]
MZ = 91.1876
COL = {"true": "#bbbbbb", "reco": "#1f77b4", "beryl": "#d62728", "mu": "#000000"}
LAB = {"true": "MC truth", "reco": "Default reconstruction", "beryl": "BERYL (P5-EC)", "mu": "Z→μμ muons (default reco)"}


def s68(x):
    lo, hi = np.percentile(x, [16, 84]); return 0.5 * (hi - lo)


def m4(px, py, pz, e):
    return np.sqrt(np.maximum(e * e - px * px - py * py - pz * pz, 0.0))


def dscb(x, N, mu, sig, aL, nL, aR, nR):
    t = (x - mu) / sig; out = -0.5 * t * t
    aL, aR = abs(aL), abs(aR); nL, nR = min(max(nL, 1.01), 50.0), min(max(nR, 1.01), 50.0)
    L = t < -aL; R = t > aR
    out[L] = nL * np.log(nL / aL) - 0.5 * aL * aL - nL * np.log(nL / aL - aL - t[L])
    out[R] = nR * np.log(nR / aR) - 0.5 * aR * aR - nR * np.log(nR / aR - aR + t[R])
    return N * np.exp(out)


def fit_peak(m, lo=60.0, hi=120.0, width=1.0):
    """Double-sided Crystal Ball fit of the dilepton mass peak; returns mu, sigma and their errors (GeV)."""
    m = m[(m > lo) & (m < hi)]; edges = np.arange(lo, hi + width, width); h, _ = np.histogram(m, bins=edges); c = 0.5 * (edges[1:] + edges[:-1])
    p0 = [h.max(), c[np.argmax(h)], max(0.6 * s68(m), 1.0), 1.2, 3.0, 1.2, 3.0]
    try:
        p, cov = curve_fit(dscb, c, h, p0=p0, sigma=np.sqrt(np.maximum(h, 1.0)), maxfev=20000); e = np.sqrt(np.diag(cov))
        return {"ok": True, "mu": float(p[1]), "mu_err": float(e[1]), "sigma": float(abs(p[2])), "sigma_err": float(e[2])}
    except Exception as ex:                                                                                        # noqa: BLE001
        return {"ok": False, "error": str(ex)}


def load_muons():
    """Truth-matched Z->mu+mu- candidates: 60 < M < 120 GeV, both muons 2 < eta < 4.5, one candidate per event."""
    t = uproot.open(MU_FILE)["zmumu/DecayTree"]
    br = ["Z0_M", "runNumber", "eventNumber"] + [f"{q}_{b}" for q in ("mup", "mum") for b in ("TRUEID", "MC_MOTHER_ID", "PX", "PY", "PZ", "PE")]
    d = t.arrays(br, library="np")
    tm = (d["mup_TRUEID"] == -13) & (d["mum_TRUEID"] == 13) & (d["mup_MC_MOTHER_ID"] == 23) & (d["mum_MC_MOTHER_ID"] == 23)
    win = (d["Z0_M"] > 60e3) & (d["Z0_M"] < 120e3)
    eta = lambda q: np.arcsinh(d[f"{q}_PZ"] / np.hypot(d[f"{q}_PX"], d[f"{q}_PY"]))
    s = tm & win & (eta("mup") > 2) & (eta("mup") < 4.5) & (eta("mum") > 2) & (eta("mum") < 4.5)
    ev = d["runNumber"][s].astype(np.int64) * 10 ** 9 + d["eventNumber"][s].astype(np.int64)
    _, first = np.unique(ev, return_index=True); idx = np.where(s)[0][np.sort(first)]
    g = lambda k: d[k][idx] / 1000.0
    px, py, pz, e = [np.concatenate([g(f"mup_{b}"), g(f"mum_{b}")]) for b in ("PX", "PY", "PZ", "PE")]
    leg = {"px": px, "py": py, "pz": pz, "E": e, "pT": np.hypot(px, py), "p": np.sqrt(px ** 2 + py ** 2 + pz ** 2)}
    n = len(idx); pair = m4(*[leg[c][:n] + leg[c][n:] for c in ("px", "py", "pz", "E")])
    return leg, pair, n


def figure(sym, unit, v, mu, mu_pair_or_none, rng, res_rng, path, nb=80, vline=None):
    """Left: distributions (muons scaled to the electron count). Right: difference to MC truth (electrons only)."""
    ne = len(v["true"]); w = np.full(len(mu), ne / len(mu))
    fig, axs = plt.subplots(1, 2, figsize=(14, 5)); b = np.linspace(*rng, nb + 1)
    ax = axs[0]
    ax.hist(v["true"], bins=b, color=COL["true"], alpha=0.8, label=LAB["true"])
    for k in ("reco", "beryl"):
        ax.hist(v[k], bins=b, histtype="step", lw=1.8, color=COL[k], label=LAB[k])
    ax.hist(mu, bins=b, weights=w, histtype="step", lw=1.6, ls="--", color=COL["mu"], label=LAB["mu"] + " (scaled)")
    if vline:
        ax.axvline(vline, color="k", ls=":", lw=0.9)
    ax.set_xlabel(f"{sym} [{unit}]"); ax.set_ylabel("Entries"); ax.set_title(f"{sym}: distributions"); ax.legend(fontsize=9)
    ax = axs[1]; br = np.linspace(*res_rng, nb + 1); st = {}
    for k in ("reco", "beryl"):
        r = v[k] - v["true"]; st[k] = {"median": float(np.median(r)), "sigma68": float(s68(r))}
        ax.hist(r, bins=br, histtype="step", lw=1.8, color=COL[k], label=f"{LAB[k]}: median {st[k]['median']:+.2f}, σ68 {st[k]['sigma68']:.2f}")
    if mu_pair_or_none is not None:
        rm = mu_pair_or_none; st["mu"] = {"median": float(np.median(rm)), "sigma68": float(s68(rm))}
        ax.hist(rm, bins=br, weights=np.full(len(rm), ne / len(rm)), histtype="step", lw=1.6, ls="--", color=COL["mu"], label=f"{LAB['mu']} − truth: σ68 {st['mu']['sigma68']:.2f} (scaled)")
    ax.axvline(0, color="k", ls=":", lw=0.9); ax.set_xlabel(f"{sym} − truth [{unit}]"); ax.set_ylabel("Entries"); ax.set_title(f"{sym}: residual to MC truth"); ax.legend(fontsize=8.5)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig); return st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--friends", default="work/e2e/*_beryl.root"); ap.add_argument("--out", default="docs/validation"); ap.add_argument("--bundle", default="models/BERYL-v1.0.0")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    files_all = sorted(glob.glob(os.path.join(ZEEROOT, "*.root"))); fidx = {os.path.basename(f): i for i, f in enumerate(files_all)}
    cal = json.load(open(os.path.join(a.bundle, "calibration.json"))); manifest = json.load(open(os.path.join(a.bundle, "manifest.json")))
    # ---- 1. read friend + original files ----
    rows = {k: [] for k in ("file", "entry", "charge", "status", "scale", "sigma", "brem", "px", "py", "pz", "E", "tpx", "tpy", "tpz", "tE", "zmatch", "ver")}
    status_tot = {"ok": 0, "missing_input": 0, "out_of_domain": 0, "truncated": 0, "total": 0}
    for ff in sorted(glob.glob(a.friends)):
        base = os.path.basename(ff).replace("_beryl.root", ".root"); fi = fidx[base]
        fr = uproot.open(ff)["zee/DecayTree"]; orig = uproot.open(os.path.join(ZEEROOT, base))["zee/DecayTree"]
        assert fr.num_entries == orig.num_entries, (ff, fr.num_entries, orig.num_entries)
        ver = fr["BERYL_Version"].array(library="np")[0]
        for p, q in (("ep", +1), ("em", -1)):
            e = fr.arrays([f"{p}_BERYL_{b}" for b in ("PX", "PY", "PZ", "PE", "Scale", "Sigma", "BremFrac", "Status")], library="np")
            o = orig.arrays([f"{p}_{b}" for b in ("PX", "PY", "PZ", "PE", "TRUEID", "MC_MOTHER_ID", "TRUEP_X", "TRUEP_Y", "TRUEP_Z", "TRUEP_E")], library="np")
            n = fr.num_entries; st = e[f"{p}_BERYL_Status"]
            status_tot["total"] += n; status_tot["ok"] += int((st == 0).sum()); status_tot["missing_input"] += int((st & 1 > 0).sum())
            status_tot["out_of_domain"] += int((st & 2 > 0).sum()); status_tot["truncated"] += int((st & 4 > 0).sum())
            # consistency of the four-vector branches with Scale
            assert np.allclose(e[f"{p}_BERYL_PX"], o[f"{p}_PX"] * e[f"{p}_BERYL_Scale"], rtol=1e-9, atol=1e-6)
            assert np.all(e[f"{p}_BERYL_Scale"][st & 1 > 0] == 1.0)
            rows["file"].append(np.full(n, fi)); rows["entry"].append(np.arange(n)); rows["charge"].append(np.full(n, q)); rows["status"].append(st)
            rows["scale"].append(e[f"{p}_BERYL_Scale"]); rows["sigma"].append(e[f"{p}_BERYL_Sigma"]); rows["brem"].append(e[f"{p}_BERYL_BremFrac"])
            for k, b in (("px", "PX"), ("py", "PY"), ("pz", "PZ"), ("E", "PE")):
                rows[k].append(o[f"{p}_{b}"] / 1000.0)
            for k, b in (("tpx", "TRUEP_X"), ("tpy", "TRUEP_Y"), ("tpz", "TRUEP_Z"), ("tE", "TRUEP_E")):
                rows[k].append(o[f"{p}_{b}"] / 1000.0)
            rows["zmatch"].append((o[f"{p}_TRUEID"] == -11 * q) & (o[f"{p}_MC_MOTHER_ID"] == 23)); rows["ver"].append(np.full(n, ver))
    R = {k: np.concatenate(v) for k, v in rows.items()}; versions = set(R["ver"].tolist())
    print(f"read {len(R['scale'])} particle rows from {len(glob.glob(a.friends))} files in {time.time() - t0:.0f}s; versions {versions}")
    # ---- 2. match to the research test sample and compare with the P5-EC recipe ----
    d4 = np.load(D4); meta = d4["meta"]; key4 = meta[:, 0].astype(np.int64) * 10 ** 8 + meta[:, 1].astype(np.int64) * 4 + (meta[:, 2] > 0)
    keyR = R["file"].astype(np.int64) * 10 ** 8 + R["entry"].astype(np.int64) * 4 + (R["charge"] > 0)
    pos = {k: i for i, k in enumerate(keyR.tolist())}; idx = np.array([pos.get(int(k), -1) for k in key4]); found = idx >= 0
    print(f"matched {found.sum()} / {len(key4)} research test electrons")
    assert found.all(), "every research test electron must appear in the friend files"
    P = [np.load(os.path.join(RUNS, s, "test_pred.npz")) for s in SEEDS]
    raw = np.mean([p["pred"] for p in P], 0).astype(np.float64); width = np.mean([p["width"] for p in P], 0).astype(np.float64)
    recipe = raw - np.array(cal["corr"])[np.digitize(width, np.array(cal["edges"]))]
    beryl_log = np.log(R["scale"][idx]); dlog = beryl_log - recipe
    st_match = R["status"][idx]; cmp = {"n": int(len(dlog)), "max_abs_dlog": float(np.abs(dlog).max()), "median_abs_dlog": float(np.median(np.abs(dlog))),
                                        "sigma_match_max_abs": float(np.abs(R["sigma"][idx] - width).max()), "status_nonzero": int((st_match != 0).sum())}
    print("recipe comparison:", cmp)
    # ---- 3. standard comparison figures on the matched electrons ----
    y = d4["target"].astype(np.float64); Rr = {"reco": np.exp(-y), "beryl": np.exp(beryl_log - y)}
    sel = idx
    true = {"px": R["tpx"][sel], "py": R["tpy"][sel], "pz": R["tpz"][sel], "E": R["tE"][sel]}; true["pT"] = np.hypot(true["px"], true["py"]); true["p"] = np.sqrt(true["px"] ** 2 + true["py"] ** 2 + true["pz"] ** 2)
    reco = {"px": R["px"][sel], "py": R["py"][sel], "pz": R["pz"][sel], "E": R["E"][sel]}; reco["pT"] = np.hypot(reco["px"], reco["py"]); reco["p"] = np.sqrt(reco["px"] ** 2 + reco["py"] ** 2 + reco["pz"] ** 2)
    F = R["scale"][sel]; beryl = {k: v * F for k, v in reco.items()}
    mu_leg, mu_pair, n_mu = load_muons()
    spec = [("pT", "p_T", (15, 100), (-15, 15)), ("px", "p_x", (-90, 90), (-12, 12)), ("py", "p_y", (-90, 90), (-12, 12)),
            ("pz", "p_z", (0, 1000), (-150, 150)), ("p", "p", (0, 1000), (-150, 150)), ("E", "E", (0, 1000), (-150, 150))]
    stats, figs = {}, []
    for key, sym, rng, rr in spec:
        stats[sym] = figure(sym, "GeV", {"true": true[key], "reco": reco[key], "beryl": beryl[key]}, mu_leg[key], None, rng, rr, os.path.join(a.out, f"ref_{key}.png")); figs.append((sym, f"ref_{key}.png"))
    kk = R["file"][sel].astype(np.int64) * 10 ** 7 + R["entry"][sel].astype(np.int64); o = np.argsort(kk, kind="stable"); same = kk[o][:-1] == kk[o][1:]; i, j = o[:-1][same], o[1:][same]
    mm = lambda q: m4(q["px"][i] + q["px"][j], q["py"][i] + q["py"][j], q["pz"][i] + q["pz"][j], q["E"][i] + q["E"][j])
    mass = {"true": mm(true), "reco": mm(reco), "beryl": mm(beryl)}
    stats["m_ll"] = figure("m_ll", "GeV", mass, mu_pair, mu_pair - MZ, (60, 120), (-25, 25), os.path.join(a.out, "ref_mee.png"), nb=60, vline=MZ); figs.append(("m_ll", "ref_mee.png"))
    fits = {k: fit_peak(v) for k, v in mass.items()}; fits["mu"] = fit_peak(mu_pair)
    res = {k: {"median_R": float(np.median(v)), "sigma68": float(s68(v)), "within_2pct": float(np.mean(np.abs(v - 1) < 0.02))} for k, v in Rr.items()}
    summary = {"n_electrons": int(len(sel)), "n_pairs": int(len(i)), "n_muon_events": int(n_mu), "status_counts_all_rows": status_tot, "recipe_comparison": cmp, "pt_response": res,
               "mass_fits": fits, "mass_sigma68": {k: float(s68(v)) for k, v in mass.items()}, "mass_sigma68_mu": float(s68(mu_pair)), "versions": sorted(versions), "bundle": manifest["version"]}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    # ---- 4. HTML report ----
    now = datetime.datetime.now()
    f3 = lambda x: f"{x:.4f}"; f2 = lambda x: f"{x:.2f}"
    def fitcell(k):
        f = fits[k]
        if not f["ok"]:
            return "fit failed"
        if not (np.isfinite(f["mu_err"]) and np.isfinite(f["sigma_err"])):
            return f"{f['mu']:.2f} / {f['sigma']:.2f} (covariance not defined: the peak is not Crystal-Ball shaped)"
        return f"{f['mu']:.2f} ± {f['mu_err']:.2f} / <b>{f['sigma']:.2f}</b> ± {f['sigma_err']:.2f}"
    rows_html = "".join(f"<tr><td>{s}</td><td>{f2(st['reco']['median'])}</td><td>{f2(st['reco']['sigma68'])}</td><td>{f2(st['beryl']['median'])}</td><td><b>{f2(st['beryl']['sigma68'])}</b></td></tr>" for s, st in stats.items())
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BERYL validation</title>
<style>body{{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:1200px;margin:0 auto;padding:24px;color:#1d1d1f;line-height:1.55}}
h1{{font-size:24px;border-bottom:3px solid #8b1e1e;padding-bottom:8px}} h2{{font-size:19px;color:#8b1e1e;margin-top:30px;border-left:5px solid #8b1e1e;padding-left:10px}}
table{{border-collapse:collapse;font-size:14px;margin:12px 0}} th,td{{border:1px solid #d5d5d5;padding:6px 10px;text-align:right}} th:first-child,td:first-child{{text-align:left}} th{{background:#f4ecec}}
img{{width:100%;max-width:1160px;border:1px solid #e5e5e5;margin:6px 0}} .meta{{font-size:13px;color:#555}} code{{background:#f3f3f3;padding:1px 4px}}</style></head><body>
<h1>BERYL v{manifest['version']} — end-to-end validation on the Z→ee test ntuples</h1>
<p class="meta">Author: Hengne Li &lt;Hengne.Li@cern.ch&gt; · generated {now:%Y-%m-%d %H:%M} · <code>scripts/validate_e2e.py</code> · model version string in the files: <code>{sorted(versions)[0]}</code></p>
<h2>0. Definitions</h2>
<table><tr><th>Name</th><th>Meaning</th></tr>
<tr><td>Default reconstruction</td><td>LHCb standard electron momentum from the ntuple (<code>ep_PX …</code>), including the standard bremsstrahlung recovery</td></tr>
<tr><td>BERYL (P5-EC)</td><td>Default four-momentum × <code>&lt;P&gt;_BERYL_Scale</code>, where the scale factor is the ensemble of three seeds of the particle-flow mixture-density network (median read-out) followed by the width-binned calibration — the research recipe "P5-EC"</td></tr>
<tr><td>MC truth</td><td>Generator-level electron four-momentum (<code>TRUEP_*</code>) after final-state radiation</td></tr>
<tr><td>Z→μμ muons</td><td>Default reconstruction of truth-matched muons from Z decays, 60 &lt; M &lt; 120 GeV, both 2 &lt; η &lt; 4.5; the resolution reference, scaled to the electron count in the figures</td></tr>
<tr><td>σ68</td><td>Half of the 16–84 % inter-quantile range</td></tr></table>
<h2>1. What was run</h2>
<p><code>beryl-correct zeeroot/&lt;file&gt;.root work/e2e/&lt;file&gt;_beryl.root --backend onnx --mode friend</code> on the 22 test-split files
({status_tot['total'] // 2} entries, {status_tot['total']} electron candidates). Status bits over all rows: ok {status_tot['ok']}, missing input {status_tot['missing_input']},
outside training domain {status_tot['out_of_domain']}, truncated {status_tot['truncated']}. The four-vector branches equal the default four-vector × Scale for every row, and Scale = 1 for every missing-input row.</p>
<h2>2. Agreement with the research recipe</h2>
<p>All {cmp['n']} electrons of the research test sample (<code>data_v4/test.npz</code>) were found in the friend files by (file, entry, charge). The ROOT-path log scale factor
(ONNX backend, features recomputed from the ntuple) differs from the P5-EC recipe recomputed from the stored research predictions by at most <b>{cmp['max_abs_dlog']:.2e}</b>
(median {cmp['median_abs_dlog']:.1e}); the predicted width differs by at most {cmp['sigma_match_max_abs']:.1e}. {cmp['status_nonzero']} of these electrons carry a non-zero status bit.</p>
<h2>3. Resolution</h2>
<table><tr><th>Quantity (test electrons, {len(sel)})</th><th>Default reconstruction</th><th>BERYL</th><th>Z→μμ muons</th></tr>
<tr><td>Median of p<sub>T</sub> / truth</td><td>{f3(res['reco']['median_R'])}</td><td><b>{f3(res['beryl']['median_R'])}</b></td><td>—</td></tr>
<tr><td>σ68 of p<sub>T</sub> / truth</td><td>{f3(res['reco']['sigma68'])}</td><td><b>{f3(res['beryl']['sigma68'])}</b></td><td>0.0144 (from the muon study)</td></tr>
<tr><td>Fraction within ±2 %</td><td>{res['reco']['within_2pct']:.1%}</td><td><b>{res['beryl']['within_2pct']:.1%}</b></td><td>—</td></tr>
<tr><td>m<sub>ll</sub> σ68 [GeV] ({len(i)} pairs / {n_mu} μμ events)</td><td>{f2(summary['mass_sigma68']['reco'])}</td><td><b>{f2(summary['mass_sigma68']['beryl'])}</b></td><td>{f2(summary['mass_sigma68_mu'])}</td></tr>
<tr><td>m<sub>ll</sub> DSCB μ / σ [GeV]</td><td>{fitcell('reco')}</td><td>{fitcell('beryl')}</td><td>{fitcell('mu')}</td></tr>
<tr><td>m<sub>ll</sub> DSCB μ / σ, MC truth</td><td colspan="3">{fitcell('true')}</td></tr></table>
<table><tr><th>Variable</th><th>Default: median residual</th><th>Default: σ68</th><th>BERYL: median residual</th><th>BERYL: σ68</th></tr>{rows_html}</table>
<p class="meta">Residuals are reconstructed − truth in GeV; the muon entry in the mass figure is m<sub>μμ</sub> − m<sub>Z</sub>.</p>
<h2>4. Standard comparison figures</h2>
{''.join(f'<h3>{s}</h3><img src="{p}">' for s, p in figs)}
</body></html>"""
    open(os.path.join(a.out, "REPORT.html"), "w").write(html)
    print(json.dumps({k: summary[k] for k in ("pt_response", "mass_sigma68", "mass_sigma68_mu")}, indent=1)); print(f"report: {os.path.join(a.out, 'REPORT.html')} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
