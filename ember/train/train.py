# Author: Hengne Li <Hengne.Li@cern.ch>
"""Train one EMBER seed (port of the research ``train_pf_mdn.py``, restricted to the released configuration).

Configuration: anchor = default reconstruction (u = log(p_true / p_reco)), no pinned mixture component, no track-hit /
window tokens. Loss = Gaussian-mixture NLL + lam * dense per-cell log-cosh supervision of the photon energy t_up and the
total true energy t_tot of every input cell (training only; the released network keeps only the mixture output).

  python3 -m ember.train.train --data DATA_DIR --out RUN_DIR --seed 42 [--epochs 50]

DATA_DIR is the output of ``ember.train.extract_training`` ({train,val,test}.npz and pf_{split}.npz). RUN_DIR receives
best.pt (best validation NLL), val_pred.npz, test_pred.npz and history.json, the inputs of ``ember.train.make_bundle``.
The network is ``ember.model.PFMDN`` itself; ``PFMDNTrainer`` only adds the forward pass that also returns the per-cell
head outputs, so the state_dict keys are exactly those of the inference model (``ember.model.load_seed`` loads best.pt).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as Fn

from ..model import DEFAULT_HPARAMS, N_CELL, N_CLUS, N_GLOB, PFMDN

LOG2PI = math.log(2 * math.pi)
SPIKE = 0.03          # half width of the "no brem" window |p_trk / p_true - 1| < SPIKE
I_P = 0               # global column: default reconstruction momentum [GeV]
Y_CUT = 1.5           # training / validation selection |log(p_true / p_reco)| <= Y_CUT


def logcosh(x):
    x = x.abs()
    return x + Fn.softplus(-2.0 * x) - math.log(2.0)


def s68(x) -> float:
    lo, hi = np.percentile(x, [16, 84])
    return float(0.5 * (hi - lo))


class PFMDNTrainer(PFMDN):
    """``PFMDN`` + a forward pass returning the per-cell outputs ``t_up`` / ``t_tot`` needed by the training loss."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        torch.nn.init.constant_(self.cell_head[-1].bias, -4.0)     # start with ~no photon energy in any cell

    def forward_full(self, cells, mask, clus, kmask, glob):
        B = glob.shape[0]
        g = self.glob_mlp(self.glob_norm(glob))
        m = mask.unsqueeze(-1).to(cells.dtype)
        km = kmask.unsqueeze(-1).to(clus.dtype)
        tc = self.cell_embed(self.cell_norm(cells) * m) + self.type_emb[0]
        tk = self.clus_embed(self.clus_norm(clus) * km) + self.type_emb[1]
        tg = (self.glob_tok(g) + self.type_emb[2]).unsqueeze(1)
        x = torch.cat([tg, tc, tk], 1)
        xm = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=glob.device), mask, kmask], 1)
        h = self.tok_norm(self.enc(x, src_key_padding_mask=~xm))
        hc = h[:, 1:1 + cells.shape[1]]
        t = Fn.softplus(self.cell_head(torch.cat([hc, g.unsqueeze(1).expand(-1, hc.shape[1], -1)], -1))) * m
        xf = xm.unsqueeze(-1).to(h.dtype)
        pooled = (h * xf).sum(1) / xf.sum(1).clamp_min(1.0)
        logpi, mu, sig = self.mixture(self.head(torch.cat([h[:, 0], pooled, g], -1)))
        return {"logpi": logpi, "mu": mu, "sig": sig, "t_up": t[..., 0], "t_tot": t[..., 1]}


def load(data_dir, split, max_n=0):
    """Training arrays of one split (port of ``train_pf2.load``)."""
    a = np.load(os.path.join(data_dir, f"{split}.npz"))
    b = np.load(os.path.join(data_dir, f"pf_{split}.npz"))
    n = max_n if max_n else None
    glob = a["glob_feats"][:n]
    p_ref = np.maximum(glob[:, I_P], 1e-3)[:, None]
    return {"cells": a["cell_feats"][:n], "mask": a["cell_mask"][:n], "clus": a["clus_feats"][:n],
            "kmask": a["clus_mask"][:n], "glob": glob, "y": a["target"][:n], "y_trk": a["target_trk"][:n],
            "meta": a["meta"][:n],
            "t_up": np.clip(b["w_up"][:n] / p_ref, 0, 5).astype(np.float32),
            "t_tot": np.clip(b["w_e"][:n] / p_ref, 0, 5).astype(np.float32), "E_up": b["scal"][:n, 0]}


def masked_stats(x, m, chunk=20000):
    """Mean / std over the valid (masked) rows of x (N, T, F), accumulated in float64 chunks."""
    s = np.zeros(x.shape[-1]); s2 = np.zeros(x.shape[-1]); n = 0.0
    for i in range(0, len(x), chunk):
        xx = x[i:i + chunk].astype(np.float64); mm = m[i:i + chunk, :, None].astype(np.float64)
        s += (xx * mm).sum((0, 1)); n += mm.sum()
    mu = s / max(n, 1.0)
    for i in range(0, len(x), chunk):
        xx = x[i:i + chunk].astype(np.float64); mm = m[i:i + chunk, :, None].astype(np.float64)
        s2 += (((xx - mu) ** 2) * mm).sum((0, 1))
    return mu.astype(np.float32), np.sqrt(s2 / max(n, 1.0)).astype(np.float32)


def nll(logpi, mu, sig, u):
    z = (u.unsqueeze(-1) - mu) / sig
    return -torch.logsumexp(logpi - 0.5 * z * z - sig.log() - 0.5 * LOG2PI, -1)


@torch.no_grad()
def points(logpi, mu, sig, grid=None, chunk=4096):
    """median, 16 %, 84 % quantiles, mode (component mean with the highest mixture density) and mean of 1-D Gaussian
    mixtures (numpy in / out); identical to ``train_pf_mdn.points``."""
    logpi, mu, sig = [torch.as_tensor(a, dtype=torch.float64) for a in (logpi, mu, sig)]
    pi = logpi.exp(); mean = (pi * mu).sum(1)
    dens = torch.stack([(pi * torch.exp(-0.5 * ((mu[:, k:k + 1] - mu) / sig) ** 2) / sig).sum(1) for k in range(mu.shape[1])], 1)
    mode = mu.gather(1, dens.argmax(1, keepdim=True)).squeeze(1)
    grid = torch.linspace(-1.0, 3.4, 1761, dtype=torch.float64) if grid is None else grid
    q = torch.empty(len(mu), 3, dtype=torch.float64)
    for i in range(0, len(mu), chunk):
        sl = slice(i, i + chunk)
        cdf = (pi[sl, None, :] * 0.5 * (1 + torch.erf((grid[None, :, None] - mu[sl, None, :]) / sig[sl, None, :] / math.sqrt(2)))).sum(-1)
        for j, p in enumerate((0.5, 0.16, 0.84)):
            idx = (cdf < p).sum(1).clamp(1, len(grid) - 1)
            c0, c1 = cdf.gather(1, (idx - 1)[:, None]).squeeze(1), cdf.gather(1, idx[:, None]).squeeze(1)
            q[sl, j] = grid[idx - 1] + (p - c0) / (c1 - c0).clamp_min(1e-12) * (grid[1] - grid[0])
    return {k: v.numpy() for k, v in zip(("median", "q16", "q84", "mode", "mean"), (q[:, 0], q[:, 1], q[:, 2], mode, mean))}


@torch.no_grad()
def predict(model, X, bs=2048):
    model.eval(); outs = {}
    for i in range(0, len(X["glob"]), bs):
        o = model.forward_full(*[X[k][i:i + bs] for k in ("cells", "mask", "clus", "kmask", "glob")])
        for k in ("logpi", "mu", "sig"):
            outs.setdefault(k, []).append(o[k].float().cpu())
        outs.setdefault("t_up", []).append(o["t_up"].half().cpu())
    return {k: torch.cat(v).numpy() for k, v in outs.items()}


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory with {train,val,test}.npz and pf_{split}.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=4); ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--d_model", type=int, default=64); ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=3); ap.add_argument("--d_ffn", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train", type=int, default=0, help="use only the first N training electrons (0 = all)")
    ap.add_argument("--max-val", type=int, default=0, help="use only the first N validation electrons (0 = all)")
    ap.add_argument("--max-test", type=int, default=0, help="use only the first N test electrons (0 = all)")
    ap.add_argument("--device", default="auto", help="auto (mps if available, else cpu), cpu or mps")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True); torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = pick_device(args.device)
    tr, va, te = load(args.data, "train", args.max_train), load(args.data, "val", args.max_val), load(args.data, "test", args.max_test)
    keep = np.abs(tr["y"]) <= Y_CUT
    tr = {k: v[keep] for k, v in tr.items()}
    cm, cs = masked_stats(tr["cells"], tr["mask"]); km_, ks = masked_stats(tr["clus"], tr["kmask"])
    stats = {"cell_mean": cm, "cell_std": cs, "clus_mean": km_, "clus_std": ks,
             "glob_mean": tr["glob"].mean(0), "glob_std": tr["glob"].std(0)}
    hp = {"d_model": args.d_model, "n_heads": args.n_heads, "n_layers": args.n_layers, "d_ffn": args.d_ffn}
    model = PFMDNTrainer(N_CELL, N_CLUS, N_GLOB, stats, K=args.K, dropout=args.dropout,
                         **{**{k: v for k, v in DEFAULT_HPARAMS.items() if k in ("d_global", "d_head")}, **hp}).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    ck_args = {**vars(args), "anchor": "reco", "hits": 0, "win": 0, "desat": 0, "seg": 0}
    print(f"train {len(tr['y'])} val {len(va['y'])} test {len(te['y'])} | K {args.K} seed {args.seed} | {n_params} params | {dev}", flush=True)
    to = lambda x, dt=torch.float32: torch.from_numpy(np.ascontiguousarray(x)).to(dev, dt)
    pack = lambda d: {"cells": to(d["cells"]), "mask": to(d["mask"], torch.bool), "clus": to(d["clus"]),
                      "kmask": to(d["kmask"], torch.bool), "glob": to(d["glob"]), "u": to(d["y"]),
                      "t_up": to(d["t_up"]), "t_tot": to(d["t_tot"])}
    Xtr, Xva, Xte = pack(tr), pack(va), pack(te)
    vsel = torch.from_numpy(np.abs(va["y"]) <= Y_CUT).to(dev)
    inputs = ("cells", "mask", "clus", "kmask", "glob")

    def loss_fn(o, u, t_up, t_tot):
        ln = nll(o["logpi"], o["mu"], o["sig"], u).mean()
        lc = logcosh(o["t_up"] - t_up).sum(1).mean() + 0.5 * logcosh(o["t_tot"] - t_tot).sum(1).mean()
        return ln + args.lam * lc, ln, lc

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    ntr = len(Xtr["u"]); steps = (ntr + args.batch - 1) // args.batch; total = steps * args.epochs; warm = int(0.03 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    hist = {"train": [], "val": [], "val_nll": [], "val_cell": [], "time": []}
    best, t0 = float("inf"), time.time(); gen = torch.Generator(device="cpu").manual_seed(args.seed)
    for ep in range(args.epochs):
        model.train(); te0 = time.time(); tot = 0.0
        perm = torch.randperm(ntr, generator=gen).to(dev)
        for i in range(0, ntr, args.batch):
            idx = perm[i:i + args.batch]
            o = model.forward_full(*[Xtr[k][idx] for k in inputs])
            loss, _, _ = loss_fn(o, *[Xtr[k][idx] for k in ("u", "t_up", "t_tot")])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        model.eval(); acc = np.zeros(3); nv = 0
        with torch.no_grad():
            for i in range(0, len(Xva["u"]), 2048):
                sl = slice(i, i + 2048); s_ = vsel[sl]
                o = model.forward_full(*[Xva[k][sl] for k in inputs]); o = {k: v[s_] for k, v in o.items()}
                l, ln, lc = loss_fn(o, *[Xva[k][sl][s_] for k in ("u", "t_up", "t_tot")]); k = int(s_.sum())
                acc += np.array([l.item(), ln.item(), lc.item()]) * k; nv += k
        vl, vn, vc = acc / nv
        for key, v in zip(("train", "val", "val_nll", "val_cell", "time"), (tot / ntr, vl, vn, vc, time.time() - te0)):
            hist[key].append(float(v))
        flag = ""
        if vn < best:
            best, flag = vn, " *"
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"state": state, "args": ck_args, "stats": stats, "epoch": ep, "n_params": n_params},
                       os.path.join(args.out, "best.pt"))
        print(f"ep {ep:3d} train {tot / ntr:.5f} val {vl:.5f} (nll {vn:.5f} cells {vc:.5f}) {time.time() - te0:.0f}s{flag}", flush=True)

    ck = torch.load(os.path.join(args.out, "best.pt"), weights_only=False); model.load_state_dict(ck["state"])
    res = {}
    for name, X, d in (("val", Xva, va), ("test", Xte, te)):
        o = predict(model, X); pt_ = points(o["logpi"], o["mu"], o["sig"])
        est = {k: pt_[k] for k in ("median", "mode", "mean")}      # anchor = reco: u is already log(p_true / p_reco)
        # P(no brem) = mixture mass inside the spike window |p_trk / p_true - 1| < SPIKE, in units of u
        sh = d["y"] - d["y_trk"]; lo = math.log(1 / (1 + SPIKE)) + sh; hi = math.log(1 / (1 - SPIKE)) + sh
        Phi = lambda t: 0.5 * (1 + torch.erf(torch.from_numpy(np.asarray(t, dtype=np.float64)) / math.sqrt(2)).numpy())
        pnb = (np.exp(o["logpi"]) * (Phi((hi[:, None] - o["mu"]) / o["sig"]) - Phi((lo[:, None] - o["mu"]) / o["sig"]))).sum(1)
        res[name] = {"est": est, "width": 0.5 * (pt_["q84"] - pt_["q16"]), "pnb": pnb,
                     "raw": np.concatenate([o["logpi"], o["mu"], o["sig"]], 1), "t_up": o["t_up"]}
    mae = {k: float(np.abs(res["val"]["est"][k] - va["y"]).mean()) for k in ("median", "mode", "mean")}
    use = min(mae, key=mae.get)
    for name, d in (("test", te), ("val", va)):
        r = res[name]
        np.savez(os.path.join(args.out, f"{name}_pred.npz"), pred=r["est"][use].astype(np.float32),
                 pred_median=r["est"]["median"].astype(np.float32), pred_mode=r["est"]["mode"].astype(np.float32),
                 pred_mean=r["est"]["mean"].astype(np.float32), width=r["width"].astype(np.float32),
                 pi0=np.full(len(d["y"]), np.nan, np.float32), prob_nobrem=r["pnb"].astype(np.float32),
                 raw=r["raw"].astype(np.float32), target=d["y"], target_trk=d["y_trk"], meta=d["meta"],
                 glob=d["glob"][:, :56], ncell=d["mask"].sum(1), nsat=d["glob"][:, 23], t_up=r["t_up"], E_up_true=d["E_up"])
    R = np.exp(res["test"]["est"][use] - te["y"]); spk = np.abs(np.exp(-te["y_trk"]) - 1) < SPIKE
    info = {"history": hist, "best_val": best, "best_epoch": ck["epoch"], "n_params": n_params, "args": ck_args,
            "train_time_s": time.time() - t0, "mdn_val_mae": mae, "mdn_primary": use,
            "test_loss": float(logcosh(torch.from_numpy(res["test"]["est"][use] - te["y"])).mean())}
    json.dump(info, open(os.path.join(args.out, "history.json"), "w"), indent=1)
    sb = lambda m: s68(R[m]) if m.sum() > 1 else float("nan")
    print(f"done: best epoch {ck['epoch']} val nll {best:.5f} | readout {use} | R med {np.median(R):.4f} s68 {s68(R):.4f} "
          f"| no-brem s68 {sb(spk):.4f} brem s68 {sb(~spk):.4f} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
