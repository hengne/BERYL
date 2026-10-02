# Author: Hengne Li <Hengne.Li@cern.ch>
"""Inference-only EMBER network: a cell/cluster/global transformer with a Gaussian-mixture head.

Architecture of ``train_pf_mdn.PFMDN`` for the reco anchor (``pin = False``, no track-hit / window tokens). The
state_dict keys are identical to those of the released checkpoints, so they load with ``strict=True``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as Fn

#: hyper-parameters of the released bundle (K = number of mixture components)
DEFAULT_HPARAMS = {"d_model": 64, "n_heads": 4, "n_layers": 3, "d_ffn": 64, "d_global": 32, "d_head": 48}
N_CELL, N_CLUS, N_GLOB = 23, 12, 80


class FeatureNorm(nn.Module):
    """(x - mean) / std (optionally clipped) with fixed statistics estimated on the training set."""

    def __init__(self, mean, std, clip=None):
        super().__init__()
        self.clip = clip
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-6))

    def forward(self, x):
        z = (x - self.mean) / self.std
        return z if self.clip is None else z.clamp(-self.clip, self.clip)


class PFMDN(nn.Module):
    """Mixture-density network for u = log(p_true / p_reco); forward -> (logpi, mu, sig), each (N, K)."""

    def __init__(self, nc, nk, ng, stats, K=4, d_model=64, n_heads=4, n_layers=3, d_ffn=64, d_global=32,
                 d_head=48, dropout=0.1):
        super().__init__()
        self.K = K
        self.cell_norm = FeatureNorm(stats["cell_mean"], stats["cell_std"], 8.0)
        self.glob_norm = FeatureNorm(stats["glob_mean"], stats["glob_std"], 8.0)
        self.clus_norm = FeatureNorm(stats["clus_mean"], stats["clus_std"], 8.0)
        self.cell_embed = nn.Linear(nc, d_model)
        self.clus_embed = nn.Linear(nk, d_model)
        self.glob_mlp = nn.Sequential(nn.Linear(ng, d_global), nn.LayerNorm(d_global), nn.ReLU(), nn.Dropout(dropout))
        self.glob_tok = nn.Linear(d_global, d_model)
        self.type_emb = nn.Parameter(torch.zeros(3, d_model))
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, n_heads, d_ffn, dropout, activation="gelu", batch_first=True,
                                       norm_first=True), n_layers, enable_nested_tensor=False)
        self.tok_norm = nn.LayerNorm(d_model)
        self.cell_head = nn.Sequential(nn.Linear(d_model + d_global, d_head), nn.ReLU(), nn.Linear(d_head, 2))
        self.head = nn.Sequential(nn.Linear(2 * d_model + d_global, d_head), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(d_head, 3 * K))

    def mixture(self, out):
        K = self.K
        logpi = Fn.log_softmax(out[:, :K], -1)
        return logpi, out[:, K:2 * K], Fn.softplus(out[:, 2 * K:]) + 0.004

    def forward(self, cells, mask, clus, kmask, glob):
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
        xf = xm.unsqueeze(-1).to(h.dtype)
        pooled = (h * xf).sum(1) / xf.sum(1).clamp_min(1.0)
        out = self.head(torch.cat([h[:, 0], pooled, g], -1))
        return self.mixture(out)


def build(stats, hparams=None, K=4) -> PFMDN:
    hp = dict(DEFAULT_HPARAMS)
    hp.update(hparams or {})
    hp = {k: hp[k] for k in DEFAULT_HPARAMS}
    return PFMDN(N_CELL, N_CLUS, N_GLOB, stats, K=K, **hp)


def trim_type_emb(state):
    """Some research checkpoints carry a 4th, all-zero (unused, hit-token) row in ``type_emb``; drop it (copy)."""
    state = dict(state)
    te = state["type_emb"]
    if te.shape[0] > 3:
        if float(te[3:].abs().sum()) != 0.0:
            raise ValueError("type_emb rows >= 3 are non-zero: this checkpoint uses hit/window tokens")
        state["type_emb"] = te[:3].clone()
    return state


def load_seed(path, stats, hparams=None, K=4) -> PFMDN:
    """Build the network and load a bundle ``seedNN.pt`` state_dict (strict); returned in eval mode on CPU.

    ``path`` may also be an already loaded state_dict.
    """
    state = path if isinstance(path, dict) else torch.load(path, map_location="cpu", weights_only=True)
    model = build(stats, hparams, K)
    model.load_state_dict(trim_type_emb(state), strict=True)
    return model.eval()
