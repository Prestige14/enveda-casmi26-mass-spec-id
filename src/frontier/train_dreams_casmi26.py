#!/usr/bin/env python3
"""Clean-Room Paradigm D: DreaMS-CASMI26 (MIT DreaMS Backbone Fine-Tune + Graph Contrast + Multi-Spec FP).

Adapts the MIT-licensed self-supervised GeMS spectral transformer (`pluskal-lab/DreaMS`
weights hosted dependency-free at `aryan-f/DreaMS/embedding_model.pth`) to Enveda CASMI 2026:
  - Prepends precursor m/z token with intensity 1.1 and formats top-100 MS2 peaks <= 1000 Da
    in ascending m/z order matching DreaMS pretraining verbatim.
  - Adds learnable adduct + polarity + collision-energy conditioning and multi-spectrum
    gated attention pooling across POS + NEG + multiple CEs of a molecule.
  - Fine-tunes top transformer layers jointly on:
      1. 10,226-bit structural FP prediction (BCE + cosine),
      2. 10-element composition prediction (SmoothL1),
      3. 512-d contrastive spectrum <-> 2D GINE molecular graph alignment with hard
         same-formula isomer discrimination (`K=12`).
  - Uses `verify_and_mask_zero_leak_v2` (0 forbidden keys, 0 cross-fold key leak) and saves
    self-contained `dreams_casmi26_fold{f}_best_fp16.pt` for offline `Internet: Off` inference.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

FRONTIER_DIR = Path(__file__).resolve().parent
if str(FRONTIER_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTIER_DIR))

from train_mist2026_v2_multispec_gine import (  # noqa: E402
    DIMER_ADDUCT_IDS,
    FP10226_BITS,
    N_ELEM10,
    unpack_fp10226,
    verify_and_mask_zero_leak_v2,
)
from ver30_common import (  # noqa: E402
    ADDUCT_SPEC,
    ATOM_FEAT_DIM,
    EDGE_FEAT_DIM,
    MODE_NEG,
    MODE_POS,
    NUM_ADDUCTS,
    collate_graphs,
    encode_adduct_str,
    read_varlen_str,
    smiles_to_graph,
)

DREAMS_PTH_URL = "https://huggingface.co/aryan-f/DreaMS/resolve/main/embedding_model.pth"


# ==============================================================================
# 1. Pure PyTorch MIT DreaMS Spectrum Backbone (adapted from pluskal-lab/DreaMS)
# ==============================================================================
class FourierFeatures(nn.Module):
    def __init__(self, strategy: str = "lin_float_int", x_min: float = 0.0001, x_max: float = 1000.0, trainable: bool = False):
        super().__init__()
        if strategy == "lin_float_int":
            b = torch.tensor(
                [1.0 / (x_min * i) for i in range(2, math.ceil(1.0 / x_min), 2)]
                + [1.0 / (1.0 * i) for i in range(2, math.ceil(x_max), 1)],
                dtype=torch.float32,
            )
        else:
            b = torch.randn(512, dtype=torch.float32) * 10.0
        self.b = nn.Parameter(b.unsqueeze(0), requires_grad=trainable)
        self.register_parameter("Fourier frequencies", self.b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = 2.0 * torch.pi * x @ self.b
        return torch.cat((torch.cos(x), torch.sin(x)), dim=-1)

    def num_features(self) -> int:
        return int(2 * self.b.shape[1])


class FeedForward(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, depth: int, act_last: bool = True, bias: bool = True, dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = []
        for l_idx in range(depth):
            d1 = in_dim if l_idx == 0 else hidden_dim
            d2 = out_dim if l_idx == depth - 1 else hidden_dim
            layers.append(nn.Linear(d1, d2, bias=bias))
            if l_idx != depth - 1:
                layers.append(nn.Dropout(p=dropout))
            if l_idx != depth - 1 or act_last:
                layers.append(nn.ReLU())
        self.ff = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class DreaMSMultiheadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, att_dropout: float, no_transformer_bias: bool):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.dropout = att_dropout
        self.use_transformer_bias = not no_transformer_bias
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.weights = nn.Parameter(torch.Tensor(4 * d_model, d_model))
        if self.use_transformer_bias:
            self.biases = nn.Parameter(torch.Tensor(4 * d_model))
        std = (2.0 / (5.0 * d_model)) ** 0.5
        nn.init.normal_(self.weights, mean=0.0, std=std)
        if self.use_transformer_bias:
            nn.init.constant_(self.biases, 0.0)

    def _proj(self, x: torch.Tensor, start: int = 0, end: int | None = None) -> torch.Tensor:
        w = self.weights[start:end, :]
        b = None if not self.use_transformer_bias else self.biases[start:end]
        return F.linear(x, weight=w, bias=b)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, graphormer_dists: torch.Tensor | None = None) -> torch.Tensor:
        bs, n, _ = x.size()
        q, k, v = self._proj(x, 0, 3 * self.d_model).chunk(3, dim=-1)
        q = q.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)

        att = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if graphormer_dists is not None:
            att = att + graphormer_dists
        if mask is not None:
            att = att.masked_fill(mask.unsqueeze(1).unsqueeze(2), -1e4)
        att = F.softmax(att, dim=-1)
        att = F.dropout(att, p=self.dropout, training=self.training)
        out = torch.matmul(att, v).transpose(1, 2).reshape(bs, n, self.d_model)
        return self._proj(out, 3 * self.d_model, 4 * self.d_model)


class TokenWiseFeedForward(nn.Module):
    def __init__(self, ff_dropout: float, d_model: int, no_transformer_bias: bool):
        super().__init__()
        self.dropout = ff_dropout
        self.ff_dim = 4 * d_model
        bias = not no_transformer_bias
        self.in_proj = nn.Linear(d_model, self.ff_dim, bias=bias)
        self.out_proj = nn.Linear(self.ff_dim, d_model, bias=bias)
        std = (2.0 / (self.ff_dim + d_model)) ** 0.5
        nn.init.normal_(self.in_proj.weight, mean=0.0, std=std)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=std)
        if bias:
            nn.init.constant_(self.in_proj.bias, 0.0)
            nn.init.constant_(self.out_proj.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.in_proj(x))
        y = F.dropout(y, p=self.dropout, training=self.training)
        return self.out_proj(y)


class DreaMSTransformerEncoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, att_dropout: float, ff_dropout: float, residual_dropout: float, no_transformer_bias: bool = True):
        super().__init__()
        self.n_layers = n_layers
        self.residual_dropout = residual_dropout
        self.atts = nn.ModuleList([DreaMSMultiheadAttention(d_model, n_heads, att_dropout, no_transformer_bias) for _ in range(n_layers)])
        self.ffs = nn.ModuleList([TokenWiseFeedForward(ff_dropout, d_model, no_transformer_bias) for _ in range(n_layers)])
        self.scales = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers * 2 + 1)])

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor, graphormer_dists: torch.Tensor | None = None) -> torch.Tensor:
        x = F.dropout(x, p=self.residual_dropout, training=self.training)
        for i in range(self.n_layers):
            res = x
            x_n = self.scales[2 * i](x)
            x = res + F.dropout(self.atts[i](x_n, pad_mask, graphormer_dists=graphormer_dists), p=self.residual_dropout, training=self.training)
            res = x
            x_n = self.scales[2 * i + 1](x)
            x = res + F.dropout(self.ffs[i](x_n), p=self.residual_dropout, training=self.training)
        return self.scales[-1](x)


class DreaMSNet(nn.Module):
    def __init__(
        self,
        *,
        max_mz: float = 1000.0,
        d_fourier: int = 980,
        d_peak: int = 44,
        d_model: int = 1024,
        ff_fourier_depth: int = 5,
        ff_fourier_d: int = 512,
        n_layers: int = 7,
        n_heads: int = 8,
        dropout: float = 0.1,
        top_n: int = 100,
    ):
        super().__init__()
        self.max_mz = float(max_mz)
        self.d_model = d_model
        self.top_n = top_n
        self.fourier_enc = FourierFeatures(strategy="lin_float_int", x_min=0.0001, x_max=self.max_mz, trainable=False)
        self.ff_fourier = FeedForward(self.fourier_enc.num_features(), d_fourier, ff_fourier_d, ff_fourier_depth, act_last=True, bias=True, dropout=dropout)
        self.ff_peak = FeedForward(2, d_peak, d_peak, 1, act_last=True, bias=True, dropout=dropout)
        self.transformer_encoder = DreaMSTransformerEncoder(n_layers, d_model, n_heads, dropout, dropout, dropout, no_transformer_bias=True)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        pad_mask = spec[:, :, 0] <= 0.0
        spec_norm = spec / spec.new_tensor([self.max_mz, 1.0])
        peak_emb = self.ff_peak(spec_norm)
        f_feat = self.ff_fourier(self.fourier_enc(spec[..., :1]))
        h = torch.cat([peak_emb, f_feat], dim=-1)
        f_sum = f_feat.sum(dim=-1)
        g_bias = (f_sum.unsqueeze(2) - f_sum.unsqueeze(1)).unsqueeze(1)
        return self.transformer_encoder(h, pad_mask, g_bias)


# ==============================================================================
# 2. Compact 2D GINE Molecular Tower + Multi-Spec Conditional Heads
# ==============================================================================
class _GINEBlock(nn.Module):
    def __init__(self, d_hid: int, dropout: float):
        super().__init__()
        self.e_proj = nn.Linear(d_hid, d_hid)
        self.mlp = nn.Sequential(nn.Linear(d_hid, d_hid * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_hid * 2, d_hid))
        self.eps = nn.Parameter(torch.zeros(1))
        self.norm = nn.LayerNorm(d_hid)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_emb: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.norm(h + self.mlp((1.0 + self.eps) * h))
        src, dst = edge_index[0], edge_index[1]
        msg = F.silu(h[src] + self.e_proj(edge_emb)).to(h.dtype)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        return self.norm(h + self.mlp((1.0 + self.eps) * h + agg))


class DreaMSGraphEncoder(nn.Module):
    def __init__(self, d_mol: int = 256, n_layers: int = 4, d_out: int = 512, dropout: float = 0.1):
        super().__init__()
        self.node_in = nn.Sequential(nn.Linear(ATOM_FEAT_DIM, d_mol), nn.SiLU(), nn.Linear(d_mol, d_mol))
        self.edge_in = nn.Sequential(nn.Linear(EDGE_FEAT_DIM, d_mol), nn.SiLU(), nn.Linear(d_mol, d_mol))
        self.blocks = nn.ModuleList([_GINEBlock(d_mol, dropout) for _ in range(n_layers)])
        self.pool_gate = nn.Linear(d_mol, 1)
        self.proj = nn.Sequential(nn.Linear(d_mol * 2, d_out), nn.SiLU(), nn.LayerNorm(d_out), nn.Linear(d_out, d_out))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, batch: torch.Tensor, n_graphs: int) -> torch.Tensor:
        h = self.node_in(x)
        ee = self.edge_in(edge_attr) if edge_attr.numel() > 0 else edge_attr.new_zeros((0, h.shape[-1]))
        for blk in self.blocks:
            h = blk(h, edge_index, ee)
        # Attention + mean pooling per graph strictly in fp32 (safe under CUDA AMP fp16/bf16)
        h_f = h.float()
        g_logits = self.pool_gate(h).squeeze(-1).float()
        g_max = torch.zeros(n_graphs, device=h.device, dtype=torch.float32).scatter_reduce(0, batch, g_logits, reduce="amax", include_self=False)[batch]
        g_logits = g_logits - g_max
        w = torch.exp(g_logits.clamp(-20.0, 20.0))
        w_sum = torch.zeros(n_graphs, device=h.device, dtype=torch.float32).index_add_(0, batch, w).clamp_min(1e-6)
        attn_pool = torch.zeros(n_graphs, h_f.shape[-1], device=h.device, dtype=torch.float32).index_add_(0, batch, h_f * (w / w_sum[batch]).unsqueeze(-1))
        cnt = torch.zeros(n_graphs, device=h.device, dtype=torch.float32).index_add_(0, batch, torch.ones_like(w)).clamp_min(1.0)
        mean_pool = torch.zeros(n_graphs, h_f.shape[-1], device=h.device, dtype=torch.float32).index_add_(0, batch, h_f) / cnt.unsqueeze(-1)
        return F.normalize(self.proj(torch.cat([attn_pool, mean_pool], dim=-1).to(h.dtype)).float(), dim=-1)


@dataclass
class DreaMSCASMI26Config:
    d_model: int = 1024
    d_fourier: int = 980
    d_peak: int = 44
    ff_fourier_depth: int = 5
    ff_fourier_d: int = 512
    n_layers: int = 7
    n_heads: int = 8
    max_mz: float = 1000.0
    top_n: int = 100
    d_mol: int = 256
    mol_layers: int = 4
    d_joint: int = 512
    dropout: float = 0.10


class DreaMSCASMI26Net(nn.Module):
    def __init__(self, cfg: DreaMSCASMI26Config):
        super().__init__()
        self.cfg = cfg
        self.backbone = DreaMSNet(
            max_mz=cfg.max_mz,
            d_fourier=cfg.d_fourier,
            d_peak=cfg.d_peak,
            d_model=cfg.d_model,
            ff_fourier_depth=cfg.ff_fourier_depth,
            ff_fourier_d=cfg.ff_fourier_d,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            dropout=cfg.dropout,
            top_n=cfg.top_n,
        )
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, 64)
        self.mode_emb = nn.Embedding(2, 32)
        self.ce_proj = nn.Sequential(nn.Linear(3, 32), nn.SiLU())
        self.spec_fuse = nn.Sequential(
            nn.Linear(cfg.d_model + 128, cfg.d_model),
            nn.SiLU(),
            nn.LayerNorm(cfg.d_model),
        )
        self.spec_attn_gate = nn.Linear(cfg.d_model, 1)
        self.fp_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, FP10226_BITS),
        )
        self.elem_head = nn.Sequential(nn.Linear(cfg.d_model, 256), nn.SiLU(), nn.Linear(256, N_ELEM10))
        self.spec_proj = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_joint), nn.SiLU(), nn.LayerNorm(cfg.d_joint), nn.Linear(cfg.d_joint, cfg.d_joint))
        self.graph_enc = DreaMSGraphEncoder(d_mol=cfg.d_mol, n_layers=cfg.mol_layers, d_out=cfg.d_joint, dropout=cfg.dropout)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))

    def encode_molecules_spec(
        self,
        spec_tensors: torch.Tensor,   # [B, S, 101, 2]
        adduct_ids: torch.Tensor,     # [B, S]
        mode_ids: torch.Tensor,       # [B, S]
        ce_feats: torch.Tensor,       # [B, S, 3]
        spec_valid: torch.Tensor,     # [B, S] bool
    ) -> dict[str, torch.Tensor]:
        B, S, L, D = spec_tensors.shape
        flat_spec = spec_tensors.reshape(B * S, L, D)
        emb = self.backbone(flat_spec)[:, 0, :]  # [B*S, d_model]
        c_in = torch.cat([
            emb,
            self.adduct_emb(adduct_ids.reshape(B * S).clamp(0, NUM_ADDUCTS - 1)),
            self.mode_emb(mode_ids.reshape(B * S).clamp(0, 1)),
            self.ce_proj(ce_feats.reshape(B * S, 3)),
        ], dim=-1)
        h = self.spec_fuse(c_in).reshape(B, S, self.cfg.d_model)
        gate_l = self.spec_attn_gate(h).squeeze(-1).masked_fill(~spec_valid, -1e4)
        alpha = F.softmax(gate_l, dim=-1).unsqueeze(-1)
        pooled = (h * alpha).sum(dim=1)
        return {
            "fp_logits": self.fp_head(pooled),
            "elem_pred": F.softplus(self.elem_head(pooled)),
            "spec_emb": F.normalize(self.spec_proj(pooled), dim=-1),
        }


def format_dreams_spectrum(mz: np.ndarray, it: np.ndarray, prec_mz: float, top_n: int = 100, max_mz: float = 1000.0) -> np.ndarray:
    """Format spectrum strictly matching `DreaMS` (`[prec_mz, 1.1]` + top_n peaks <= 1000 Da sorted ascending by m/z)."""
    out = np.zeros((top_n + 1, 2), dtype=np.float32)
    out[0, 0] = float(np.clip(prec_mz, 1.0, max_mz))
    out[0, 1] = 1.1
    if mz.size == 0 or it.size == 0:
        return out
    keep = np.isfinite(mz) & (mz > 0.0) & (mz <= max_mz) & np.isfinite(it) & (it > 0.0)
    mzv, itv = mz[keep], it[keep]
    if mzv.size == 0:
        return out
    if mzv.size > top_n:
        sel = np.sort(np.argsort(-itv, kind="stable")[:top_n])
        mzv, itv = mzv[sel], itv[sel]
    else:
        ord_m = np.argsort(mzv, kind="stable")
        mzv, itv = mzv[ord_m], itv[ord_m]
    imax = float(itv.max())
    if imax > 0.0:
        itv = itv / imax
    n = len(mzv)
    out[1 : 1 + n, 0] = mzv.astype(np.float32)
    out[1 : 1 + n, 1] = itv.astype(np.float32)
    return out


# ==============================================================================
# 3. Zero-Leak Multi-Spec + Hard Same-Formula Dataset & Training
# ==============================================================================
def _build_mol_feats(
    spectra: Sequence[Mapping[str, Any]],
    *,
    top_n: int = 100,
    max_mz: float = 1000.0,
    max_specs: int = 4,
    rng: np.random.Generator | None = None,
    augment: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    parsed = []
    for sp in spectra:
        aid = int(sp["adduct_id"]) if "adduct_id" in sp else encode_adduct_str(sp.get("adduct"), sp.get("ionization_mode", sp.get("ion_mode")))
        if aid in DIMER_ADDUCT_IDS:
            continue
        md = int(sp["mode"]) if "mode" in sp else ADDUCT_SPEC[aid][4]
        prec = float(sp.get("prec_mz", sp.get("precursor_mz", 0.0)))
        mz = np.asarray(sp.get("mz", sp.get("mzs", [])), dtype=np.float64)
        it = np.asarray(sp.get("it", sp.get("intensities", [])), dtype=np.float64)
        if (not math.isfinite(prec)) or prec <= 10.0 or mz.size == 0 or it.size == 0:
            continue
        ce_raw = sp.get("ce_ev", sp.get("collision_energy", -1.0))
        try:
            ce_val = float(ce_raw) if ce_raw is not None else -1.0
        except (TypeError, ValueError):
            ce_val = -1.0
        parsed.append((mz, it, prec, aid, md, ce_val, bool(sp.get("is_ramp", False))))
    if not parsed:
        return None
    if augment and rng is not None:
        pos_l = [x for x in parsed if x[4] == MODE_POS]
        neg_l = [x for x in parsed if x[4] == MODE_NEG]
        if pos_l and neg_l and float(rng.random()) < 0.25:
            parsed = pos_l if float(rng.random()) < 0.70 else neg_l
        if len(parsed) > max_specs:
            idx = rng.choice(len(parsed), size=max_specs, replace=False)
            parsed = [parsed[int(i)] for i in idx]
    elif len(parsed) > max_specs:
        parsed.sort(key=lambda x: (x[4], x[3], -len(x[0])))
        pos_l = [x for x in parsed if x[4] == MODE_POS]
        neg_l = [x for x in parsed if x[4] == MODE_NEG]
        if pos_l and neg_l:
            parsed = pos_l[: max_specs // 2] + neg_l[: max_specs - max_specs // 2]
        else:
            parsed = parsed[:max_specs]

    S = len(parsed)
    specs_arr = np.zeros((max_specs, top_n + 1, 2), dtype=np.float32)
    aids = np.zeros((max_specs,), dtype=np.int64)
    modes = np.zeros((max_specs,), dtype=np.int64)
    ces = np.zeros((max_specs, 3), dtype=np.float32)
    valid = np.zeros((max_specs,), dtype=np.bool_)
    for i, (mz, it, prec, aid, md, ce, is_rmp) in enumerate(parsed):
        specs_arr[i] = format_dreams_spectrum(mz, it, prec, top_n=top_n, max_mz=max_mz)
        aids[i] = aid
        modes[i] = 0 if md == MODE_POS else 1
        ce_ok = math.isfinite(ce) and ce > 0.0
        ces[i] = [float(np.clip(ce, 0.0, 150.0)) / 100.0 if ce_ok else 0.0, 1.0 if is_rmp else 0.0, 1.0 if ce_ok else 0.0]
        valid[i] = True
    return specs_arr, aids, modes, ces, valid


class DreaMSCasmiDataset(IterableDataset):
    def __init__(self, pack_dir: Path, mol_indices: np.ndarray, *, top_n: int = 100, max_specs: int = 4, k_hard: int = 10, seed: int = 42):
        super().__init__()
        self.pack_dir = Path(pack_dir)
        self.mol_indices = np.asarray(mol_indices, dtype=np.int64)
        self.top_n = top_n
        self.max_specs = max_specs
        self.k_hard = k_hard
        self.seed = seed

        mol_fb = np.load(self.pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
        mol_fp = np.load(self.pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
        mol_np = np.load(self.pack_dir / "mol_np_flag.npy", mmap_mode="r")
        mol_sind = np.load(self.pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
        s_env = np.load(self.pack_dir / "spec_is_enveda.npy", mmap_mode="r")

        self.by_fm: dict[str, np.ndarray] = {}
        tmp_fm: dict[str, list[int]] = defaultdict(list)
        w_list = np.zeros(len(self.mol_indices), dtype=np.float64)
        for j, mi in enumerate(self.mol_indices.tolist()):
            fm = read_varlen_str(mol_fb, mol_fp, mi)
            if fm:
                tmp_fm[fm].append(mi)
            s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
            is_env = bool(np.any(s_env[s0:s1] > 0))
            is_np = int(mol_np[mi]) > 0
            w_list[j] = 1.8 if (not is_env and is_np) else (1.0 if is_env else 0.7)
        for fm, lst in tmp_fm.items():
            if len(lst) >= 2:
                self.by_fm[fm] = np.asarray(lst, dtype=np.int64)
        self.probs = w_list / max(float(w_list.sum()), 1e-12)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (wi.id * 9973 if wi else 0))
        mol_sb = np.load(self.pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
        mol_sp = np.load(self.pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
        mol_fb = np.load(self.pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
        mol_fp = np.load(self.pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
        mol_fp10 = np.load(self.pack_dir / "mol_fp10226_packed.npy", mmap_mode="r")
        mol_el = np.load(self.pack_dir / "mol_elem10.npy", mmap_mode="r")
        mol_sind = np.load(self.pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
        s_prec = np.load(self.pack_dir / "spec_prec_mz.npy", mmap_mode="r")
        s_ad = np.load(self.pack_dir / "spec_adduct_id.npy", mmap_mode="r")
        s_md = np.load(self.pack_dir / "spec_mode.npy", mmap_mode="r")
        s_ce = np.load(self.pack_dir / "spec_ce_ev.npy", mmap_mode="r")
        s_rmp = np.load(self.pack_dir / "spec_is_ramp.npy", mmap_mode="r")
        s_pind = np.load(self.pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
        p_mz = np.load(self.pack_dir / "peak_mz_q.npy", mmap_mode="r")
        p_it = np.load(self.pack_dir / "peak_it_q.npy", mmap_mode="r")

        g_cache: dict[int, tuple] = {}
        while True:
            mi = int(rng.choice(self.mol_indices, p=self.probs))
            s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
            specs = []
            for sid in range(s0, s1):
                p0, p1 = int(s_pind[sid]), int(s_pind[sid + 1])
                if p1 <= p0:
                    continue
                specs.append({
                    "mz": p_mz[p0:p1].astype(np.float64) * 1e-4,
                    "it": p_it[p0:p1].astype(np.float64),
                    "prec_mz": float(s_prec[sid]),
                    "adduct_id": int(s_ad[sid]),
                    "mode": int(s_md[sid]),
                    "ce_ev": float(s_ce[sid]),
                    "is_ramp": bool(s_rmp[sid] > 0),
                })
            feats = _build_mol_feats(specs, top_n=self.top_n, max_specs=self.max_specs, rng=rng, augment=True)
            if feats is None:
                continue
            fm = read_varlen_str(mol_fb, mol_fp, mi)
            pool = self.by_fm.get(fm)
            c_idx = [mi]
            if pool is not None and len(pool) > 1:
                negs = pool[pool != mi]
                if len(negs) > self.k_hard - 1:
                    negs = rng.choice(negs, size=self.k_hard - 1, replace=False)
                c_idx.extend(negs.tolist())
            while len(c_idx) < self.k_hard:
                c_idx.append(int(rng.choice(self.mol_indices)))

            graphs = []
            ok = True
            for ci in c_idx:
                if ci not in g_cache:
                    if len(g_cache) > 50000:
                        g_cache.clear()
                    g_cache[ci] = smiles_to_graph(read_varlen_str(mol_sb, mol_sp, ci))
                if g_cache[ci] is None:
                    ok = False
                    break
                graphs.append(g_cache[ci])
            if not ok:
                continue

            yield {
                "specs": feats[0],
                "aids": feats[1],
                "modes": feats[2],
                "ces": feats[3],
                "valid": feats[4],
                "fp10": unpack_fp10226(mol_fp10[mi]),
                "elem10": mol_el[mi].astype(np.float32),
                "cand_graphs": graphs,
            }


def collate_dreams_batch(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    all_graphs = []
    B = len(items)
    K = len(items[0]["cand_graphs"])
    for it in items:
        all_graphs.extend(it["cand_graphs"])
    g_d = collate_graphs(all_graphs)
    return {
        "specs": torch.from_numpy(np.stack([it["specs"] for it in items], axis=0)),
        "aids": torch.from_numpy(np.stack([it["aids"] for it in items], axis=0)),
        "modes": torch.from_numpy(np.stack([it["modes"] for it in items], axis=0)),
        "ces": torch.from_numpy(np.stack([it["ces"] for it in items], axis=0)),
        "valid": torch.from_numpy(np.stack([it["valid"] for it in items], axis=0)),
        "fp10": torch.from_numpy(np.stack([it["fp10"] for it in items], axis=0)),
        "elem10": torch.from_numpy(np.stack([it["elem10"] for it in items], axis=0)),
        "gx": g_d["x"],
        "gei": g_d["edge_index"],
        "gea": g_d["edge_attr"],
        "gbatch": g_d["batch"],
        "B": B,
        "K": K,
    }


@torch.no_grad()
def score_dreams_candidates(
    models: Sequence[DreaMSCASMI26Net],
    query_spectra: Sequence[Mapping[str, Any]],
    cand_smiles: Sequence[str],
    device: torch.device,
    cand_fp10: np.ndarray | None = None,
) -> np.ndarray:
    """Offline inference scorer: blends GINE-contrastive cosine + predicted FP likelihood."""
    if not models or not cand_smiles:
        return np.zeros(len(cand_smiles), dtype=np.float64)
    cfg = models[0].cfg
    feats = _build_mol_feats(query_spectra, top_n=cfg.top_n, max_specs=max(4, min(8, len(query_spectra))), augment=False)
    if feats is None:
        return np.zeros(len(cand_smiles), dtype=np.float64)
    graphs = [smiles_to_graph(s) for s in cand_smiles]
    valid_g = [g for g in graphs if g is not None]
    if not valid_g:
        return np.zeros(len(cand_smiles), dtype=np.float64)

    sp_t = torch.from_numpy(feats[0]).unsqueeze(0).to(device)
    ad_t = torch.from_numpy(feats[1]).unsqueeze(0).to(device)
    md_t = torch.from_numpy(feats[2]).unsqueeze(0).to(device)
    ce_t = torch.from_numpy(feats[3]).unsqueeze(0).to(device)
    vl_t = torch.from_numpy(feats[4]).unsqueeze(0).to(device)

    g_d = collate_graphs(valid_g)
    gx, gei, gea, gbatch = g_d["x"].to(device), g_d["edge_index"].to(device), g_d["edge_attr"].to(device), g_d["batch"].to(device)
    valid_idx = [i for i, g in enumerate(graphs) if g is not None]

    out = np.zeros(len(cand_smiles), dtype=np.float64)
    fp_t = torch.from_numpy(cand_fp10.astype(np.float32)).to(device) if cand_fp10 is not None else None

    for m in models:
        res = m.encode_molecules_spec(sp_t, ad_t, md_t, ce_t, vl_t)
        mol_emb = m.graph_enc(gx, gei, gea, gbatch, len(valid_g))
        cos_v = (mol_emb @ res["spec_emb"][0]).detach().cpu().numpy().astype(np.float64)
        sc_m = np.full(len(cand_smiles), -1e9, dtype=np.float64)
        for j, ci in enumerate(valid_idx):
            sc_m[ci] = cos_v[j]
        if fp_t is not None:
            lg = res["fp_logits"][0].float()
            pos_w = lg.clamp(-12.0, 12.0)
            fp_sc = (fp_t @ F.sigmoid(pos_w) - (1.0 - fp_t) @ F.softplus(pos_w)).detach().cpu().numpy().astype(np.float64) / float(FP10226_BITS)
            sc_m = 0.65 * sc_m + 0.35 * ((fp_sc - np.mean(fp_sc)) / max(float(np.std(fp_sc)), 1e-6)) * float(np.std(cos_v) + 1e-6)
        out += sc_m / float(len(models))
    return out


def save_dreams_fp16(model: DreaMSCASMI26Net, ema_sd: dict[str, torch.Tensor] | None, path: Path, meta: dict[str, Any]) -> None:
    src = ema_sd if ema_sd is not None else model.state_dict()
    sd = {k: (v.detach().cpu().half() if (v.is_floating_point() and not k.endswith(".b")) else v.detach().cpu()) for k, v in src.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "DreaMSCASMI26Net", "cfg": asdict(model.cfg), "state_dict": sd, "meta": meta}, path)


@torch.no_grad()
def eval_dreams_val_fold(model: DreaMSCASMI26Net, pack_dir: Path, mol_folds: np.ndarray, val_fold: int, device: torch.device, n_queries: int = 240) -> dict[str, Any]:
    rng = np.random.default_rng(202612)
    val_mols = np.flatnonzero(mol_folds == int(val_fold))
    mol_v13 = np.load(pack_dir / "mol_v13_key.npy")
    mol_sb = np.load(pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
    mol_sp = np.load(pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
    mol_fb = np.load(pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
    mol_fp = np.load(pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
    mol_np = np.load(pack_dir / "mol_np_flag.npy", mmap_mode="r")
    mol_sind = np.load(pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
    s_prec = np.load(pack_dir / "spec_prec_mz.npy", mmap_mode="r")
    s_ad = np.load(pack_dir / "spec_adduct_id.npy", mmap_mode="r")
    s_md = np.load(pack_dir / "spec_mode.npy", mmap_mode="r")
    s_ce = np.load(pack_dir / "spec_ce_ev.npy", mmap_mode="r")
    s_rmp = np.load(pack_dir / "spec_is_ramp.npy", mmap_mode="r")
    s_pind = np.load(pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
    p_mz = np.load(pack_dir / "peak_mz_q.npy", mmap_mode="r")
    p_it = np.load(pack_dir / "peak_it_q.npy", mmap_mode="r")
    s_env = np.load(pack_dir / "spec_is_enveda.npy", mmap_mode="r")

    by_fm: dict[str, list[int]] = defaultdict(list)
    vkeys = {}
    elig_np, elig_all = [], []
    for mi in val_mols.tolist():
        fm = read_varlen_str(mol_fb, mol_fp, mi)
        if not fm:
            continue
        by_fm[fm].append(mi)
        vkeys[mi] = mol_v13[mi].decode("ascii").strip().upper()[:14]
    for fm, lst in by_fm.items():
        if len(lst) < 4:
            continue
        for mi in lst:
            s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
            is_env = bool(np.any(s_env[s0:s1] > 0))
            if (not is_env) and int(mol_np[mi]) > 0:
                elig_np.append(mi)
            else:
                elig_all.append(mi)
    q_list = rng.permutation(elig_np)[: n_queries // 2].tolist() + rng.permutation(elig_all)[: n_queries - n_queries // 2].tolist()

    model.eval()
    mrr_all, mrr_np, neg_only = [], [], []
    for mi in q_list:
        fm = read_varlen_str(mol_fb, mol_fp, mi)
        s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
        specs = []
        for sid in range(s0, s1):
            p0, p1 = int(s_pind[sid]), int(s_pind[sid + 1])
            if p1 <= p0:
                continue
            specs.append({
                "mz": p_mz[p0:p1].astype(np.float64) * 1e-4, "it": p_it[p0:p1].astype(np.float64),
                "prec_mz": float(s_prec[sid]), "adduct_id": int(s_ad[sid]),
                "mode": int(s_md[sid]), "ce_ev": float(s_ce[sid]), "is_ramp": bool(s_rmp[sid] > 0),
            })
        cands, used = [mi], {vkeys[mi]}
        for ci in rng.permutation(by_fm[fm]).tolist():
            if ci != mi and vkeys[ci] not in used:
                used.add(vkeys[ci])
                cands.append(ci)
            if len(cands) >= 16:
                break
        if len(cands) < 4 or not specs:
            continue
        smis = [read_varlen_str(mol_sb, mol_sp, ci) for ci in cands]
        sc = score_dreams_candidates([model], specs, smis, device)
        rk = 1 + int(np.sum(sc[1:] >= sc[0]))
        rr = 1.0 / rk if rk <= 25 else 0.0
        mrr_all.append(rr)
        is_env = bool(np.any(s_env[s0:s1] > 0))
        if (not is_env) and int(mol_np[mi]) > 0:
            mrr_np.append(rr)
        mds = {s["mode"] for s in specs}
        if mds == {MODE_NEG}:
            neg_only.append(rr)
    model.train()
    return {
        "n_eval": len(mrr_all),
        "val_sf_mrr_all": float(np.mean(mrr_all)) if mrr_all else 0.0,
        "val_sf_mrr_np": float(np.mean(mrr_np)) if mrr_np else 0.0,
        "n_np": len(mrr_np),
        "val_neg_only_mrr": float(np.mean(neg_only)) if neg_only else 0.0,
        "n_neg_only": len(neg_only),
    }


def _load_pretrained_dreams(backbone: DreaMSNet, ckpt_path: Path | None, cache_dir: Path) -> int:
    if ckpt_path is None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = cache_dir / "embedding_model.pth"
        if not ckpt_path.is_file():
            print(f"[DreaMS] Downloading MIT pretrained weights from {DREAMS_PTH_URL} ...", flush=True)
            urllib.request.urlretrieve(DREAMS_PTH_URL, ckpt_path)
    sd_raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(sd_raw, dict) and "state_dict" in sd_raw:
        sd_raw = sd_raw["state_dict"]
    target_keys = set(backbone.state_dict().keys())
    cleaned = {}
    for k, v in sd_raw.items():
        k2 = k.removeprefix("network.").removeprefix("model.")
        if k2 in target_keys and tuple(v.shape) == tuple(backbone.state_dict()[k2].shape):
            cleaned[k2] = v.float()
    if len(cleaned) < 40:
        raise RuntimeError(f"Expected >=40 pretrained DreaMS tensors, matched only {len(cleaned)}/{len(target_keys)}")
    backbone.load_state_dict(cleaned, strict=False)
    print(f"[DreaMS] Loaded {len(cleaned)}/{len(target_keys)} pretrained backbone tensors from {ckpt_path.name}", flush=True)
    return len(cleaned)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train DreaMS-CASMI26 (Clean-Room Paradigm D)")
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./runs/dreams_casmi26"))
    ap.add_argument("--exclude-csvs", nargs="*", default=[])
    ap.add_argument("--folds", type=str, default="0")
    ap.add_argument("--pretrained-path", type=Path, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--freeze-bottom-layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--warmup-steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=6)
    ap.add_argument("--k-hard", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-queries", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--max-wall-min", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    folds, audit = verify_and_mask_zero_leak_v2(
        args.pack_dir,
        extra_exclude_csvs=[Path(p) for p in args.exclude_csvs] if args.exclude_csvs else (),
    )
    print(f"[ZERO-LEAK AUDIT PASS] {json.dumps(audit)}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() and (not args.cpu) and (not args.smoke_test) else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = dev.type == "cuda" and amp_dtype == torch.float16

    fold_id = int(args.folds.split(",")[0].strip())
    if args.smoke_test:
        cfg = DreaMSCASMI26Config(d_model=64, d_fourier=48, d_peak=16, ff_fourier_depth=2, ff_fourier_d=64, n_layers=2, n_heads=4, d_mol=64, mol_layers=2, d_joint=64)
        steps, bs, ga, n_w = 4, 2, 1, 0
    else:
        cfg = DreaMSCASMI26Config()
        steps, bs, ga, n_w = args.steps, args.batch_size, args.grad_accum, args.workers

    train_mols = np.flatnonzero((folds >= 0) & (folds != fold_id))
    ds = DreaMSCasmiDataset(args.pack_dir, train_mols, top_n=cfg.top_n, max_specs=4, k_hard=args.k_hard if not args.smoke_test else 4, seed=args.seed)
    dl = DataLoader(ds, batch_size=bs, num_workers=n_w, collate_fn=collate_dreams_batch, pin_memory=(dev.type == "cuda"))

    model = DreaMSCASMI26Net(cfg).to(dev)
    if (not args.smoke_test) and (not args.no_pretrained):
        _load_pretrained_dreams(model.backbone, args.pretrained_path, args.out_dir / "_cache")
        n_frz = min(args.freeze_bottom_layers, cfg.n_layers)
        if n_frz > 0:
            for p in model.backbone.ff_fourier.parameters():
                p.requires_grad = False
            for p in model.backbone.ff_peak.parameters():
                p.requires_grad = False
            for s in model.backbone.transformer_encoder.scales[: 2 * n_frz]:
                for p in s.parameters():
                    p.requires_grad = False
        for idx in range(n_frz):
            for p in model.backbone.transformer_encoder.atts[idx].parameters():
                p.requires_grad = False
            for p in model.backbone.transformer_encoder.ffs[idx].parameters():
                p.requires_grad = False

    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    hd_params = [p for n, p in model.named_parameters() if (not n.startswith("backbone.")) and p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": args.lr * 0.15}, {"params": hd_params, "lr": args.lr}],
        weight_decay=1e-2,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    it = iter(dl)
    t0 = time.perf_counter()
    best_sc, best_meta = -1.0, {}
    for step in range(1, steps + 1):
        lr_mult = (step / max(1, args.warmup_steps)) if step <= args.warmup_steps else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - args.warmup_steps) / max(1, steps - args.warmup_steps))))
        opt.param_groups[0]["lr"] = args.lr * 0.15 * lr_mult
        opt.param_groups[1]["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for _ in range(ga):
            b = next(it)
            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                res = model.encode_molecules_spec(
                    b["specs"].to(dev), b["aids"].to(dev), b["modes"].to(dev), b["ces"].to(dev), b["valid"].to(dev)
                )
                B, K = b["B"], b["K"]
                g_emb = model.graph_enc(b["gx"].to(dev), b["gei"].to(dev), b["gea"].to(dev), b["gbatch"].to(dev), B * K).reshape(B, K, -1)
                scale = model.logit_scale.exp().clamp(1.0, 40.0)
                logits_rank = scale * torch.einsum("bd,bkd->bk", res["spec_emb"], g_emb)
                loss_rank = F.cross_entropy(logits_rank, torch.zeros(B, dtype=torch.long, device=dev))
                loss_fp = F.binary_cross_entropy_with_logits(res["fp_logits"], b["fp10"].to(dev))
                loss_el = F.smooth_l1_loss(res["elem_pred"], b["elem10"].to(dev))
                loss = (0.55 * loss_rank + 0.40 * loss_fp + 0.05 * loss_el) / float(ga)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            tot_loss += float(loss.item())
        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        ema_d = min(0.999, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(ema_d).add_(v.detach().float(), alpha=1.0 - ema_d)
                else:
                    ema_sd[k].copy_(v)

        if step == 1 or step % args.log_every == 0 or step == steps:
            print(f"  [DreaMS f={fold_id} step={step:5d}/{steps}] loss={tot_loss:.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

        hit_wall = (args.max_wall_min > 0) and ((time.perf_counter() - t0) >= float(args.max_wall_min) * 60.0)
        if (not args.smoke_test) and (step % args.eval_every == 0 or step == steps or hit_wall):
            ema_m = DreaMSCASMI26Net(cfg).to(dev)
            ema_m.load_state_dict({k: v.to(dev) for k, v in ema_sd.items()})
            ev = eval_dreams_val_fold(ema_m, args.pack_dir, folds, fold_id, dev, n_queries=args.eval_queries)
            sc = 0.60 * ev["val_sf_mrr_np"] + 0.40 * ev["val_sf_mrr_all"]
            print(f"  [EVAL DreaMS f={fold_id} step={step}] {json.dumps(ev)}", flush=True)
            meta = {"fold": fold_id, "step": step, "score": sc, "eval": ev, "wall_sec": round(time.perf_counter() - t0, 1), "audit": audit}
            if sc >= best_sc:
                best_sc = sc
                best_meta = meta
                save_dreams_fp16(ema_m, None, args.out_dir / f"dreams_casmi26_fold{fold_id}_best_fp16.pt", best_meta)
            save_dreams_fp16(ema_m, None, args.out_dir / f"dreams_casmi26_fold{fold_id}_last_fp16.pt", meta)
            del ema_m
            if hit_wall:
                print(f"  [WALL-CAP] Reached {args.max_wall_min}m cleanly at step={step}", flush=True)
                break

    if args.smoke_test:
        save_dreams_fp16(model, ema_sd, args.out_dir / f"dreams_casmi26_fold{fold_id}_best_fp16.pt", {"smoke": True})
        print("DREAMS_CASMI26_SMOKE_OK", flush=True)
    else:
        (args.out_dir / f"dreams_casmi26_fold{fold_id}_metrics.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
