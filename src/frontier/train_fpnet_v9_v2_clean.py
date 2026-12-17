#!/usr/bin/env python3
"""Clean-Room Pillar 5C / Pillar 2 Retrieval Engine: `FPNet-v9-v2` (`10,226`-Bit Instrument-Invariant
High-Res Multi-Spectrum `PeakTF-20NL-RBF`, 1-for-1 Drop-In Upgrade for Broken `FPNet-v9-411k`!).

100% Pure-MIT Clean-Room (Prize-Eligible):
  * Trained strictly on `denovo_v4_pack` (`411,824` real mols, `2,539,890` real spectra, `0` synthetic).
  * Fail-closed zero-leak exclusion (`0/833` forbidden keys incl. all `362` lockbox_half, `A_NP250`,
    `val_enveda_c3`, `pack_idx=1480`), strict cross-fold `v13_key` & `raw_ik14` disjointness.

ALL 4 FORENSICALLY DIAGNOSED `FPNet-v9-411k` FAILURE MODES FIXED:
  1. BUG #1 FIXED (`timsTOF` Synthetic-Drug Poison `-0.1043` MRR!): Completely removes `inst_emb`!
  2. BUG #2 FIXED (Broken `fold1..4` Undertraining `0.075-0.082` vs `fold0` `0.2414`!): Full batch
     size (`B=256` via grad-accum if needed) & full schedule across ALL 5 folds with identical config!
  3. BUG #3 FIXED (Dimer Contamination & Coarse `3.91 Da` Fourier): Filters out all `[2M+*]` dimers
     (`DIMER_ADDUCT_IDS={8,9,17,21}`), upgrades to `18`-scale exact-mass float32 Fourier (`1000 Da ->
     0.003 Da`, resolving `CO` vs `C2H4`!), and applies `50/35/15` balanced molecule-level sampling!
  4. BUG #4 FIXED (Tanimoto-Stratified Same-Formula Hard Negatives + Dual-Polarity Fusion + Astra
     §4.5 Held-Out Callback): Mines `K_hard=31` Tanimoto-stratified same-formula hard negatives with
     `assert neg_v13 != pos_v13 and neg_raw != pos_raw`, adds polarity-aware multi-scan pooling
     (`[h_attn, h_mean, h_pos - h_neg]`), and evaluates held-out `val_fold` clean same-formula MRR
     (`nonEnv_NP`, `ALL`, paired `neg_delta`, `neg_only`) + `10,226`-bit BinTan every 2,000 steps!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

if "--smoke-test" in sys.argv or "--sanity-50" in sys.argv or "--cpu" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from ver30_common import (
    ADDUCT_SPEC,
    MODE_NEG,
    MODE_POS,
    NUM_ADDUCTS,
    _LOG101,
    encode_adduct_str,
    read_varlen_str,
)
from train_mist2026_v2_multispec_gine import (
    DIMER_ADDUCT_IDS,
    ENVEDA_POS_MZ_SHIFT_DA,
    FP10226_BITS,
    MASS_FOURIER_WAVELENGTHS_DA,
    N_ELEM10,
    PAIRWISE_NL_20,
    _POPCNT_LUT,
    verify_and_mask_zero_leak_v2,
)

N_FP_BITS: int = FP10226_BITS
N_FP_BYTES: int = (N_FP_BITS + 7) // 8  # 1279 (big-endian packed!)
_BYTE_TO_BITS_BIG_LUT: np.ndarray = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="big")


def unpack_fp10226_torch(packed_u8: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    orig_shape = packed_u8.shape[:-1]
    bits = lut[packed_u8.to(torch.long)]
    return bits.reshape(*orig_shape, N_FP_BYTES * 8)[..., :N_FP_BITS]


# ==============================================================================
# 1. Shared Train-Serve Single-Spectrum Featurizer (ZERO `inst_emb`, ZERO Dimers!)
# ==============================================================================
def encode_single_spec_v2(
    mzs: np.ndarray,
    its: np.ndarray,
    prec_mz: float,
    mode: int,
    adduct_id: int,
    ce_ev: float,
    is_ramp: bool,
    *,
    max_peaks: int = 96,
    drop_ce: bool = False,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, int]:
    """Return `(pk_sc[P, 4], pk_mz[P], pk_nl[P], n_valid, meta[6], adduct_id)`."""
    pk_sc = np.zeros((max_peaks, 4), dtype=np.float32)
    pk_mz = np.zeros(max_peaks, dtype=np.float32)
    pk_nl = np.zeros(max_peaks, dtype=np.float32)
    keep = np.isfinite(mzs) & np.isfinite(its) & (mzs > 1.0) & (its > 0.0) & (mzs <= prec_mz + 3.5)
    mz = mzs[keep].astype(np.float64)
    it = its[keep].astype(np.float64)

    if mz.size > 0:
        it = it / max(float(it.max()), 1e-12)
        if augment and rng is not None:
            mz = mz * (1.0 + rng.normal(0.0, 2.0e-6, size=mz.size))
            it = np.clip(it * np.exp(rng.normal(0.0, 0.15, size=it.size)), 1e-4, 1.0)
            if mz.size > 8 and rng.random() < 0.35:
                keep_d = rng.random(mz.size) > 0.08
                if keep_d.sum() >= 4:
                    mz, it = mz[keep_d], it[keep_d]
            it = it / max(float(it.max()), 1e-12)
        if mz.size > max_peaks:
            sel = np.argpartition(-it, max_peaks - 1)[:max_peaks]
            sel = sel[np.argsort(mz[sel], kind="mergesort")]
            mz, it = mz[sel], it[sel]
        else:
            o = np.argsort(mz, kind="mergesort")
            mz, it = mz[o], it[o]

        n = int(mz.size)
        nl = np.clip(float(prec_mz) - mz, -4.0, 2000.0)
        pk_mz[:n] = mz.astype(np.float32)
        pk_nl[:n] = nl.astype(np.float32)
        pk_sc[:n, 0] = (mz / 1000.0).astype(np.float32)
        pk_sc[:n, 1] = np.sqrt(np.clip(it, 0.0, 1.0)).astype(np.float32)
        pk_sc[:n, 2] = (np.log1p(100.0 * np.clip(it, 0.0, 1.0)) / _LOG101).astype(np.float32)
        pk_sc[:n, 3] = (nl / 1000.0).astype(np.float32)
    else:
        n = 0

    ce_ok = (not drop_ce) and math.isfinite(ce_ev) and ce_ev > 0.0
    ce_n = (float(np.clip(ce_ev, 0.0, 150.0)) / 100.0) if ce_ok else 0.30
    meta = np.array([
        float(prec_mz) / 1000.0,
        1.0 if int(mode) == MODE_POS else 0.0,
        1.0 if int(mode) == MODE_NEG else 0.0,
        ce_n,
        1.0 if (is_ramp and not drop_ce) else 0.0,
        1.0 if ce_ok else 0.0,
    ], dtype=np.float32)
    return pk_sc, pk_mz, pk_nl, n, meta, int(adduct_id)


def featurize_mol_acqs_v2(
    spec_dicts: Sequence[Mapping[str, Any]],
    *,
    max_acqs: int = 8,
    max_peaks: int = 96,
    single_spec_prob: float = 0.25,
    ce_drop_prob: float = 0.25,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray] | None:
    valid_s = []
    for sp in spec_dicts:
        aid = int(sp["adduct_id"]) if "adduct_id" in sp else encode_adduct_str(sp.get("adduct"), sp.get("ionization_mode"))
        if aid in DIMER_ADDUCT_IDS:
            continue
        mzs = np.asarray(sp["mz"], dtype=np.float64)
        its = np.asarray(sp["it"], dtype=np.float64)
        if mzs.size == 0 or its.size == 0:
            continue
        valid_s.append({
            "mz": mzs, "it": its, "prec_mz": float(sp["prec_mz"]),
            "mode": int(sp["mode"]) if "mode" in sp else ADDUCT_SPEC[aid][4],
            "adduct_id": aid, "ce_ev": float(sp.get("ce_ev", -1.0)),
            "is_ramp": bool(sp.get("is_ramp", False)),
        })
    if not valid_s:
        return None

    pos_s = [s for s in valid_s if s["mode"] == MODE_POS]
    neg_s = [s for s in valid_s if s["mode"] == MODE_NEG]

    if augment and rng is not None:
        if pos_s and neg_s:
            u = float(rng.random())
            if u < 0.12:
                valid_s = pos_s
            elif u < 0.16:
                valid_s = neg_s
        if len(valid_s) > 1 and rng.random() < single_spec_prob:
            chosen = [valid_s[int(rng.integers(0, len(valid_s)))]]
        else:
            k_want = min(len(valid_s), int(rng.integers(2, max_acqs + 1))) if len(valid_s) > 1 else 1
            p_idx = [i for i, s in enumerate(valid_s) if s["mode"] == MODE_POS]
            n_idx = [i for i, s in enumerate(valid_s) if s["mode"] == MODE_NEG]
            chosen_i: list[int] = []
            if p_idx and n_idx and k_want >= 2:
                chosen_i.append(p_idx[int(rng.integers(0, len(p_idx)))])
                chosen_i.append(n_idx[int(rng.integers(0, len(n_idx)))])
            cset = set(chosen_i)
            rem_i = [i for i in range(len(valid_s)) if i not in cset]
            if rem_i and len(chosen_i) < k_want:
                pick = rng.choice(len(rem_i), size=min(len(rem_i), k_want - len(chosen_i)), replace=False)
                chosen_i.extend(rem_i[int(k)] for k in pick)
            chosen = [valid_s[i] for i in chosen_i]
        drop_ce = bool(rng.random() < ce_drop_prob)
    else:
        # Deterministic polarity-balanced selection for serving!
        pos_s.sort(key=lambda s: (-len(s["mz"]), s["adduct_id"], round(s["ce_ev"], 1)))
        neg_s.sort(key=lambda s: (-len(s["mz"]), s["adduct_id"], round(s["ce_ev"], 1)))
        chosen = []
        pi = ni = 0
        while len(chosen) < max_acqs and (pi < len(pos_s) or ni < len(neg_s)):
            if pi < len(pos_s):
                chosen.append(pos_s[pi]); pi += 1
            if len(chosen) < max_acqs and ni < len(neg_s):
                chosen.append(neg_s[ni]); ni += 1
        drop_ce = False

    pk_sc = np.zeros((max_acqs, max_peaks, 4), dtype=np.float32)
    pk_mz = np.zeros((max_acqs, max_peaks), dtype=np.float32)
    pk_nl = np.zeros((max_acqs, max_peaks), dtype=np.float32)
    lens = np.zeros(max_acqs, dtype=np.int64)
    meta = np.zeros((max_acqs, 6), dtype=np.float32)
    add = np.full(max_acqs, 22, dtype=np.int64)
    valid = np.zeros(max_acqs, dtype=np.bool_)
    acq_mode = np.zeros(max_acqs, dtype=np.int64)

    for ki, sp in enumerate(chosen[:max_acqs]):
        sc, mz, nl, ln, mt, ad = encode_single_spec_v2(
            sp["mz"], sp["it"], sp["prec_mz"], sp["mode"], sp["adduct_id"], sp["ce_ev"], sp["is_ramp"],
            max_peaks=max_peaks, drop_ce=drop_ce, augment=augment, rng=rng,
        )
        pk_sc[ki] = sc; pk_mz[ki] = mz; pk_nl[ki] = nl; lens[ki] = ln
        meta[ki] = mt; add[ki] = ad; valid[ki] = True; acq_mode[ki] = int(sp["mode"])

    return {
        "pk_sc": pk_sc, "pk_mz": pk_mz, "pk_nl": pk_nl, "lens": lens,
        "meta": meta, "adduct": add, "acq_valid": valid, "acq_mode": acq_mode,
    }


# ==============================================================================
# 2. Model: `FPNetV9v2PeakTF` (18-Scale 0.003 Da Fourier, ZERO `inst_emb`, Dual-Pol!)
# ==============================================================================
@dataclass
class FPNetV9v2Config:
    n_bits: int = N_FP_BITS
    n_elem: int = N_ELEM10
    max_peaks: int = 96
    max_acqs: int = 8
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1536
    nl_rbf_sigma_da: float = 0.020
    dropout: float = 0.10
    w_bce: float = 10.0
    w_focal: float = 5.0
    focal_gamma: float = 1.5
    focal_pos_alpha: float = 0.50
    w_cos: float = 1.0
    w_rank: float = 0.25
    rank_tau: float = 0.05
    w_elem: float = 0.10


class NeutralLossPairEncoderV2(nn.Module):
    def __init__(self, d_model: int, n_heads: int, sigma_da: float = 0.020) -> None:
        super().__init__()
        self.register_buffer("nl_centers", torch.from_numpy(PAIRWISE_NL_20))
        self.register_buffer("nl_freq", (2.0 ** torch.arange(6, dtype=torch.float32)) * math.pi)
        self.inv_2sig2 = 0.5 / (float(sigma_da) ** 2)
        n_rbf = len(PAIRWISE_NL_20)
        self.pair_to_bias = nn.Sequential(nn.Linear(2 + 12 + n_rbf, 64), nn.GELU(), nn.Linear(64, n_heads))
        self.nl_ctx_proj = nn.Linear(n_rbf * 2, d_model)

    def forward(self, pk_sc: torch.Tensor, pk_mz: torch.Tensor, pk_valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, p, _ = pk_sc.shape
        with torch.amp.autocast(device_type=pk_sc.device.type, enabled=False):
            mz_da = pk_mz.float()
            it_sq = pk_sc[:, :, 1].float()
            dmz_da = mz_da[:, :, None] - mz_da[:, None, :]
            admz_da = dmz_da.abs()
            dmz_kda = dmz_da * 1e-3
            admz_kda = admz_da * 1e-3

            rbf = torch.exp(-(admz_da.unsqueeze(-1) - self.nl_centers.float()).pow(2) * self.inv_2sig2)
            pv = pk_valid[:, :, None] & pk_valid[:, None, :]
            eye = torch.eye(p, device=pk_sc.device, dtype=torch.bool).unsqueeze(0)
            pnd = pv & (~eye)

            w_j = it_sq[:, None, :] * pnd.float()
            ctx_loss = (rbf * (w_j * (dmz_da > 0.5).float()).unsqueeze(-1)).sum(dim=2).clamp_max(4.0)
            ctx_gain = (rbf * (w_j * (dmz_da < -0.5).float()).unsqueeze(-1)).sum(dim=2).clamp_max(4.0)
            ang = admz_kda.unsqueeze(-1) * self.nl_freq.float()
            pf_f32 = torch.cat([dmz_kda.unsqueeze(-1), admz_kda.unsqueeze(-1), ang.sin(), ang.cos(), rbf], dim=-1)
            ctx_f32 = torch.cat([ctx_loss, ctx_gain], dim=-1)
        nl_ctx = self.nl_ctx_proj(ctx_f32.to(pk_sc.dtype))
        bias = self.pair_to_bias(pf_f32.to(pk_sc.dtype)).permute(0, 3, 1, 2).contiguous().masked_fill(~pv[:, None, :, :], 0.0)
        return nl_ctx, bias


class SDPABlockV2(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.bias_scale = nn.Parameter(torch.ones(1, n_heads, 1, 1) * 0.25)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, key_valid: torch.Tensor, pair_bias: torch.Tensor) -> torch.Tensor:
        n, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, t, 3, self.n_heads, self.hd).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        neg_inf = -1e4 if q.dtype in (torch.float16, torch.bfloat16) else -1e9
        am = (pair_bias * self.bias_scale).to(q.dtype).clamp(-50.0, 50.0).masked_fill(~key_valid[:, None, None, :], neg_inf)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=am, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(out.transpose(1, 2).contiguous().view(n, t, d)))
        x = x + self.mlp(self.norm2(x))
        return x


class FPNetV9v2PeakTF(nn.Module):
    """Instrument-Invariant `10,226`-Bit Multi-Spectrum High-Res PeakTF (`~16M` params, `~31 MB` fp16)."""

    def __init__(self, cfg: FPNetV9v2Config, bit_prior_rates: np.ndarray | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        # 18-scale exact-mass Fourier wavelengths (`1000 Da -> 0.003 Da`, always evaluated in fp32 via remainder!)
        self.register_buffer("mass_wavelengths", torch.from_numpy(MASS_FOURIER_WAVELENGTHS_DA))
        # Input: 4 scalars + 36 mz-Fourier + 36 nl-Fourier = 76
        self.peak_proj = nn.Linear(4 + 72, d)
        self.nl_pair_enc = NeutralLossPairEncoderV2(d, cfg.n_heads, cfg.nl_rbf_sigma_da)
        self.meta_mlp = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, d)
        # ZERO `inst_emb`!
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls_tok, std=0.02)

        self.blocks = nn.ModuleList([SDPABlockV2(d, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)])
        self.spec_norm = nn.LayerNorm(d)

        # Polarity-aware multi-acquisition fusion: `[h_attn, h_mean, h_pos, h_neg]`
        self.acq_gate = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.mol_fuse = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
        self.mol_spec_norm = nn.LayerNorm(d)

        self.fp_head = nn.Linear(d, cfg.n_bits)
        if bit_prior_rates is not None:
            pr = np.clip(np.asarray(bit_prior_rates, dtype=np.float64), 1e-4, 1.0 - 1e-4)
            with torch.no_grad():
                self.fp_head.bias.copy_(torch.from_numpy(np.log(pr / (1.0 - pr)).astype(np.float32)))
        else:
            nn.init.constant_(self.fp_head.bias, -3.5)
        self.bit_log_temp = nn.Parameter(torch.zeros(cfg.n_bits, dtype=torch.float32))
        self.elem_head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, cfg.n_elem))
        self.register_buffer("bit_lut", torch.from_numpy(_BYTE_TO_BITS_BIG_LUT.astype(np.float32)), persistent=False)

    def encode_single_spectra(
        self, pk_sc: torch.Tensor, pk_mz: torch.Tensor, pk_nl: torch.Tensor,
        lens: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor,
    ) -> torch.Tensor:
        n, p, _ = pk_sc.shape
        with torch.amp.autocast(device_type=pk_sc.device.type, enabled=False):
            wl = self.mass_wavelengths.float()[None, None, :]
            mz_a = (torch.remainder(pk_mz.float().unsqueeze(-1), wl) / wl) * (2.0 * math.pi)
            nl_a = (torch.remainder(pk_nl.float().unsqueeze(-1), wl) / wl) * (2.0 * math.pi)
            f_in = torch.cat([pk_sc.float(), mz_a.sin(), mz_a.cos(), nl_a.sin(), nl_a.cos()], dim=-1)
        p_tok = self.peak_proj(f_in.to(pk_sc.dtype))
        pos_p = torch.arange(p, device=pk_sc.device)[None, :]
        pk_valid = pos_p < lens[:, None]
        nl_ctx, nl_bias = self.nl_pair_enc(pk_sc, pk_mz, pk_valid)
        p_tok = p_tok + nl_ctx

        cls = self.cls_tok.expand(n, -1, -1) + self.meta_mlp(meta).unsqueeze(1) + self.adduct_emb(adduct.clamp(0, NUM_ADDUCTS - 1)).unsqueeze(1)
        x = torch.cat([cls, p_tok], dim=1)
        key_valid = torch.arange(p + 1, device=pk_sc.device)[None, :] <= lens[:, None]
        full_bias = F.pad(nl_bias, (1, 0, 1, 0), value=0.0)
        for blk in self.blocks:
            x = blk(x, key_valid, full_bias)
        return self.spec_norm(x[:, 0])

    def predict_fp_and_elem(
        self, pk_sc: torch.Tensor, pk_mz: torch.Tensor, pk_nl: torch.Tensor,
        lens: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor,
        acq_valid: torch.Tensor, acq_mode: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, k, p, _ = pk_sc.shape
        fv = acq_valid.reshape(b * k)
        idx = torch.nonzero(fv, as_tuple=False).squeeze(-1)
        h_sub = self.encode_single_spectra(
            pk_sc.reshape(b * k, p, 4).index_select(0, idx),
            pk_mz.reshape(b * k, p).index_select(0, idx),
            pk_nl.reshape(b * k, p).index_select(0, idx),
            lens.reshape(b * k).index_select(0, idx),
            meta.reshape(b * k, 6).index_select(0, idx),
            adduct.reshape(b * k).index_select(0, idx),
        )
        h_k = torch.zeros((b * k, h_sub.shape[-1]), device=pk_sc.device, dtype=h_sub.dtype)
        h_k.index_copy_(0, idx, h_sub)
        h_k = h_k.view(b, k, -1)

        scores = self.acq_gate(h_k).squeeze(-1).float().masked_fill(~acq_valid, -1e9)
        w = torch.softmax(scores, dim=-1).to(h_k.dtype)
        h_attn = (h_k * w.unsqueeze(-1)).sum(dim=1)
        h_mean = (h_k * acq_valid.unsqueeze(-1).to(h_k.dtype)).sum(dim=1) / acq_valid.sum(dim=1, keepdim=True).clamp_min(1).to(h_k.dtype)

        pos_m = acq_valid & (acq_mode == MODE_POS)
        neg_m = acq_valid & (acq_mode == MODE_NEG)
        h_pos = (h_k * pos_m.unsqueeze(-1).to(h_k.dtype)).sum(dim=1) / pos_m.sum(dim=1, keepdim=True).clamp_min(1).to(h_k.dtype)
        h_neg = (h_k * neg_m.unsqueeze(-1).to(h_k.dtype)).sum(dim=1) / neg_m.sum(dim=1, keepdim=True).clamp_min(1).to(h_k.dtype)

        h_mol = self.mol_spec_norm(0.5 * (h_attn + h_mean) + self.mol_fuse(torch.cat([h_attn, h_mean, h_pos, h_neg], dim=-1)))
        raw_logits = self.fp_head(h_mol)
        temp = torch.exp(self.bit_log_temp.float().clamp(-1.5, 1.5))
        return (raw_logits.float() * temp).to(raw_logits.dtype), self.elem_head(h_mol)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        logits_cal, elem_pred = self.predict_fp_and_elem(
            batch["pk_sc"], batch["pk_mz"], batch["pk_nl"], batch["lens"],
            batch["meta"], batch["adduct"], batch["acq_valid"], batch["acq_mode"],
        )
        z_f = logits_cal.float()
        y_fp = unpack_fp10226_torch(batch["pos_fp_u8"], self.bit_lut).float()
        bce_mat = F.binary_cross_entropy_with_logits(z_f, y_fp, reduction="none")
        loss_bce = bce_mat.mean()

        p_cal = torch.sigmoid(z_f)
        p_t = y_fp * p_cal + (1.0 - y_fp) * (1.0 - p_cal)
        w_foc = (1.0 - p_t).clamp_min(1e-6).pow(self.cfg.focal_gamma) * (1.0 + self.cfg.focal_pos_alpha * y_fp)
        loss_focal = (w_foc * bce_mat).mean()

        p_norm = p_cal / p_cal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        y_norm = y_fp / y_fp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos_pos = (p_norm * y_norm).sum(dim=-1)
        loss_cos = (1.0 - cos_pos).mean()

        hard_u8 = batch["hard_fp_u8"]
        b, h, _ = hard_u8.shape
        if h > 0 and self.cfg.w_rank > 0.0:
            hard_fp = unpack_fp10226_torch(hard_u8.reshape(b * h, N_FP_BYTES), self.bit_lut).float().view(b, h, N_FP_BITS)
            hard_norm = hard_fp / hard_fp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            cos_neg = torch.bmm(hard_norm, p_norm.unsqueeze(-1)).squeeze(-1)
            sim_all = torch.cat([cos_pos.unsqueeze(1), cos_neg], dim=1) / self.cfg.rank_tau
            loss_rank = F.cross_entropy(sim_all, torch.zeros(b, dtype=torch.long, device=z_f.device))
            hard_h1 = float((sim_all.argmax(dim=-1) == 0).float().mean().item())
        else:
            loss_rank = torch.zeros((), device=z_f.device)
            hard_h1 = 1.0

        loss_elem = F.smooth_l1_loss(elem_pred.float(), torch.log1p(batch["pos_elem"].float().clamp_min(0.0)))
        total = (
            self.cfg.w_bce * loss_bce + self.cfg.w_focal * loss_focal
            + self.cfg.w_cos * loss_cos + self.cfg.w_rank * loss_rank + self.cfg.w_elem * loss_elem
        )
        pred_bin = (p_cal >= 0.5).float()
        bintan = ((pred_bin * y_fp).sum(dim=-1) / (pred_bin + y_fp - pred_bin * y_fp).sum(dim=-1).clamp_min(1.0)).mean()
        return total, {
            "loss": float(total.item()), "bce": float(loss_bce.item()), "cos": float(cos_pos.mean().item()),
            "rank": float(loss_rank.item()), "h1": hard_h1, "bintan": float(bintan.item()),
        }


# ==============================================================================
# 3. Clean 3-Stratum Balanced Dataset (`50/35/15`, ZERO `w^2` Skew, `K_hard=31`)
# ==============================================================================
class FPNetV9v2Dataset(IterableDataset):
    def __init__(
        self, pack_dir: Path, mol_indices: Sequence[int], *,
        max_acqs: int = 8, max_peaks: int = 96, k_hard: int = 31,
        p_nonenv_np: float = 0.50, p_e180: float = 0.35, p_nonenv_other: float = 0.15,
        neg_pol_boost: float = 1.50, e180_np_boost: float = 4.00, seed: int = 42,
    ) -> None:
        super().__init__()
        self.pack_dir = Path(pack_dir)
        self.max_acqs, self.max_peaks, self.k_hard, self.seed = int(max_acqs), int(max_peaks), int(k_hard), int(seed)
        self.mol_v13 = np.load(self.pack_dir / "mol_v13_key.npy")
        self.mol_raw = np.load(self.pack_dir / "mol_raw_ik14.npy")
        self.mol_fb = np.load(self.pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
        self.mol_fp = np.load(self.pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
        self.mol_mass = np.load(self.pack_dir / "mol_exact_mass.npy", mmap_mode="r")
        self.mol_np = np.load(self.pack_dir / "mol_np_flag.npy", mmap_mode="r")
        self.mol_elem = np.load(self.pack_dir / "mol_elem10.npy", mmap_mode="r")
        self.mol_sind = np.load(self.pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
        self.mol_fp4 = np.load(self.pack_dir / "mol_fp4263_packed.npy", mmap_mode="r")
        self.mol_fp10 = np.load(self.pack_dir / "mol_fp10226_packed.npy", mmap_mode="r")
        self.s_prec = np.load(self.pack_dir / "spec_prec_mz.npy", mmap_mode="r")
        self.s_ad = np.load(self.pack_dir / "spec_adduct_id.npy", mmap_mode="r")
        self.s_md = np.load(self.pack_dir / "spec_mode.npy", mmap_mode="r")
        self.s_env = np.load(self.pack_dir / "spec_is_enveda.npy", mmap_mode="r")
        self.s_ce = np.load(self.pack_dir / "spec_ce_ev.npy", mmap_mode="r")
        self.s_rmp = np.load(self.pack_dir / "spec_is_ramp.npy", mmap_mode="r")
        self.s_pind = np.load(self.pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
        self.p_mz = np.load(self.pack_dir / "peak_mz_q.npy", mmap_mode="r")
        self.p_it = np.load(self.pack_dir / "peak_it_q.npy", mmap_mode="r")

        dimer_arr = np.array(sorted(DIMER_ADDUCT_IDS), dtype=np.int64)
        kept, src_cls, pol_cls, fms, is_np_l, mass_l = [], [], [], [], [], []
        for mi in np.asarray(mol_indices, dtype=np.int32).tolist():
            s0, s1 = int(self.mol_sind[mi]), int(self.mol_sind[mi + 1])
            if s1 <= s0:
                continue
            ok = ~np.isin(self.s_ad[s0:s1], dimer_arr)
            if not ok.any():
                continue
            mds = self.s_md[s0:s1][ok]
            hp, hn = bool(np.any(mds == MODE_POS)), bool(np.any(mds == MODE_NEG))
            p_tag = 2 if (hp and hn) else (1 if hn else 0)
            has_env = bool(np.any(self.s_env[s0:s1] > 0))
            npf = int(self.mol_np[mi]) > 0
            s_tag = 1 if has_env else (0 if npf else 2)
            kept.append(mi); src_cls.append(s_tag); pol_cls.append(p_tag)
            fms.append(read_varlen_str(self.mol_fb, self.mol_fp, mi))
            is_np_l.append(npf); mass_l.append(float(self.mol_mass[mi]))

        self.mol_indices = np.asarray(kept, dtype=np.int32)
        self.src_cls = np.asarray(src_cls, dtype=np.int8)
        self.v13_map = {mi: self.mol_v13[mi].decode("ascii").strip().upper()[:14] for mi in kept}
        self.raw_map = {mi: self.mol_raw[mi].decode("ascii").strip().upper()[:14] for mi in kept}

        tmp_f, tmp_m = defaultdict(list), defaultdict(list)
        for mi, fm, mw in zip(kept, fms, mass_l):
            if fm:
                tmp_f[fm].append(mi)
            tmp_m[int(round(mw * 20.0))].append(mi)
        self.by_formula = {k: np.array(v, dtype=np.int32) for k, v in tmp_f.items() if len(v) >= 2}
        self.by_mass_bin = {k: np.array(v, dtype=np.int32) for k, v in tmp_m.items() if len(v) >= 2}
        fm_cnt = Counter(fms)

        probs = np.zeros(len(kept), dtype=np.float64)
        for s_id, tp in ((0, p_nonenv_np), (1, p_e180), (2, p_nonenv_other)):
            idxs = np.flatnonzero(self.src_cls == s_id)
            if len(idxs) == 0 or tp <= 0:
                continue
            w = np.ones(len(idxs), dtype=np.float64)
            for k_rel, li in enumerate(idxs.tolist()):
                if pol_cls[li] in (1, 2):
                    w[k_rel] *= float(neg_pol_boost)
                if s_id == 0:
                    if fm_cnt[fms[li]] > 50:
                        w[k_rel] /= math.sqrt(fm_cnt[fms[li]] / 50.0)
                    if mass_l[li] > 850.0:
                        w[k_rel] *= 0.35
                elif s_id == 1 and is_np_l[li]:
                    w[k_rel] *= float(e180_np_boost)
            probs[idxs] = tp * (w / w.sum())
        probs /= probs.sum()
        self.sample_probs = probs

    def _mine_hard(self, mi: int, rng: np.random.Generator) -> list[int]:
        pv13, praw = self.v13_map[mi], self.raw_map[mi]
        chosen, seen_i, seen_k = [], {mi}, {pv13, praw}
        def _try(c: int) -> bool:
            if c in seen_i:
                return False
            seen_i.add(c)
            cv, cr = self.v13_map[c], self.raw_map[c]
            if cv in seen_k or cr in seen_k:
                return False
            seen_k.add(cv); seen_k.add(cr); chosen.append(c)
            return True

        fm = read_varlen_str(self.mol_fb, self.mol_fp, mi)
        pool = self.by_formula.get(fm)
        if pool is not None and len(pool) > 1:
            n_d = min(64, len(pool))
            cands = [int(pool[int(k)]) for k in rng.choice(len(pool), size=n_d, replace=False) if int(pool[int(k)]) != mi]
            if cands:
                a = self.mol_fp4[mi]; b = self.mol_fp4[cands]
                tans = _POPCNT_LUT[np.bitwise_and(b, a[None, :])].sum(axis=1) / np.maximum(_POPCNT_LUT[np.bitwise_or(b, a[None, :])].sum(axis=1), 1.0)
                for ti in np.argsort(-tans):
                    _try(cands[int(ti)])
                    if len(chosen) >= self.k_hard // 2:
                        break
                for ci in rng.permutation(len(cands)):
                    _try(cands[int(ci)])
                    if len(chosen) >= self.k_hard:
                        break
        if len(chosen) < self.k_hard:
            mb = int(round(float(self.mol_mass[mi]) * 20.0))
            for db in (0, -1, 1):
                mp = self.by_mass_bin.get(mb + db)
                if mp is None or len(mp) <= 1:
                    continue
                for _ in range(min(len(mp) * 2, self.k_hard * 3)):
                    _try(int(mp[int(rng.integers(0, len(mp)))]))
                    if len(chosen) >= self.k_hard:
                        break
                if len(chosen) >= self.k_hard:
                    break
        while len(chosen) < self.k_hard:
            _try(int(self.mol_indices[int(rng.integers(0, len(self.mol_indices)))]))
        return chosen

    def build_sample(self, li: int, rng: np.random.Generator) -> dict[str, Any] | None:
        mi = int(self.mol_indices[li])
        s0, s1 = int(self.mol_sind[mi]), int(self.mol_sind[mi + 1])
        sps = []
        for sid in range(s0, s1):
            aid = int(self.s_ad[sid])
            if aid in DIMER_ADDUCT_IDS:
                continue
            p0, p1 = int(self.s_pind[sid]), int(self.s_pind[sid + 1])
            if p1 <= p0:
                continue
            md = int(self.s_md[sid])
            # denovo_v4_pack ALREADY applied ENVEDA_POS_MZ_SHIFT_DA at pack build time (do NOT double-shift!)
            sps.append({
                "mz": self.p_mz[p0:p1].astype(np.float64) * 1e-4,
                "it": self.p_it[p0:p1].astype(np.float64),
                "prec_mz": float(self.s_prec[sid]), "adduct_id": aid, "mode": md,
                "ce_ev": float(self.s_ce[sid]), "is_ramp": bool(self.s_rmp[sid] > 0),
            })
        ft = featurize_mol_acqs_v2(sps, max_acqs=self.max_acqs, max_peaks=self.max_peaks, augment=True, rng=rng)
        if ft is None:
            return None
        h_ids = self._mine_hard(mi, rng)
        pv, pr = self.v13_map[mi], self.raw_map[mi]
        for hid in h_ids:
            assert self.v13_map[hid] != pv and self.raw_map[hid] != pr, "BUG COLLISION!"
        return {
            **ft,
            "pos_fp_u8": np.asarray(self.mol_fp10[mi], dtype=np.uint8),
            "pos_elem": np.asarray(self.mol_elem[mi], dtype=np.float32),
            "hard_fp_u8": np.asarray(self.mol_fp10[h_ids], dtype=np.uint8),
            "src_cls": int(self.src_cls[li]),
        }

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + 10007 * wid + int(time.time() * 1000) % 997)
        n = len(self.mol_indices)
        while True:
            for li in rng.choice(n, size=256, replace=True, p=self.sample_probs):
                it = self.build_sample(int(li), rng)
                if it is not None:
                    yield it


def collate_fpv9_v2(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    keys = ("pk_sc", "pk_mz", "pk_nl", "lens", "meta", "adduct", "acq_valid", "acq_mode", "pos_fp_u8", "pos_elem", "hard_fp_u8")
    out: dict[str, Any] = {k: torch.from_numpy(np.stack([b[k] for b in batch])) for k in keys}
    out["src_cls"] = [int(b["src_cls"]) for b in batch]
    return out


def save_fpv9_v2_fp16(model: FPNetV9v2PeakTF, ema_sd: dict[str, torch.Tensor] | None, path: Path, meta: dict[str, Any]) -> None:
    src = ema_sd if ema_sd is not None else model.state_dict()
    buf_names = {k for k, _ in model.named_buffers()}
    sd = {
        k: (
            v.detach().cpu().float() if k in buf_names
            else (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        )
        for k, v in src.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "FPNetV9v2PeakTF", "cfg": asdict(model.cfg), "state_dict": sd, "meta": meta}, path)


@torch.no_grad()
def predict_fpv9_v2_logits(models: Sequence[FPNetV9v2PeakTF], query_spectra: Sequence[Mapping[str, Any]], device: torch.device) -> np.ndarray:
    ft = featurize_mol_acqs_v2(query_spectra, max_acqs=models[0].cfg.max_acqs, max_peaks=models[0].cfg.max_peaks, augment=False)
    if ft is None:
        return np.zeros(N_FP_BITS, dtype=np.float32)
    t = {k: torch.from_numpy(v[None]).to(device) for k, v in ft.items()}
    acc = np.zeros(N_FP_BITS, dtype=np.float32)
    for m in models:
        m.eval()
        z, _ = m.predict_fp_and_elem(t["pk_sc"], t["pk_mz"], t["pk_nl"], t["lens"], t["meta"], t["adduct"], t["acq_valid"], t["acq_mode"])
        acc += z[0].float().cpu().numpy() / float(len(models))
    return acc


def run_smoke_test(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    print("=== FPNet-v9-v2 SMOKE TEST (CPU, ZERO COLAB CU) ===", flush=True)
    folds, audit = verify_and_mask_zero_leak_v2(
        args.pack_dir,
        extra_exclude_csvs=[Path(p) for p in args.exclude_csvs] if args.exclude_csvs else (),
        dmitrii_fold_npz=args.dmitrii_fold_npz,
        structures_5fold_pq=args.structures_5fold_pq,
    )
    print(f"[ZERO-LEAK] PASS: active={audit['n_mols_active']:,}, overlap={audit['forbidden_overlap']}, cross_fold_leak={audit['cross_fold_leak']}", flush=True)
    train_mols = np.flatnonzero((folds >= 0) & (folds != 0))
    ds = FPNetV9v2Dataset(args.pack_dir, train_mols, k_hard=args.k_hard, seed=42)
    model = FPNetV9v2PeakTF(FPNetV9v2Config(d_model=args.d_model))
    assert not hasattr(model, "inst_emb"), "FAIL-CLOSED: inst_emb forbidden!"
    print(f"[MODEL] FPNetV9v2PeakTF: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params (inst_emb=NONE)", flush=True)

    rng = np.random.default_rng(42)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    for st in range(1, 4):
        items = []
        while len(items) < 4:
            it = ds.build_sample(int(rng.choice(len(ds.mol_indices), p=ds.sample_probs)), rng)
            if it is not None:
                items.append(it)
        b = collate_fpv9_v2(items)
        loss, m = model(b)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)); opt.step()
        assert math.isfinite(m["loss"]) and math.isfinite(gn)
        print(f"  [step {st}/3] loss={m['loss']:.4f} bce={m['bce']:.4f} cos={m['cos']:.4f} h1={m['h1']:.3f} gn={gn:.3f}", flush=True)

    ckpt_p = args.out_dir / "smoke_fpnet_v9_v2_fp16.pt"
    save_fpv9_v2_fp16(model, None, ckpt_p, {"smoke": True})
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert ck["state_dict"]["mass_wavelengths"].dtype == torch.float32, "BUG: mass_wavelengths not fp32!"
    assert ck["state_dict"]["nl_pair_enc.nl_centers"].dtype == torch.float32, "BUG: nl_centers not fp32!"
    assert ck["state_dict"]["nl_pair_enc.nl_freq"].dtype == torch.float32, "BUG: nl_freq not fp32!"
    m2 = FPNetV9v2PeakTF(FPNetV9v2Config(**ck["cfg"]))
    m2.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=True)
    # Independent parity: live model (fp32) vs reloaded fp16 checkpoint + packed-bit unpack parity!
    q_sp = [{"mz": np.array([153.018, 229.050, 303.050]), "it": np.array([0.8, 0.3, 1.0]), "prec_mz": 303.050, "adduct_id": 0, "mode": MODE_POS, "ce_ev": 35.0, "is_ramp": False}]
    z_live = predict_fpv9_v2_logits([model], q_sp, torch.device("cpu"))
    z_reld = predict_fpv9_v2_logits([m2], q_sp, torch.device("cpu"))
    diff_fp16 = float(np.max(np.abs(z_live - z_reld)))
    assert diff_fp16 < 5e-2, f"Live vs reloaded fp16 logit drift too large: {diff_fp16}"
    # Verify big-endian unpack LUT matches numpy unpackbits 100%!
    pk0 = np.array(ds.mol_fp10[int(ds.mol_indices[0])], dtype=np.uint8, copy=True)
    u_np = np.unpackbits(pk0, bitorder="big")[:N_FP_BITS].astype(np.float32)
    u_lut = unpack_fp10226_torch(torch.from_numpy(pk0[None]), m2.bit_lut).numpy()[0]
    assert int(np.sum(u_np != u_lut)) == 0, "FP10226 LUT vs np.unpackbits mismatch!"
    # Independent raw-spectrum-to-logit parity (serving path vs direct featurize_mol_acqs_v2!)
    ft_chk = featurize_mol_acqs_v2(q_sp, max_acqs=m2.cfg.max_acqs, max_peaks=m2.cfg.max_peaks, augment=False)
    assert ft_chk is not None
    with torch.no_grad():
        z_dir, _ = m2.predict_fp_and_elem(
            torch.from_numpy(ft_chk["pk_sc"][None]), torch.from_numpy(ft_chk["pk_mz"][None]),
            torch.from_numpy(ft_chk["pk_nl"][None]), torch.from_numpy(ft_chk["lens"][None]),
            torch.from_numpy(ft_chk["meta"][None]), torch.from_numpy(ft_chk["adduct"][None]),
            torch.from_numpy(ft_chk["acq_valid"][None]), torch.from_numpy(ft_chk["acq_mode"][None]),
        )
    diff_raw = float(np.max(np.abs(z_reld - z_dir[0].float().numpy())))
    assert diff_raw < 1e-5, f"Raw-to-logit parity mismatch: {diff_raw}"
    print(f"[PARITY] PASS! live_vs_fp16_diff={diff_fp16:.2e} | raw_vs_direct_diff={diff_raw:.2e} | packed_bit_mismatch=0 | ckpt={ckpt_p.stat().st_size/1024/1024:.1f} MB | {time.perf_counter()-t0:.1f}s", flush=True)


@torch.no_grad()
def eval_fpv9_v2_val_fold(
    model: FPNetV9v2PeakTF, pack_dir: Path, mol_folds: np.ndarray, val_fold: int, device: torch.device,
    *, n_sf_queries: int = 320, pool_size: int = 32, seed: int = 2026,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    val_mols = np.flatnonzero(mol_folds == int(val_fold))
    mol_v13 = np.load(pack_dir / "mol_v13_key.npy")
    mol_raw = np.load(pack_dir / "mol_raw_ik14.npy")
    mol_fb = np.load(pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
    mol_fp = np.load(pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
    mol_np = np.load(pack_dir / "mol_np_flag.npy", mmap_mode="r")
    mol_sind = np.load(pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
    mol_fp10 = np.load(pack_dir / "mol_fp10226_packed.npy", mmap_mode="r")
    s_prec = np.load(pack_dir / "spec_prec_mz.npy", mmap_mode="r")
    s_ad = np.load(pack_dir / "spec_adduct_id.npy", mmap_mode="r")
    s_md = np.load(pack_dir / "spec_mode.npy", mmap_mode="r")
    s_env = np.load(pack_dir / "spec_is_enveda.npy", mmap_mode="r")
    s_ce = np.load(pack_dir / "spec_ce_ev.npy", mmap_mode="r")
    s_rmp = np.load(pack_dir / "spec_is_ramp.npy", mmap_mode="r")
    s_pind = np.load(pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
    p_mz = np.load(pack_dir / "peak_mz_q.npy", mmap_mode="r")
    p_it = np.load(pack_dir / "peak_it_q.npy", mmap_mode="r")

    dimer_arr = np.array(sorted(DIMER_ADDUCT_IDS))
    by_fm: dict[str, list[int]] = defaultdict(list)
    val_info: dict[int, tuple[str, str, str, bool, bool]] = {}
    for mi in val_mols.tolist():
        fm = read_varlen_str(mol_fb, mol_fp, mi)
        if not fm:
            continue
        s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
        if s1 <= s0 or not (~np.isin(s_ad[s0:s1], dimer_arr)).any():
            continue
        by_fm[fm].append(mi)
        val_info[mi] = (
            fm, mol_v13[mi].decode("ascii").strip().upper()[:14], mol_raw[mi].decode("ascii").strip().upper()[:14],
            int(mol_np[mi]) > 0, bool(np.any(s_env[s0:s1] > 0)),
        )

    elig_np, elig_other, elig_dual, elig_neg = [], [], [], []
    for mi, (fm, _v, _r, is_np, is_env) in val_info.items():
        if len(by_fm[fm]) < 4:
            continue
        s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
        mds = s_md[s0:s1][~np.isin(s_ad[s0:s1], dimer_arr)]
        hp, hn = bool(np.any(mds == MODE_POS)), bool(np.any(mds == MODE_NEG))
        if hp and hn:
            elig_dual.append(mi)
        elif hn and not hp:
            elig_neg.append(mi)
        (elig_np if ((not is_env) and is_np) else elig_other).append(mi)

    q_set, seen_q = [], set()
    for grp, cap in ((elig_dual, n_sf_queries // 3), (elig_neg, n_sf_queries // 6), (elig_np, n_sf_queries // 2), (elig_other, n_sf_queries)):
        if not grp:
            continue
        added = 0
        for mi in rng.permutation(grp).tolist():
            if mi not in seen_q:
                seen_q.add(mi); q_set.append(mi); added += 1
            if len(q_set) >= n_sf_queries or added >= cap:
                break
        if len(q_set) >= n_sf_queries:
            break

    def _load_sps(mi: int) -> list[dict[str, Any]]:
        s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
        out = []
        for sid in range(s0, s1):
            aid = int(s_ad[sid])
            if aid in DIMER_ADDUCT_IDS:
                continue
            p0, p1 = int(s_pind[sid]), int(s_pind[sid + 1])
            if p1 <= p0:
                continue
            md = int(s_md[sid])
            # denovo_v4_pack ALREADY applied ENVEDA_POS_MZ_SHIFT_DA at pack build time (do NOT double-shift!)
            out.append({
                "mz": p_mz[p0:p1].astype(np.float64) * 1e-4, "it": p_it[p0:p1].astype(np.float64),
                "prec_mz": float(s_prec[sid]), "adduct_id": aid, "mode": md,
                "ce_ev": float(s_ce[sid]), "is_ramp": bool(s_rmp[sid] > 0),
            })
        return out

    model.eval()
    mrr_all, mrr_np, dual_full, dual_pos, neg_only, bt_all = [], [], [], [], [], []
    for mi in q_set:
        fm, pv, pr, is_np, is_env = val_info[mi]
        cands = [mi]; used = {pv, pr}
        for ci in rng.permutation(by_fm[fm]).tolist():
            if ci == mi:
                continue
            _, cv, cr, _, _ = val_info[ci]
            if cv in used or cr in used:
                continue
            used.add(cv); used.add(cr); cands.append(ci)
            if len(cands) >= pool_size:
                break
        if len(cands) < 4:
            continue
        sps = _load_sps(mi)
        if not sps:
            continue
        cfp = np.unpackbits(mol_fp10[cands], axis=1, bitorder="big")[:, :N_FP_BITS].astype(np.float32)
        cfp_n = cfp / np.maximum(np.linalg.norm(cfp, axis=1, keepdims=True), 1e-6)
        z = predict_fpv9_v2_logits([model], sps, device)
        prb = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        sc = cfp_n @ (prb / max(float(np.linalg.norm(prb)), 1e-6))
        rk = 1 + int(np.sum(sc[1:] >= sc[0]))
        rr = (1.0 / rk) if rk <= 25 else 0.0
        mrr_all.append(rr)
        pb = (prb >= 0.5).astype(np.float32)
        bt_all.append(float((pb * cfp[0]).sum() / max(float((pb + cfp[0] - pb * cfp[0]).sum()), 1.0)))
        if (not is_env) and is_np:
            mrr_np.append(rr)
        mds = {s["mode"] for s in sps}
        if MODE_POS in mds and MODE_NEG in mds:
            dual_full.append(rr)
            zp = predict_fpv9_v2_logits([model], [s for s in sps if s["mode"] == MODE_POS], device)
            pp = 1.0 / (1.0 + np.exp(-np.clip(zp, -20.0, 20.0)))
            scp = cfp_n @ (pp / max(float(np.linalg.norm(pp)), 1e-6))
            rkp = 1 + int(np.sum(scp[1:] >= scp[0]))
            dual_pos.append((1.0 / rkp) if rkp <= 25 else 0.0)
        elif MODE_NEG in mds and MODE_POS not in mds:
            neg_only.append(rr)

    model.train()
    return {
        "n_eval": len(mrr_all),
        "val_sf_mrr_all": float(np.mean(mrr_all)) if mrr_all else 0.0,
        "val_sf_mrr_np": float(np.mean(mrr_np)) if mrr_np else 0.0,
        "n_np": len(mrr_np),
        "val_bintan": float(np.mean(bt_all)) if bt_all else 0.0,
        "val_neg_delta": float(np.mean(dual_full) - np.mean(dual_pos)) if dual_full else 0.0,
        "n_dual": len(dual_full),
        "val_neg_only_mrr": float(np.mean(neg_only)) if neg_only else 0.0,
        "n_neg_only": len(neg_only),
    }


def train_fold(fold_id: int, folds: np.ndarray, audit: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() and (not args.cpu) else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    train_mols = np.flatnonzero((folds >= 0) & (folds != int(fold_id)))
    # Compute empirical train-fold bit prior rates (sample 32k mols -> <0.3s)
    fp10_mm = np.load(args.pack_dir / "mol_fp10226_packed.npy", mmap_mode="r")
    rng_p = np.random.default_rng(args.seed + fold_id)
    sub = train_mols[rng_p.choice(len(train_mols), size=min(32768, len(train_mols)), replace=False)]
    bit_rates = np.unpackbits(fp10_mm[sub], axis=1, bitorder="big")[:, :N_FP_BITS].mean(axis=0)

    ds = FPNetV9v2Dataset(args.pack_dir, train_mols, k_hard=args.k_hard, seed=args.seed + 100 * fold_id)
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_fpv9_v2, pin_memory=(device.type == "cuda"), persistent_workers=(args.workers > 0))

    cfg = FPNetV9v2Config(d_model=args.d_model)
    model = FPNetV9v2PeakTF(cfg, bit_prior_rates=bit_rates).to(device)
    ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ga = max(1, int(args.grad_accum))
    print(f"\n[FPNet-v9-v2 Fold {fold_id}] train_mols={len(ds.mol_indices):,} eff_B={args.batch_size*ga} (B={args.batch_size}x{ga}) device={device} amp={amp_dtype}", flush=True)
    it = iter(dl)
    best_sc, best_meta = -1.0, {}
    acc: dict[str, float] = defaultdict(float)
    acc_n = 0
    t_start = t_log = time.perf_counter()

    for step in range(1, args.steps + 1):
        if step <= args.warmup_steps:
            lr_now = args.lr * (step / max(1, args.warmup_steps))
        else:
            prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr_now = args.lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        step_m: dict[str, float] = defaultdict(float)
        for _ in range(ga):
            b = next(it)
            bd = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss, m = model(bd)
                loss_s = loss / float(ga)
            if use_scaler:
                scaler.scale(loss_s).backward()
            else:
                loss_s.backward()
            for mk, mv in m.items():
                step_m[mk] += mv / float(ga)

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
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

        for mk, mv in step_m.items():
            acc[mk] += mv
        acc_n += 1

        if step % args.log_every == 0 or step == 1:
            dt = max(time.perf_counter() - t_log, 1e-6)
            print(
                f"  [FPv9-v2 f={fold_id} step {step:5d}/{args.steps}] lr={lr_now:.2e} {acc_n/dt:.2f} st/s | "
                f"loss={acc['loss']/acc_n:.4f} bce={acc['bce']/acc_n:.4f} cos={acc['cos']/acc_n:.4f} h1={acc['h1']/acc_n:.3f} bt={acc['bintan']/acc_n:.3f}",
                flush=True,
            )
            acc.clear(); acc_n = 0; t_log = time.perf_counter()

        if step % args.eval_every == 0 or step == args.steps:
            ema_m = FPNetV9v2PeakTF(cfg).to(device)
            ema_m.load_state_dict({k: v.to(device) for k, v in ema_sd.items()})
            ev = eval_fpv9_v2_val_fold(ema_m, args.pack_dir, folds, fold_id, device, n_sf_queries=args.eval_queries)
            sc = 0.55 * ev["val_sf_mrr_np"] + 0.35 * ev["val_sf_mrr_all"] + 0.10 * ev["val_bintan"]
            print(
                f"  [EVAL FPv9-v2 f={fold_id} step={step}] sf_mrr_np={ev['val_sf_mrr_np']:.4f} (n={ev['n_np']}) "
                f"sf_mrr_all={ev['val_sf_mrr_all']:.4f} bt={ev['val_bintan']:.4f} | neg_delta={ev['val_neg_delta']:+.4f} neg_only={ev['val_neg_only_mrr']:.4f}",
                flush=True,
            )
            meta = {"fold": fold_id, "step": step, "score": sc, "eval": ev, "wall_sec": round(time.perf_counter() - t_start, 1), "audit": audit}
            if sc >= best_sc:
                best_sc = sc; best_meta = meta
                save_fpv9_v2_fp16(ema_m, None, args.out_dir / f"fpnet_v9_v2_fold{fold_id}_best_fp16.pt", best_meta)
            save_fpv9_v2_fp16(ema_m, None, args.out_dir / f"fpnet_v9_v2_fold{fold_id}_last_fp16.pt", meta)
            if step == 6000:
                save_fpv9_v2_fp16(ema_m, None, args.out_dir / f"fpnet_v9_v2_fold{fold_id}_step6000_fp16.pt", meta)
            del ema_m

    (args.out_dir / f"fpnet_v9_v2_fold{fold_id}_metrics.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")
    return best_meta


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Clean-Room FPNet-v9-v2 Instrument-Invariant High-Res PeakTF")
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./runs/fpnet_v9_v2"))
    ap.add_argument("--exclude-csvs", nargs="*", default=[])
    ap.add_argument("--dmitrii-fold-npz", type=Path, default=None)
    ap.add_argument("--structures-5fold-pq", type=Path, default=None)
    ap.add_argument("--folds", type=str, default="0")
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--k-hard", type=int, default=31)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-queries", type=int, default=320)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke_test:
        run_smoke_test(args)
        return
    folds, audit = verify_and_mask_zero_leak_v2(
        args.pack_dir,
        extra_exclude_csvs=[Path(p) for p in args.exclude_csvs] if args.exclude_csvs else (),
        dmitrii_fold_npz=args.dmitrii_fold_npz,
        structures_5fold_pq=args.structures_5fold_pq,
    )
    print(f"[ZERO-LEAK AUDIT PASS] {json.dumps(audit)}", flush=True)
    summary = {}
    for fi in [int(x.strip()) for x in args.folds.split(",") if x.strip()]:
        summary[f"fold{fi}"] = train_fold(fi, folds, audit, args)
    (args.out_dir / "fpnet_v9_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if os.name == "nt" and torch.cuda.is_available() and (not args.cpu):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
