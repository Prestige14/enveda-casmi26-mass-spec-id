#!/usr/bin/env python3
"""Clean-Room Paradigm E: CrossPhys-v2 (3D MAGMa Peak<->Atom Bond-Cleavage Physics Tensor Cross-Attention).

5th Clean-Room Neural Paradigm built directly on top of `magma_v2_kit.py`'s exact
Peak<->Atom Bond-Cleavage Physics Tensor `(P, N_a, 6)` and scalar peak physics `(P, 4)`:
  1. Pools top multi-CE / dual-polarity observed MS2 peaks (`P <= 48`) per query molecule,
     keeping exact `(prec_mz, pol, adduct_str)` provenance on every peak.
  2. Encodes each candidate's 2D molecular graph (`smiles_to_graph`, 40-d atoms / 12-d edges)
     via a 4-layer GINEConv network into atom node states `H_a [N_a, d_model]`.
  3. Computes exact `build_peak_atom_cleavage_features(...) -> pair_feat [P, N_a, 6], peak_phys [P, 4]`
     between EVERY peak and EVERY candidate atom (`[in_best_frag, bde_weight, ppm_gauss,
     is_1bond, in_complement_nl, signed_H_transfer]`).
  4. Runs bidirectional Peak <-> Atom Cross-Attention with `pair_feat` projected directly
     into multi-head attention logits bias, plus physics-gated atom/peak readout for listwise
     hard same-formula isomer ranking (`K=12`).
  5. Strictly zero-leak (`verify_and_mask_zero_leak_v2`), EMA-tracked, wall-guarded, saving
     `crossphys_v2_fold{f}_best_fp16.pt`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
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

from magma_v2_kit import build_peak_atom_cleavage_features, enumerate_cleavage_v2  # noqa: E402
from train_mist2026_v2_multispec_gine import DIMER_ADDUCT_IDS, verify_and_mask_zero_leak_v2  # noqa: E402
from ver30_common import (  # noqa: E402
    ADDUCT_SPEC,
    ATOM_FEAT_DIM,
    EDGE_FEAT_DIM,
    MODE_NEG,
    MODE_POS,
    NUM_ADDUCTS,
    collate_graphs,
    encode_adduct_str,
    implied_neutral_mass,
    read_varlen_str,
    smiles_to_graph,
)

PEAK_IN_DIM = 10  # mz/1000, nl/1000, sqrt(I), log1p(100I)/ln101, mz/prec, is_pos, is_neg, ce/100, is_ramp, ce_ok
PHYS_PAIR_DIM = 6
PEAK_PHYS_DIM = 4


# ==============================================================================
# 1. Peak-Atom Physics Cross-Attention Architecture (CrossPhys-v2)
# ==============================================================================
class _GINEConvLayer(nn.Module):
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.edge_proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.eps = nn.Parameter(torch.zeros(1))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, ee: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.norm(h + self.mlp((1.0 + self.eps) * h))
        src, dst = edge_index[0], edge_index[1]
        msg = F.silu(h[src] + self.edge_proj(ee))
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        return self.norm(h + self.mlp((1.0 + self.eps) * h + agg))


class _PhysicsBiasedCrossAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int, pair_dim: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.pair_bias = nn.Sequential(nn.Linear(pair_dim, n_heads * 2), nn.SiLU(), nn.Linear(n_heads * 2, n_heads))
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))

    def forward(self, q_in: torch.Tensor, k_in: torch.Tensor, kv_mask: torch.Tensor, pair_feat: torch.Tensor) -> torch.Tensor:
        # q_in: [M, Lq, D], k_in: [M, Lk, D], kv_mask: [M, Lk] (True = valid), pair_feat: [M, Lq, Lk, C]
        M, Lq, _ = q_in.shape
        Lk = k_in.shape[1]
        q = self.q_proj(q_in).view(M, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k_in).view(M, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(k_in).view(M, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        logits = logits + self.pair_bias(pair_feat).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~kv_mask.unsqueeze(1).unsqueeze(2), -1e4)
        attn = self.drop(F.softmax(logits, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(M, Lq, self.d_model)
        x = self.norm1(q_in + self.drop(self.o_proj(out)))
        return self.norm2(x + self.drop(self.ffn(x)))


@dataclass
class CrossPhysV2Config:
    d_model: int = 192
    n_heads: int = 6
    gnn_layers: int = 4
    spec_layers: int = 2
    cross_layers: int = 2
    max_peaks: int = 48
    max_atoms: int = 96
    dropout: float = 0.10


class CrossPhysV2Net(nn.Module):
    def __init__(self, cfg: CrossPhysV2Config):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.atom_in = nn.Sequential(nn.Linear(ATOM_FEAT_DIM, D), nn.SiLU(), nn.Linear(D, D))
        self.edge_in = nn.Sequential(nn.Linear(EDGE_FEAT_DIM, D), nn.SiLU(), nn.Linear(D, D))
        self.gnn = nn.ModuleList([_GINEConvLayer(D, cfg.dropout) for _ in range(cfg.gnn_layers)])

        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, 24)
        self.peak_in = nn.Sequential(nn.Linear(PEAK_IN_DIM + PEAK_PHYS_DIM + 24, D), nn.SiLU(), nn.Linear(D, D))
        enc_l = nn.TransformerEncoderLayer(d_model=D, nhead=cfg.n_heads, dim_feedforward=D * 2, dropout=cfg.dropout, activation="gelu", batch_first=True)
        self.spec_enc = nn.TransformerEncoder(enc_l, num_layers=cfg.spec_layers)

        self.p2a_layers = nn.ModuleList([_PhysicsBiasedCrossAttn(D, cfg.n_heads, PHYS_PAIR_DIM, cfg.dropout) for _ in range(cfg.cross_layers)])
        self.a2p_layers = nn.ModuleList([_PhysicsBiasedCrossAttn(D, cfg.n_heads, PHYS_PAIR_DIM, cfg.dropout) for _ in range(cfg.cross_layers)])

        self.peak_gate = nn.Linear(D, 1)
        self.atom_gate = nn.Linear(D, 1)
        self.head = nn.Sequential(
            nn.Linear(D * 2 + 8, D),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, 1),
        )

    def encode_graphs_padded(self, gx: torch.Tensor, gei: torch.Tensor, gea: torch.Tensor, gbatch: torch.Tensor, n_graphs: int, max_atoms_b: int) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.atom_in(gx)
        ee = self.edge_in(gea) if gea.numel() > 0 else gea.new_zeros((0, h.shape[-1]))
        for blk in self.gnn:
            h = blk(h, gei, ee)
        h_pad = h.new_zeros((n_graphs, max_atoms_b, h.shape[-1]))
        a_mask = torch.zeros((n_graphs, max_atoms_b), dtype=torch.bool, device=h.device)
        counts = torch.bincount(gbatch, minlength=n_graphs)
        offset = 0
        for g_i in range(n_graphs):
            n_a = int(counts[g_i].item())
            take = min(n_a, max_atoms_b)
            if take > 0:
                h_pad[g_i, :take] = h[offset : offset + take]
                a_mask[g_i, :take] = True
            offset += n_a
        return h_pad, a_mask

    def score_pairs(
        self,
        peak_x: torch.Tensor,       # [M, P, 10]
        peak_phys: torch.Tensor,    # [M, P, 4]
        peak_ad: torch.Tensor,      # [M, P]
        peak_mask: torch.Tensor,    # [M, P] bool
        pair_feat: torch.Tensor,    # [M, P, N_a, 6]
        atom_h: torch.Tensor,       # [M, N_a, D]
        atom_mask: torch.Tensor,    # [M, N_a] bool
    ) -> torch.Tensor:
        hp = self.peak_in(torch.cat([peak_x, peak_phys, self.adduct_emb(peak_ad.clamp(0, NUM_ADDUCTS - 1))], dim=-1))
        # Ensure at least 1 valid key token per row for transformer safety
        safe_pm = peak_mask.clone()
        empty_p = ~safe_pm.any(dim=1)
        if empty_p.any():
            safe_pm[empty_p, 0] = True
        hp = self.spec_enc(hp, src_key_padding_mask=~safe_pm)

        pair_t = pair_feat.transpose(1, 2)  # [M, N_a, P, 6]
        ha = atom_h
        for p2a, a2p in zip(self.p2a_layers, self.a2p_layers):
            hp_n = p2a(hp, ha, atom_mask, pair_feat)
            ha_n = a2p(ha, hp, safe_pm, pair_t)
            hp, ha = hp_n, ha_n

        pw = F.softmax(self.peak_gate(hp).squeeze(-1).masked_fill(~safe_pm, -1e4), dim=-1).unsqueeze(-1)
        p_pool = (hp * pw).sum(dim=1)
        aw = F.softmax(self.atom_gate(ha).squeeze(-1).masked_fill(~atom_mask, -1e4), dim=-1).unsqueeze(-1)
        a_pool = (ha * aw).sum(dim=1)

        # Weighted global physics summary over peaks (mean intensity-weighted explained, bde, ppm, 1bond + unweighted means)
        pi_sqrt = peak_x[..., 2:3] * peak_mask.unsqueeze(-1).float()
        pi_sum = pi_sqrt.sum(dim=1).clamp_min(1e-4)
        w_phys = (peak_phys * pi_sqrt).sum(dim=1) / pi_sum
        m_phys = (peak_phys * peak_mask.unsqueeze(-1).float()).sum(dim=1) / peak_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        feat = torch.cat([p_pool, a_pool, w_phys, m_phys], dim=-1)
        return self.head(feat).squeeze(-1)


# ==============================================================================
# 2. Pooled Peak Builder + Vectorized MAGMa Pair Builder
# ==============================================================================
def build_pooled_peaks_for_crossphys(
    query_spectra: Sequence[Mapping[str, Any]],
    *,
    max_peaks: int = 48,
    max_specs: int = 8,
    rng: np.random.Generator | None = None,
    augment: bool = False,
) -> dict[str, Any] | None:
    parsed = []
    for sp in query_spectra:
        aid = int(sp["adduct_id"]) if "adduct_id" in sp else encode_adduct_str(sp.get("adduct"), sp.get("ionization_mode", sp.get("ion_mode")))
        if aid in DIMER_ADDUCT_IDS:
            continue
        md = int(sp["mode"]) if "mode" in sp else ADDUCT_SPEC[aid][4]
        ad_str = str(sp.get("adduct_str") or ADDUCT_SPEC[aid][0])
        prec = float(sp.get("prec_mz", sp.get("precursor_mz", 0.0)))
        mz = np.asarray(sp.get("mz", sp.get("mzs", [])), dtype=np.float64)
        it = np.asarray(sp.get("it", sp.get("intensities", [])), dtype=np.float64)
        if (not math.isfinite(prec)) or prec <= 10.0 or mz.size == 0 or it.size == 0:
            continue
        keep = np.isfinite(mz) & (mz >= 45.0) & (mz < prec - 0.5) & np.isfinite(it) & (it > 0.0)
        mz, it = mz[keep], it[keep]
        if mz.size == 0:
            continue
        imax = float(it.max())
        if imax > 0.0:
            it = it / imax
        ce_raw = sp.get("ce_ev", sp.get("collision_energy", -1.0))
        try:
            ce_val = float(ce_raw) if ce_raw is not None else -1.0
        except (TypeError, ValueError):
            ce_val = -1.0
        parsed.append((mz, it, prec, aid, ad_str, md, ce_val, bool(sp.get("is_ramp", False))))
    if not parsed:
        return None
    if augment and rng is not None:
        pos_l = [x for x in parsed if x[5] == MODE_POS]
        neg_l = [x for x in parsed if x[5] == MODE_NEG]
        if pos_l and neg_l and float(rng.random()) < 0.25:
            parsed = pos_l if float(rng.random()) < 0.70 else neg_l
        if len(parsed) > max_specs:
            idx = rng.choice(len(parsed), size=max_specs, replace=False)
            parsed = [parsed[int(i)] for i in idx]
    elif len(parsed) > max_specs:
        parsed.sort(key=lambda x: (x[5], x[3], -len(x[0])))
        pos_l = [x for x in parsed if x[5] == MODE_POS]
        neg_l = [x for x in parsed if x[5] == MODE_NEG]
        if pos_l and neg_l:
            parsed = pos_l[: max_specs // 2] + neg_l[: max_specs - max_specs // 2]
        else:
            parsed = parsed[:max_specs]

    # Allocate top peaks evenly across parsed spectra (ordered by sqrt(I))
    per_spec = max(4, max_peaks // len(parsed))
    rows_x, rows_ad, rows_meta = [], [], []
    for sp_idx, (mz, it, prec, aid, ad_str, md, ce, is_rmp) in enumerate(parsed):
        order = np.argsort(-it, kind="stable")[:per_spec]
        ce_ok = math.isfinite(ce) and ce > 0.0
        ce_n = float(np.clip(ce, 0.0, 150.0)) / 100.0 if ce_ok else 0.0
        for pi in order:
            pmz, pit = float(mz[pi]), float(it[pi])
            pnl = max(prec - pmz, 0.0)
            rows_x.append([
                pmz / 1000.0, pnl / 1000.0, math.sqrt(max(pit, 0.0)), math.log1p(100.0 * max(pit, 0.0)) / math.log(101.0),
                pmz / max(prec, 50.0), 1.0 if md == MODE_POS else 0.0, 1.0 if md == MODE_NEG else 0.0,
                ce_n, 1.0 if is_rmp else 0.0, 1.0 if ce_ok else 0.0,
            ])
            rows_ad.append(aid)
            rows_meta.append((sp_idx, pmz, prec, 1 if md == MODE_POS else -1, ad_str))
    # Sort descending by sqrt(I) and truncate to max_peaks
    if len(rows_x) > max_peaks:
        top_i = np.argsort([-r[2] for r in rows_x], kind="stable")[:max_peaks]
        rows_x = [rows_x[int(i)] for i in top_i]
        rows_ad = [rows_ad[int(i)] for i in top_i]
        rows_meta = [rows_meta[int(i)] for i in top_i]

    P = len(rows_x)
    px = np.zeros((max_peaks, PEAK_IN_DIM), dtype=np.float32)
    pad = np.zeros((max_peaks,), dtype=np.int64)
    pmask = np.zeros((max_peaks,), dtype=np.bool_)
    if P > 0:
        px[:P] = np.asarray(rows_x, dtype=np.float32)
        pad[:P] = np.asarray(rows_ad, dtype=np.int64)
        pmask[:P] = True
    return {"peak_x": px, "peak_ad": pad, "peak_mask": pmask, "meta": rows_meta, "n_valid": P}


def compute_cand_physics_tensors(
    peak_info: dict[str, Any],
    frag_info: dict | None,
    n_atoms: int,
    max_peaks: int,
    max_atoms: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(pair_feat[max_peaks, max_atoms, 6], peak_phys[max_peaks, 4])` grouped per spectrum."""
    pair_out = np.zeros((max_peaks, max_atoms, PHYS_PAIR_DIM), dtype=np.float32)
    phys_out = np.zeros((max_peaks, PEAK_PHYS_DIM), dtype=np.float32)
    if frag_info is None or peak_info["n_valid"] == 0 or n_atoms <= 0:
        return pair_out, phys_out
    by_spec: dict[int, list[tuple[int, float, float, int, str]]] = defaultdict(list)
    for p_idx, (sp_i, pmz, prec, pol, ad_s) in enumerate(peak_info["meta"]):
        by_spec[sp_i].append((p_idx, pmz, prec, pol, ad_s))
    use_atoms = min(n_atoms, max_atoms)
    for sp_i, lst in by_spec.items():
        mzs = np.array([t[1] for t in lst], dtype=np.float64)
        _, prec, pol, ad_s = lst[0][1], lst[0][2], lst[0][3], lst[0][4]
        pf, pp = build_peak_atom_cleavage_features(mzs, prec, pol, ad_s, frag_info, n_atoms)
        for j, (p_idx, _, _, _, _) in enumerate(lst):
            pair_out[p_idx, :use_atoms] = pf[j, :use_atoms]
            phys_out[p_idx] = pp[j]
    return pair_out, phys_out


class CrossPhysV2Dataset(IterableDataset):
    def __init__(self, pack_dir: Path, mol_indices: np.ndarray, *, max_peaks: int = 48, max_atoms: int = 96, k_hard: int = 12, seed: int = 42):
        super().__init__()
        self.pack_dir = Path(pack_dir)
        self.mol_indices = np.asarray(mol_indices, dtype=np.int64)
        self.max_peaks = max_peaks
        self.max_atoms = max_atoms
        self.k_hard = k_hard
        self.seed = seed

        mol_fb = np.load(self.pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
        mol_fp = np.load(self.pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
        mol_np = np.load(self.pack_dir / "mol_np_flag.npy", mmap_mode="r")
        mol_sind = np.load(self.pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
        s_env = np.load(self.pack_dir / "spec_is_enveda.npy", mmap_mode="r")

        tmp_fm: dict[str, list[int]] = defaultdict(list)
        eligible = []
        weights = []
        for mi in self.mol_indices.tolist():
            fm = read_varlen_str(mol_fb, mol_fp, mi)
            if fm:
                tmp_fm[fm].append(mi)
        self.by_fm = {fm: np.asarray(lst, dtype=np.int64) for fm, lst in tmp_fm.items() if len(lst) >= 4}
        for mi in self.mol_indices.tolist():
            fm = read_varlen_str(mol_fb, mol_fp, mi)
            if fm not in self.by_fm:
                continue
            s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
            is_env = bool(np.any(s_env[s0:s1] > 0))
            is_np = int(mol_np[mi]) > 0
            eligible.append(mi)
            weights.append(1.8 if (not is_env and is_np) else (1.0 if is_env else 0.7))
        self.elig_mols = np.asarray(eligible, dtype=np.int64)
        w = np.asarray(weights, dtype=np.float64)
        self.probs = w / max(float(w.sum()), 1e-12)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (wi.id * 9973 if wi else 0))
        mol_sb = np.load(self.pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
        mol_sp = np.load(self.pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
        mol_fb = np.load(self.pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
        mol_fp = np.load(self.pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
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
        f_cache: dict[int, dict | None] = {}
        while True:
            mi = int(rng.choice(self.elig_mols, p=self.probs))
            s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
            specs = []
            for sid in range(s0, s1):
                p0, p1 = int(s_pind[sid]), int(s_pind[sid + 1])
                if p1 <= p0:
                    continue
                aid = int(s_ad[sid])
                specs.append({
                    "mz": p_mz[p0:p1].astype(np.float64) * 1e-4, "it": p_it[p0:p1].astype(np.float64),
                    "prec_mz": float(s_prec[sid]), "adduct_id": aid,
                    "adduct_str": ADDUCT_SPEC[aid][0] if 0 <= aid < len(ADDUCT_SPEC) else "[M+H]+",
                    "mode": int(s_md[sid]), "ce_ev": float(s_ce[sid]), "is_ramp": bool(s_rmp[sid] > 0),
                })
            pinfo = build_pooled_peaks_for_crossphys(specs, max_peaks=self.max_peaks, rng=rng, augment=True)
            if pinfo is None:
                continue
            fm = read_varlen_str(mol_fb, mol_fp, mi)
            pool = self.by_fm[fm]
            negs = pool[pool != mi]
            if len(negs) >= self.k_hard - 1:
                negs = rng.choice(negs, size=self.k_hard - 1, replace=False)
            else:
                negs = rng.choice(negs, size=self.k_hard - 1, replace=True)
            c_idx = [mi] + negs.tolist()

            graphs, pair_l, phys_l = [], [], []
            ok = True
            for ci in c_idx:
                if ci not in g_cache:
                    if len(g_cache) > 40000:
                        g_cache.clear()
                        f_cache.clear()
                    smi = read_varlen_str(mol_sb, mol_sp, ci)
                    g = smiles_to_graph(smi)
                    if g is None or len(g[0]) > self.max_atoms:
                        g_cache[ci] = None
                        f_cache[ci] = None
                    else:
                        g_cache[ci] = g
                        try:
                            f_cache[ci] = enumerate_cleavage_v2(smi, return_masks=True)
                        except Exception:
                            f_cache[ci] = None
                if g_cache[ci] is None:
                    ok = False
                    break
                graphs.append(g_cache[ci])
                n_a = int(g_cache[ci][0].shape[0])
                pf, pp = compute_cand_physics_tensors(pinfo, f_cache[ci], n_a, self.max_peaks, self.max_atoms)
                pair_l.append(pf)
                phys_l.append(pp)
            if not ok:
                continue

            yield {
                "peak_x": pinfo["peak_x"],
                "peak_ad": pinfo["peak_ad"],
                "peak_mask": pinfo["peak_mask"],
                "graphs": graphs,
                "pairs": np.stack(pair_l, axis=0),   # [K, P, N_max, 6] -> trim in collate
                "phys": np.stack(phys_l, axis=0),    # [K, P, 4]
            }


def collate_crossphys_batch(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    B = len(items)
    K = len(items[0]["graphs"])
    all_graphs = []
    max_na = 1
    for it in items:
        for g in it["graphs"]:
            all_graphs.append(g)
            if g[0].shape[0] > max_na:
                max_na = int(g[0].shape[0])
    g_d = collate_graphs(all_graphs)
    px = np.repeat(np.stack([it["peak_x"] for it in items], axis=0)[:, None, :, :], K, axis=1).reshape(B * K, -1, PEAK_IN_DIM)
    pad = np.repeat(np.stack([it["peak_ad"] for it in items], axis=0)[:, None, :], K, axis=1).reshape(B * K, -1)
    pmk = np.repeat(np.stack([it["peak_mask"] for it in items], axis=0)[:, None, :], K, axis=1).reshape(B * K, -1)
    pairs = np.concatenate([it["pairs"][:, :, :max_na, :] for it in items], axis=0)
    phys = np.concatenate([it["phys"] for it in items], axis=0)
    return {
        "gx": g_d["x"], "gei": g_d["edge_index"], "gea": g_d["edge_attr"], "gbatch": g_d["batch"], "max_na": max_na,
        "peak_x": torch.from_numpy(px), "peak_ad": torch.from_numpy(pad), "peak_mask": torch.from_numpy(pmk),
        "pairs": torch.from_numpy(pairs), "phys": torch.from_numpy(phys),
        "B": B, "K": K,
    }


@torch.no_grad()
def score_crossphys_v2_candidates(
    models: Sequence[CrossPhysV2Net],
    query_spectra: Sequence[Mapping[str, Any]],
    cand_smiles: Sequence[str],
    device: torch.device,
    cleav_cache: dict[str, dict | None] | None = None,
) -> np.ndarray:
    if not models or not cand_smiles:
        return np.zeros(len(cand_smiles), dtype=np.float64)
    cfg = models[0].cfg
    pinfo = build_pooled_peaks_for_crossphys(query_spectra, max_peaks=cfg.max_peaks, augment=False)
    if pinfo is None:
        return np.zeros(len(cand_smiles), dtype=np.float64)
    cache = cleav_cache if cleav_cache is not None else {}

    graphs, valid_idx, pairs_l, phys_l = [], [], [], []
    max_na = 1
    for i, smi in enumerate(cand_smiles):
        g = smiles_to_graph(smi)
        if g is None or len(g[0]) > cfg.max_atoms:
            continue
        if smi not in cache:
            try:
                cache[smi] = enumerate_cleavage_v2(smi, return_masks=True)
            except Exception:
                cache[smi] = None
        n_a = int(g[0].shape[0])
        if n_a > max_na:
            max_na = n_a
        pf, pp = compute_cand_physics_tensors(pinfo, cache[smi], n_a, cfg.max_peaks, cfg.max_atoms)
        graphs.append(g)
        valid_idx.append(i)
        pairs_l.append(pf)
        phys_l.append(pp)
    if not graphs:
        return np.zeros(len(cand_smiles), dtype=np.float64)

    M = len(graphs)
    g_d = collate_graphs(graphs)
    gx, gei, gea, gbatch = g_d["x"].to(device), g_d["edge_index"].to(device), g_d["edge_attr"].to(device), g_d["batch"].to(device)
    px = torch.from_numpy(np.repeat(pinfo["peak_x"][None], M, axis=0)).to(device)
    pad = torch.from_numpy(np.repeat(pinfo["peak_ad"][None], M, axis=0)).to(device)
    pmk = torch.from_numpy(np.repeat(pinfo["peak_mask"][None], M, axis=0)).to(device)
    pairs_t = torch.from_numpy(np.stack([p[:, :max_na, :] for p in pairs_l], axis=0)).to(device)
    phys_t = torch.from_numpy(np.stack(phys_l, axis=0)).to(device)

    out = np.full(len(cand_smiles), -1e9, dtype=np.float64)
    acc = np.zeros(M, dtype=np.float64)
    for m in models:
        ah, am = m.encode_graphs_padded(gx, gei, gea, gbatch, M, max_na)
        sc = m.score_pairs(px, phys_t, pad, pmk, pairs_t, ah, am).detach().cpu().numpy().astype(np.float64)
        acc += sc / float(len(models))
    for j, orig_i in enumerate(valid_idx):
        out[orig_i] = acc[j]
    return out


def save_crossphys_fp16(model: CrossPhysV2Net, ema_sd: dict[str, torch.Tensor] | None, path: Path, meta: dict[str, Any]) -> None:
    src = ema_sd if ema_sd is not None else model.state_dict()
    sd = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in src.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "CrossPhysV2Net", "cfg": asdict(model.cfg), "state_dict": sd, "meta": meta}, path)


@torch.no_grad()
def eval_crossphys_val_fold(model: CrossPhysV2Net, pack_dir: Path, mol_folds: np.ndarray, val_fold: int, device: torch.device, n_queries: int = 160) -> dict[str, Any]:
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
    ccache: dict[str, dict | None] = {}
    mrr_all, mrr_np, neg_only = [], [], []
    for mi in q_list:
        fm = read_varlen_str(mol_fb, mol_fp, mi)
        s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
        specs = []
        for sid in range(s0, s1):
            p0, p1 = int(s_pind[sid]), int(s_pind[sid + 1])
            if p1 <= p0:
                continue
            aid = int(s_ad[sid])
            specs.append({
                "mz": p_mz[p0:p1].astype(np.float64) * 1e-4, "it": p_it[p0:p1].astype(np.float64),
                "prec_mz": float(s_prec[sid]), "adduct_id": aid,
                "adduct_str": ADDUCT_SPEC[aid][0] if 0 <= aid < len(ADDUCT_SPEC) else "[M+H]+",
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
        sc = score_crossphys_v2_candidates([model], specs, smis, device, cleav_cache=ccache)
        rk = 1 + int(np.sum(sc[1:] >= sc[0]))
        rr = 1.0 / rk if rk <= 25 else 0.0
        mrr_all.append(rr)
        is_env = bool(np.any(s_env[s0:s1] > 0))
        if (not is_env) and int(mol_np[mi]) > 0:
            mrr_np.append(rr)
        if {s["mode"] for s in specs} == {MODE_NEG}:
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Train CrossPhys-v2 (Clean-Room Paradigm E)")
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./runs/crossphys_v2"))
    ap.add_argument("--exclude-csvs", nargs="*", default=[])
    ap.add_argument("--folds", type=str, default="0")
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--warmup-steps", type=int, default=700)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--k-hard", type=int, default=12)
    ap.add_argument("--rank-temp", type=float, default=0.08)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-queries", type=int, default=160)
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
        cfg = CrossPhysV2Config(d_model=60, n_heads=4, gnn_layers=2, spec_layers=1, cross_layers=1, max_peaks=24, max_atoms=48)
        steps, bs, ga, k_h, n_w = 4, 2, 1, 4, 0
    else:
        cfg = CrossPhysV2Config()
        steps, bs, ga, k_h, n_w = args.steps, args.batch_size, args.grad_accum, args.k_hard, args.workers

    train_mols = np.flatnonzero((folds >= 0) & (folds != fold_id))
    ds = CrossPhysV2Dataset(args.pack_dir, train_mols, max_peaks=cfg.max_peaks, max_atoms=cfg.max_atoms, k_hard=k_h, seed=args.seed)
    dl = DataLoader(ds, batch_size=bs, num_workers=n_w, collate_fn=collate_crossphys_batch, pin_memory=(dev.type == "cuda"))

    model = CrossPhysV2Net(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    it = iter(dl)
    t0 = time.perf_counter()
    best_sc, best_meta = -1.0, {}
    for step in range(1, steps + 1):
        lr_mult = (step / max(1, args.warmup_steps)) if step <= args.warmup_steps else (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (step - args.warmup_steps) / max(1, steps - args.warmup_steps))))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for _ in range(ga):
            b = next(it)
            B, K = b["B"], b["K"]
            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                ah, am = model.encode_graphs_padded(b["gx"].to(dev), b["gei"].to(dev), b["gea"].to(dev), b["gbatch"].to(dev), B * K, b["max_na"])
                sc = model.score_pairs(
                    b["peak_x"].to(dev), b["phys"].to(dev), b["peak_ad"].to(dev),
                    b["peak_mask"].to(dev), b["pairs"].to(dev), ah, am,
                ).reshape(B, K)
                loss = F.cross_entropy(sc / float(args.rank_temp), torch.zeros(B, dtype=torch.long, device=dev)) / float(ga)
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
            print(f"  [CrossPhys-v2 f={fold_id} step={step:5d}/{steps}] loss={tot_loss:.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

        hit_wall = (args.max_wall_min > 0) and ((time.perf_counter() - t0) >= float(args.max_wall_min) * 60.0)
        if (not args.smoke_test) and (step % args.eval_every == 0 or step == steps or hit_wall):
            ema_m = CrossPhysV2Net(cfg).to(dev)
            ema_m.load_state_dict({k: v.to(dev) for k, v in ema_sd.items()})
            ev = eval_crossphys_val_fold(ema_m, args.pack_dir, folds, fold_id, dev, n_queries=args.eval_queries)
            sc = 0.60 * ev["val_sf_mrr_np"] + 0.40 * ev["val_sf_mrr_all"]
            print(f"  [EVAL CrossPhys-v2 f={fold_id} step={step}] {json.dumps(ev)}", flush=True)
            meta = {"fold": fold_id, "step": step, "score": sc, "eval": ev, "wall_sec": round(time.perf_counter() - t0, 1), "audit": audit}
            if sc >= best_sc:
                best_sc = sc
                best_meta = meta
                save_crossphys_fp16(ema_m, None, args.out_dir / f"crossphys_v2_fold{fold_id}_best_fp16.pt", best_meta)
            save_crossphys_fp16(ema_m, None, args.out_dir / f"crossphys_v2_fold{fold_id}_last_fp16.pt", meta)
            del ema_m
            if hit_wall:
                print(f"  [WALL-CAP] Reached {args.max_wall_min}m cleanly at step={step}", flush=True)
                break

    if args.smoke_test:
        save_crossphys_fp16(model, ema_sd, args.out_dir / f"crossphys_v2_fold{fold_id}_best_fp16.pt", {"smoke": True})
        print("CROSSPHYS_V2_SMOKE_OK", flush=True)
    else:
        (args.out_dir / f"crossphys_v2_fold{fold_id}_metrics.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
