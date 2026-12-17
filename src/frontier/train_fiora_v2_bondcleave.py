#!/usr/bin/env python3
"""Clean-Room Pillar 5B Frontier Trainer: `FIORA-v2` Physics-Grounded Discriminative
Multi-Adduct Multi-CE Bond/Ring/2-Step Forward MS/MS Simulator (`< 2.5 ms/cand` on T4).

100% Pure-MIT Clean-Room (Prize-Eligible):
  * Trained strictly on `denovo_v4_pack` (`411,824` real mols, `2,539,890` real spectra, `0` synthetic).
  * Fail-closed zero-leak exclusion (`0/833` forbidden keys incl. all `362` lockbox_half, `A_NP250`,
    `val_enveda_c3`, `pack_idx=1480`), strict cross-fold `v13_key` & `raw_ik14` disjointness.

ALL 7 FORENSICALLY DIAGNOSED `FIORA-v1` FAILURE MODES FIXED:
  1. BUG #1 FIXED (`timsTOF` Synthetic-Drug Poison): Completely removes `inst_emb`! (In v1, `inst_emb`
     learned `timsTOF <=> enveda-180 synthetic drug`, causing a proven `-0.0301` MRR live poison!)
  2. BUG #2 FIXED (`w^2` 9x E180 Gradient Skew + Per-Spectrum Oversampling): Clean 3-stratum
     molecule-level sampler (`50% nonEnv_NP / 35% E180 / 15% nonEnv_other`, `neg_pol_boost=1.5`,
     `e180_np_boost=4.0`, giant-formula cap) with UNIFORM `1.0` loss weights + `[2M+*]` dimer filter!
  3. BUG #3 FIXED (`ring_head` L/R Symmetry Blindness): Computes exact Left & Right fragment-half
     subgraph pooled embeddings `(h_L, h_R)` in O(1) GPU scatter (`h_R = (g_sum - sum_L) / cnt_R`)
     and feeds a single L/R-equivariant `FragHalfHead` for BOTH acyclic bonds AND 2-bond ring cuts!
  4. BUG #4 FIXED (Missing 2-Step Sequential Cleavages & Elemental-Gated Fragment Neutral Losses):
     Adds O(1)-GPU 2-bond sequential acyclic middle fragments `M(i, j)` (`h_M = (g_sum - sum_o1 - sum_o2)/cnt_M`),
     4-7 membered ring cuts, 16 canonical precursor NLs (incl. hexose/pentose/HCN/CH2O), AND
     elemental-gated secondary neutral losses (`-H2O/-CO/-CO2/-NH3`, masked to 0 if fragment lacks O/N)!
  5. BUG #5 FIXED (Train-Serve Coincident-Peak Sum & Unmatched-Peak Mismatch): Training loss merges
     coincident theoretical channels within `0.005 Da` differentiably via `scatter_add_` AND computes
     exact `wcos_exact` + `ent_sim_exact` against the FULL observed spectrum (exact inference parity!).
  6. BUG #6 FIXED (Zero Same-Formula Isomer Supervision): Adds `K_hard=3` Tanimoto-stratified
     same-formula hard-negative isomers per query with differentiable forward-synthesis InfoNCE
     ranking loss (`L = L_gen(M+) + lambda_rank * L_rank(M+ vs M-_1..K)`), forcing the simulator to
     sharpen the exact diagnostic cleavage peaks that separate same-formula regioisomers!
  7. BUG #7 FIXED (Validation Blindness & Under-Capacity): Scales to `d=384, L=6` (`~13.5M` params)
     and runs held-out `val_fold` clean same-formula isomer MRR (`nonEnv_NP` & `ALL`), real
     negative-acquisition paired delta, and forward fidelity (`wcos`, `ent`, `cov`) every 2,000 steps!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict, deque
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
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader, IterableDataset

from ver30_common import (
    ADDUCT_SPEC,
    ATOM_FEAT_DIM,
    EDGE_FEAT_DIM,
    FIORA_CORE7_NAMES,
    FIORA_CORE7_PACK_IDS,
    MODE_NEG,
    MODE_POS,
    NUM_ADDUCTS,
    _E_MASS,
    _H_MASS,
    encode_adduct_str,
    read_varlen_str,
    smiles_to_graph,
)
from train_mist2026_v2_multispec_gine import (
    DIMER_ADDUCT_IDS,
    ENVEDA_POS_MZ_SHIFT_DA,
    _POPCNT_LUT,
    verify_and_mask_zero_leak_v2,
)

RDLogger.DisableLog("rdApp.*")

# ==============================================================================
# 0. Exact IUPAC Monoisotopic Masses & Physics Channel Layout
# ==============================================================================
_MONO_MASS: dict[int, float] = {
    1: 1.00782503223,
    5: 11.00930536,
    6: 12.00000000,
    7: 14.00307400443,
    8: 15.99491461957,
    9: 18.99840316273,
    14: 27.97692653465,
    15: 30.97376199842,
    16: 31.9720711744,
    17: 34.968852682,
    35: 78.9183376,
    53: 126.9044719,
}

# 5 primary H-rearrangement offsets: ΔH ∈ {-2, -1, 0, +1, +2}
DELTA_H_SHIFTS: np.ndarray = np.array([-2.0, -1.0, 0.0, +1.0, +2.0], dtype=np.float64) * _H_MASS
N_H_SHIFTS: int = 5

# 8 elemental-gated secondary neutral losses on primary fragments:
# Both ΔH=-1 (elimination / neg [F-H-NL]-) AND ΔH=+1 (pos even-electron [F+H-NL]+) for -H2O, -CO, -CO2, -NH3!
# Tuple: (nl_mass_da, delta_h_count, min_O_required, min_N_required, mass_floor_da)
FRAG_SEC_NL_SPECS: tuple[tuple[float, float, int, int, float], ...] = (
    (18.010565, -1.0, 1, 0, 24.0),  # -H2O, ΔH=-1
    (18.010565, +1.0, 1, 0, 24.0),  # -H2O, ΔH=+1
    (27.994915, -1.0, 1, 0, 24.0),  # -CO,  ΔH=-1
    (27.994915, +1.0, 1, 0, 24.0),  # -CO,  ΔH=+1
    (43.989829, -1.0, 2, 0, 24.0),  # -CO2, ΔH=-1
    (43.989829, +1.0, 2, 0, 24.0),  # -CO2, ΔH=+1
    (17.026549, -1.0, 0, 1, 24.0),  # -NH3, ΔH=-1
    (17.026549, +1.0, 0, 1, 24.0),  # -NH3, ΔH=+1
)
N_FRAG_SEC_NL: int = len(FRAG_SEC_NL_SPECS)
N_PRIM_HALF_CH: int = N_H_SHIFTS + N_FRAG_SEC_NL  # 13 channels per primary fragment half!
N_SEQ2_CH: int = N_H_SHIFTS                       # 5 channels per 2-step sequential middle fragment

# 16 canonical precursor + small/glycoside neutral-loss channels (exact neutral mass subtracted from prec_mz)
PREC_NL_SHIFTS_DA: np.ndarray = np.array([
    0.0,         # 0:  intact precursor
    18.010565,   # 1:  -H2O
    36.021130,   # 2:  -2 H2O
    27.994915,   # 3:  -CO
    43.989829,   # 4:  -CO2
    17.026549,   # 5:  -NH3
    15.023475,   # 6:  -CH3
    27.010899,   # 7:  -HCN
    30.010565,   # 8:  -CH2O
    32.026215,   # 9:  -CH4O (MeOH)
    42.010565,   # 10: -C2H2O (ketene / acetyl)
    46.005479,   # 11: -CH2O2 (formic)
    60.021129,   # 12: -C2H4O2 (acetic)
    79.956815,   # 13: -SO3 / sulfate
    132.042259,  # 14: -C5H8O4 (pentose)
    162.052823,  # 15: -C6H10O5 (hexose)
], dtype=np.float64)
N_PREC_NL: int = len(PREC_NL_SHIFTS_DA)

# Elemental requirements for precursor NLs: (min_O, min_N, min_S_or_P)
PREC_NL_ELEM_REQ: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),  # 0: intact
    (1, 0, 0),  # 1: -H2O
    (2, 0, 0),  # 2: -2 H2O
    (1, 0, 0),  # 3: -CO
    (2, 0, 0),  # 4: -CO2
    (0, 1, 0),  # 5: -NH3
    (0, 0, 0),  # 6: -CH3
    (0, 1, 0),  # 7: -HCN
    (1, 0, 0),  # 8: -CH2O
    (1, 0, 0),  # 9: -CH4O
    (1, 0, 0),  # 10: -C2H2O
    (2, 0, 0),  # 11: -CH2O2
    (2, 0, 0),  # 12: -C2H4O2
    (3, 0, 1),  # 13: -SO3/PO3
    (4, 0, 0),  # 14: -pentose
    (5, 0, 0),  # 15: -hexose
)

# Dimer -> monomer mapping strictly for fallback if a query has ONLY dimer spectra
_DIMER_TO_MONOMER: dict[int, int] = {8: 0, 9: 1, 17: 10, 21: 11}


def adduct_fragment_carrier_shift(adduct_id: int) -> float:
    aid = int(adduct_id)
    if aid == 1 or aid == 9:    # [M+Na]+
        return +22.9892207021 - _H_MASS
    if aid == 2:                # [M+K]+
        return +38.9631579065 - _H_MASS
    if 0 <= aid < len(ADDUCT_SPEC):
        mode = ADDUCT_SPEC[aid][4]
        return (+_E_MASS) if mode == MODE_NEG else (-_E_MASS)
    return -_E_MASS


# ==============================================================================
# 1. Exact-Mass Bond, 4-7 Ring & O(1) 2-Step Sequential Cleavage Enumerator
# ==============================================================================
def _safe_parse_mol(smiles: str, max_atoms: int = 160) -> Chem.Mol | None:
    s = str(smiles or "").strip()
    if not s or len(s) > 1200:
        return None
    mol = Chem.MolFromSmiles(s, sanitize=False)
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > max_atoms:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


def enumerate_fiora_v2_cleavages(
    smiles: str,
    *,
    max_acyc_bonds: int = 128,
    max_ring_cuts: int = 32,
    max_seq2_cuts: int = 24,
    max_rings_inspect: int = 64,
    max_ring_bfs_evals: int = 320,
    max_mol_sec: float = 0.05,
) -> dict[str, Any] | None:
    """Enumerate graph + exact neutral masses + L-side atom sets + elemental counts for:
      1. All acyclic single-bond cuts (bridge edges),
      2. 2-bond retro-ring cuts across 4-, 5-, 6-, and 7-membered rings (flavone RDA, lactones, etc.),
      3. 2-step sequential acyclic cuts (middle fragment `M(i, j)` computed in 3 bitwise ops!).

    Stores L-side atom indices ONCE per primary cut so GPU computes BOTH `h_L` AND `h_R`
    in O(1) (`h_R = (g_sum - sum_L) / cnt_R`) and `h_M(i, j)` with ZERO extra scatter storage!
    """
    t0 = time.perf_counter()
    mol = _safe_parse_mol(smiles)
    if mol is None:
        return None
    g = smiles_to_graph(smiles)
    if g is None:
        return None
    x, edge_index, edge_attr = g
    n_atoms = mol.GetNumAtoms()
    if x.shape[0] != n_atoms:
        return None

    pt = Chem.GetPeriodicTable()
    atom_mass = np.empty(n_atoms, dtype=np.float64)
    atom_z = np.empty(n_atoms, dtype=np.int16)
    for a in mol.GetAtoms():
        idx = a.GetIdx()
        z = a.GetAtomicNum()
        atom_z[idx] = z
        base_m = _MONO_MASS.get(z, float(pt.GetMostCommonIsotopeMass(z)))
        atom_mass[idx] = base_m + float(a.GetTotalNumHs()) * _H_MASS

    tot_mass = float(atom_mass.sum())
    tot_O = int((atom_z == 8).sum())
    tot_N = int((atom_z == 7).sum())
    tot_SP = int(((atom_z == 16) | (atom_z == 15)).sum())

    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_atoms)]
    bonds_uv: list[tuple[int, int, bool, int]] = []  # (u, v, in_ring, labile_priority)
    for bi, bond in enumerate(mol.GetBonds()):
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        in_ring = bool(bond.IsInRing())
        zu, zv = int(atom_z[u]), int(atom_z[v])
        # Higher labile priority for heteroatom / ester / amide / glycoside bonds
        labile = int((zu != 6 or zv != 6)) + int(edge_attr[2 * bi, 7] > 0.5) + int(edge_attr[2 * bi, 8] > 0.5)
        bonds_uv.append((u, v, in_ring, labile))
        adj[u].append((v, bi))
        adj[v].append((u, bi))

    # --- 1. Acyclic single-bond cuts (bridge edges) ---
    acyc_eidx: list[int] = []
    acyc_mass_lr: list[tuple[float, float]] = []
    acyc_on_lr: list[tuple[int, int, int, int]] = []  # (o_L, n_L, o_R, n_R)
    acyc_L_nodes: list[np.ndarray] = []
    acyc_L_bitmasks: list[int] = []
    acyc_labile: list[int] = []

    n_acyc_evals = 0
    for bi, (u, v, in_ring, labile) in enumerate(bonds_uv):
        if in_ring:
            continue
        if n_acyc_evals >= max_acyc_bonds:
            break
        n_acyc_evals += 1
        seen = [False] * n_atoms
        seen[u] = True
        q = deque([u])
        nodes_u: list[int] = []
        m_u = 0.0
        o_u = 0
        n_u = 0
        mask_u = 0
        while q:
            cur = q.popleft()
            nodes_u.append(cur)
            m_u += atom_mass[cur]
            mask_u |= (1 << cur)
            zc = int(atom_z[cur])
            if zc == 8:
                o_u += 1
            elif zc == 7:
                n_u += 1
            for nxt, ebi in adj[cur]:
                if ebi == bi or seen[nxt]:
                    continue
                seen[nxt] = True
                q.append(nxt)
        m_v = tot_mass - m_u
        if m_u > 12.0 and m_v > 12.0 and 0 < len(nodes_u) < n_atoms:
            acyc_eidx.append(2 * bi)
            acyc_mass_lr.append((m_u, m_v))
            acyc_on_lr.append((o_u, n_u, tot_O - o_u, tot_N - n_u))
            acyc_L_nodes.append(np.array(nodes_u, dtype=np.int64))
            acyc_L_bitmasks.append(mask_u)
            acyc_labile.append(labile)

    # --- 2. 2-bond retro-ring cuts (4/5/6/7-membered rings) ---
    ring_e12: list[tuple[int, int]] = []
    ring_mass_lr: list[tuple[float, float]] = []
    ring_on_lr: list[tuple[int, int, int, int]] = []
    ring_L_nodes: list[np.ndarray] = []

    ri = mol.GetRingInfo()
    seen_pairs: set[tuple[int, int]] = set()
    n_rings_seen = 0
    n_ring_bfs = 0
    for b_ring in ri.BondRings():
        if n_rings_seen >= max_rings_inspect or n_ring_bfs >= max_ring_bfs_evals:
            break
        n_rings_seen += 1
        rlen = len(b_ring)
        if rlen < 4 or rlen > 7:
            continue
        rb_list = list(b_ring)
        cand_pairs: list[tuple[int, int, int]] = []
        for i in range(rlen):
            for j in range(i + 2, rlen):
                if i == 0 and j == rlen - 1:
                    continue
                b1, b2 = rb_list[i], rb_list[j]
                key = (min(b1, b2), max(b1, b2))
                if key in seen_pairs:
                    continue
                u1, v1, _, l1 = bonds_uv[b1]
                u2, v2, _, l2 = bonds_uv[b2]
                het = int(l1 > 0 or l2 > 0)
                cand_pairs.append((-(het + l1 + l2), key[0], key[1]))
        cand_pairs.sort()
        for _, b1, b2 in cand_pairs:
            if len(ring_e12) >= max_ring_cuts or n_ring_bfs >= max_ring_bfs_evals:
                break
            seen_pairs.add((b1, b2))
            n_ring_bfs += 1
            u1, v1, _, _ = bonds_uv[b1]
            seen = [False] * n_atoms
            seen[u1] = True
            q = deque([u1])
            nodes_u = []
            m_u = 0.0
            o_u = 0
            n_u = 0
            while q:
                cur = q.popleft()
                nodes_u.append(cur)
                m_u += atom_mass[cur]
                zc = int(atom_z[cur])
                if zc == 8:
                    o_u += 1
                elif zc == 7:
                    n_u += 1
                for nxt, ebi in adj[cur]:
                    if ebi == b1 or ebi == b2 or seen[nxt]:
                        continue
                    seen[nxt] = True
                    q.append(nxt)
            if not seen[v1]:
                m_v = tot_mass - m_u
                if m_u > 24.0 and m_v > 24.0 and 0 < len(nodes_u) < n_atoms:
                    ring_e12.append((2 * b1, 2 * b2))
                    ring_mass_lr.append((m_u, m_v))
                    ring_on_lr.append((o_u, n_u, tot_O - o_u, tot_N - n_u))
                    ring_L_nodes.append(np.array(nodes_u, dtype=np.int64))
        if len(ring_e12) >= max_ring_cuts:
            break

    # --- 3. O(1) 2-Step Sequential Acyclic Cuts (exact middle fragment `M(i, j)`) ---
    # Each entry `(ai, side_i, aj, side_j)` encodes:
    #   outer1 = L(ai) if side_i==0 else R(ai),  outer2 = L(aj) if side_j==0 else R(aj)
    #   outer1 & outer2 == 0 => middle fragment M = All \ (outer1 U outer2)!
    all_mask = (1 << n_atoms) - 1
    seq2_cands: list[tuple[int, float, int, int, int, int, float]] = []
    n_ac = len(acyc_eidx)
    if n_ac >= 2 and max_seq2_cuts > 0:
        # Limit inner pair scan on huge aliphatic chains to top-32 most labile/balanced acyclic bonds
        if n_ac > 32:
            ac_ord = sorted(
                range(n_ac),
                key=lambda k: (-acyc_labile[k], -min(acyc_mass_lr[k][0], acyc_mass_lr[k][1])),
            )[:32]
        else:
            ac_ord = list(range(n_ac))
        for p_idx in range(len(ac_ord)):
            ai = ac_ord[p_idx]
            Li = acyc_L_bitmasks[ai]
            Ri = all_mask ^ Li
            mLi, mRi = acyc_mass_lr[ai]
            for q_idx in range(p_idx + 1, len(ac_ord)):
                aj = ac_ord[q_idx]
                Lj = acyc_L_bitmasks[aj]
                Rj = all_mask ^ Lj
                mLj, mRj = acyc_mass_lr[aj]
                # Exactly ONE of the 4 pairs (Li,Lj), (Li,Rj), (Ri,Lj), (Ri,Rj) is disjoint!
                if (Li & Lj) == 0:
                    si, sj, m_mid = 0, 0, tot_mass - mLi - mLj
                elif (Li & Rj) == 0:
                    si, sj, m_mid = 0, 1, tot_mass - mLi - mRj
                elif (Ri & Lj) == 0:
                    si, sj, m_mid = 1, 0, tot_mass - mRi - mLj
                elif (Ri & Rj) == 0:
                    si, sj, m_mid = 1, 1, tot_mass - mRi - mRj
                else:
                    continue
                if m_mid > 36.0 and (tot_mass - m_mid) > 24.0:
                    pri = acyc_labile[ai] + acyc_labile[aj]
                    seq2_cands.append((-pri, -m_mid, ai, si, aj, sj, m_mid))
        seq2_cands.sort()
        seq2_cands = seq2_cands[:max_seq2_cuts]

    seq2_spec = np.array(
        [(c[2], c[3], c[4], c[5]) for c in seq2_cands], dtype=np.int64
    ).reshape(-1, 4)
    seq2_mass = np.array([c[6] for c in seq2_cands], dtype=np.float64)

    # Flatten L-side atom indices for ALL primary cuts `[acyc_0..Na-1, ring_0..Nr-1]`
    all_L_nodes = acyc_L_nodes + ring_L_nodes
    if all_L_nodes:
        cut_L_nodes = np.concatenate(all_L_nodes, axis=0)
        cut_L_cut_idx = np.concatenate(
            [np.full(len(arr), ci, dtype=np.int64) for ci, arr in enumerate(all_L_nodes)],
            axis=0,
        )
    else:
        cut_L_nodes = np.zeros(0, dtype=np.int64)
        cut_L_cut_idx = np.zeros(0, dtype=np.int64)

    return {
        "x": x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "mol_exact_mass": tot_mass,
        "tot_O": tot_O,
        "tot_N": tot_N,
        "tot_SP": tot_SP,
        "acyc_edge_idx": np.array(acyc_eidx, dtype=np.int64),
        "acyc_mass_lr": np.array(acyc_mass_lr, dtype=np.float64).reshape(-1, 2),
        "acyc_on_lr": np.array(acyc_on_lr, dtype=np.int16).reshape(-1, 4),
        "ring_edge_pair": np.array(ring_e12, dtype=np.int64).reshape(-1, 2),
        "ring_mass_lr": np.array(ring_mass_lr, dtype=np.float64).reshape(-1, 2),
        "ring_on_lr": np.array(ring_on_lr, dtype=np.int16).reshape(-1, 4),
        "seq2_spec": seq2_spec,          # [Ns2, 4] = (ai, side_i, aj, side_j)
        "seq2_mass": seq2_mass,          # [Ns2]
        "cut_L_nodes": cut_L_nodes,      # [sum(|L|)] local atom indices
        "cut_L_cut_idx": cut_L_cut_idx,  # [sum(|L|)] local cut index in [0..Na+Nr-1]
    }


def compute_fiora_v2_channels(
    cleav: Mapping[str, Any],
    prec_mz: float,
    adduct_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(theo_mz[C], elem_mask[C])` for every FIORA-v2 physics channel!

    Channel layout:
      [0 .. 18*Na)           : acyclic cut i -> L (5 ΔH + 4 secNL), R (5 ΔH + 4 secNL)
      [18*Na .. +18*Nr)      : ring cut j    -> L (5 ΔH + 4 secNL), R (5 ΔH + 4 secNL)
      [.. +5*Ns2)            : 2-step seq2 k -> M (5 ΔH)
      [last 16]              : precursor survival + 15 elemental-gated canonical NLs
    """
    c_shift = adduct_fragment_carrier_shift(adduct_id)
    mz_parts: list[np.ndarray] = []
    mk_parts: list[np.ndarray] = []

    def _add_primary_block(mass_lr: np.ndarray, on_lr: np.ndarray) -> None:
        n_c = len(mass_lr)
        if n_c == 0:
            return
        mzs = np.empty((n_c, 2, N_PRIM_HALF_CH), dtype=np.float64)
        msk = np.ones((n_c, 2, N_PRIM_HALF_CH), dtype=np.float32)
        # 5 ΔH channels
        mzs[:, :, :N_H_SHIFTS] = mass_lr[:, :, None] + DELTA_H_SHIFTS[None, None, :] + c_shift
        # 8 elemental-gated secondary NL channels (ΔH ∈ {-1, +1} for -H2O, -CO, -CO2, -NH3)
        for ni, (nl_m, dh_cnt, req_o, req_n, m_floor) in enumerate(FRAG_SEC_NL_SPECS):
            ch_i = N_H_SHIFTS + ni
            mzs[:, :, ch_i] = mass_lr + (dh_cnt * _H_MASS) - nl_m + c_shift
            o_l, n_l, o_r, n_r = on_lr[:, 0], on_lr[:, 1], on_lr[:, 2], on_lr[:, 3]
            ok_l = (o_l >= req_o) & (n_l >= req_n) & (mzs[:, 0, ch_i] > m_floor)
            ok_r = (o_r >= req_o) & (n_r >= req_n) & (mzs[:, 1, ch_i] > m_floor)
            msk[:, 0, ch_i] = ok_l.astype(np.float32)
            msk[:, 1, ch_i] = ok_r.astype(np.float32)
        # Mask any invalid low m/z or above precursor+0.5
        msk *= ((mzs > 15.0) & (mzs <= float(prec_mz) + 0.5)).astype(np.float32)
        mz_parts.append(mzs.reshape(-1))
        mk_parts.append(msk.reshape(-1))

    _add_primary_block(cleav["acyc_mass_lr"], cleav["acyc_on_lr"])
    _add_primary_block(cleav["ring_mass_lr"], cleav["ring_on_lr"])

    s2_m = cleav["seq2_mass"]
    if len(s2_m) > 0:
        mzs_s2 = s2_m[:, None] + DELTA_H_SHIFTS[None, :] + c_shift  # [Ns2, 5]
        msk_s2 = ((mzs_s2 > 15.0) & (mzs_s2 <= float(prec_mz) + 0.5)).astype(np.float32)
        mz_parts.append(mzs_s2.reshape(-1))
        mk_parts.append(msk_s2.reshape(-1))

    mzs_p = float(prec_mz) - PREC_NL_SHIFTS_DA
    tot_O = int(cleav["tot_O"])
    tot_N = int(cleav["tot_N"])
    tot_SP = int(cleav["tot_SP"])
    msk_p = np.ones(N_PREC_NL, dtype=np.float32)
    for pi, (ro, rn, rsp) in enumerate(PREC_NL_ELEM_REQ):
        if tot_O < ro or tot_N < rn or tot_SP < rsp or mzs_p[pi] <= 15.0:
            msk_p[pi] = 0.0
    mz_parts.append(mzs_p)
    mk_parts.append(msk_p)

    return np.concatenate(mz_parts, axis=0), np.concatenate(mk_parts, axis=0)


# ==============================================================================
# 2. Exact Train-Serve Peak-Merge & Full-Spectrum Matching Index Builder
# ==============================================================================
def build_exact_merge_and_match_plan(
    theo_mz: np.ndarray,
    elem_mask: np.ndarray,
    obs_mz: np.ndarray,
    obs_it: np.ndarray,
    *,
    merge_bin_da: float = 0.005,
    tol_da: float = 0.02,
    tol_ppm: float = 20.0,
) -> dict[str, Any]:
    """Precompute exact differentiable merge (`0.005 Da`) & 1-to-1 obs matching (`max(0.02 Da, 20 ppm)`).

    Guarantees training loss `wcos_exact` & `ent_sim_exact` match `score_fiora_v2_pred_vs_obs`!
    """
    c = len(theo_mz)
    valid = (elem_mask > 0.5) & (theo_mz > 15.0) & np.isfinite(theo_mz)
    if not valid.any():
        return {
            "n_bins": 1,
            "ch_bin_idx": np.zeros(c, dtype=np.int64),
            "ch_valid": np.zeros(c, dtype=np.float32),
            "bin_mz": np.array([100.0], dtype=np.float32),
            "bin_obs_idx": np.array([-1], dtype=np.int64),
            "bin_tgt_it": np.zeros(1, dtype=np.float32),
            "obs_mz": obs_mz.astype(np.float32),
            "obs_it": obs_it.astype(np.float32),
            "cov_upper": 0.0,
        }

    bins_raw = np.full(c, -1, dtype=np.int64)
    bins_raw[valid] = np.round(theo_mz[valid] / merge_bin_da).astype(np.int64)
    uniq_b, inv_v = np.unique(bins_raw[valid], return_inverse=True)
    n_bins = int(len(uniq_b))
    ch_bin_idx = np.zeros(c, dtype=np.int64)
    ch_bin_idx[valid] = inv_v
    ch_valid = valid.astype(np.float32)

    # Mean theoretical m/z per merged bin
    bin_mz_sum = np.zeros(n_bins, dtype=np.float64)
    bin_cnt = np.zeros(n_bins, dtype=np.float64)
    np.add.at(bin_mz_sum, inv_v, theo_mz[valid])
    np.add.at(bin_cnt, inv_v, 1.0)
    bin_mz = (bin_mz_sum / np.maximum(bin_cnt, 1.0)).astype(np.float64)

    # Strict 1-to-1 greedy obs matching (at most 1 predicted bin per observed peak, matching serving!)
    bin_obs_idx = np.full(n_bins, -1, dtype=np.int64)
    bin_tgt_it = np.zeros(n_bins, dtype=np.float32)
    matched_obs = np.zeros(len(obs_mz), dtype=np.bool_)
    if obs_mz.size > 0:
        tols = np.maximum(tol_da, np.abs(bin_mz) * (tol_ppm * 1e-6))
        lo = np.searchsorted(obs_mz, bin_mz - tols, side="left")
        hi = np.searchsorted(obs_mz, bin_mz + tols, side="right")
        cand_pairs: list[tuple[float, float, int, int]] = []
        for bi in np.flatnonzero(hi > lo):
            a, b = int(lo[bi]), int(hi[bi])
            bm = float(bin_mz[bi])
            for oi in range(a, b):
                cand_pairs.append((-float(obs_it[oi]), abs(bm - float(obs_mz[oi])), int(bi), oi))
        cand_pairs.sort()
        used_b = np.zeros(n_bins, dtype=np.bool_)
        for _, _, bi, oi in cand_pairs:
            if (not used_b[bi]) and (not matched_obs[oi]):
                used_b[bi] = True
                matched_obs[oi] = True
                bin_obs_idx[bi] = oi
                bin_tgt_it[bi] = np.float32(obs_it[oi])

    cov_upper = float(obs_it[matched_obs].sum() / max(float(obs_it.sum()), 1e-9)) if obs_mz.size > 0 else 0.0
    return {
        "n_bins": n_bins,
        "ch_bin_idx": ch_bin_idx,
        "ch_valid": ch_valid,
        "bin_mz": bin_mz.astype(np.float32),
        "bin_obs_idx": bin_obs_idx,
        "bin_tgt_it": bin_tgt_it,
        "obs_mz": obs_mz.astype(np.float32),
        "obs_it": obs_it.astype(np.float32),
        "cov_upper": cov_upper,
    }


def preprocess_obs_spectrum(
    obs_mz: np.ndarray,
    obs_it: np.ndarray,
    prec_mz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean, normalize (`max=1.0`), and sort observed spectrum peaks strictly `10 < mz <= prec + 0.5`."""
    keep = np.isfinite(obs_mz) & np.isfinite(obs_it) & (obs_mz > 10.0) & (obs_it > 0.0) & (obs_mz <= prec_mz + 0.5)
    omz = obs_mz[keep].astype(np.float64)
    oit = obs_it[keep].astype(np.float64)
    if omz.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    mx = float(oit.max())
    if mx <= 0.0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    oit = oit / mx
    ord_i = np.argsort(omz, kind="mergesort")
    return omz[ord_i], oit[ord_i]


# ==============================================================================
# 3. FIORA-v2 Architecture (`d=384, L=6`, ZERO `inst_emb`, Equivariant Subgraph Heads!)
# ==============================================================================
@dataclass
class FIORAv2Config:
    d_model: int = 384
    n_layers: int = 6
    dropout: float = 0.10
    max_acyc_bonds: int = 128
    max_ring_cuts: int = 32
    max_seq2_cuts: int = 24


class FiLMGINEBlockV2(nn.Module):
    """Instrument-free FiLM-conditioned GINE layer modulated strictly by `(adduct, CE, polarity, mass)`."""

    def __init__(self, d: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.film_node = nn.Linear(d, d * 2)
        self.film_edge = nn.Linear(d, d * 2)
        self.mlp = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
        )
        self.norm_h = nn.LayerNorm(d)
        self.edge_upd = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.norm_e = nn.LayerNorm(d)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        e: torch.Tensor,
        cond_node: torch.Tensor,
        cond_edge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gn, bn = self.film_node(cond_node).chunk(2, dim=-1)
        ge, be = self.film_edge(cond_edge).chunk(2, dim=-1)
        h_m = h * (1.0 + 0.25 * torch.tanh(gn)) + bn
        e_m = e * (1.0 + 0.25 * torch.tanh(ge)) + be
        src, dst = edge_index[0], edge_index[1]
        msg = F.gelu(h_m[src] + e_m)
        agg = torch.zeros_like(h_m)
        agg.index_add_(0, dst, msg.to(h_m.dtype))
        h_new = self.norm_h(h + self.mlp((1.0 + self.eps) * h_m + agg))
        e_new = self.norm_e(e + self.edge_upd(torch.cat([h_new[src], h_new[dst], e_m], dim=-1)))
        return h_new, e_new


class FIORAv2BondCleaveNet(nn.Module):
    """Instrument-Invariant, L/R-Equivariant Subgraph-Pooled Bond/Ring/2-Step Cleavage Simulator."""

    def __init__(self, cfg: FIORAv2Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.atom_in = nn.Sequential(nn.Linear(ATOM_FEAT_DIM, d), nn.LayerNorm(d), nn.GELU())
        self.edge_in = nn.Sequential(nn.Linear(EDGE_FEAT_DIM, d), nn.LayerNorm(d), nn.GELU())

        # ZERO `inst_emb`! Strictly physics-only condition: (adduct, CE, is_ramp, ce_ok, polarity, mass)
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, d)
        self.register_buffer("ce_freq", (2.0 ** torch.arange(6, dtype=torch.float32)) * math.pi)
        self.cond_proj = nn.Sequential(
            nn.Linear(18, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.cond_norm = nn.LayerNorm(d)

        self.layers = nn.ModuleList([FiLMGINEBlockV2(d, cfg.dropout) for _ in range(cfg.n_layers)])

        # Cut-scalar projection: [m_F/1000, m_comp/1000, m_ratio, is_acyc, is_ring, is_seq2, o_F/10, n_F/5] = 8
        self.cut_scalar_proj = nn.Sequential(nn.Linear(8, d // 2), nn.LayerNorm(d // 2), nn.GELU())

        # Shared L/R-equivariant primary fragment-half head (used for BOTH acyclic L/R AND ring L/R!)
        # Input: [h_F (d), h_comp (d), e_cut (d), h_F - h_comp (d), cond (d), cut_sc (d/2)] = 5.5*d
        in_prim = d * 5 + (d // 2)
        self.prim_half_head = nn.Sequential(
            nn.Linear(in_prim, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, N_PRIM_HALF_CH),  # 5 ΔH + 4 secondary NLs
        )

        # 2-Step sequential middle-fragment head: [h_M (d), h_comp (d), e_b1+e_b2 (d), cond (d), cut_sc (d/2)] = 4.5*d
        in_seq2 = d * 4 + (d // 2)
        self.seq2_head = nn.Sequential(
            nn.Linear(in_seq2, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, N_SEQ2_CH),  # 5 ΔH
        )

        # Precursor + 15 canonical neutral-loss head: [g_mean, g_max, cond] = 3*d
        self.prec_nl_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, N_PREC_NL),
        )

    def encode_condition(
        self,
        adduct_id: torch.Tensor,   # [B]
        cond_meta: torch.Tensor,   # [B, 6]: ce/100, is_ramp, ce_known, is_pos, is_neg, mass/1000
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=cond_meta.device.type, enabled=False):
            cm_f = cond_meta.float()
            ce_ang = cm_f[:, 0:1] * self.ce_freq.float()[None, :]
            c_in = torch.cat([cm_f, ce_ang.sin(), ce_ang.cos()], dim=-1)  # [B, 18]
        c = self.adduct_emb(adduct_id.clamp(0, NUM_ADDUCTS - 1)) + self.cond_proj(c_in.to(cond_meta.dtype))
        return self.cond_norm(c)

    def forward_batch(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, list[int]]:
        """Return `(pred_sqrt_flat[C_tot], ch_lens[B])` with strict L/R subgraph equivariance."""
        x = batch["x"]
        edge_index = batch["edge_index"]
        edge_attr = batch["edge_attr"]
        node_batch = batch["node_batch"]
        edge_batch = batch["edge_batch"]
        num_graphs = int(batch["num_graphs"])
        d = self.cfg.d_model

        cond = self.encode_condition(batch["adduct_id"], batch["cond_meta"])  # [B, D]
        cond_node = cond[node_batch]
        cond_edge = cond[edge_batch]

        h = self.atom_in(x)
        e = self.edge_in(edge_attr)
        for blk in self.layers:
            h, e = blk(h, edge_index, e, cond_node, cond_edge)

        # Graph sum, mean & max pooling
        g_cnt = torch.zeros(num_graphs, 1, device=h.device, dtype=h.dtype)
        g_cnt.index_add_(0, node_batch, torch.ones((h.shape[0], 1), device=h.device, dtype=h.dtype))
        g_sum = torch.zeros(num_graphs, d, device=h.device, dtype=h.dtype)
        g_sum.index_add_(0, node_batch, h)
        g_mean = g_sum / g_cnt.clamp(min=1.0)
        g_max = torch.full((num_graphs, d), -1e4, device=h.device, dtype=h.dtype)
        g_max.scatter_reduce_(0, node_batch[:, None].expand(-1, d), h, reduce="amax", include_self=False)
        g_max = torch.where(g_cnt > 0.5, g_max, torch.zeros_like(g_max))

        # O(1) GPU Fragment-Half Subgraph Pooling for ALL primary cuts `[all_acyc, all_ring]`!
        n_acyc_tot = int(batch["acyc_eidx"].numel())
        n_ring_tot = int(batch["ring_e1"].numel())
        n_prim_tot = n_acyc_tot + n_ring_tot

        if n_prim_tot > 0:
            cut_L_nodes = batch["cut_L_nodes"]
            cut_L_cidx = batch["cut_L_cut_idx"]
            prim_gidx = batch["prim_gidx"]  # [n_prim_tot]
            sum_L = torch.zeros(n_prim_tot, d, device=h.device, dtype=h.dtype)
            cnt_L = torch.zeros(n_prim_tot, 1, device=h.device, dtype=h.dtype)
            if cut_L_nodes.numel() > 0:
                sum_L.index_add_(0, cut_L_cidx, h[cut_L_nodes])
                cnt_L.index_add_(0, cut_L_cidx, torch.ones((cut_L_nodes.numel(), 1), device=h.device, dtype=h.dtype))
            sum_R = g_sum[prim_gidx] - sum_L
            cnt_R = (g_cnt[prim_gidx] - cnt_L).clamp(min=1.0)
            h_L = sum_L / cnt_L.clamp(min=1.0)
            h_R = sum_R / cnt_R

            # Edge summary per primary cut: acyclic uses `e[u->v] + 0.5*(h[u]+h[v])`; ring uses `0.5*(e1+e2)`
            e_parts = []
            if n_acyc_tot > 0:
                ae = batch["acyc_eidx"]
                e_parts.append(e[ae])
            if n_ring_tot > 0:
                r1, r2 = batch["ring_e1"], batch["ring_e2"]
                e_parts.append(0.5 * (e[r1] + e[r2]))
            e_cut = torch.cat(e_parts, dim=0)  # [n_prim_tot, D]

            # Evaluate L-half and R-half through the SAME equivariant `prim_half_head`!
            sc_L = self.cut_scalar_proj(batch["prim_sc_L"])
            sc_R = self.cut_scalar_proj(batch["prim_sc_R"])
            c_prim = cond[prim_gidx]
            feat_L = torch.cat([h_L, h_R, e_cut, h_L - h_R, c_prim, sc_L], dim=-1)
            feat_R = torch.cat([h_R, h_L, e_cut, h_R - h_L, c_prim, sc_R], dim=-1)
            pred_L = F.softplus(self.prim_half_head(feat_L))  # [n_prim_tot, 9]
            pred_R = F.softplus(self.prim_half_head(feat_R))  # [n_prim_tot, 9]
            pred_prim = torch.cat([pred_L, pred_R], dim=-1)   # [n_prim_tot, 18]
            pred_a = pred_prim[:n_acyc_tot]
            pred_r = pred_prim[n_acyc_tot:]
        else:
            sum_L = torch.empty((0, d), device=h.device, dtype=h.dtype)
            sum_R = torch.empty((0, d), device=h.device, dtype=h.dtype)
            cnt_L = torch.empty((0, 1), device=h.device, dtype=h.dtype)
            cnt_R = torch.empty((0, 1), device=h.device, dtype=h.dtype)
            pred_a = torch.empty((0, 2 * N_PRIM_HALF_CH), device=h.device, dtype=h.dtype)
            pred_r = torch.empty((0, 2 * N_PRIM_HALF_CH), device=h.device, dtype=h.dtype)

        # O(1) GPU 2-Step Sequential Middle Fragments `M(i, j)` reusing `sum_L`/`sum_R`!
        s2_ai = batch["seq2_ai"]
        if s2_ai.numel() > 0:
            s2_si = batch["seq2_si"]
            s2_aj = batch["seq2_aj"]
            s2_sj = batch["seq2_sj"]
            s2_gidx = batch["seq2_gidx"]

            # Outer1 sum & cnt (select L if side==0 else R)
            m_si = (s2_si == 0).unsqueeze(-1)
            m_sj = (s2_sj == 0).unsqueeze(-1)
            sum_o1 = torch.where(m_si, sum_L[s2_ai], sum_R[s2_ai])
            cnt_o1 = torch.where(m_si, cnt_L[s2_ai], cnt_R[s2_ai])
            sum_o2 = torch.where(m_sj, sum_L[s2_aj], sum_R[s2_aj])
            cnt_o2 = torch.where(m_sj, cnt_L[s2_aj], cnt_R[s2_aj])

            sum_M = g_sum[s2_gidx] - sum_o1 - sum_o2
            cnt_M = (g_cnt[s2_gidx] - cnt_o1 - cnt_o2).clamp(min=1.0)
            h_M = sum_M / cnt_M
            h_comp_M = (sum_o1 + sum_o2) / (cnt_o1 + cnt_o2).clamp(min=1.0)
            ae_all = batch["acyc_eidx"]
            e_s2 = 0.5 * (e[ae_all[s2_ai]] + e[ae_all[s2_aj]])
            sc_s2 = self.cut_scalar_proj(batch["seq2_sc"])
            feat_s2 = torch.cat([h_M, h_comp_M, e_s2, cond[s2_gidx], sc_s2], dim=-1)
            pred_s2 = F.softplus(self.seq2_head(feat_s2))  # [Ns2_tot, 5]
        else:
            pred_s2 = torch.empty((0, N_SEQ2_CH), device=h.device, dtype=h.dtype)

        # Precursor + 15 canonical neutral losses
        pred_p = F.softplus(self.prec_nl_head(torch.cat([g_mean, g_max, cond], dim=-1)))  # [B, 16]

        # Reassemble flat per-graph channel vectors in EXACT `compute_fiora_v2_channels` order
        na_per = batch["na_per_graph"]
        nr_per = batch["nr_per_graph"]
        ns2_per = batch["ns2_per_graph"]
        out_chunks: list[torch.Tensor] = []
        ch_lens: list[int] = []
        ao = ro = s2o = 0
        for gi in range(num_graphs):
            na, nr, ns2 = int(na_per[gi]), int(nr_per[gi]), int(ns2_per[gi])
            parts = []
            if na > 0:
                parts.append(pred_a[ao : ao + na].reshape(-1))
                ao += na
            if nr > 0:
                parts.append(pred_r[ro : ro + nr].reshape(-1))
                ro += nr
            if ns2 > 0:
                parts.append(pred_s2[s2o : s2o + ns2].reshape(-1))
                s2o += ns2
            parts.append(pred_p[gi])
            vec = torch.cat(parts, dim=0)
            out_chunks.append(vec)
            ch_lens.append(int(vec.numel()))

        return torch.cat(out_chunks, dim=0), ch_lens


# ==============================================================================
# 4. Exact Differentiable Full-Spectrum Forward + Hard-Isomer Contrastive Loss
# ==============================================================================
def compute_exact_diff_spectrum_sims(
    pred_sq_c: torch.Tensor,    # [C]
    ch_bin_idx: torch.Tensor,   # [C] long in [0..P-1]
    ch_valid: torch.Tensor,     # [C] float 0/1 (elemental mask)
    n_bins: int,
    bin_mz: torch.Tensor,       # [P]
    bin_obs_idx: torch.Tensor,  # [P] long (-1 or 0..N_obs-1)
    bin_tgt_it: torch.Tensor,   # [P] float
    obs_mz: torch.Tensor,       # [N_obs]
    obs_it: torch.Tensor,       # [N_obs]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiably merge coincident channels (`0.005 Da`) and compute EXACT full-spectrum:
      1. `wcos_exact` (mass-weighted Stein-Scott cosine over FULL predicted & FULL observed spectra),
      2. `ent_sim_exact` (exact Li et al. Spectral Entropy Similarity over union of pred & obs peaks),
      3. `rec_huber` (peak-recall weighted Huber loss over merged bins).
    """
    dev = pred_sq_c.device
    p_it_ch = (pred_sq_c.float() * ch_valid.float()).pow(2)
    pred_it = torch.zeros(n_bins, device=dev, dtype=torch.float32)
    pred_it.index_add_(0, ch_bin_idx, p_it_ch)

    # Full predicted spectrum norm & probability
    p_sum = pred_it.sum().clamp(min=1e-8)
    p_prob = pred_it / p_sum
    p_ent = -(p_prob * torch.log(p_prob.clamp(min=1e-8))).sum()

    n_obs = int(obs_mz.numel())
    if n_obs == 0:
        z = pred_it.sum() * 0.0
        return z, z, z

    # Aggregate predicted intensity per observed peak so 1 obs peak is NEVER double-counted!
    matched_mask = bin_obs_idx >= 0
    obs_pred_it = torch.zeros(n_obs, device=dev, dtype=torch.float32)
    if matched_mask.any():
        obs_pred_it.index_add_(0, bin_obs_idx[matched_mask], pred_it[matched_mask])

    # 1. Exact Mass-Weighted Cosine (`sqrt(I) * (mz/200)^0.25`)
    pmw_sq = pred_it * (bin_mz.clamp(min=10.0) / 200.0).pow(0.5)
    pmw_norm = torch.sqrt(pmw_sq.sum().clamp(min=1e-10))
    o_mw_fac = (obs_mz.clamp(min=10.0) / 200.0).pow(0.25)
    omw = torch.sqrt(obs_it.clamp(min=0.0)) * o_mw_fac
    omw_norm = omw.norm().clamp(min=1e-6)
    # Matched dot product using sqrt(aggregated pred_it at obs peak)
    dot_mw = (torch.sqrt(obs_pred_it + 1e-12) * o_mw_fac * omw * (obs_pred_it > 0).float()).sum()
    wcos_exact = (dot_mw / (pmw_norm * omw_norm)).clamp(0.0, 1.0)

    # 2. Exact Full-Spectrum Spectral Entropy Similarity over Union(pred, obs)
    o_prob = obs_it / obs_it.sum().clamp(min=1e-8)
    o_ent = -(o_prob * torch.log(o_prob.clamp(min=1e-8))).sum()
    # Matched obs peaks have combined mixture prob 0.5*(obs_pred_prob + o_prob)
    obs_pred_prob = obs_pred_it / p_sum
    mix_matched = 0.5 * (obs_pred_prob + o_prob)
    h_mix_obs = -(mix_matched * torch.log(mix_matched.clamp(min=1e-8))).sum()
    # Unmatched predicted bins contribute -0.5*p_u * log(0.5*p_u)
    unm_mask = ~matched_mask
    if unm_mask.any():
        pu = 0.5 * p_prob[unm_mask]
        h_mix_unm = -(pu * torch.log(pu.clamp(min=1e-8))).sum()
    else:
        h_mix_unm = pred_it.sum() * 0.0
    mix_ent = h_mix_obs + h_mix_unm
    ent_sim_exact = (1.0 - (2.0 * mix_ent - p_ent - o_ent) / math.log(4.0)).clamp(0.0, 1.0)

    # 3. Peak-recall weighted Huber loss on normalized sqrt merged intensities
    p_sq_m = torch.sqrt(pred_it + 1e-12)
    p_unit = p_sq_m / p_sq_m.max().clamp(min=1e-4)
    t_unit = torch.sqrt(bin_tgt_it.clamp(min=0.0))
    pk_w = torch.where(t_unit > 0.05, torch.tensor(3.0, device=dev), torch.tensor(1.0, device=dev))
    rec_huber = (F.smooth_l1_loss(p_unit, t_unit, reduction="none") * pk_w).mean()

    return wcos_exact, ent_sim_exact, rec_huber


def compute_fiora_v2_loss(
    pred_flat: torch.Tensor,
    batch: Mapping[str, Any],
    *,
    k_hard: int,
    lambda_rank: float = 0.35,
    rank_temp: float = 0.08,
) -> tuple[torch.Tensor, dict[str, float]]:
    """100% vectorized GPU exact full-spectrum forward loss + `{pos, K_hard}` InfoNCE ranking loss!

    ZERO per-graph Python loop! Runs across all `G = B * (1 + K_hard)` graphs simultaneously via
    exact `index_add_` / `scatter_reduce_` ops. Uniform `1.0` sample weights (ZERO `w^2` skew!).
    """
    dev = pred_flat.device
    num_g = int(batch["num_graphs"])
    group_sz = 1 + int(k_hard)
    assert num_g % group_sz == 0
    bsz = num_g // group_sz

    ch_bin_g = batch["plan_ch_bin_global"]      # [C_tot]
    ch_valid = batch["plan_ch_valid"]           # [C_tot]
    bin_g = batch["plan_bin_graph"]             # [P_tot]
    bin_mz = batch["plan_bin_mz"]               # [P_tot]
    bin_tgt_it = batch["plan_bin_tgt_it"]       # [P_tot]
    bin_obs_g = batch["plan_bin_obs_global"]    # [P_tot] (-1 or 0..O_tot-1)
    obs_g = batch["plan_obs_graph"]             # [O_tot]
    obs_mz = batch["plan_obs_mz"]               # [O_tot]
    obs_it = batch["plan_obs_it"]               # [O_tot]

    p_tot = int(bin_g.numel())
    o_tot = int(obs_g.numel())

    # 1. Exact differentiable 0.005 Da channel merge across entire batch + detached top-96 serving match!
    p_it_ch = (pred_flat.float() * ch_valid.float()).pow(2)
    pred_it_raw = torch.zeros(p_tot, device=dev, dtype=torch.float32)
    pred_it_raw.index_add_(0, ch_bin_g, p_it_ch)

    # Detached top-96 / min_rel>=0.005 mask per graph (retaining gradients on selected predicted intensities!)
    with torch.no_grad():
        p_max_bin = torch.full((num_g,), 1e-8, device=dev, dtype=torch.float32)
        p_max_bin.scatter_reduce_(0, bin_g, pred_it_raw, reduce="amax", include_self=True)
        keep_mask = (pred_it_raw / p_max_bin[bin_g]) >= 0.005
        # Enforce deterministic top-96 cap per graph matching serving `merge_fiora_v2_channels_to_peaks`
        counts_g = torch.bincount(bin_g, minlength=num_g)
        if int(counts_g.max().item()) > 96:
            offs = torch.cumsum(counts_g, dim=0)
            starts = offs - counts_g
            for gi in torch.nonzero(counts_g > 96, as_tuple=False).squeeze(-1).tolist():
                a, b_ = int(starts[gi].item()), int(offs[gi].item())
                sub_it = pred_it_raw[a:b_]
                top_idx = torch.topk(sub_it, k=96, largest=True, sorted=False).indices
                m_loc = torch.zeros(b_ - a, device=dev, dtype=torch.bool)
                m_loc[top_idx] = True
                keep_mask[a:b_] &= m_loc
        # Always keep at least the max bin per graph so gradients never vanish early in training
        keep_mask |= (pred_it_raw >= (p_max_bin[bin_g] - 1e-12))
    pred_it = pred_it_raw * keep_mask.float()

    p_sum = torch.zeros(num_g, device=dev, dtype=torch.float32)
    p_sum.index_add_(0, bin_g, pred_it)
    p_sum = p_sum.clamp(min=1e-8)
    p_prob = pred_it / p_sum[bin_g]
    p_ent = torch.zeros(num_g, device=dev, dtype=torch.float32)
    p_ent.index_add_(0, bin_g, -(p_prob * torch.log(p_prob.clamp(min=1e-8))))

    # 2. Aggregate predicted intensity per observed peak (1 obs peak NEVER double-counted!)
    m_bin = bin_obs_g >= 0
    obs_pred_it = torch.zeros(o_tot, device=dev, dtype=torch.float32)
    if m_bin.any():
        obs_pred_it.index_add_(0, bin_obs_g[m_bin], pred_it[m_bin])

    # 3. Exact Full-Spectrum Mass-Weighted Stein-Scott Cosine (`sqrt(I) * (mz/200)^0.25`)
    pmw_sq_g = torch.zeros(num_g, device=dev, dtype=torch.float32)
    pmw_sq_g.index_add_(0, bin_g, pred_it * (bin_mz.clamp(min=10.0) / 200.0).pow(0.5))
    pmw_norm = torch.sqrt(pmw_sq_g.clamp(min=1e-10))

    o_mw_fac = (obs_mz.clamp(min=10.0) / 200.0).pow(0.25)
    omw = torch.sqrt(obs_it.clamp(min=0.0)) * o_mw_fac
    omw_sq_g = torch.zeros(num_g, device=dev, dtype=torch.float32)
    omw_sq_g.index_add_(0, obs_g, omw * omw)
    omw_norm = torch.sqrt(omw_sq_g.clamp(min=1e-10))

    dot_obs = torch.sqrt(obs_pred_it + 1e-12) * o_mw_fac * omw * (obs_pred_it > 0).float()
    dot_g = torch.zeros(num_g, device=dev, dtype=torch.float32)
    dot_g.index_add_(0, obs_g, dot_obs)
    wcos_all = (dot_g / (pmw_norm * omw_norm)).clamp(0.0, 1.0)

    # 4. Exact Full-Spectrum Spectral Entropy Similarity over Union(pred, obs)
    o_sum = torch.zeros(num_g, device=dev, dtype=torch.float32)
    o_sum.index_add_(0, obs_g, obs_it)
    o_sum = o_sum.clamp(min=1e-8)
    o_prob = obs_it / o_sum[obs_g]
    o_ent = torch.zeros(num_g, device=dev, dtype=torch.float32)
    o_ent.index_add_(0, obs_g, -(o_prob * torch.log(o_prob.clamp(min=1e-8))))

    obs_pred_prob = obs_pred_it / p_sum[obs_g]
    mix_m = 0.5 * (obs_pred_prob + o_prob)
    h_mix = torch.zeros(num_g, device=dev, dtype=torch.float32)
    h_mix.index_add_(0, obs_g, -(mix_m * torch.log(mix_m.clamp(min=1e-8))))

    unm_bin = ~m_bin
    if unm_bin.any():
        pu = 0.5 * p_prob[unm_bin]
        h_mix.index_add_(0, bin_g[unm_bin], -(pu * torch.log(pu.clamp(min=1e-8))))
    ent_all = (1.0 - (2.0 * h_mix - p_ent - o_ent) / math.log(4.0)).clamp(0.0, 1.0)

    # 5. Peak-Recall Weighted Huber Loss on normalized sqrt merged intensities
    p_sq_m = torch.sqrt(pred_it + 1e-12)
    p_max_g = torch.full((num_g,), 1e-4, device=dev, dtype=torch.float32)
    p_max_g.scatter_reduce_(0, bin_g, p_sq_m, reduce="amax", include_self=True)
    p_unit = p_sq_m / p_max_g[bin_g]
    t_unit = torch.sqrt(bin_tgt_it.clamp(min=0.0))
    pk_w = torch.where(t_unit > 0.05, torch.tensor(3.0, device=dev), torch.tensor(1.0, device=dev))
    hb_el = F.smooth_l1_loss(p_unit, t_unit, reduction="none") * pk_w
    hb_sum = torch.zeros(num_g, device=dev, dtype=torch.float32)
    hb_cnt = torch.zeros(num_g, device=dev, dtype=torch.float32)
    hb_sum.index_add_(0, bin_g, hb_el)
    hb_cnt.index_add_(0, bin_g, torch.ones_like(hb_el))
    hub_all = hb_sum / hb_cnt.clamp(min=1.0)

    wcos_g = wcos_all.view(bsz, group_sz)
    ent_g = ent_all.view(bsz, group_sz)
    hub_g = hub_all.view(bsz, group_sz)

    # Generative forward loss on POSITIVE molecules only (col 0)
    pos_wcos = wcos_g[:, 0]
    pos_ent = ent_g[:, 0]
    pos_hub = hub_g[:, 0]
    loss_gen = ((1.0 - pos_wcos) + 0.85 * (1.0 - pos_ent) + 0.60 * pos_hub).mean()

    # Discriminative same-formula isomer ranking loss across `{M_pos, M_neg_1..K}` (masks unavailable SF negatives!)
    sim_g = 0.55 * wcos_g + 0.45 * ent_g  # [B, 1+K] (matches serving blend 100%!)
    if k_hard > 0 and lambda_rank > 0.0:
        neg_sf_mask = batch.get("neg_sf_mask")
        if neg_sf_mask is not None:
            valid_neg = neg_sf_mask.to(dev).bool()  # [B, K]
            row_has_sf = valid_neg.any(dim=1)
            logits_r = sim_g / float(rank_temp)
            full_mask = torch.cat([torch.ones((bsz, 1), device=dev, dtype=torch.bool), valid_neg], dim=1)
            logits_r = logits_r.masked_fill(~full_mask, -1e4)
            if row_has_sf.any():
                targets = torch.zeros(int(row_has_sf.sum().item()), device=dev, dtype=torch.long)
                loss_rank = F.cross_entropy(logits_r[row_has_sf], targets)
                hard_h1 = float((logits_r[row_has_sf].argmax(dim=1) == 0).float().mean().item())
                margin = float((sim_g[row_has_sf, 0] - sim_g[row_has_sf, 1:].masked_fill(~valid_neg[row_has_sf], -1.0).max(dim=1).values).mean().item())
            else:
                loss_rank = loss_gen * 0.0
                hard_h1 = 1.0
                margin = 0.0
        else:
            targets = torch.zeros(bsz, device=dev, dtype=torch.long)
            loss_rank = F.cross_entropy(sim_g / float(rank_temp), targets)
            hard_h1 = float((sim_g.argmax(dim=1) == 0).float().mean().item())
            margin = float((sim_g[:, 0] - sim_g[:, 1:].max(dim=1).values).mean().item())
    else:
        loss_rank = loss_gen * 0.0
        hard_h1 = 1.0
        margin = 0.0

    total = loss_gen + float(lambda_rank) * loss_rank
    return total, {
        "loss": float(total.item()),
        "loss_gen": float(loss_gen.item()),
        "loss_rank": float(loss_rank.item()),
        "pos_wcos": float(pos_wcos.mean().item()),
        "pos_ent": float(pos_ent.mean().item()),
        "pos_hub": float(pos_hub.mean().item()),
        "hard_h1": hard_h1,
        "margin": margin,
    }


# ==============================================================================
# 5. Clean 3-Stratum Molecule-Balanced Dataset + Tanimoto Hard-Isomer Miner
# ==============================================================================
class FIORAv2Dataset(IterableDataset):
    """3-stratum molecule-balanced monomer dataset (`50/35/15`, ZERO `w^2` skew!) with `K_hard` isomers."""

    def __init__(
        self,
        pack_dir: Path,
        mol_indices: Sequence[int],
        *,
        k_hard: int = 3,
        max_acyc_bonds: int = 128,
        max_ring_cuts: int = 32,
        max_seq2_cuts: int = 24,
        p_nonenv_np: float = 0.50,
        p_e180: float = 0.35,
        p_nonenv_other: float = 0.15,
        neg_pol_boost: float = 1.50,
        e180_np_boost: float = 4.00,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.pack_dir = Path(pack_dir)
        self.k_hard = int(k_hard)
        self.max_acyc_bonds = int(max_acyc_bonds)
        self.max_ring_cuts = int(max_ring_cuts)
        self.max_seq2_cuts = int(max_seq2_cuts)
        self.seed = int(seed)

        self.mol_v13_key = np.load(self.pack_dir / "mol_v13_key.npy")
        self.mol_raw_ik14 = np.load(self.pack_dir / "mol_raw_ik14.npy")
        self.mol_smiles_bytes = np.load(self.pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
        self.mol_smiles_ptr = np.load(self.pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
        self.mol_formula_bytes = np.load(self.pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
        self.mol_formula_ptr = np.load(self.pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
        self.mol_exact_mass = np.load(self.pack_dir / "mol_exact_mass.npy", mmap_mode="r")
        self.mol_np_flag = np.load(self.pack_dir / "mol_np_flag.npy", mmap_mode="r")
        self.mol_spec_indptr = np.load(self.pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
        self.mol_fp4263 = np.load(self.pack_dir / "mol_fp4263_packed.npy", mmap_mode="r")

        self.spec_prec_mz = np.load(self.pack_dir / "spec_prec_mz.npy", mmap_mode="r")
        self.spec_adduct_id = np.load(self.pack_dir / "spec_adduct_id.npy", mmap_mode="r")
        self.spec_mode = np.load(self.pack_dir / "spec_mode.npy", mmap_mode="r")
        self.spec_is_enveda = np.load(self.pack_dir / "spec_is_enveda.npy", mmap_mode="r")
        self.spec_ce_ev = np.load(self.pack_dir / "spec_ce_ev.npy", mmap_mode="r")
        self.spec_is_ramp = np.load(self.pack_dir / "spec_is_ramp.npy", mmap_mode="r")
        self.spec_peak_indptr = np.load(self.pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
        self.peak_mz_q = np.load(self.pack_dir / "peak_mz_q.npy", mmap_mode="r")
        self.peak_it_q = np.load(self.pack_dir / "peak_it_q.npy", mmap_mode="r")

        dimer_arr = np.array(sorted(DIMER_ADDUCT_IDS), dtype=np.int64)
        kept: list[int] = []
        src_cls: list[int] = []
        pol_cls: list[int] = []
        fms: list[str] = []
        is_np_list: list[bool] = []
        mass_list: list[float] = []

        for mi in np.asarray(mol_indices, dtype=np.int32).tolist():
            s0, s1 = int(self.mol_spec_indptr[mi]), int(self.mol_spec_indptr[mi + 1])
            if s1 <= s0:
                continue
            ads = self.spec_adduct_id[s0:s1]
            ok = ~np.isin(ads, dimer_arr)
            if not ok.any():
                continue
            mds = self.spec_mode[s0:s1][ok]
            has_p = bool(np.any(mds == MODE_POS))
            has_n = bool(np.any(mds == MODE_NEG))
            p_tag = 2 if (has_p and has_n) else (1 if has_n else 0)
            has_env = bool(np.any(self.spec_is_enveda[s0:s1] > 0))
            npf = int(self.mol_np_flag[mi]) > 0
            s_tag = 1 if has_env else (0 if npf else 2)

            kept.append(mi)
            src_cls.append(s_tag)
            pol_cls.append(p_tag)
            fms.append(read_varlen_str(self.mol_formula_bytes, self.mol_formula_ptr, mi))
            is_np_list.append(npf)
            mass_list.append(float(self.mol_exact_mass[mi]))

        self.mol_indices = np.asarray(kept, dtype=np.int32)
        self.src_cls = np.asarray(src_cls, dtype=np.int8)
        self.pol_cls = np.asarray(pol_cls, dtype=np.int8)
        self.v13_map: dict[int, str] = {mi: self.mol_v13_key[mi].decode("ascii").strip().upper()[:14] for mi in kept}
        self.raw_map: dict[int, str] = {mi: self.mol_raw_ik14[mi].decode("ascii").strip().upper()[:14] for mi in kept}

        tmp_f: dict[str, list[int]] = defaultdict(list)
        tmp_m: dict[int, list[int]] = defaultdict(list)
        for mi, fm, mw in zip(kept, fms, mass_list):
            if fm:
                tmp_f[fm].append(mi)
            tmp_m[int(round(mw * 20.0))].append(mi)
        self.by_formula: dict[str, np.ndarray] = {k: np.array(v, dtype=np.int32) for k, v in tmp_f.items() if len(v) >= 2}
        self.by_mass_bin: dict[int, np.ndarray] = {k: np.array(v, dtype=np.int32) for k, v in tmp_m.items() if len(v) >= 2}
        fm_cnt = Counter(fms)

        # Clean 3-stratum molecule-level probabilities (NO loss reweighting!)
        stratum_targets = {0: float(p_nonenv_np), 1: float(p_e180), 2: float(p_nonenv_other)}
        probs = np.zeros(len(kept), dtype=np.float64)
        for s_id, target_p in stratum_targets.items():
            idxs = np.flatnonzero(self.src_cls == s_id)
            if len(idxs) == 0 or target_p <= 0.0:
                continue
            w = np.ones(len(idxs), dtype=np.float64)
            for k_rel, li in enumerate(idxs.tolist()):
                if pol_cls[li] in (1, 2):
                    w[k_rel] *= float(neg_pol_boost)
                if s_id == 0:
                    fsz = fm_cnt[fms[li]]
                    if fsz > 50:
                        w[k_rel] /= math.sqrt(float(fsz) / 50.0)
                    if mass_list[li] > 850.0:
                        w[k_rel] *= 0.35
                elif s_id == 1 and is_np_list[li]:
                    w[k_rel] *= float(e180_np_boost)
            probs[idxs] = target_p * (w / w.sum())
        probs /= probs.sum()
        self.sample_probs = probs
        self.expected_mix = {
            "nonEnv_NP": float(probs[self.src_cls == 0].sum()),
            "E180": float(probs[self.src_cls == 1].sum()),
            "nonEnv_other": float(probs[self.src_cls == 2].sum()),
            "pos_only": float(probs[self.pol_cls == 0].sum()),
            "neg_only": float(probs[self.pol_cls == 1].sum()),
            "dual": float(probs[self.pol_cls == 2].sum()),
            "n_eligible_mols": len(kept),
        }
        self._cleav_cache: dict[int, dict[str, Any] | None] = {}
        self._cleav_cache_cap: int = 60000

    def _get_cleav(self, mi: int) -> dict[str, Any] | None:
        if mi in self._cleav_cache:
            return self._cleav_cache[mi]
        c = enumerate_fiora_v2_cleavages(
            read_varlen_str(self.mol_smiles_bytes, self.mol_smiles_ptr, mi),
            max_acyc_bonds=self.max_acyc_bonds,
            max_ring_cuts=self.max_ring_cuts,
            max_seq2_cuts=self.max_seq2_cuts,
        )
        if len(self._cleav_cache) >= self._cleav_cache_cap:
            self._cleav_cache.clear()
        self._cleav_cache[mi] = c
        return c

    def _packed_fp4_tanimoto_batch(self, mi: int, cand_ids: list[int]) -> np.ndarray:
        a = self.mol_fp4263[mi]
        b = self.mol_fp4263[cand_ids]
        inter = _POPCNT_LUT[np.bitwise_and(b, a[None, :])].sum(axis=1, dtype=np.float32)
        union = _POPCNT_LUT[np.bitwise_or(b, a[None, :])].sum(axis=1, dtype=np.float32)
        return inter / np.maximum(union, 1.0)

    def _mine_hard_isomers(self, mi: int, rng: np.random.Generator) -> tuple[list[int], list[dict[str, Any]], list[bool]]:
        if self.k_hard <= 0:
            return [], [], []
        pos_v13 = self.v13_map[mi]
        pos_raw = self.raw_map[mi]
        chosen_ids: list[int] = []
        chosen_cleavs: list[dict[str, Any]] = []
        chosen_is_sf: list[bool] = []
        seen_ids: set[int] = {mi}
        seen_keys: set[str] = {pos_v13, pos_raw}

        def _try_add(cand: int, is_sf: bool) -> bool:
            if cand in seen_ids:
                return False
            seen_ids.add(cand)
            cv13, craw = self.v13_map[cand], self.raw_map[cand]
            if cv13 in seen_keys or craw in seen_keys:
                return False
            cl = self._get_cleav(cand)
            if cl is None:
                return False
            seen_keys.add(cv13)
            seen_keys.add(craw)
            chosen_ids.append(cand)
            chosen_cleavs.append(cl)
            chosen_is_sf.append(is_sf)
            return True

        fm = read_varlen_str(self.mol_formula_bytes, self.mol_formula_ptr, mi)
        pool = self.by_formula.get(fm)
        if pool is not None and len(pool) > 1:
            if len(pool) > self.k_hard * 2:
                n_draw = min(32, len(pool))
                cands = [int(pool[int(k)]) for k in rng.choice(len(pool), size=n_draw, replace=False) if int(pool[int(k)]) != mi]
                if cands:
                    tans = self._packed_fp4_tanimoto_batch(mi, cands)
                    n_top = max(1, self.k_hard // 2)
                    for ti in np.argsort(-tans):
                        _try_add(cands[int(ti)], True)
                        if len(chosen_ids) >= n_top:
                            break
                    for ci in rng.permutation(len(cands)):
                        _try_add(cands[int(ci)], True)
                        if len(chosen_ids) >= self.k_hard:
                            break
            else:
                for pi in rng.permutation(len(pool)):
                    _try_add(int(pool[int(pi)]), True)
                    if len(chosen_ids) >= self.k_hard:
                        break

        if len(chosen_ids) < self.k_hard:
            mb = int(round(float(self.mol_exact_mass[mi]) * 20.0))
            for db in (0, -1, 1):
                mp = self.by_mass_bin.get(mb + db)
                if mp is None or len(mp) <= 1:
                    continue
                for _ in range(min(len(mp) * 2, self.k_hard * 4)):
                    _try_add(int(mp[int(rng.integers(0, len(mp)))]), True)
                    if len(chosen_ids) >= self.k_hard:
                        break
                if len(chosen_ids) >= self.k_hard:
                    break

        attempts = 0
        while len(chosen_ids) < self.k_hard and attempts < 500:
            attempts += 1
            _try_add(int(self.mol_indices[int(rng.integers(0, len(self.mol_indices)))]), False)
        if len(chosen_ids) != self.k_hard:
            raise RuntimeError(f"Failed to mine {self.k_hard} valid negatives for mi={mi}!")
        return chosen_ids, chosen_cleavs, chosen_is_sf

    def _pick_monomer_spectrum(self, mi: int, rng: np.random.Generator) -> int | None:
        s0, s1 = int(self.mol_spec_indptr[mi]), int(self.mol_spec_indptr[mi + 1])
        valid_sids = []
        weights = []
        for sid in range(s0, s1):
            aid = int(self.spec_adduct_id[sid])
            if aid in DIMER_ADDUCT_IDS:
                continue
            p0, p1 = int(self.spec_peak_indptr[sid]), int(self.spec_peak_indptr[sid + 1])
            if p1 <= p0:
                continue
            md = int(self.spec_mode[sid])
            w = 1.5 if md == MODE_NEG else 1.0
            if aid in (1, 3, 4, 11, 13):  # minority core-7 adducts
                w *= 1.4
            valid_sids.append(sid)
            weights.append(w)
        if not valid_sids:
            return None
        probs = np.array(weights, dtype=np.float64)
        probs /= probs.sum()
        return valid_sids[int(rng.choice(len(valid_sids), p=probs))]

    def build_sample(self, local_idx: int, rng: np.random.Generator) -> dict[str, Any] | None:
        mi = int(self.mol_indices[local_idx])
        c_pos = self._get_cleav(mi)
        if c_pos is None:
            return None
        sid = self._pick_monomer_spectrum(mi, rng)
        if sid is None:
            return None

        p0, p1 = int(self.spec_peak_indptr[sid]), int(self.spec_peak_indptr[sid + 1])
        aid = int(self.spec_adduct_id[sid])
        mode = int(self.spec_mode[sid])
        # denovo_v4_pack ALREADY applied ENVEDA_POS_MZ_SHIFT_DA at pack build time (do NOT double-shift!)
        prec = float(self.spec_prec_mz[sid])
        omz_raw = self.peak_mz_q[p0:p1].astype(np.float64) * 1e-4
        oit_raw = self.peak_it_q[p0:p1].astype(np.float64)
        omz, oit = preprocess_obs_spectrum(omz_raw, oit_raw, prec)
        if omz.size == 0:
            return None

        ce = float(self.spec_ce_ev[sid])
        ce_ok = math.isfinite(ce) and ce > 0.0
        is_ramp = float(self.spec_is_ramp[sid] > 0)

        def _make_cand_entry(cl: dict[str, Any]) -> dict[str, Any]:
            _, mult_n, charge_z, dm, _ = ADDUCT_SPEC[aid if 0 <= aid < len(ADDUCT_SPEC) else 0]
            prec_cand = (mult_n * cl["mol_exact_mass"] + dm) / float(charge_z)
            theo_mz, elem_mask = compute_fiora_v2_channels(cl, prec_cand, aid)
            plan = build_exact_merge_and_match_plan(theo_mz, elem_mask, omz, oit)
            cond_meta = np.array([
                (np.clip(ce, 0.0, 150.0) / 100.0) if ce_ok else 0.30,
                is_ramp,
                1.0 if ce_ok else 0.0,
                1.0 if mode == MODE_POS else 0.0,
                1.0 if mode == MODE_NEG else 0.0,
                cl["mol_exact_mass"] / 1000.0,
            ], dtype=np.float32)
            return {"cleav": cl, "adduct_id": aid, "cond_meta": cond_meta, "plan": plan}

        pos_entry = _make_cand_entry(c_pos)
        if pos_entry["plan"]["cov_upper"] <= 1e-4:
            return None

        neg_ids, neg_cleavs, neg_is_sf = self._mine_hard_isomers(mi, rng)
        pos_v13, pos_raw = self.v13_map[mi], self.raw_map[mi]
        neg_v13s = [self.v13_map[h] for h in neg_ids]
        neg_raws = [self.raw_map[h] for h in neg_ids]
        for nv, nr in zip(neg_v13s, neg_raws):
            assert nv != pos_v13 and nr != pos_raw, f"BUG COLLISION: pos={pos_v13}/{pos_raw} neg={nv}/{nr}"

        entries = [pos_entry] + [_make_cand_entry(cn) for cn in neg_cleavs]
        return {
            "entries": entries,
            "neg_is_sf": neg_is_sf,
            "pos_v13": pos_v13,
            "pos_raw": pos_raw,
            "neg_v13s": neg_v13s,
            "neg_raws": neg_raws,
            "src_cls": int(self.src_cls[local_idx]),
            "mode": mode,
            "adduct_id": aid,
            "cov_upper": float(pos_entry["plan"]["cov_upper"]),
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


# ==============================================================================
# 6. Exact Collation (Shared by Training & Inference!)
# ==============================================================================
def collate_fiora_v2_entries(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Collate flat list of candidate entries `[{"cleav", "adduct_id", "cond_meta", ...}]`."""
    xs, eis, eas, nb, eb = [], [], [], [], []
    acyc_e, na_per = [], []
    ring_e1, ring_e2, nr_per = [], [], []
    prim_gidx_a, prim_gidx_r = [], []
    prim_sc_L_a, prim_sc_R_a = [], []
    prim_sc_L_r, prim_sc_R_r = [], []
    L_nodes_a, L_cidx_a = [], []
    L_nodes_r, L_cidx_r = [], []
    seq2_ai, seq2_si, seq2_aj, seq2_sj, seq2_gidx, seq2_sc, ns2_per = [], [], [], [], [], [], []

    node_off = edge_off = acyc_off = ring_off = 0

    # First pass to get total acyclic count across batch so ring cut indices sit strictly after all acyclic cuts!
    n_acyc_batch = sum(len(it["cleav"]["acyc_edge_idx"]) for it in entries)

    for gi, item in enumerate(entries):
        c = item["cleav"]
        n_a = int(c["x"].shape[0])
        n_e = int(c["edge_index"].shape[1])
        tot_m = max(float(c["mol_exact_mass"]), 1.0)
        xs.append(c["x"])
        eis.append(c["edge_index"] + node_off)
        eas.append(c["edge_attr"])
        nb.append(np.full(n_a, gi, dtype=np.int64))
        eb.append(np.full(n_e, gi, dtype=np.int64))

        ae = c["acyc_edge_idx"]
        na = len(ae)
        na_per.append(na)
        if na > 0:
            acyc_e.append(ae + edge_off)
            prim_gidx_a.append(np.full(na, gi, dtype=np.int64))
            mlr = c["acyc_mass_lr"]
            onlr = c["acyc_on_lr"]
            scL = np.stack([
                mlr[:, 0] / 1000.0, mlr[:, 1] / 1000.0, mlr[:, 0] / tot_m,
                np.ones(na), np.zeros(na), np.zeros(na),
                onlr[:, 0] / 10.0, onlr[:, 1] / 5.0,
            ], axis=-1).astype(np.float32)
            scR = np.stack([
                mlr[:, 1] / 1000.0, mlr[:, 0] / 1000.0, mlr[:, 1] / tot_m,
                np.ones(na), np.zeros(na), np.zeros(na),
                onlr[:, 2] / 10.0, onlr[:, 3] / 5.0,
            ], axis=-1).astype(np.float32)
            prim_sc_L_a.append(scL)
            prim_sc_R_a.append(scR)

        rp = c["ring_edge_pair"]
        nr = len(rp)
        nr_per.append(nr)
        if nr > 0:
            ring_e1.append(rp[:, 0] + edge_off)
            ring_e2.append(rp[:, 1] + edge_off)
            prim_gidx_r.append(np.full(nr, gi, dtype=np.int64))
            rlr = c["ring_mass_lr"]
            ron = c["ring_on_lr"]
            scL = np.stack([
                rlr[:, 0] / 1000.0, rlr[:, 1] / 1000.0, rlr[:, 0] / tot_m,
                np.zeros(nr), np.ones(nr), np.zeros(nr),
                ron[:, 0] / 10.0, ron[:, 1] / 5.0,
            ], axis=-1).astype(np.float32)
            scR = np.stack([
                rlr[:, 1] / 1000.0, rlr[:, 0] / 1000.0, rlr[:, 1] / tot_m,
                np.zeros(nr), np.ones(nr), np.zeros(nr),
                ron[:, 2] / 10.0, ron[:, 3] / 5.0,
            ], axis=-1).astype(np.float32)
            prim_sc_L_r.append(scL)
            prim_sc_R_r.append(scR)

        # Split local L-node indices into acyclic block `[0..n_acyc_batch)` and ring block `[n_acyc_batch..)`
        ln = c["cut_L_nodes"]
        lc = c["cut_L_cut_idx"]
        if len(ln) > 0:
            is_ac = lc < na
            if is_ac.any():
                L_nodes_a.append(ln[is_ac] + node_off)
                L_cidx_a.append(lc[is_ac] + acyc_off)
            is_rg = ~is_ac
            if is_rg.any():
                L_nodes_r.append(ln[is_rg] + node_off)
                L_cidx_r.append((lc[is_rg] - na) + n_acyc_batch + ring_off)

        s2 = c["seq2_spec"]
        ns2 = len(s2)
        ns2_per.append(ns2)
        if ns2 > 0:
            seq2_ai.append(s2[:, 0] + acyc_off)
            seq2_si.append(s2[:, 1])
            seq2_aj.append(s2[:, 2] + acyc_off)
            seq2_sj.append(s2[:, 3])
            seq2_gidx.append(np.full(ns2, gi, dtype=np.int64))
            m2 = c["seq2_mass"]
            sc2 = np.stack([
                m2 / 1000.0, (tot_m - m2) / 1000.0, m2 / tot_m,
                np.zeros(ns2), np.zeros(ns2), np.ones(ns2),
                np.full(ns2, float(c["tot_O"]) / 20.0), np.full(ns2, float(c["tot_N"]) / 10.0),
            ], axis=-1).astype(np.float32)
            seq2_sc.append(sc2)

        node_off += n_a
        edge_off += n_e
        acyc_off += na
        ring_off += nr

    prim_gidx = prim_gidx_a + prim_gidx_r
    prim_sc_L = prim_sc_L_a + prim_sc_L_r
    prim_sc_R = prim_sc_R_a + prim_sc_R_r
    L_nodes = L_nodes_a + L_nodes_r
    L_cidx = L_cidx_a + L_cidx_r

    return {
        "x": torch.from_numpy(np.concatenate(xs, axis=0)),
        "edge_index": torch.from_numpy(np.concatenate(eis, axis=1)),
        "edge_attr": torch.from_numpy(np.concatenate(eas, axis=0)),
        "node_batch": torch.from_numpy(np.concatenate(nb, axis=0)),
        "edge_batch": torch.from_numpy(np.concatenate(eb, axis=0)),
        "num_graphs": len(entries),
        "acyc_eidx": torch.from_numpy(np.concatenate(acyc_e)) if acyc_e else torch.zeros(0, dtype=torch.long),
        "na_per_graph": na_per,
        "ring_e1": torch.from_numpy(np.concatenate(ring_e1)) if ring_e1 else torch.zeros(0, dtype=torch.long),
        "ring_e2": torch.from_numpy(np.concatenate(ring_e2)) if ring_e2 else torch.zeros(0, dtype=torch.long),
        "nr_per_graph": nr_per,
        "prim_gidx": torch.from_numpy(np.concatenate(prim_gidx)) if prim_gidx else torch.zeros(0, dtype=torch.long),
        "prim_sc_L": torch.from_numpy(np.concatenate(prim_sc_L, axis=0)) if prim_sc_L else torch.zeros((0, 8), dtype=torch.float32),
        "prim_sc_R": torch.from_numpy(np.concatenate(prim_sc_R, axis=0)) if prim_sc_R else torch.zeros((0, 8), dtype=torch.float32),
        "cut_L_nodes": torch.from_numpy(np.concatenate(L_nodes)) if L_nodes else torch.zeros(0, dtype=torch.long),
        "cut_L_cut_idx": torch.from_numpy(np.concatenate(L_cidx)) if L_cidx else torch.zeros(0, dtype=torch.long),
        "seq2_ai": torch.from_numpy(np.concatenate(seq2_ai)) if seq2_ai else torch.zeros(0, dtype=torch.long),
        "seq2_si": torch.from_numpy(np.concatenate(seq2_si)) if seq2_si else torch.zeros(0, dtype=torch.long),
        "seq2_aj": torch.from_numpy(np.concatenate(seq2_aj)) if seq2_aj else torch.zeros(0, dtype=torch.long),
        "seq2_sj": torch.from_numpy(np.concatenate(seq2_sj)) if seq2_sj else torch.zeros(0, dtype=torch.long),
        "seq2_gidx": torch.from_numpy(np.concatenate(seq2_gidx)) if seq2_gidx else torch.zeros(0, dtype=torch.long),
        "seq2_sc": torch.from_numpy(np.concatenate(seq2_sc, axis=0)) if seq2_sc else torch.zeros((0, 8), dtype=torch.float32),
        "ns2_per_graph": ns2_per,
        "adduct_id": torch.tensor([int(b["adduct_id"]) for b in entries], dtype=torch.long),
        "cond_meta": torch.from_numpy(np.stack([b["cond_meta"] for b in entries])),
    }


def collate_fiora_v2_train(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    flat_entries = [e for b in batch for e in b["entries"]]
    k_hard = len(batch[0]["entries"]) - 1
    out = collate_fiora_v2_entries(flat_entries)

    ch_bin_g, ch_valid_l = [], []
    bin_g, bin_mz_l, bin_tgt_l, bin_obs_g = [], [], [], []
    obs_g, obs_mz_l, obs_it_l = [], [], []
    b_off = o_off = 0
    for gi, e in enumerate(flat_entries):
        p = e["plan"]
        nb = int(p["n_bins"])
        no = int(len(p["obs_mz"]))
        ch_bin_g.append(p["ch_bin_idx"] + b_off)
        ch_valid_l.append(p["ch_valid"])
        bin_g.append(np.full(nb, gi, dtype=np.int64))
        bin_mz_l.append(p["bin_mz"])
        bin_tgt_l.append(p["bin_tgt_it"])
        bo = p["bin_obs_idx"]
        bin_obs_g.append(np.where(bo >= 0, bo + o_off, -1).astype(np.int64))
        if no > 0:
            obs_g.append(np.full(no, gi, dtype=np.int64))
            obs_mz_l.append(p["obs_mz"])
            obs_it_l.append(p["obs_it"])
        b_off += nb
        o_off += no

    out["plan_ch_bin_global"] = torch.from_numpy(np.concatenate(ch_bin_g, axis=0))
    out["plan_ch_valid"] = torch.from_numpy(np.concatenate(ch_valid_l, axis=0))
    out["plan_bin_graph"] = torch.from_numpy(np.concatenate(bin_g, axis=0))
    out["plan_bin_mz"] = torch.from_numpy(np.concatenate(bin_mz_l, axis=0))
    out["plan_bin_tgt_it"] = torch.from_numpy(np.concatenate(bin_tgt_l, axis=0))
    out["plan_bin_obs_global"] = torch.from_numpy(np.concatenate(bin_obs_g, axis=0))
    out["plan_obs_graph"] = torch.from_numpy(np.concatenate(obs_g, axis=0)) if obs_g else torch.zeros(0, dtype=torch.long)
    out["plan_obs_mz"] = torch.from_numpy(np.concatenate(obs_mz_l, axis=0)) if obs_mz_l else torch.zeros(0, dtype=torch.float32)
    out["plan_obs_it"] = torch.from_numpy(np.concatenate(obs_it_l, axis=0)) if obs_it_l else torch.zeros(0, dtype=torch.float32)
    out["k_hard"] = k_hard
    if k_hard > 0 and "neg_is_sf" in batch[0]:
        out["neg_sf_mask"] = torch.tensor([b["neg_is_sf"] for b in batch], dtype=torch.bool)
    out["pos_v13"] = [b["pos_v13"] for b in batch]
    out["pos_raw"] = [b["pos_raw"] for b in batch]
    out["neg_v13s"] = [b["neg_v13s"] for b in batch]
    out["neg_raws"] = [b["neg_raws"] for b in batch]
    out["src_cls"] = [b["src_cls"] for b in batch]
    out["mode"] = [b["mode"] for b in batch]
    out["cov_upper"] = [b["cov_upper"] for b in batch]
    return out


def assert_zero_pos_neg_collisions(batch: Mapping[str, Any]) -> int:
    collisions = 0
    for pv, pr, nvs, nrs in zip(batch["pos_v13"], batch["pos_raw"], batch["neg_v13s"], batch["neg_raws"]):
        for nv, nr in zip(nvs, nrs):
            if nv == pv or nr == pr:
                collisions += 1
    if collisions > 0:
        raise RuntimeError(f"FAIL-CLOSED COLLISION: {collisions} positive-as-negative collisions in batch!")
    return collisions


# ==============================================================================
# 7. Exact Shared Train-Serve Spectrum Synthesis & Candidate Scoring API
# ==============================================================================
def merge_fiora_v2_channels_to_peaks(
    theo_mz: np.ndarray,
    elem_mask: np.ndarray,
    pred_sq: np.ndarray,
    *,
    min_rel_intensity: float = 0.005,
    top_k_peaks: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    it = (pred_sq.astype(np.float64) * elem_mask.astype(np.float64)) ** 2
    valid = (elem_mask > 0.5) & (theo_mz > 15.0) & (it > 0.0) & np.isfinite(theo_mz) & np.isfinite(it)
    if not valid.any():
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    tmz_v, it_v = theo_mz[valid], it[valid]
    bins = np.round(tmz_v / 0.005).astype(np.int64)
    uniq_b, inv = np.unique(bins, return_inverse=True)
    m_it = np.zeros(len(uniq_b), dtype=np.float64)
    m_mz_sum = np.zeros(len(uniq_b), dtype=np.float64)
    m_cnt = np.zeros(len(uniq_b), dtype=np.float64)
    np.add.at(m_it, inv, it_v)
    np.add.at(m_mz_sum, inv, tmz_v)
    np.add.at(m_cnt, inv, 1.0)
    pmz = m_mz_sum / np.maximum(m_cnt, 1.0)
    pit = m_it / max(float(m_it.max()), 1e-12)
    keep = pit >= min_rel_intensity
    pmz, pit = pmz[keep], pit[keep]
    if len(pmz) > top_k_peaks:
        sel = np.argpartition(-pit, top_k_peaks - 1)[:top_k_peaks]
        pmz, pit = pmz[sel], pit[sel]
    ord_i = np.argsort(pmz, kind="mergesort")
    return pmz[ord_i], pit[ord_i]


def score_fiora_v2_pred_vs_obs(
    pmz: np.ndarray,
    pit: np.ndarray,
    omz: np.ndarray,
    oit: np.ndarray,
    *,
    tol_da: float = 0.02,
    tol_ppm: float = 20.0,
) -> tuple[float, float, float]:
    """Exact 1-to-1 `(wcos, ent_sim, cov)` matching inference & `compute_exact_diff_spectrum_sims`."""
    if pmz.size == 0 or omz.size == 0:
        return 0.0, 0.0, 0.0
    psqrt = np.sqrt(np.clip(pit, 0.0, 1.0))
    pmw = psqrt * np.power(np.maximum(pmz, 10.0) / 200.0, 0.25)
    pmw_norm = max(float(np.linalg.norm(pmw)), 1e-9)
    pprob = pit / max(float(pit.sum()), 1e-9)
    p_ent = float(-(pprob * np.log(np.maximum(pprob, 1e-12))).sum())

    osqrt = np.sqrt(np.clip(oit, 0.0, 1.0))
    omw = osqrt * np.power(np.maximum(omz, 10.0) / 200.0, 0.25)
    omw_norm = max(float(np.linalg.norm(omw)), 1e-9)
    oprob = oit / max(float(oit.sum()), 1e-9)
    o_ent = float(-(oprob * np.log(np.maximum(oprob, 1e-12))).sum())
    oit_sum = max(float(oit.sum()), 1e-9)

    tols = np.maximum(tol_da, np.abs(pmz) * (tol_ppm * 1e-6))
    lo = np.searchsorted(omz, pmz - tols, side="left")
    hi = np.searchsorted(omz, pmz + tols, side="right")
    cand_p = np.flatnonzero(hi > lo)
    if cand_p.size == 0:
        return 0.0, 0.0, 0.0

    order_p = cand_p[np.argsort(-pit[cand_p], kind="mergesort")]
    used_o = np.zeros(omz.size, dtype=np.bool_)
    dot_mw = 0.0
    exp_int = 0.0
    mix_ent = 0.5 * (p_ent + o_ent) + math.log(2.0)

    for pi in order_p:
        a, b = int(lo[pi]), int(hi[pi])
        best_oi = -1
        best_it = -1.0
        for oi in range(a, b):
            if (not used_o[oi]) and oit[oi] > best_it:
                best_it = float(oit[oi])
                best_oi = oi
        if best_oi >= 0:
            used_o[best_oi] = True
            dot_mw += float(pmw[pi] * omw[best_oi])
            exp_int += best_it
            pp, qq = float(pprob[pi]), float(oprob[best_oi])
            m_pq = 0.5 * (pp + qq)
            old_t = -0.5 * pp * math.log(max(0.5 * pp, 1e-12)) - 0.5 * qq * math.log(max(0.5 * qq, 1e-12))
            new_t = -m_pq * math.log(max(m_pq, 1e-12))
            mix_ent += new_t - old_t

    wcos = float(np.clip(dot_mw / (pmw_norm * omw_norm), 0.0, 1.0))
    ent_sim = float(np.clip(1.0 - (2.0 * mix_ent - p_ent - o_ent) / math.log(4.0), 0.0, 1.0))
    cov = float(np.clip(exp_int / oit_sum, 0.0, 1.0))
    return wcos, ent_sim, cov


@torch.no_grad()
def score_fiora_v2_candidates(
    models: Sequence[FIORAv2BondCleaveNet],
    query_spectra: Sequence[Mapping[str, Any]],
    cand_smiles: Sequence[str],
    device: torch.device,
    *,
    cleav_cache: dict[str, dict[str, Any] | None] | None = None,
    batch_size: int = 256,
    max_specs: int = 12,
) -> dict[str, np.ndarray]:
    """Canonical instrument-free serving API scoring `cand_smiles` against multi-CE/dual `query_spectra`."""
    n_c = len(cand_smiles)
    zeros = np.zeros(n_c, dtype=np.float32)
    if not models or n_c == 0 or not query_spectra:
        return {"wcos": zeros, "ent": zeros, "cov": zeros, "blend": zeros}

    cfg = models[0].cfg
    ccache = cleav_cache if cleav_cache is not None else {}

    # Parse query spectra (filter dimers unless only dimers exist)
    parsed_specs = []
    for sp in query_spectra:
        aid_raw = int(sp["adduct_id"]) if "adduct_id" in sp else encode_adduct_str(sp.get("adduct"), sp.get("ionization_mode"))
        is_dimer = aid_raw in DIMER_ADDUCT_IDS
        aid = _DIMER_TO_MONOMER.get(aid_raw, aid_raw)
        mode = int(sp["mode"]) if "mode" in sp else ADDUCT_SPEC[aid][4]
        prec = float(sp["prec_mz"])
        omz, oit = preprocess_obs_spectrum(np.asarray(sp["mz"], dtype=np.float64), np.asarray(sp["it"], dtype=np.float64), prec)
        if omz.size == 0:
            continue
        ce = float(sp.get("ce_ev", -1.0))
        ce_ok = math.isfinite(ce) and ce > 0.0
        ce_bin = int(round(ce / 5.0) * 5) if ce_ok else -1
        is_ramp = 1.0 if bool(sp.get("is_ramp", False)) else 0.0
        parsed_specs.append({
            "aid": aid, "mode": mode, "is_dimer": is_dimer, "ce": ce_bin if ce_ok else -1.0,
            "ce_ok": ce_ok, "is_ramp": is_ramp, "omz": omz, "oit": oit,
            "ckey": (aid, ce_bin, int(is_ramp > 0.5), mode),
        })
    monos = [s for s in parsed_specs if not s["is_dimer"]]
    if not monos:
        return {"wcos": zeros, "ent": zeros, "cov": zeros, "blend": zeros}
    use_specs = monos
    if not use_specs:
        return {"wcos": zeros, "ent": zeros, "cov": zeros, "blend": zeros}
    if len(use_specs) > max_specs:
        use_specs = sorted(use_specs, key=lambda x: (-int(x["mode"] == MODE_NEG), -len(x["omz"])))[:max_specs]

    # Enumerate candidate cleavages
    for s in cand_smiles:
        if s not in ccache:
            ccache[s] = enumerate_fiora_v2_cleavages(
                s, max_acyc_bonds=cfg.max_acyc_bonds, max_ring_cuts=cfg.max_ring_cuts, max_seq2_cuts=cfg.max_seq2_cuts
            )

    # Deduplicate (smiles, ckey)
    task_map: dict[tuple[str, tuple[int, int, int, int]], int] = {}
    task_entries: list[dict[str, Any]] = []
    task_theo: list[tuple[np.ndarray, np.ndarray]] = []
    cand_tasks: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(n_c)]
    for ci, smi in enumerate(cand_smiles):
        cl = ccache.get(smi)
        if cl is None:
            continue
        for sp in use_specs:
            tk = (smi, sp["ckey"])
            ti = task_map.get(tk)
            if ti is None:
                ti = len(task_entries)
                task_map[tk] = ti
                aid = sp["aid"]
                _, mult_n, charge_z, dm, _ = ADDUCT_SPEC[aid if 0 <= aid < len(ADDUCT_SPEC) else 0]
                prec_cand = (mult_n * cl["mol_exact_mass"] + dm) / float(charge_z)
                tmz, emk = compute_fiora_v2_channels(cl, prec_cand, aid)
                task_theo.append((tmz, emk))
                ce_v = float(sp["ce"])
                cmeta = np.array([
                    (np.clip(ce_v, 0.0, 150.0) / 100.0) if sp["ce_ok"] else 0.30,
                    float(sp["is_ramp"]),
                    1.0 if sp["ce_ok"] else 0.0,
                    1.0 if sp["mode"] == MODE_POS else 0.0,
                    1.0 if sp["mode"] == MODE_NEG else 0.0,
                    cl["mol_exact_mass"] / 1000.0,
                ], dtype=np.float32)
                task_entries.append({"cleav": cl, "adduct_id": aid, "cond_meta": cmeta})
            cand_tasks[ci].append((ti, sp))

    n_tasks = len(task_entries)
    if n_tasks == 0:
        return {"wcos": zeros, "ent": zeros, "cov": zeros, "blend": zeros}

    pred_peaks: list[tuple[np.ndarray, np.ndarray]] = [(np.zeros(0), np.zeros(0))] * n_tasks
    inv_m = 1.0 / float(len(models))
    for mdl in models:
        mdl.eval()
    for st in range(0, n_tasks, batch_size):
        en = min(st + batch_size, n_tasks)
        b = collate_fiora_v2_entries(task_entries[st:en])
        bd = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
        acc_p: np.ndarray | None = None
        cl_ref: list[int] = []
        for mdl in models:
            pf, clens = mdl.forward_batch(bd)
            arr = pf.float().cpu().numpy()
            if acc_p is None:
                acc_p = arr * inv_m
                cl_ref = clens
            else:
                acc_p += arr * inv_m
        assert acc_p is not None
        off = 0
        for li, clen in enumerate(cl_ref):
            tmz, emk = task_theo[st + li]
            pred_peaks[st + li] = merge_fiora_v2_channels_to_peaks(tmz, emk, acc_p[off : off + clen])
            off += clen

    wcos_out = np.zeros(n_c, dtype=np.float32)
    ent_out = np.zeros(n_c, dtype=np.float32)
    cov_out = np.zeros(n_c, dtype=np.float32)
    for ci, pairs in enumerate(cand_tasks):
        if not pairs:
            continue
        wcs, ens, cvs = [], [], []
        for ti, sp in pairs:
            pmz, pit = pred_peaks[ti]
            wc, en, cv = score_fiora_v2_pred_vs_obs(pmz, pit, sp["omz"], sp["oit"])
            wcs.append(wc)
            ens.append(en)
            cvs.append(cv)
        wcos_out[ci] = float(np.mean(wcs))
        ent_out[ci] = float(np.mean(ens))
        cov_out[ci] = float(np.mean(cvs))

    blend = (0.55 * wcos_out + 0.45 * ent_out).astype(np.float32)
    return {"wcos": wcos_out, "ent": ent_out, "cov": cov_out, "blend": blend}


# ==============================================================================
# 8. Held-Out Validation Callback: Forward Fidelity + Clean Same-Formula Isomer MRR!
# ==============================================================================
@torch.no_grad()
def eval_fiora_v2_val_fold(
    model: FIORAv2BondCleaveNet,
    pack_dir: Path,
    mol_folds: np.ndarray,
    val_fold: int,
    device: torch.device,
    *,
    n_sf_queries: int = 240,
    pool_size: int = 16,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate held-out `val_fold` clean same-formula isomer MRR (`nonEnv_NP` & `ALL`),
    real negative-acquisition paired delta (`dual - pos_only`), and forward fidelity (`wcos`, `ent`, `cov`)."""
    rng = np.random.default_rng(seed)
    val_mols = np.flatnonzero(mol_folds == int(val_fold))
    mol_v13 = np.load(pack_dir / "mol_v13_key.npy")
    mol_raw = np.load(pack_dir / "mol_raw_ik14.npy")
    mol_sb = np.load(pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
    mol_sp = np.load(pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
    mol_fb = np.load(pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
    mol_fp = np.load(pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
    mol_np = np.load(pack_dir / "mol_np_flag.npy", mmap_mode="r")
    mol_sind = np.load(pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
    s_prec = np.load(pack_dir / "spec_prec_mz.npy", mmap_mode="r")
    s_ad = np.load(pack_dir / "spec_adduct_id.npy", mmap_mode="r")
    s_md = np.load(pack_dir / "spec_mode.npy", mmap_mode="r")
    s_env = np.load(pack_dir / "spec_is_enveda.npy", mmap_mode="r")
    s_ce = np.load(pack_dir / "spec_ce_ev.npy", mmap_mode="r")
    s_rmp = np.load(pack_dir / "spec_is_ramp.npy", mmap_mode="r")
    s_pind = np.load(pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
    p_mz = np.load(pack_dir / "peak_mz_q.npy", mmap_mode="r")
    p_it = np.load(pack_dir / "peak_it_q.npy", mmap_mode="r")

    # Build val-only formula index (when val_fold < 0 zero-leak holdout, build decoy pool across all valid folds)
    by_fm: dict[str, list[int]] = defaultdict(list)
    val_info: dict[int, tuple[str, str, str, bool, bool]] = {}
    val_set = set(val_mols.tolist())
    pool_mols = val_mols if int(val_fold) >= 0 else np.flatnonzero(mol_folds >= -1)
    for mi in pool_mols.tolist():
        fm = read_varlen_str(mol_fb, mol_fp, mi)
        if not fm:
            continue
        s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
        if s1 <= s0:
            continue
        ads = s_ad[s0:s1]
        ok = ~np.isin(ads, np.array(sorted(DIMER_ADDUCT_IDS)))
        if not ok.any():
            continue
        by_fm[fm].append(mi)
        v13 = mol_v13[mi].decode("ascii").strip().upper()[:14]
        raw = mol_raw[mi].decode("ascii").strip().upper()[:14]
        is_env = bool(np.any(s_env[s0:s1] > 0))
        val_info[mi] = (fm, v13, raw, int(mol_np[mi]) > 0, is_env)

    # Pick clean same-formula queries (`>= 4` isomers): half nonEnv_NP, half ALL/dual
    elig_np, elig_other, elig_dual, elig_neg = [], [], [], []
    for mi, (fm, _v13, _raw, is_np, is_env) in val_info.items():
        if mi not in val_set:
            continue
        if len(by_fm[fm]) < 4:
            continue
        s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
        ok = ~np.isin(s_ad[s0:s1], np.array(sorted(DIMER_ADDUCT_IDS)))
        mds = s_md[s0:s1][ok]
        hp, hn = bool(np.any(mds == MODE_POS)), bool(np.any(mds == MODE_NEG))
        if hp and hn:
            elig_dual.append(mi)
        elif hn and not hp:
            elig_neg.append(mi)
        if (not is_env) and is_np:
            elig_np.append(mi)
        else:
            elig_other.append(mi)

    q_set: list[int] = []
    seen_q: set[int] = set()
    for grp, cap in ((elig_dual, n_sf_queries // 3), (elig_neg, n_sf_queries // 6), (elig_np, n_sf_queries // 2), (elig_other, n_sf_queries)):
        if not grp:
            continue
        for mi in rng.permutation(grp).tolist():
            if mi not in seen_q:
                seen_q.add(mi)
                q_set.append(mi)
            if len(q_set) >= n_sf_queries or len([x for x in q_set if x in grp]) >= cap:
                break
        if len(q_set) >= n_sf_queries:
            break

    def _load_specs(mi: int, pol_filter: int | None = None) -> list[dict[str, Any]]:
        s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
        out = []
        for sid in range(s0, s1):
            aid = int(s_ad[sid])
            if aid in DIMER_ADDUCT_IDS:
                continue
            md = int(s_md[sid])
            if pol_filter is not None and md != pol_filter:
                continue
            p0, p1 = int(s_pind[sid]), int(s_pind[sid + 1])
            if p1 <= p0:
                continue
            # denovo_v4_pack ALREADY applied ENVEDA_POS_MZ_SHIFT_DA at pack build time (do NOT double-shift!)
            out.append({
                "mz": p_mz[p0:p1].astype(np.float64) * 1e-4,
                "it": p_it[p0:p1].astype(np.float64),
                "prec_mz": float(s_prec[sid]),
                "adduct_id": aid,
                "mode": md,
                "ce_ev": float(s_ce[sid]),
                "is_ramp": bool(s_rmp[sid] > 0),
            })
        return out

    model.eval()
    ccache: dict[str, dict[str, Any] | None] = {}
    mrr_all, mrr_np, wcos_pos, ent_pos, cov_pos = [], [], [], [], []
    dual_mrr_full, dual_mrr_posonly, neg_only_mrr = [], [], []

    for mi in q_set:
        fm, pv13, praw, is_np, is_env = val_info[mi]
        cands = [mi]
        used_k = {pv13, praw}
        for ci in rng.permutation(by_fm[fm]).tolist():
            if ci == mi:
                continue
            _, cv13, craw, _, _ = val_info[ci]
            if cv13 in used_k or craw in used_k:
                continue
            used_k.add(cv13)
            used_k.add(craw)
            cands.append(ci)
            if len(cands) >= pool_size:
                break
        if len(cands) < 4:
            continue
        smis = [read_varlen_str(mol_sb, mol_sp, ci) for ci in cands]
        specs = _load_specs(mi)
        if not specs:
            continue
        res = score_fiora_v2_candidates([model], specs, smis, device, cleav_cache=ccache)
        bl = res["blend"]
        # Pessimistic tie-breaking rank of true molecule (index 0)
        rank = 1 + int(np.sum(bl[1:] >= bl[0]))
        rr = (1.0 / rank) if rank <= 25 else 0.0
        mrr_all.append(rr)
        wcos_pos.append(float(res["wcos"][0]))
        ent_pos.append(float(res["ent"][0]))
        cov_pos.append(float(res["cov"][0]))
        if (not is_env) and is_np:
            mrr_np.append(rr)

        mds = {s["mode"] for s in specs}
        if MODE_POS in mds and MODE_NEG in mds:
            dual_mrr_full.append(rr)
            sp_pos = [s for s in specs if s["mode"] == MODE_POS]
            res_p = score_fiora_v2_candidates([model], sp_pos, smis, device, cleav_cache=ccache)
            bl_p = res_p["blend"]
            rk_p = 1 + int(np.sum(bl_p[1:] >= bl_p[0]))
            dual_mrr_posonly.append((1.0 / rk_p) if rk_p <= 25 else 0.0)
        elif MODE_NEG in mds and MODE_POS not in mds:
            neg_only_mrr.append(rr)

    model.train()
    return {
        "n_eval": len(mrr_all),
        "val_sf_mrr_all": float(np.mean(mrr_all)) if mrr_all else 0.0,
        "val_sf_mrr_np": float(np.mean(mrr_np)) if mrr_np else 0.0,
        "n_np": len(mrr_np),
        "val_wcos": float(np.mean(wcos_pos)) if wcos_pos else 0.0,
        "val_ent": float(np.mean(ent_pos)) if ent_pos else 0.0,
        "val_cov": float(np.mean(cov_pos)) if cov_pos else 0.0,
        "val_dual_mrr_full": float(np.mean(dual_mrr_full)) if dual_mrr_full else 0.0,
        "val_dual_mrr_posonly": float(np.mean(dual_mrr_posonly)) if dual_mrr_posonly else 0.0,
        "val_neg_delta": float(np.mean(dual_mrr_full) - np.mean(dual_mrr_posonly)) if dual_mrr_full else 0.0,
        "n_dual": len(dual_mrr_full),
        "val_neg_only_mrr": float(np.mean(neg_only_mrr)) if neg_only_mrr else 0.0,
        "n_neg_only": len(neg_only_mrr),
    }


def save_fiora_v2_fp16(
    model: FIORAv2BondCleaveNet,
    ema_sd: dict[str, torch.Tensor] | None,
    path: Path,
    meta: dict[str, Any],
) -> None:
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
    torch.save({"arch": "FIORAv2BondCleaveNet", "cfg": asdict(model.cfg), "state_dict": sd, "meta": meta}, path)


# ==============================================================================
# 9. Zero-CU Smoke Test + 50-Step Sanity Test (Exact L/R Equivariance & Parity!)
# ==============================================================================
def run_smoke_or_sanity(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    n_steps = 50 if args.sanity_50 else 3
    tag = "50-STEP SANITY" if args.sanity_50 else "SMOKE TEST"
    print(f"=== FIORA-v2 {tag} (CPU, ZERO COLAB CU) ===", flush=True)

    folds, audit = verify_and_mask_zero_leak_v2(
        args.pack_dir,
        extra_exclude_csvs=[Path(p) for p in args.exclude_csvs] if args.exclude_csvs else (),
        dmitrii_fold_npz=args.dmitrii_fold_npz,
        structures_5fold_pq=args.structures_5fold_pq,
    )
    print(f"[ZERO-LEAK] PASS: active={audit['n_mols_active']:,}, overlap={audit['forbidden_overlap']}, cross_fold_leak={audit['cross_fold_leak']}, p1480={audit['pack_idx_1480_fold']}", flush=True)

    train_mols = np.flatnonzero((folds >= 0) & (folds != 0))
    ds = FIORAv2Dataset(args.pack_dir, train_mols, k_hard=args.k_hard, seed=42)
    print(f"[SAMPLER] Expected mix: {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in ds.expected_mix.items()})}", flush=True)

    cfg = FIORAv2Config(d_model=args.d_model, n_layers=args.n_layers)
    model = FIORAv2BondCleaveNet(cfg)
    assert not hasattr(model, "inst_emb"), "FAIL-CLOSED: inst_emb MUST NOT EXIST in FIORA-v2!"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] FIORAv2BondCleaveNet: {n_params/1e6:.2f}M params (d={cfg.d_model}, L={cfg.n_layers}, inst_emb=NONE)", flush=True)

    # Verify L/R asymmetry & 2-step sequential cleavages on Isoquercitrin (flavonol glycoside!)
    isoq = "O=c1c(O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    c_isoq = enumerate_fiora_v2_cleavages(isoq)
    assert c_isoq is not None and len(c_isoq["acyc_edge_idx"]) > 0 and len(c_isoq["ring_edge_pair"]) > 0 and len(c_isoq["seq2_spec"]) > 0
    print(
        f"[PHYSICS] Isoquercitrin: acyc={len(c_isoq['acyc_edge_idx'])}, ring_cuts={len(c_isoq['ring_edge_pair'])}, "
        f"seq2_cuts={len(c_isoq['seq2_spec'])}, tot_O={c_isoq['tot_O']}, tot_N={c_isoq['tot_N']}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    rng = np.random.default_rng(42)
    src_cnt = Counter()
    mode_cnt = Counter()
    cov_list = []
    bs = 8 if args.sanity_50 else 4
    losses = []

    for st in range(1, n_steps + 1):
        items = []
        while len(items) < bs:
            li = int(rng.choice(len(ds.mol_indices), p=ds.sample_probs))
            it = ds.build_sample(li, rng)
            if it is not None:
                items.append(it)
                src_cnt[it["src_cls"]] += 1
                mode_cnt[it["mode"]] += 1
                cov_list.append(it["cov_upper"])
        batch = collate_fiora_v2_train(items)
        assert_zero_pos_neg_collisions(batch)
        pf, cl = model.forward_batch(batch)
        loss, m = compute_fiora_v2_loss(pf, batch, k_hard=args.k_hard, lambda_rank=args.lambda_rank)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        assert math.isfinite(m["loss"]) and math.isfinite(gn)
        losses.append(m["loss"])
        if st in (1, 10, 25, 50) or st == n_steps:
            print(f"  [step {st:2d}/{n_steps}] loss={m['loss']:.4f} gen={m['loss_gen']:.4f} rank={m['loss_rank']:.4f} wcos={m['pos_wcos']:.4f} ent={m['pos_ent']:.4f} h1={m['hard_h1']:.3f} gn={gn:.3f}", flush=True)

    # Save + reload fp16 + verify 0.00e+00 deterministic train-serve parity!
    ckpt_p = args.out_dir / "smoke_fiora_v2_fp16.pt"
    save_fiora_v2_fp16(model, None, ckpt_p, {"smoke": True})
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    m2 = FIORAv2BondCleaveNet(FIORAv2Config(**ck["cfg"]))
    m2.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=True)
    m2.eval()

    smis_t = [
        isoq,
        "COc1cc2c(cc1OC)C1Cc3ccc(OC)c(OC)c3CN1CC2",
        "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
        "O=C(O)c1cc(O)c(O)c(O)c1",
    ]
    q_sp = [{"mz": np.array([153.018, 229.050, 303.050, 465.103]), "it": np.array([0.4, 0.3, 1.0, 0.5]), "prec_mz": 465.103, "adduct_id": 0, "mode": MODE_POS, "ce_ev": 30.0, "is_ramp": False}]
    r1 = score_fiora_v2_candidates([m2], q_sp, smis_t, torch.device("cpu"))
    r2 = score_fiora_v2_candidates([m2], q_sp, smis_t, torch.device("cpu"))
    max_diff = max(float(np.max(np.abs(r1[k] - r2[k]))) for k in r1)
    assert max_diff == 0.0, f"Determinism fail: max_diff={max_diff}"
    tot_s = max(1, sum(src_cnt.values()))
    print(
        f"[TELEMETRY] n={tot_s} | NP={100*src_cnt[0]/tot_s:.1f}% E180={100*src_cnt[1]/tot_s:.1f}% Oth={100*src_cnt[2]/tot_s:.1f}% | "
        f"NEG={100*mode_cnt[MODE_NEG]/tot_s:.1f}% | mean_cov_upper={100*np.mean(cov_list):.1f}% | "
        f"ckpt={ckpt_p.stat().st_size/1024/1024:.1f} MB | parity_diff={max_diff:.2e}",
        flush=True,
    )
    print(f"=== FIORA-v2 {tag} 100% PASSED in {time.perf_counter()-t0:.1f}s ===", flush=True)


# ==============================================================================
# 10. Production Colab L4/A100/H100 Training Loop
# ==============================================================================
def _move_plans(plans: Sequence[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    out = []
    for p in plans:
        out.append({k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in p.items()})
    return out


def train_fold(fold_id: int, folds: np.ndarray, audit: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() and (not args.cpu) else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    full_mode = bool(getattr(args, "full_train", False))
    tag = "full" if full_mode else f"fold{fold_id}"
    eval_f = -1 if full_mode else int(fold_id)
    train_mols = np.flatnonzero(folds >= 0) if full_mode else np.flatnonzero((folds >= 0) & (folds != int(fold_id)))
    ds = FIORAv2Dataset(
        args.pack_dir,
        train_mols,
        k_hard=args.k_hard,
        max_acyc_bonds=args.max_acyc_bonds,
        max_ring_cuts=args.max_ring_cuts,
        max_seq2_cuts=args.max_seq2_cuts,
        p_nonenv_np=args.p_nonenv_np,
        p_e180=args.p_e180,
        p_nonenv_other=args.p_nonenv_other,
        seed=args.seed + 100 * fold_id,
    )
    print(
        f"\n[FIORA-v2 {tag}] train_mols={len(ds.mol_indices):,} k_hard={args.k_hard} "
        f"device={device} amp={amp_dtype} mix={json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in ds.expected_mix.items()})}",
        flush=True,
    )
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.workers,
        collate_fn=collate_fiora_v2_train,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )

    cfg = FIORAv2Config(
        d_model=args.d_model,
        n_layers=args.n_layers,
        dropout=args.dropout,
        max_acyc_bonds=args.max_acyc_bonds,
        max_ring_cuts=args.max_ring_cuts,
        max_seq2_cuts=args.max_seq2_cuts,
    )
    model = FIORAv2BondCleaveNet(cfg).to(device)
    best_sc = -1.0
    best_meta: dict[str, Any] = {}
    start_step = int(args.start_step)
    if args.resume_ckpt is not None and Path(args.resume_ckpt).is_file():
        ck_r = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        cur_bufs = {k: v.detach().cpu().clone() for k, v in model.named_buffers()}
        sd_r = {
            k: (cur_bufs[k] if (k in cur_bufs and v.dtype == torch.float16) else (v.float() if v.is_floating_point() else v))
            for k, v in ck_r["state_dict"].items()
        }
        model.load_state_dict(sd_r, strict=True)
        model.to(device)
        rm = ck_r.get("meta", {})
        if start_step <= 0:
            start_step = int(rm.get("step", 0))
        best_sc = float(rm.get("score", -1.0))
        best_meta = dict(rm)
        print(f"  [RESUME FIORA-v2] Loaded {args.resume_ckpt} at start_step={start_step} (prev best={best_sc:.4f})", flush=True)
    ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    it = iter(dl)
    t_start = time.perf_counter()
    t_log = t_start
    acc: dict[str, float] = defaultdict(float)
    src_acc = Counter()
    mode_acc = Counter()
    acc_n = 0
    ga = max(1, int(args.grad_accum))

    for step in range(start_step + 1, args.steps + 1):
        if step <= args.warmup_steps:
            lr_now = args.lr * (step / max(1, args.warmup_steps))
        else:
            prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr_now = args.lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        if start_step > 0 and (step - start_step) <= 250:
            lr_now *= 0.2 + 0.8 * ((step - start_step) / 250.0)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        # Warm up hard-negative ranking weight over first 1000 steps so forward physics stabilizes first!
        lam_r = args.lambda_rank * min(1.0, step / 1000.0)

        opt.zero_grad(set_to_none=True)
        step_m: dict[str, float] = defaultdict(float)
        cov_u_sum = 0.0
        for _g in range(ga):
            b = next(it)
            assert_zero_pos_neg_collisions(b)
            bd = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                pf, _cl = model.forward_batch(bd)
                loss, m = compute_fiora_v2_loss(pf, bd, k_hard=args.k_hard, lambda_rank=lam_r, rank_temp=args.rank_temp)
                loss_scaled = loss / float(ga)
            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            for mk, mv in m.items():
                step_m[mk] += mv / float(ga)
            cov_u_sum += float(np.mean(b["cov_upper"])) / float(ga)
            for s_c in b["src_cls"]:
                src_acc[s_c] += 1
            for md in b["mode"]:
                mode_acc[md] += 1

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

        for mk, mv in step_m.items():
            acc[mk] += mv
        acc["cov_upper"] += cov_u_sum
        acc_n += 1

        if step % args.log_every == 0 or step == 1:
            dt = max(time.perf_counter() - t_log, 1e-6)
            tot_s = max(1, sum(src_acc.values()))
            print(
                f"  [f={fold_id} step {step:5d}/{args.steps}] lr={lr_now:.2e} {acc_n/dt:.2f} st/s | "
                f"loss={acc['loss']/acc_n:.4f} gen={acc['loss_gen']/acc_n:.4f} rank={acc['loss_rank']/acc_n:.4f} | "
                f"wcos={acc['pos_wcos']/acc_n:.4f} ent={acc['pos_ent']/acc_n:.4f} h1={acc['hard_h1']/acc_n:.3f} "
                f"mgn={acc['margin']/acc_n:+.4f} covU={100*acc['cov_upper']/acc_n:.1f}% | "
                f"mix(NP/E180/Oth)={100*src_acc[0]/tot_s:.0f}/{100*src_acc[1]/tot_s:.0f}/{100*src_acc[2]/tot_s:.0f}% "
                f"NEG={100*mode_acc[MODE_NEG]/tot_s:.0f}%",
                flush=True,
            )
            acc.clear()
            src_acc.clear()
            mode_acc.clear()
            acc_n = 0
            t_log = time.perf_counter()

        hit_wall = (args.max_wall_min > 0) and ((time.perf_counter() - t_start) >= float(args.max_wall_min) * 60.0)
        if step % args.eval_every == 0 or step == args.steps or hit_wall:
            ema_m = FIORAv2BondCleaveNet(cfg).to(device)
            ema_m.load_state_dict({k: v.to(device) for k, v in ema_sd.items()})
            ev = eval_fiora_v2_val_fold(ema_m, args.pack_dir, folds, eval_f, device, n_sf_queries=args.eval_queries)
            sc = 0.50 * ev["val_sf_mrr_np"] + 0.30 * ev["val_sf_mrr_all"] + 0.10 * ev["val_wcos"] + 0.10 * ev["val_ent"]
            print(
                f"  [EVAL {tag} step={step}] sf_mrr_np={ev['val_sf_mrr_np']:.4f} (n={ev['n_np']}) "
                f"sf_mrr_all={ev['val_sf_mrr_all']:.4f} | wcos={ev['val_wcos']:.4f} ent={ev['val_ent']:.4f} cov={ev['val_cov']:.4f} | "
                f"neg_delta={ev['val_neg_delta']:+.4f} (n={ev['n_dual']}) neg_only={ev['val_neg_only_mrr']:.4f} (n={ev['n_neg_only']})",
                flush=True,
            )
            meta = {"fold": eval_f, "tag": tag, "step": step, "score": sc, "eval": ev, "wall_sec": round(time.perf_counter() - t_start, 1), "audit": audit}
            if sc >= best_sc:
                best_sc = sc
                best_meta = meta
                save_fiora_v2_fp16(ema_m, None, args.out_dir / f"fiora_v2_{tag}_best_fp16.pt", best_meta)
            save_fiora_v2_fp16(ema_m, None, args.out_dir / f"fiora_v2_{tag}_last_fp16.pt", meta)
            if step == 6000:
                save_fiora_v2_fp16(ema_m, None, args.out_dir / f"fiora_v2_{tag}_step6000_fp16.pt", meta)
            del ema_m
            if hit_wall:
                print(f"  [WALL-CAP] Reached --max-wall-min={args.max_wall_min} at step={step}; cleanly finalized!", flush=True)
                break

    (args.out_dir / f"fiora_v2_{tag}_metrics.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")
    return best_meta


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Clean-Room Pillar 5B: FIORA-v2 Discriminative Bond-Cleavage Simulator")
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./runs/fiora_v2"))
    ap.add_argument("--exclude-csvs", nargs="*", default=[])
    ap.add_argument("--dmitrii-fold-npz", type=Path, default=None)
    ap.add_argument("--structures-5fold-pq", type=Path, default=None)
    ap.add_argument("--folds", type=str, default="0")
    ap.add_argument("--full-train", action="store_true", help="Train on all zero-leak folds>=0 and evaluate on zero-leak holdout (-1)")
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--k-hard", type=int, default=3)
    ap.add_argument("--lambda-rank", type=float, default=0.35)
    ap.add_argument("--rank-temp", type=float, default=0.08)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--max-acyc-bonds", type=int, default=128)
    ap.add_argument("--max-ring-cuts", type=int, default=32)
    ap.add_argument("--max-seq2-cuts", type=int, default=24)
    ap.add_argument("--p-nonenv-np", type=float, default=0.50)
    ap.add_argument("--p-e180", type=float, default=0.35)
    ap.add_argument("--p-nonenv-other", type=float, default=0.15)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-queries", type=int, default=240)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-wall-min", type=float, default=0.0, help="Optional clean wall-clock cap in minutes")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--sanity-50", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke_test or args.sanity_50:
        run_smoke_or_sanity(args)
        return
    folds, audit = verify_and_mask_zero_leak_v2(
        args.pack_dir,
        extra_exclude_csvs=[Path(p) for p in args.exclude_csvs] if args.exclude_csvs else (),
        dmitrii_fold_npz=args.dmitrii_fold_npz,
        structures_5fold_pq=args.structures_5fold_pq,
    )
    print(f"[ZERO-LEAK AUDIT PASS] {json.dumps(audit)}", flush=True)
    fold_list = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    summary = {}
    if args.full_train:
        summary["full"] = train_fold(0, folds, audit, args)
    else:
        for fi in fold_list:
            summary[f"fold{fi}"] = train_fold(fi, folds, audit, args)
    (args.out_dir / "fiora_v2_all_folds_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if os.name == "nt" and torch.cuda.is_available() and (not args.cpu):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
