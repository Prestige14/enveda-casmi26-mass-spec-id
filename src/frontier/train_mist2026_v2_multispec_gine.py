#!/usr/bin/env python3
"""Clean-Room Pillar 5 Frontier Trainer: `MIST-2026-v2` Dual-Polarity Multi-CE
Exact-Mass Subformula Transformer + Hard-Isomer `Spec-GINE` + Coarse-to-Fine Dual Multi-FP.

100% Pure-MIT Clean-Room (Prize-Eligible):
  * Trained strictly on `denovo_v4_pack` (`411,824` real mols, `2,539,890` real spectra, `0` synthetic).
  * Fail-closed zero-leak exclusion (`0/833` forbidden keys incl. all `362` lockbox_half, `A_NP250`,
    `val_enveda_c3`, `UNSEEN_411K_5f` incl. `pack_idx=1480`), strict cross-fold `v13_key` & `raw_ik14`
    disjointness, and strict train-only hard-negative pools.

ALL 7 FORENSICALLY DIAGNOSED `MIST-2026 v1` FAILURE MODES FIXED:
  1. BUG #1 FIXED (Catastrophic Contrastive Poisoning): NEVER substitutes `g_pos` on failed negative
     graphs; resamples strictly valid same-formula / mass-bin negatives and HARD-ASSERTS
     `neg_v13_key != pos_v13_key` AND `neg_raw_ik14 != pos_raw_ik14` on EVERY training batch!
  2. BUG #2 FIXED (`w^2` Double-Weighting -> 77.8% E180 Gradient Skew): Clean molecule-level
     3-stratum source-balanced sampler (default `50% nonEnv_NP / 35% E180 / 15% nonEnv_other`,
     giant-cluster capped & polarity-boosted) with UNIFORM `1.0` loss weights (NO double-weighting!)
     and live batch-mix telemetry (`E180 / nonEnv_NP / nonEnv_other`, polarity, top adducts).
  3. BUG #3 FIXED (`inst_id == 1` E180 Synthetic Prior Shortcut): Removed `inst_emb` completely
     for 100% instrument-invariant spectral representations (in `denovo_v4_pack`, `inst_id == 1`
     was 99.3% E180 synthetics vs 0% `nonEnv_NP`; forcing `inst_id=0` on broken v1 nearly 3x'd A_NP250!).
  4. BUG #4 FIXED (Dimer Contamination + BPI Source Shortcut + Unstratified Sampling): Filters out
     all `[2M+*]` dimer adducts (`aid in {8, 9, 17, 21}` — 26.6% of E180 vs 0.0% of test!), drops
     noisy `bpi_log10` & 24-dim dataset-fingerprint `adduct_cov` from `mol_global`, and implements
     true polarity- & `(adduct, CE)`-stratified spectrum selection + view/polarity dropout augmentation.
  5. BUG #5 FIXED (`fp4263` Byte-Bitorder Bug): Unpacks `mol_fp4263_packed.npy` with `bitorder="little"`
     and `mol_fp10226_packed.npy` with `bitorder="big"` + startup 0-bit-error RDKit self-assertion!
  6. BUG #6 FIXED (Coarse 3.91 Da Fourier Limit + Sawtooth Discontinuity + Mass-Cheated Contrastive):
     18-scale exact-mass float32 Fourier basis (`1000 Da` down to `0.003 Da` resolving `CO` vs `C2H4`!),
     20-NL pairwise peak-diff attention bias, polarity-aware cross-spectrum fusion (`pos_h`, `neg_h`,
     `pos_h - neg_h`), Tanimoto-stratified `K_hard=8` hard same-formula negatives with dedicated
     mass-cheat-proof `loss_hard_nce`, and coarse-to-fine bit-folding calibrated Multi-FP supervision!
  7. BUG #7 FIXED (Validation Blindness): Proper Astra §4.5 validation callback every `2,000` steps
     reporting held-out `val_fold` clean same-formula isomer MRR (`nonEnv_NP` & `ALL`), real
     negative-acquisition paired delta (`MRR(dual) - MRR(pos_only)`), and authentic `NEG_ONLY` MRR,
     plus exact shared train-serve inference helper (`featurize_mol_spectra_v2` / `score_candidates_v2`).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

if "--smoke-test" in sys.argv or "--sanity-50" in sys.argv or "--cpu" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from torch.utils.data import DataLoader, IterableDataset

from ver30_common import (
    ADDUCT_SPEC,
    ATOM_FEAT_DIM,
    EDGE_FEAT_DIM,
    ISOTOPE_FEAT_DIM,
    MODE_NEG,
    MODE_POS,
    NUM_ADDUCTS,
    PEAK_RAW_DIM,
    collate_graphs,
    encode_adduct_str,
    extract_isotope_features,
    featurize_unclipped_peaks,
    implied_neutral_mass,
    read_varlen_str,
    smiles_to_graph,
)

RDLogger.DisableLog("rdApp.*")

# ==============================================================================
# 0. Constants, Monomer Filter, Bit-Exact Unpackers & Physics Tables
# ==============================================================================
FP4263_BITS: int = 4263
FP10226_BITS: int = 10226
N_ELEM10: int = 10
DIMER_ADDUCT_IDS: frozenset[int] = frozenset({8, 9, 17, 21})  # [2M+H]+, [2M+Na]+, [2M-H]-, [2M+CH2O2-H]-
SPEC_META_DIM_V2: int = 8    # prec/1000, nm/1000, ce/100, is_ramp, ce_ok, is_pos, is_neg, n_peaks/max_peaks
MOL_GLOBAL_DIM_V2: int = 12  # nm/1000, sin/cos(nm), sin/cos(kmd_nm), has_pos, has_neg, has_both, ce_min, ce_max, multi_ce, log1p(n)/3
ENVEDA_POS_MZ_SHIFT_DA: float = -0.00054857990907

# 18-scale smooth exact-mass Fourier wavelengths (Da): 1000 Da down to 0.003 Da!
# Eliminates sawtooth discontinuity at integer masses AND resolves 0.036 Da CO vs C2H4 subformulas!
MASS_FOURIER_WAVELENGTHS_DA: np.ndarray = np.array([
    1000.0, 500.0, 250.0, 100.0, 50.0, 20.0, 10.0, 5.0, 2.0,
    1.0, 0.5, 0.25, 0.10, 0.05, 0.025, 0.012, 0.006, 0.003,
], dtype=np.float32)

# 20 canonical NP pairwise peak-difference neutral losses (Da) for peak-to-peak attention bias
PAIRWISE_NL_20: np.ndarray = np.array([
    2.01565,    # H2
    14.01565,   # CH2
    15.02348,   # CH3
    17.02655,   # NH3
    18.01056,   # H2O
    26.01565,   # C2H2
    27.01090,   # HCN
    27.99491,   # CO
    28.03130,   # C2H4
    30.01056,   # CH2O
    32.02621,   # CH4O (MeOH)
    36.02113,   # 2 H2O
    42.01056,   # C2H2O (ketene/acetyl)
    43.98983,   # CO2
    46.00548,   # CH2O2 (formic)
    60.02113,   # C2H4O2 (acetic)
    68.06260,   # C5H8 (isoprene)
    132.04226,  # pentose
    146.05791,  # deoxyhexose / rhamnose
    162.05282,  # hexose / glucoside
], dtype=np.float32)

# Precomputed uint8 popcount LUT for ultra-fast packed-bit Tanimoto hard-isomer mining
_POPCNT_LUT: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.int16)


def unpack_fp4263(packed_row: np.ndarray) -> np.ndarray:
    """Bit-exact unpack of `mol_fp4263_packed.npy` (packed with `bitorder='little'`)."""
    return np.unpackbits(packed_row, bitorder="little")[:FP4263_BITS].astype(np.float32)


def unpack_fp10226(packed_row: np.ndarray) -> np.ndarray:
    """Bit-exact unpack of `mol_fp10226_packed.npy` (packed with `bitorder='big'`)."""
    return np.unpackbits(packed_row, bitorder="big")[:FP10226_BITS].astype(np.float32)


def verify_fp4263_bitorder_clean(pack_dir: Path, n_check: int = 5) -> None:
    """Fail-closed startup self-test verifying 0 bit error on `unpack_fp4263` vs fresh RDKit!"""
    sb = np.load(pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
    sp = np.load(pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
    fp4_p = np.load(pack_dir / "mol_fp4263_packed.npy", mmap_mode="r")
    g2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    g3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    ma = np.zeros(167, dtype=np.int8)
    for i in range(n_check):
        smi = read_varlen_str(sb, sp, i)
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"RDKit failed on pack_idx={i}"
        Chem.RemoveStereochemistry(mol)
        ref = np.zeros(FP4263_BITS, dtype=np.uint8)
        ref[:2048] = g2.GetFingerprintAsNumPy(mol)
        ref[2048:4096] = g3.GetFingerprintAsNumPy(mol)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), ma)
        ref[4096:] = (ma > 0).astype(np.uint8)
        got = unpack_fp4263(fp4_p[i]).astype(np.uint8)
        err = int(np.abs(ref.astype(np.int32) - got.astype(np.int32)).sum())
        if err != 0:
            raise RuntimeError(f"FAIL-CLOSED fp4263 BITORDER MISMATCH on pack_idx={i}: err={err} bits!")


# ==============================================================================
# 1. Fail-Closed Zero-Leak Exclusion Guard (0/833 Forbidden + pack_idx=1480 Mask!)
# ==============================================================================
def verify_and_mask_zero_leak_v2(
    pack_dir: Path,
    *,
    extra_exclude_csvs: Sequence[Path] = (),
    dmitrii_fold_npz: Path | None = None,
    structures_5fold_pq: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load `mol_fpnet_v9_folds.npy`, mask any forbidden key (incl. `pack_idx=1480`),
    and assert ZERO overlap with ALL forbidden eval sets + ZERO cross-fold `v13_key`/`raw_ik14` leak!

    NEVER prints or logs any lockbox structure labels.
    """
    pack_dir = Path(pack_dir)
    mol_v13 = np.load(pack_dir / "mol_v13_key.npy")
    mol_raw = np.load(pack_dir / "mol_raw_ik14.npy")
    mol_folds = np.load(pack_dir / "mol_fpnet_v9_folds.npy").astype(np.int8, copy=True)
    n_mols = len(mol_folds)
    assert len(mol_v13) == n_mols and len(mol_raw) == n_mols

    v13_strs = [k.decode("ascii").strip().upper()[:14] for k in mol_v13]
    raw_strs = [k.decode("ascii").strip().upper()[:14] for k in mol_raw]

    # Collect ALL forbidden eval keys (read-only key sets; NEVER inspect/print structure labels!)
    forbidden: set[str] = set()
    sources: dict[str, int] = {}

    for vname in ("val_np250_dev.npz", "val_enveda_c3.npz"):
        vp = pack_dir / vname
        if vp.is_file():
            zv = np.load(vp, allow_pickle=False)
            ks = {k.decode("ascii").strip().upper()[:14] for k in zv["mol_v13_key"]}
            ks |= {k.decode("ascii").strip().upper()[:14] for k in zv["mol_raw_ik14"]}
            forbidden |= ks
            sources[vname] = len(ks)

    if dmitrii_fold_npz is not None and structures_5fold_pq is not None:
        if Path(dmitrii_fold_npz).is_file() and Path(structures_5fold_pq).is_file():
            import pyarrow.parquet as pq
            zd = np.load(dmitrii_fold_npz, allow_pickle=False)
            is_np = np.asarray(zd["is_np250_panel"], dtype=np.bool_)
            s5_v13 = pq.read_table(structures_5fold_pq, columns=["v13_key"])["v13_key"].to_pylist()
            ks = {str(s5_v13[i]).strip().upper()[:14] for i in np.flatnonzero(is_np)}
            forbidden |= ks
            sources["dmitrii_is_np250_panel"] = len(ks)

    for ep in extra_exclude_csvs:
        ep = Path(ep)
        if not ep.is_file():
            raise FileNotFoundError(f"Requested --exclude-csvs path not found: {ep}")
        ks = set()
        with ep.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                for col in ("v13_key", "inchikey14", "ik14", "raw_ik14"):
                    v = (row.get(col) or "").strip().upper()[:14]
                    if len(v) == 14:
                        ks.add(v)
        forbidden |= ks
        sources[ep.name] = len(ks)

    # Explicitly mask known UNSEEN_411K conflict `pack_idx=1480` + any key matching `forbidden`
    n_newly_masked = 0
    if n_mols > 1480 and v13_strs[1480] == "PHDYQKJVCGRFFH" and mol_folds[1480] >= 0:
        mol_folds[1480] = np.int8(-1)
        n_newly_masked += 1

    for i in range(n_mols):
        if mol_folds[i] >= 0 and (v13_strs[i] in forbidden or raw_strs[i] in forbidden):
            mol_folds[i] = np.int8(-1)
            n_newly_masked += 1

    # Fail-closed verification AFTER masking
    active_mask = mol_folds >= 0
    active_keys = {v13_strs[i] for i in np.flatnonzero(active_mask)} | {raw_strs[i] for i in np.flatnonzero(active_mask)}
    overlap = active_keys & forbidden
    if overlap:
        raise RuntimeError(f"FAIL-CLOSED ZERO-LEAK VIOLATION: {len(overlap)} forbidden keys remain active!")

    # Strict cross-fold disjointness by BOTH `v13_key` AND `raw_ik14`
    fold_key_sets: list[set[str]] = []
    for fi in range(5):
        idxs = np.flatnonzero(mol_folds == fi)
        ks = {v13_strs[i] for i in idxs} | {raw_strs[i] for i in idxs}
        fold_key_sets.append(ks)
    cross_fold_leak = 0
    for i in range(5):
        for j in range(i + 1, 5):
            cross_fold_leak += len(fold_key_sets[i] & fold_key_sets[j])
    if cross_fold_leak > 0:
        raise RuntimeError(f"FAIL-CLOSED: {cross_fold_leak} cross-fold v13/raw_ik14 key leaks!")

    # Verify synthetic_spectra_count == 0
    man_p = pack_dir / "pack_manifest.json"
    syn_cnt = 0
    if man_p.is_file():
        man = json.loads(man_p.read_text(encoding="utf-8"))
        syn_cnt = int(man.get("synthetic_spectra_count", 0))
        if syn_cnt != 0:
            raise RuntimeError(f"FAIL-CLOSED CLEAN-ROOM VIOLATION: synthetic_spectra_count={syn_cnt} != 0!")

    audit = {
        "n_mols_total": int(n_mols),
        "n_mols_active": int(active_mask.sum()),
        "n_mols_masked": int((~active_mask).sum()),
        "n_newly_masked_forbidden": int(n_newly_masked),
        "pack_idx_1480_fold": int(mol_folds[1480]) if n_mols > 1480 else -99,
        "per_fold_counts": {str(fi): int((mol_folds == fi).sum()) for fi in range(5)},
        "cross_fold_leak": 0,
        "n_forbidden_checked": len(forbidden),
        "sources_checked": sources,
        "forbidden_overlap": 0,
        "synthetic_spectra_count": syn_cnt,
    }
    return mol_folds, audit


# ==============================================================================
# 2. Shared Train-Serve Spectrum Selector & Featurizer (Bit-Exact Parity!)
# ==============================================================================
def _ce_bucket(ce: float, is_ramp: bool) -> int:
    if is_ramp:
        return 3
    if (not math.isfinite(ce)) or ce <= 0.0:
        return 4
    if ce <= 22.0:
        return 0
    if ce <= 45.0:
        return 1
    return 2


def select_diverse_spectra_indices(
    adducts: Sequence[int],
    modes: Sequence[int],
    ces: Sequence[float],
    is_ramps: Sequence[bool],
    n_peaks: Sequence[int],
    *,
    max_specs: int = 12,
    rng: np.random.Generator | None = None,
    filter_dimers: bool = True,
    disable_neg_scans: bool = False,
    single_ce_ablation: bool = False,
) -> list[int]:
    """Stratified polarity- & `(adduct, CE_bucket)`-diverse spectrum selection up to `max_specs`.

    Guarantees BOTH positive and negative scans + low/mid/high CE coverage when available,
    eliminates `[2M+*]` dimer contamination, and supports deterministic serving (`rng=None`)
    or randomized training (`rng!=None`).
    """
    cand = []
    for idx in range(len(adducts)):
        aid = int(adducts[idx])
        md = int(modes[idx])
        if filter_dimers and aid in DIMER_ADDUCT_IDS:
            continue
        if disable_neg_scans and md == MODE_NEG:
            continue
        if int(n_peaks[idx]) <= 0:
            continue
        cand.append(idx)
    if not cand:
        return []

    if single_ce_ablation:
        # Keep only one CE per (mode, adduct), preferring mid-CE (~35 eV) or richest peaks
        by_ma: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx in cand:
            by_ma[(int(modes[idx]), int(adducts[idx]))].append(idx)
        cand = []
        for grp in by_ma.values():
            grp.sort(key=lambda i: (abs((float(ces[i]) if (math.isfinite(ces[i]) and ces[i] > 0) else 35.0) - 35.0), -int(n_peaks[i]), i))
            cand.append(grp[0])

    if len(cand) <= max_specs:
        if rng is None:
            cand.sort(key=lambda i: (int(modes[i]), int(adducts[i]), float(ces[i]) if math.isfinite(ces[i]) else -1.0, -int(n_peaks[i]), i))
        else:
            perm = rng.permutation(len(cand))
            cand = [cand[int(k)] for k in perm]
        return cand

    # Group by polarity first so minority polarity NEVER gets starved out of the 12-slot budget!
    pos_c = [i for i in cand if int(modes[i]) == MODE_POS]
    neg_c = [i for i in cand if int(modes[i]) == MODE_NEG]
    other_c = [i for i in cand if int(modes[i]) not in (MODE_POS, MODE_NEG)]

    def _stratified_pick(indices: list[int], budget: int) -> list[int]:
        if budget <= 0 or not indices:
            return []
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i in indices:
            bk = (int(adducts[i]), _ce_bucket(float(ces[i]), bool(is_ramps[i])))
            buckets[bk].append(i)
        bkeys = sorted(buckets.keys())
        for bk in bkeys:
            if rng is None:
                buckets[bk].sort(key=lambda i: (-int(n_peaks[i]), i))
            else:
                p = rng.permutation(len(buckets[bk]))
                buckets[bk] = [buckets[bk][int(k)] for k in p]
        if rng is not None:
            bkeys = [bkeys[int(k)] for k in rng.permutation(len(bkeys))]
        picked: list[int] = []
        while len(picked) < budget:
            progressed = False
            for bk in bkeys:
                if buckets[bk]:
                    picked.append(buckets[bk].pop(0))
                    progressed = True
                    if len(picked) >= budget:
                        break
            if not progressed:
                break
        return picked

    if pos_c and neg_c:
        # Allocate balanced polarity budget (up to half for each polarity, surplus goes to the other)
        half = max_specs // 2
        n_neg_b = min(len(neg_c), half)
        n_pos_b = min(len(pos_c), max_specs - n_neg_b)
        if n_pos_b + n_neg_b < max_specs:
            n_neg_b = min(len(neg_c), max_specs - n_pos_b)
        sel = _stratified_pick(pos_c, n_pos_b) + _stratified_pick(neg_c, n_neg_b)
    else:
        sel = _stratified_pick(pos_c + neg_c + other_c, max_specs)

    if len(sel) < max_specs and other_c:
        used = set(sel)
        rem = [i for i in other_c if i not in used]
        sel.extend(_stratified_pick(rem, max_specs - len(sel)))

    if rng is None:
        sel.sort(key=lambda i: (int(modes[i]), int(adducts[i]), float(ces[i]) if math.isfinite(ces[i]) else -1.0, -int(n_peaks[i]), i))
    return sel[:max_specs]


def featurize_mol_spectra_v2(
    spectra: Sequence[dict[str, Any]],
    *,
    max_specs: int = 12,
    max_peaks: int = 64,
    rng: np.random.Generator | None = None,
    augment: bool = False,
    filter_dimers: bool = True,
    disable_neg_scans: bool = False,
    single_ce_ablation: bool = False,
) -> dict[str, np.ndarray] | None:
    """SINGLE canonical train-serve featurizer for `MIST2026v2MultiSpecGINE` (`diff <= 1e-6` parity!).

    Each dict in `spectra` must contain:
      - `mz`:       `float32[N]` (already m/z-calibrated & quantized to 1e-4 Da)
      - `it`:       `float32[N]` (positive intensities)
      - `prec_mz`:  `float`
      - `adduct_id`: `int` (0..23)
      - `mode`:     `int` (`MODE_POS=1` or `MODE_NEG=0`)
      - `ce_ev`:    `float` (<=0 or NaN if unknown)
      - `is_ramp`:  `bool`
    """
    if not spectra:
        return None

    adducts = [int(s["adduct_id"]) for s in spectra]
    modes = [int(s["mode"]) for s in spectra]
    ces = [float(s["ce_ev"]) for s in spectra]
    is_ramps = [bool(s["is_ramp"]) for s in spectra]
    n_peaks_raw = [int(len(s["mz"])) for s in spectra]

    sel_idx = select_diverse_spectra_indices(
        adducts, modes, ces, is_ramps, n_peaks_raw,
        max_specs=max_specs,
        rng=rng if augment else None,
        filter_dimers=filter_dimers,
        disable_neg_scans=disable_neg_scans,
        single_ce_ablation=single_ce_ablation,
    )
    if not sel_idx:
        return None

    # Training-only modality-view augmentation so pos_only, neg_only, dual & low-scan-count queries stay calibrated!
    if augment and rng is not None and len(sel_idx) >= 2:
        sel_pos = [i for i in sel_idx if modes[i] == MODE_POS]
        sel_neg = [i for i in sel_idx if modes[i] == MODE_NEG]
        if sel_pos and sel_neg:
            u = float(rng.random())
            if u < 0.15:
                sel_idx = sel_pos
            elif u < 0.30:
                sel_idx = sel_neg
        if len(sel_idx) >= 3 and float(rng.random()) < 0.20:
            k_sub = int(rng.integers(1, min(4, len(sel_idx))))
            sel_idx = [sel_idx[int(k)] for k in rng.choice(len(sel_idx), size=k_sub, replace=False)]

    peaks = np.zeros((max_specs, max_peaks, PEAK_RAW_DIM), dtype=np.float32)
    peak_mzs = np.zeros((max_specs, max_peaks), dtype=np.float32)
    peak_lens = np.zeros((max_specs,), dtype=np.int64)
    spec_meta = np.zeros((max_specs, SPEC_META_DIM_V2), dtype=np.float32)
    iso_feats = np.zeros((max_specs, ISOTOPE_FEAT_DIM), dtype=np.float32)
    adduct_id = np.zeros((max_specs,), dtype=np.int64)
    spec_valid = np.zeros((max_specs,), dtype=np.bool_)

    nms: list[float] = []
    valid_ces: list[float] = []
    slot = 0

    for idx in sel_idx:
        if slot >= max_specs:
            break
        sp = spectra[idx]
        mz = np.asarray(sp["mz"], dtype=np.float32)
        it = np.asarray(sp["it"], dtype=np.float32)
        prec = float(sp["prec_mz"])
        aid = int(sp["adduct_id"])
        mode = int(sp["mode"])
        ce = float(sp["ce_ev"])
        is_ramp = 1.0 if bool(sp["is_ramp"]) else 0.0
        ce_ok = math.isfinite(ce) and ce > 0.0
        if (not math.isfinite(prec)) or prec <= 10.0 or mz.size == 0 or it.size == 0:
            continue

        # Training-only gentle fragment intensity jitter & low-intensity peak dropout (NEVER touches M0/M+1/M+2!)
        if augment and rng is not None and mz.size >= 4:
            it = it.copy()
            dm = mz - np.float32(prec)
            is_iso = (np.abs(dm) <= 0.025) | (np.abs(dm - 1.003355) <= 0.020) | (np.abs(dm - 2.002) <= 0.015)
            jit = rng.uniform(0.80, 1.25, size=it.shape).astype(np.float32)
            it = np.where(is_iso, it, it * jit)
            # Drop up to 8% non-base non-isotope fragments
            imax = float(it.max())
            if imax > 0.0:
                drop = (~is_iso) & (it < 0.35 * imax) & (rng.random(it.shape) < 0.08)
                if int((~drop).sum()) >= 2:
                    mz = mz[~drop]
                    it = it[~drop]

        iso = extract_isotope_features(mz, it, prec, mode)
        pk_f, pk_m, n_pk = featurize_unclipped_peaks(mz, it, prec, max_peaks)
        if n_pk <= 0:
            continue

        nm = implied_neutral_mass(prec, aid)
        nms.append(nm)
        if ce_ok:
            valid_ces.append(float(np.clip(ce, 0.0, 150.0)))

        peaks[slot] = pk_f
        peak_mzs[slot] = pk_m
        peak_lens[slot] = n_pk
        iso_feats[slot] = iso
        adduct_id[slot] = aid
        spec_valid[slot] = True

        spec_meta[slot, 0] = prec / 1000.0
        spec_meta[slot, 1] = nm / 1000.0
        spec_meta[slot, 2] = (float(np.clip(ce, 0.0, 150.0)) / 100.0) if ce_ok else 0.0
        spec_meta[slot, 3] = is_ramp
        spec_meta[slot, 4] = 1.0 if ce_ok else 0.0
        spec_meta[slot, 5] = 1.0 if mode == MODE_POS else 0.0
        spec_meta[slot, 6] = 1.0 if mode == MODE_NEG else 0.0
        spec_meta[slot, 7] = float(n_pk) / float(max_peaks)
        slot += 1

    if slot == 0:
        return None

    # Clean, domain-invariant 12-dim physics-only mol_global (ZERO inst_id, ZERO BPI, ZERO adduct-cov shortcut!)
    mol_global = np.zeros((MOL_GLOBAL_DIM_V2,), dtype=np.float32)
    med_nm = float(np.median(nms)) if nms else 0.0
    kmd_nm = med_nm * (14.0 / 14.01565)
    has_pos = 1.0 if (spec_meta[:, 5].sum() > 0.0) else 0.0
    has_neg = 1.0 if (spec_meta[:, 6].sum() > 0.0) else 0.0
    ce_min = (min(valid_ces) / 100.0) if valid_ces else 0.0
    ce_max = (max(valid_ces) / 100.0) if valid_ces else 0.0
    has_multi_ce = 1.0 if (len(valid_ces) >= 2 and (max(valid_ces) - min(valid_ces)) >= 10.0) else 0.0

    mol_global[0] = med_nm / 1000.0
    mol_global[1] = math.sin(2.0 * math.pi * (med_nm % 1.0))
    mol_global[2] = math.cos(2.0 * math.pi * (med_nm % 1.0))
    mol_global[3] = math.sin(2.0 * math.pi * (kmd_nm % 1.0))
    mol_global[4] = math.cos(2.0 * math.pi * (kmd_nm % 1.0))
    mol_global[5] = has_pos
    mol_global[6] = has_neg
    mol_global[7] = has_pos * has_neg
    mol_global[8] = ce_min
    mol_global[9] = ce_max
    mol_global[10] = has_multi_ce
    mol_global[11] = math.log1p(float(slot)) / 3.0

    return {
        "peaks": peaks,
        "peak_mzs": peak_mzs,
        "peak_lens": peak_lens,
        "spec_meta": spec_meta,
        "iso_feats": iso_feats,
        "adduct_id": adduct_id,
        "spec_valid": spec_valid,
        "mol_global": mol_global,
    }


# ==============================================================================
# 3. Model Architecture (`MIST2026v2MultiSpecGINE` — Instrument-Invariant & Hi-Res)
# ==============================================================================
@dataclass
class MIST2026v2Config:
    d_model: int = 384
    n_heads: int = 8
    peak_layers: int = 4
    spec_layers: int = 3
    gine_layers: int = 6
    emb_dim: int = 512
    max_specs: int = 12
    max_peaks: int = 64
    dropout: float = 0.10
    fp4263_bits: int = FP4263_BITS
    fp10226_bits: int = FP10226_BITS
    init_temp_clip: float = 0.07
    init_temp_hard: float = 0.10
    hard_margin: float = 0.25


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, mult: float = 2.67, dropout: float = 0.10) -> None:
        super().__init__()
        hid = int(round(d_model * mult / 64.0)) * 64
        self.w12 = nn.Linear(d_model, 2 * hid, bias=False)
        self.w3 = nn.Linear(hid, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class PairwiseBiasAttnLayer(nn.Module):
    """Pre-norm Multi-Head Self-Attention with additive pairwise neutral-loss attention bias (bf16-safe)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.10) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_pad_mask: torch.Tensor,
        pair_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n, l, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(n, l, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_mask = None
        if pair_bias is not None:
            attn_mask = pair_bias.to(dtype=q.dtype)
        if key_pad_mask is not None:
            pm = key_pad_mask[:, None, None, :].to(dtype=q.dtype) * (-1e4)
            attn_mask = pm if attn_mask is None else (attn_mask + pm)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(n, l, d)
        x = x + self.drop(self.proj(out))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class GINEConvPure(nn.Module):
    """Pure-PyTorch GINEConv layer (zero PyG dependency, bf16-safe)."""

    def __init__(self, d_model: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm = nn.LayerNorm(d_model)
        self.edge_upd = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.edge_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        e: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]
        msg = F.gelu(h[src] + e)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg.to(h.dtype))
        h_new = self.norm(h + self.mlp((1.0 + self.eps) * h + agg))
        e_new = self.edge_norm(e + self.edge_upd(torch.cat([h_new[src], h_new[dst], e], dim=-1)))
        return h_new, e_new


class SpecGINEEncoder(nn.Module):
    """6-layer GINE + Virtual Node + bf16-safe fp32 Multi-Scale Attentive Graph Readout -> 512-d."""

    def __init__(self, cfg: MIST2026v2Config) -> None:
        super().__init__()
        d = cfg.d_model
        self.atom_in = nn.Sequential(nn.Linear(ATOM_FEAT_DIM, d), nn.LayerNorm(d), nn.GELU())
        self.edge_in = nn.Sequential(nn.Linear(EDGE_FEAT_DIM, d), nn.LayerNorm(d), nn.GELU())
        self.layers = nn.ModuleList([GINEConvPure(d, cfg.dropout) for _ in range(cfg.gine_layers)])
        self.vn_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, d))
            for _ in range(cfg.gine_layers - 1)
        ])
        self.vn_init = nn.Parameter(torch.zeros(1, d))
        self.attn_gate = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.head = nn.Sequential(
            nn.Linear(d * 3, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, cfg.emb_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        h = self.atom_in(x)
        e = self.edge_in(edge_attr)
        vn = self.vn_init.expand(num_graphs, -1)
        counts = torch.zeros(num_graphs, 1, device=h.device, dtype=h.dtype)
        counts.index_add_(0, batch, torch.ones((h.shape[0], 1), device=h.device, dtype=h.dtype))
        counts = counts.clamp(min=1.0)

        for li, conv in enumerate(self.layers):
            h = h + vn[batch]
            h, e = conv(h, edge_index, e)
            if li < len(self.vn_mlps):
                pool_sum = torch.zeros(num_graphs, h.shape[1], device=h.device, dtype=h.dtype)
                pool_sum.index_add_(0, batch, h)
                vn = vn + self.vn_mlps[li](vn + pool_sum / counts)

        # Pure fp32 readout (bf16-safe scatter_reduce + softmax!)
        h_f = h.float()
        gate_logits = self.attn_gate(h).squeeze(-1).float()
        gate_max = torch.full((num_graphs,), -1e4, device=h.device, dtype=torch.float32)
        gate_max.scatter_reduce_(0, batch, gate_logits, reduce="amax", include_self=True)
        w = torch.exp((gate_logits - gate_max[batch]).clamp(-20.0, 20.0))
        w_sum = torch.zeros(num_graphs, device=h.device, dtype=torch.float32)
        w_sum.index_add_(0, batch, w)
        w_norm = (w / w_sum[batch].clamp(min=1e-6)).unsqueeze(-1)

        attn_pool = torch.zeros(num_graphs, h.shape[1], device=h.device, dtype=torch.float32)
        attn_pool.index_add_(0, batch, h_f * w_norm)
        mean_pool = torch.zeros(num_graphs, h.shape[1], device=h.device, dtype=torch.float32)
        mean_pool.index_add_(0, batch, h_f)
        mean_pool = mean_pool / counts.float()

        g_feat = torch.cat([attn_pool, mean_pool, vn.float()], dim=-1)
        return F.normalize(self.head(g_feat).float(), dim=-1)


class CoarseToFineFPHead(nn.Module):
    """MIST-inspired Coarse-to-Fine multi-scale FP head (`coarse -> mid -> full` logits)."""

    def __init__(self, d_model: int, full_bits: int, mid_bits: int, coarse_bits: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.full_bits = full_bits
        self.mid_bits = mid_bits
        self.coarse_bits = coarse_bits
        hid = d_model * 2
        self.trunk = nn.Sequential(
            nn.Linear(d_model, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_full = nn.Linear(hid, full_bits)
        self.out_mid = nn.Linear(hid, mid_bits)
        self.out_coarse = nn.Linear(hid, coarse_bits)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.trunk(h)
        return self.out_full(z), self.out_mid(z), self.out_coarse(z)


class MIST2026v2MultiSpecGINE(nn.Module):
    """Instrument-Invariant, Exact-Mass High-Res Dual-Polarity Multi-CE Transformer + Hard-Isomer Spec-GINE."""

    def __init__(self, cfg: MIST2026v2Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.register_buffer("mass_wavelengths", torch.from_numpy(MASS_FOURIER_WAVELENGTHS_DA))
        self.register_buffer("pair_nl_centers", torch.from_numpy(PAIRWISE_NL_20))
        self.register_buffer("ce_freq", (2.0 ** torch.arange(6, dtype=torch.float32)) * math.pi)

        # Peak input: 44 raw + 2*18*2 (72 exact-mass mz+nl Fourier) + 2 smooth circular KMD = 118
        n_w = len(MASS_FOURIER_WAVELENGTHS_DA)
        peak_in_dim = PEAK_RAW_DIM + 4 * n_w + 2
        self.peak_proj = nn.Sequential(nn.Linear(peak_in_dim, d), nn.LayerNorm(d), nn.GELU())
        self.pair_nl_proj = nn.Linear(len(PAIRWISE_NL_20) + 2, cfg.n_heads, bias=False)

        # Instrument-INVARIANT spectrum conditioning (NO inst_emb!)
        self.spec_cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, d)
        self.spec_meta_proj = nn.Sequential(
            nn.Linear(SPEC_META_DIM_V2 + ISOTOPE_FEAT_DIM + 12, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        self.peak_encoder = nn.ModuleList([
            PairwiseBiasAttnLayer(d, cfg.n_heads, cfg.dropout)
            for _ in range(cfg.peak_layers)
        ])
        self.peak_norm = nn.LayerNorm(d)

        # Level-2 Cross-Spectrum Set-Attention + Explicit Dual-Polarity Fusion
        self.mol_cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.mol_global_proj = nn.Sequential(
            nn.Linear(MOL_GLOBAL_DIM_V2, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.spec_encoder = nn.ModuleList([
            PairwiseBiasAttnLayer(d, cfg.n_heads, cfg.dropout)
            for _ in range(cfg.spec_layers)
        ])
        self.spec_out_norm = nn.LayerNorm(d)
        self.mol_fuse = nn.Sequential(
            nn.Linear(d * 4, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
        )

        # Heads: Hard-Isomer Embedding + Coarse-to-Fine Dual Multi-FP + Element Count
        self.spec_emb_head = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, cfg.emb_dim),
        )
        self.fp4263_head = CoarseToFineFPHead(d, cfg.fp4263_bits, 1024, 256, cfg.dropout)
        self.fp10226_head = CoarseToFineFPHead(d, cfg.fp10226_bits, 2048, 512, cfg.dropout)
        self.elem10_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, N_ELEM10),
        )

        # Graph Branch (`Spec-GINE`)
        self.mol_encoder = SpecGINEEncoder(cfg)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / cfg.init_temp_clip), dtype=torch.float32))
        self.logit_scale_hard = nn.Parameter(torch.tensor(math.log(1.0 / cfg.init_temp_hard), dtype=torch.float32))

    def _highres_mass_fourier(self, mz_da: torch.Tensor, nl_da: torch.Tensor) -> torch.Tensor:
        """Compute exact float32 multi-scale Fourier features (`1000 Da -> 0.003 Da`) + circular KMD."""
        # Always run remainder & trig in float32 so bf16 NEVER destroys sub-0.01 Da exact-mass phase!
        mz_f = mz_da.float()
        nl_f = nl_da.float().clamp(-5.0, 2000.0)
        wl = self.mass_wavelengths.float()  # [18]
        ang_mz = (torch.remainder(mz_f.unsqueeze(-1), wl) / wl) * (2.0 * math.pi)
        ang_nl = (torch.remainder(nl_f.unsqueeze(-1), wl) / wl) * (2.0 * math.pi)
        kmd_ang = (torch.remainder(mz_f * (14.0 / 14.01565), 1.0)) * (2.0 * math.pi)
        return torch.cat([
            ang_mz.sin(), ang_mz.cos(),
            ang_nl.sin(), ang_nl.cos(),
            kmd_ang.sin().unsqueeze(-1), kmd_ang.cos().unsqueeze(-1),
        ], dim=-1)  # [BM, K, 4*18 + 2]

    def encode_spectra(
        self,
        peaks: torch.Tensor,          # [B, M, K, 44]
        peak_mzs: torch.Tensor,       # [B, M, K] exact Da
        peak_lens: torch.Tensor,      # [B, M]
        spec_meta: torch.Tensor,      # [B, M, 8]
        iso_feats: torch.Tensor,      # [B, M, 14]
        adduct_id: torch.Tensor,      # [B, M]
        spec_valid: torch.Tensor,     # [B, M] bool
        mol_global: torch.Tensor,     # [B, 12]
    ) -> dict[str, torch.Tensor]:
        b, m, k, _ = peaks.shape
        bm = b * m
        pk_flat = peaks.view(bm, k, -1)
        mz_flat = peak_mzs.view(bm, k)
        pl_flat = peak_lens.view(bm)
        ad_flat = adduct_id.view(bm).clamp(0, NUM_ADDUCTS - 1)
        sm_raw = spec_meta.view(bm, -1)
        prec_da = sm_raw[:, 0:1].float() * 1000.0
        nl_flat = prec_da - mz_flat.float()

        # High-resolution float32 Fourier peak representation (resolves CO vs C2H4 at 0.036 Da!)
        hr_f = self._highres_mass_fourier(mz_flat, nl_flat).to(dtype=pk_flat.dtype)
        # Zero Fourier features on padded peaks cleanly
        pk_valid = (torch.arange(k, device=peaks.device)[None, :] < pl_flat[:, None]).unsqueeze(-1)
        pk_aug = torch.cat([pk_flat, hr_f * pk_valid.to(pk_flat.dtype)], dim=-1)
        pk_tok = self.peak_proj(pk_aug)  # [BM, K, D]

        # CE Fourier conditioning into [SPEC_CLS] (NO inst_emb!)
        ce_ang = sm_raw[:, 2:3].float() * self.ce_freq[None, :]
        ce_f = torch.cat([ce_ang.sin(), ce_ang.cos()], dim=-1).to(dtype=sm_raw.dtype)
        sm_full = torch.cat([sm_raw, iso_feats.view(bm, -1), ce_f], dim=-1)
        cls_tok = (
            self.spec_cls.expand(bm, 1, -1)
            + self.adduct_emb(ad_flat).unsqueeze(1)
            + self.spec_meta_proj(sm_full).unsqueeze(1)
        )
        seq = torch.cat([cls_tok, pk_tok], dim=1)  # [BM, 1+K, D]

        pos_idx = torch.arange(k + 1, device=peaks.device)[None, :]
        pad_mask = pos_idx > pl_flat[:, None]  # [BM, 1+K]

        # Pairwise neutral-loss attention bias computed in float32 from exact Da peak_mzs!
        dm_signed = mz_flat.float().unsqueeze(2) - mz_flat.float().unsqueeze(1)  # [BM, K, K]
        dm_abs = dm_signed.abs()
        nl_rbf = torch.exp(-0.5 * ((dm_abs.unsqueeze(-1) - self.pair_nl_centers.float()) / 0.015) ** 2)
        prox = torch.exp(-dm_abs / 50.0).unsqueeze(-1)
        dir_f = torch.tanh(dm_signed / 200.0).unsqueeze(-1)
        # Zero pairwise bias whenever either endpoint peak is padded
        pair_valid = (pk_valid[:, :, 0].unsqueeze(2) & pk_valid[:, :, 0].unsqueeze(1)).unsqueeze(-1).float()
        pb_in = torch.cat([nl_rbf, prox, dir_f], dim=-1) * pair_valid
        pb_pk = self.pair_nl_proj(pb_in.to(dtype=self.pair_nl_proj.weight.dtype)).permute(0, 3, 1, 2)
        pair_bias = torch.zeros(bm, self.cfg.n_heads, k + 1, k + 1, device=peaks.device, dtype=pk_tok.dtype)
        pair_bias[:, :, 1:, 1:] = pb_pk.to(pk_tok.dtype)

        h = seq
        for layer in self.peak_encoder:
            h = layer(h, pad_mask, pair_bias)
        spec_h = self.peak_norm(h[:, 0]).view(b, m, -1)  # [B, M, D]

        # Level 2: Cross-Spectrum Set-Attention
        mol_tok = self.mol_cls.expand(b, 1, -1) + self.mol_global_proj(mol_global).unsqueeze(1)
        mol_seq = torch.cat([mol_tok, spec_h], dim=1)  # [B, 1+M, D]
        mol_pad = torch.cat(
            [torch.zeros((b, 1), dtype=torch.bool, device=peaks.device), ~spec_valid],
            dim=1,
        )
        mh = mol_seq
        for layer in self.spec_encoder:
            mh = layer(mh, mol_pad, None)
        mh = self.spec_out_norm(mh)

        # Explicit polarity-aware fusion: [MOL_CLS] + mean(pos specs) + mean(neg specs) + (pos - neg)*has_both
        cls_h = mh[:, 0]
        sp_toks = mh[:, 1:]  # [B, M, D]
        pos_w = (spec_valid & (spec_meta[:, :, 5] > 0.5)).to(dtype=sp_toks.dtype).unsqueeze(-1)
        neg_w = (spec_valid & (spec_meta[:, :, 6] > 0.5)).to(dtype=sp_toks.dtype).unsqueeze(-1)
        pos_cnt = pos_w.sum(dim=1)  # [B, 1]
        neg_cnt = neg_w.sum(dim=1)  # [B, 1]
        pos_h = (sp_toks * pos_w).sum(dim=1) / pos_cnt.clamp(min=1.0)
        neg_h = (sp_toks * neg_w).sum(dim=1) / neg_cnt.clamp(min=1.0)
        both_m = ((pos_cnt > 0.5) & (neg_cnt > 0.5)).to(dtype=sp_toks.dtype)
        mol_h = self.mol_fuse(torch.cat([cls_h, pos_h, neg_h, (pos_h - neg_h) * both_m], dim=-1))

        fp4_f, fp4_m, fp4_c = self.fp4263_head(mol_h)
        fp10_f, fp10_m, fp10_c = self.fp10226_head(mol_h)
        return {
            "z_spec": F.normalize(self.spec_emb_head(mol_h).float(), dim=-1),
            "fp4263_logits": fp4_f,
            "fp4263_mid_logits": fp4_m,
            "fp4263_coarse_logits": fp4_c,
            "fp10226_logits": fp10_f,
            "fp10226_mid_logits": fp10_m,
            "fp10226_coarse_logits": fp10_c,
            "elem10_pred": self.elem10_head(mol_h),
        }

    def encode_molecules(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        return self.mol_encoder(x, edge_index, edge_attr, batch, num_graphs)


# ==============================================================================
# 4. Rebalanced Loss Function (UNIFORM w=1.0, Hard-Isomer NCE + Coarse-to-Fine FP!)
# ==============================================================================
def _fold_fp_general(y: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Bitwise OR-folding (`amax`) from `y[B, D]` to `[B, target_dim]` (works for any `D`)."""
    b, d = y.shape
    if d == target_dim:
        return y
    rem = d % target_dim
    if rem != 0:
        y = F.pad(y, (0, target_dim - rem), value=0.0)
    factor = y.shape[1] // target_dim
    return y.view(b, factor, target_dim).amax(dim=1)


def compute_mist2026_v2_loss(
    model: MIST2026v2MultiSpecGINE,
    spec_out: dict[str, torch.Tensor],
    z_pos: torch.Tensor,           # [B, E]
    z_hard: torch.Tensor,          # [B, K_hard, E]
    fp4263_tgt: torch.Tensor,      # [B, 4263]
    fp10226_tgt: torch.Tensor,     # [B, 10226]
    elem10_tgt: torch.Tensor,      # [B, 10]
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pure uniform (`w=1.0`, NO double-weighting!) multi-task loss focused on:
      1. Mass-cheat-proof Hard-Isomer InfoNCE + Margin (`K_hard` same-formula isomers!)
      2. Moderate-weight Symmetric In-Batch InfoNCE (global embedding isotropy)
      3. Strong Calibrated Coarse-to-Fine Dual Multi-FP BCE + SoftTanimoto (`fp4263` + `fp10226`)
      4. Element count Smooth-L1 (isotope physics anchor)
    """
    z_spec = spec_out["z_spec"].float()
    z_pos = z_pos.float()
    z_hard = z_hard.float()
    b, k_hard, _ = z_hard.shape

    scale_clip = model.logit_scale.float().exp().clamp(1.0, 30.0)
    scale_hard = model.logit_scale_hard.float().exp().clamp(1.0, 30.0)

    # 1. Dedicated Mass-Cheat-Proof Hard Same-Formula Isomer InfoNCE ([pos, hard_1..K_hard])
    pos_cos = (z_spec * z_pos).sum(dim=-1)                        # [B]
    hard_cos = torch.einsum("be,bke->bk", z_spec, z_hard)         # [B, K_hard]
    logits_hard_only = torch.cat([pos_cos.unsqueeze(1), hard_cos], dim=1) * scale_hard  # [B, 1+K_hard]
    zeros_lbl = torch.zeros(b, dtype=torch.long, device=z_spec.device)
    loss_hard_nce = F.cross_entropy(logits_hard_only, zeros_lbl)

    # 2. Explicit Hard-Isomer Margin Loss (`hard_margin = 0.25`)
    hard_max = hard_cos.max(dim=-1).values
    loss_margin = F.relu(model.cfg.hard_margin - (pos_cos - hard_max)).mean()
    hard_acc1 = (pos_cos > hard_max).float().mean().item()

    # 3. Moderate-weight Global Symmetric In-Batch + Hard InfoNCE (embedding isotropy)
    sim_batch = (z_spec @ z_pos.T) * scale_clip                   # [B, B]
    logits_s2m = torch.cat([sim_batch, hard_cos * scale_clip], dim=1)
    labels = torch.arange(b, device=z_spec.device)
    loss_clip = 0.5 * (F.cross_entropy(logits_s2m, labels) + F.cross_entropy(sim_batch.T, labels))

    # 4. Calibrated Coarse-to-Fine Multi-FP Supervision (pure BCE dominance prevents logit overconfidence!)
    def c2f_fp_loss(
        lg_full: torch.Tensor,
        lg_mid: torch.Tensor,
        lg_coarse: torch.Tensor,
        tgt: torch.Tensor,
    ) -> tuple[torch.Tensor, float, float]:
        lg_f = lg_full.float()
        t_f = tgt.float()
        bce_f = F.binary_cross_entropy_with_logits(lg_f, t_f)
        bce_m = F.binary_cross_entropy_with_logits(lg_mid.float(), _fold_fp_general(t_f, lg_mid.shape[-1]))
        bce_c = F.binary_cross_entropy_with_logits(lg_coarse.float(), _fold_fp_general(t_f, lg_coarse.shape[-1]))
        p = torch.sigmoid(lg_f)
        inter = (p * t_f).sum(dim=-1)
        union = (p + t_f - p * t_f).sum(dim=-1).clamp(min=1.0)
        soft_tan = (inter / union).mean()
        # BCE dominates (~80% of FP loss) so per-bit log-likelihood scoring stays sharply calibrated!
        l_tot = 12.0 * bce_f + 3.0 * bce_m + 1.5 * bce_c + 0.50 * (1.0 - soft_tan)
        with torch.no_grad():
            pb = (lg_f > 0.0).float()
            btan = ((pb * t_f).sum(-1) / (pb + t_f - pb * t_f).sum(-1).clamp(min=1.0)).mean().item()
        return l_tot, float(bce_f.item()), float(btan)

    l_fp4, bce4, btan4 = c2f_fp_loss(
        spec_out["fp4263_logits"], spec_out["fp4263_mid_logits"], spec_out["fp4263_coarse_logits"], fp4263_tgt
    )
    l_fp10, bce10, btan10 = c2f_fp_loss(
        spec_out["fp10226_logits"], spec_out["fp10226_mid_logits"], spec_out["fp10226_coarse_logits"], fp10226_tgt
    )

    # 5. Element Count Physics Anchor
    l_elem = F.smooth_l1_loss(spec_out["elem10_pred"].float(), torch.log1p(elem10_tgt.float()))

    total = (
        1.00 * loss_hard_nce
        + 1.00 * loss_margin
        + 0.35 * loss_clip
        + 1.50 * l_fp4
        + 1.50 * l_fp10
        + 0.20 * l_elem
    )
    metrics = {
        "loss": float(total.item()),
        "hard_nce": float(loss_hard_nce.item()),
        "margin": float(loss_margin.item()),
        "clip": float(loss_clip.item()),
        "hard_acc1": float(hard_acc1),
        "bce4k": bce4,
        "bce10k": bce10,
        "btan4k": btan4,
        "btan10k": btan10,
        "elem": float(l_elem.item()),
        "pos_cos": float(pos_cos.mean().item()),
        "hard_max": float(hard_max.mean().item()),
    }
    return total, metrics


# ==============================================================================
# 5. Source-Balanced Zero-Collision Hard-Isomer Dataset (`MIST2026v2Dataset`)
# ==============================================================================
class MIST2026v2Dataset(IterableDataset):
    """Clean 3-stratum molecule-level source-balanced dataset with Tanimoto-stratified hard
    same-formula isomer mining and ZERO positive-as-negative collisions!"""

    def __init__(
        self,
        pack_dir: Path,
        mol_indices: np.ndarray,
        *,
        max_specs: int = 12,
        max_peaks: int = 64,
        k_hard: int = 8,
        p_nonenv_np: float = 0.50,
        p_e180: float = 0.35,
        p_nonenv_other: float = 0.15,
        neg_pol_boost: float = 1.50,
        e180_np_boost: float = 4.00,
        filter_dimers: bool = True,
        disable_neg_scans: bool = False,
        single_ce_ablation: bool = False,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.pack_dir = Path(pack_dir)
        self.max_specs = int(max_specs)
        self.max_peaks = int(max_peaks)
        self.k_hard = int(k_hard)
        self.filter_dimers = bool(filter_dimers)
        self.disable_neg_scans = bool(disable_neg_scans)
        self.single_ce_ablation = bool(single_ce_ablation)
        self.augment = bool(augment)
        self.seed = int(seed)

        # Memory-mapped pack arrays
        self.mol_v13_key = np.load(self.pack_dir / "mol_v13_key.npy")
        self.mol_raw_ik14 = np.load(self.pack_dir / "mol_raw_ik14.npy")
        self.mol_smiles_bytes = np.load(self.pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
        self.mol_smiles_ptr = np.load(self.pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
        self.mol_formula_bytes = np.load(self.pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
        self.mol_formula_ptr = np.load(self.pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
        self.mol_exact_mass = np.load(self.pack_dir / "mol_exact_mass.npy", mmap_mode="r")
        self.mol_np_flag = np.load(self.pack_dir / "mol_np_flag.npy", mmap_mode="r")
        self.mol_elem10 = np.load(self.pack_dir / "mol_elem10.npy", mmap_mode="r")
        self.mol_spec_indptr = np.load(self.pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
        self.mol_fp4263 = np.load(self.pack_dir / "mol_fp4263_packed.npy", mmap_mode="r")
        self.mol_fp10226 = np.load(self.pack_dir / "mol_fp10226_packed.npy", mmap_mode="r")

        self.spec_prec_mz = np.load(self.pack_dir / "spec_prec_mz.npy", mmap_mode="r")
        self.spec_adduct_id = np.load(self.pack_dir / "spec_adduct_id.npy", mmap_mode="r")
        self.spec_mode = np.load(self.pack_dir / "spec_mode.npy", mmap_mode="r")
        self.spec_is_enveda = np.load(self.pack_dir / "spec_is_enveda.npy", mmap_mode="r")
        self.spec_ce_ev = np.load(self.pack_dir / "spec_ce_ev.npy", mmap_mode="r")
        self.spec_is_ramp = np.load(self.pack_dir / "spec_is_ramp.npy", mmap_mode="r")
        self.spec_peak_indptr = np.load(self.pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
        self.peak_mz_q = np.load(self.pack_dir / "peak_mz_q.npy", mmap_mode="r")
        self.peak_it_q = np.load(self.pack_dir / "peak_it_q.npy", mmap_mode="r")

        # Keep strictly eligible molecules (must have >=1 valid monomer spectrum under current flags!)
        raw_mols = np.asarray(mol_indices, dtype=np.int32)
        kept: list[int] = []
        src_cls: list[int] = []   # 0 = nonEnv_NP, 1 = E180, 2 = nonEnv_other
        pol_cls: list[int] = []   # 0 = pos_only, 1 = neg_only, 2 = dual
        fms: list[str] = []
        is_np_list: list[bool] = []
        mass_list: list[float] = []

        dimer_arr = np.array(sorted(DIMER_ADDUCT_IDS), dtype=np.int64)
        for mi in raw_mols.tolist():
            s0, s1 = int(self.mol_spec_indptr[mi]), int(self.mol_spec_indptr[mi + 1])
            if s1 <= s0:
                continue
            ads = self.spec_adduct_id[s0:s1]
            mds = self.spec_mode[s0:s1]
            ok = np.ones(s1 - s0, dtype=np.bool_)
            if self.filter_dimers:
                ok &= ~np.isin(ads, dimer_arr)
            if self.disable_neg_scans:
                ok &= (mds != MODE_NEG)
            if not ok.any():
                continue
            has_p = bool(np.any(mds[ok] == MODE_POS))
            has_n = bool(np.any(mds[ok] == MODE_NEG))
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
        self.v13_map: dict[int, str] = {
            mi: self.mol_v13_key[mi].decode("ascii").strip().upper()[:14] for mi in kept
        }
        self.raw_map: dict[int, str] = {
            mi: self.mol_raw_ik14[mi].decode("ascii").strip().upper()[:14] for mi in kept
        }

        # Build same-formula & mass-bin hard-negative pools STRICTLY over train `self.mol_indices`!
        tmp_f: dict[str, list[int]] = defaultdict(list)
        tmp_m: dict[int, list[int]] = defaultdict(list)
        for mi, fm, mw in zip(kept, fms, mass_list):
            if fm:
                tmp_f[fm].append(mi)
            mb = int(round(mw * 20.0))  # 0.05 Da bins
            tmp_m[mb].append(mi)
        self.by_formula: dict[str, np.ndarray] = {k: np.array(v, dtype=np.int32) for k, v in tmp_f.items() if len(v) >= 2}
        self.by_mass_bin: dict[int, np.ndarray] = {k: np.array(v, dtype=np.int32) for k, v in tmp_m.items() if len(v) >= 2}
        fm_cnt = Counter(fms)

        # Clean 3-stratum molecule-level sampling probabilities (ZERO loss double-weighting!)
        stratum_targets = {0: float(p_nonenv_np), 1: float(p_e180), 2: float(p_nonenv_other)}
        probs = np.zeros(len(kept), dtype=np.float64)
        for s_id, target_p in stratum_targets.items():
            idxs = np.flatnonzero(self.src_cls == s_id)
            if len(idxs) == 0 or target_p <= 0.0:
                continue
            w = np.ones(len(idxs), dtype=np.float64)
            for k_rel, li in enumerate(idxs.tolist()):
                # Boost neg_only & dual polarity molecules cleanly inside each stratum
                if pol_cls[li] in (1, 2):
                    w[k_rel] *= float(neg_pol_boost)
                if s_id == 0:
                    # Cap giant combinatorial lipid/peptide formula buckets (>100 isomers) & extreme MW>850
                    fsz = fm_cnt[fms[li]]
                    if fsz > 50:
                        w[k_rel] /= math.sqrt(float(fsz) / 50.0)
                    if mass_list[li] > 850.0:
                        w[k_rel] *= 0.35
                elif s_id == 1:
                    # Upweight rare biological timsTOF NPs (1,586 mols) inside E180!
                    if is_np_list[li]:
                        w[k_rel] *= float(e180_np_boost)
            probs[idxs] = target_p * (w / w.sum())
        probs /= probs.sum()
        self.sample_probs = probs

        # Store theoretical expected mix for telemetry comparison
        self.expected_mix = {
            "nonEnv_NP": float(probs[self.src_cls == 0].sum()),
            "E180": float(probs[self.src_cls == 1].sum()),
            "nonEnv_other": float(probs[self.src_cls == 2].sum()),
            "pos_only": float(probs[self.pol_cls == 0].sum()),
            "neg_only": float(probs[self.pol_cls == 1].sum()),
            "dual": float(probs[self.pol_cls == 2].sum()),
            "n_eligible_mols": len(kept),
        }

        self._graph_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray] | None] = {}
        self._graph_cache_cap: int = 80000

    def _get_graph(self, mi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if mi in self._graph_cache:
            return self._graph_cache[mi]
        g = smiles_to_graph(read_varlen_str(self.mol_smiles_bytes, self.mol_smiles_ptr, mi))
        if len(self._graph_cache) >= self._graph_cache_cap:
            self._graph_cache.clear()
        self._graph_cache[mi] = g
        return g

    def _packed_fp4_tanimoto_batch(self, mi: int, cand_ids: list[int]) -> np.ndarray:
        """Ultra-fast packed-uint8 bit Tanimoto (`< 0.05 ms`) for hard regioisomer selection!"""
        a = self.mol_fp4263[mi]  # uint8[533]
        b = self.mol_fp4263[cand_ids]  # uint8[C, 533]
        inter = _POPCNT_LUT[np.bitwise_and(b, a[None, :])].sum(axis=1, dtype=np.float32)
        union = _POPCNT_LUT[np.bitwise_or(b, a[None, :])].sum(axis=1, dtype=np.float32)
        return inter / np.maximum(union, 1.0)

    def _mine_hard_isomers_valid(
        self,
        mi: int,
        rng: np.random.Generator,
    ) -> tuple[list[int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """Mine `K_hard` STRICTLY VALID distinct negative graphs (NEVER substitutes `g_pos`!)."""
        pos_v13 = self.v13_map[mi]
        pos_raw = self.raw_map[mi]
        chosen_ids: list[int] = []
        chosen_graphs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        seen_ids: set[int] = {mi}
        seen_keys: set[str] = {pos_v13, pos_raw}

        def _try_add(cand: int) -> bool:
            if cand in seen_ids:
                return False
            seen_ids.add(cand)
            cv13 = self.v13_map[cand]
            craw = self.raw_map[cand]
            if cv13 in seen_keys or craw in seen_keys:
                return False
            gh = self._get_graph(cand)
            if gh is None:
                return False
            seen_keys.add(cv13)
            seen_keys.add(craw)
            chosen_ids.append(cand)
            chosen_graphs.append(gh)
            return True

        # Stage 1: Exact same-formula pool with Tanimoto-stratified hard regioisomer mining!
        fm = read_varlen_str(self.mol_formula_bytes, self.mol_formula_ptr, mi)
        pool = self.by_formula.get(fm)
        if pool is not None and len(pool) > 1:
            if len(pool) > self.k_hard * 2:
                # Sample up to 32 candidates from same-formula pool -> pick half top-Tanimoto hard isomers + half random!
                n_draw = min(32, len(pool))
                draw_idx = rng.choice(len(pool), size=n_draw, replace=False)
                cands = [int(pool[int(k)]) for k in draw_idx if int(pool[int(k)]) != mi]
                if cands:
                    tans = self._packed_fp4_tanimoto_batch(mi, cands)
                    n_top = self.k_hard // 2
                    top_ord = np.argsort(-tans)
                    for ti in top_ord:
                        _try_add(cands[int(ti)])
                        if len(chosen_ids) >= n_top:
                            break
                    # Fill remaining from shuffled cands for structural diversity
                    for ci in rng.permutation(len(cands)):
                        _try_add(cands[int(ci)])
                        if len(chosen_ids) >= self.k_hard:
                            break
            else:
                for pi in rng.permutation(len(pool)):
                    _try_add(int(pool[int(pi)]))
                    if len(chosen_ids) >= self.k_hard:
                        break

        # Stage 2: Exact ±0.05 Da mass-bin pool fallback
        if len(chosen_ids) < self.k_hard:
            mb = int(round(float(self.mol_exact_mass[mi]) * 20.0))
            for delta_b in (0, -1, 1):
                mpool = self.by_mass_bin.get(mb + delta_b)
                if mpool is None or len(mpool) <= 1:
                    continue
                for _ in range(min(len(mpool) * 2, self.k_hard * 4)):
                    cand = int(mpool[int(rng.integers(0, len(mpool)))])
                    _try_add(cand)
                    if len(chosen_ids) >= self.k_hard:
                        break
                if len(chosen_ids) >= self.k_hard:
                    break

        # Stage 3: Guaranteed valid random train-pool fallback (NEVER `g_pos`!)
        attempts = 0
        while len(chosen_ids) < self.k_hard and attempts < 500:
            attempts += 1
            cand = int(self.mol_indices[int(rng.integers(0, len(self.mol_indices)))])
            _try_add(cand)

        if len(chosen_ids) != self.k_hard:
            raise RuntimeError(f"Failed to mine {self.k_hard} valid distinct negatives for mi={mi}!")
        return chosen_ids, chosen_graphs

    def _load_mol_spectra_dicts(self, mi: int) -> list[dict[str, Any]]:
        s0, s1 = int(self.mol_spec_indptr[mi]), int(self.mol_spec_indptr[mi + 1])
        out = []
        for sid in range(s0, s1):
            p0, p1 = int(self.spec_peak_indptr[sid]), int(self.spec_peak_indptr[sid + 1])
            if p1 <= p0:
                continue
            out.append({
                "mz": self.peak_mz_q[p0:p1].astype(np.float32) * np.float32(1e-4),
                "it": self.peak_it_q[p0:p1].astype(np.float32),
                "prec_mz": float(self.spec_prec_mz[sid]),
                "adduct_id": int(self.spec_adduct_id[sid]),
                "mode": int(self.spec_mode[sid]),
                "ce_ev": float(self.spec_ce_ev[sid]),
                "is_ramp": bool(self.spec_is_ramp[sid] > 0),
            })
        return out

    def build_sample(self, local_idx: int, rng: np.random.Generator) -> dict[str, Any] | None:
        mi = int(self.mol_indices[local_idx])
        g_pos = self._get_graph(mi)
        if g_pos is None:
            return None

        spec_dicts = self._load_mol_spectra_dicts(mi)
        feats = featurize_mol_spectra_v2(
            spec_dicts,
            max_specs=self.max_specs,
            max_peaks=self.max_peaks,
            rng=rng,
            augment=self.augment,
            filter_dimers=self.filter_dimers,
            disable_neg_scans=self.disable_neg_scans,
            single_ce_ablation=self.single_ce_ablation,
        )
        if feats is None:
            return None

        hard_ids, g_hards = self._mine_hard_isomers_valid(mi, rng)
        pos_v13 = self.v13_map[mi]
        pos_raw = self.raw_map[mi]
        neg_v13s = [self.v13_map[h] for h in hard_ids]
        neg_raws = [self.raw_map[h] for h in hard_ids]

        # Item-level fail-closed assertion (Bug #1 can NEVER happen silently!)
        for nv, nr in zip(neg_v13s, neg_raws):
            assert nv != pos_v13 and nr != pos_raw, f"BUG #1 COLLISION DETECTED: pos={pos_v13}/{pos_raw} neg={nv}/{nr}"

        # Compute actual observed polarity after augmentation for batch telemetry
        has_p = bool(feats["mol_global"][5] > 0.5)
        has_n = bool(feats["mol_global"][6] > 0.5)
        obs_pol = 2 if (has_p and has_n) else (1 if has_n else 0)

        return {
            **feats,
            "g_pos": g_pos,
            "g_hards": g_hards,
            "fp4263": unpack_fp4263(self.mol_fp4263[mi]),
            "fp10226": unpack_fp10226(self.mol_fp10226[mi]),
            "elem10": self.mol_elem10[mi].astype(np.float32),
            "pos_v13": pos_v13,
            "pos_raw": pos_raw,
            "neg_v13s": neg_v13s,
            "neg_raws": neg_raws,
            "src_cls": int(self.src_cls[local_idx]),
            "obs_pol": obs_pol,
        }

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + 10007 * wid + int(time.time() * 1000) % 997)
        n = len(self.mol_indices)
        while True:
            idxs = rng.choice(n, size=256, replace=True, p=self.sample_probs)
            for li in idxs:
                item = self.build_sample(int(li), rng)
                if item is not None:
                    yield item


def collate_mist2026_v2(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    g_pos_batch = collate_graphs([b["g_pos"] for b in batch])
    k_hard = len(batch[0]["g_hards"])
    flat_hards = [gh for b in batch for gh in b["g_hards"]]
    g_hard_batch = collate_graphs(flat_hards)
    return {
        "peaks": torch.from_numpy(np.stack([b["peaks"] for b in batch])),
        "peak_mzs": torch.from_numpy(np.stack([b["peak_mzs"] for b in batch])),
        "peak_lens": torch.from_numpy(np.stack([b["peak_lens"] for b in batch])),
        "spec_meta": torch.from_numpy(np.stack([b["spec_meta"] for b in batch])),
        "iso_feats": torch.from_numpy(np.stack([b["iso_feats"] for b in batch])),
        "adduct_id": torch.from_numpy(np.stack([b["adduct_id"] for b in batch])),
        "spec_valid": torch.from_numpy(np.stack([b["spec_valid"] for b in batch])),
        "mol_global": torch.from_numpy(np.stack([b["mol_global"] for b in batch])),
        "g_pos": g_pos_batch,
        "g_hard": g_hard_batch,
        "k_hard": k_hard,
        "fp4263": torch.from_numpy(np.stack([b["fp4263"] for b in batch])),
        "fp10226": torch.from_numpy(np.stack([b["fp10226"] for b in batch])),
        "elem10": torch.from_numpy(np.stack([b["elem10"] for b in batch])),
        "pos_v13": [b["pos_v13"] for b in batch],
        "pos_raw": [b["pos_raw"] for b in batch],
        "neg_v13s": [b["neg_v13s"] for b in batch],
        "neg_raws": [b["neg_raws"] for b in batch],
        "src_cls": [b["src_cls"] for b in batch],
        "obs_pol": [b["obs_pol"] for b in batch],
    }


def assert_zero_pos_neg_collisions(batch: dict[str, Any]) -> int:
    """Hard batch-level assertion verifying ZERO positive-as-negative collisions (`Bug #1` guard!)."""
    collisions = 0
    for pv, pr, nvs, nrs in zip(batch["pos_v13"], batch["pos_raw"], batch["neg_v13s"], batch["neg_raws"]):
        for nv, nr in zip(nvs, nrs):
            if nv == pv or nr == pr:
                collisions += 1
    if collisions > 0:
        raise RuntimeError(f"FAIL-CLOSED BUG #1 VIOLATION: {collisions} positive-as-negative collisions in batch!")
    return collisions


# ==============================================================================
# 6. Train-Serve Inference Helper (`score_candidates_v2` — Bit-Exact Parity!)
# ==============================================================================
def _fp_neg_bce(pred_logits: np.ndarray, cand_fp_u8: np.ndarray) -> np.ndarray:
    """Higher = better negative mean binary cross-entropy against binary candidate matrix `[N, B]`."""
    lg = np.clip(pred_logits.astype(np.float32), -15.0, 15.0)
    log_sig = -np.logaddexp(0.0, -lg)
    log_1msig = -np.logaddexp(0.0, lg)
    return ((cand_fp_u8.astype(np.float32) @ (log_sig - log_1msig)) + float(log_1msig.sum())) / float(len(lg))


def _zscore_1d(x: np.ndarray, clip: float = 4.0) -> np.ndarray:
    if len(x) < 2:
        return np.zeros_like(x, dtype=np.float32)
    sd = float(np.std(x))
    if sd <= 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - float(np.mean(x))) / sd, -clip, clip).astype(np.float32)


@torch.no_grad()
def score_candidates_v2(
    model: MIST2026v2MultiSpecGINE,
    query_spectra: Sequence[dict[str, Any]],
    cand_smiles: Sequence[str],
    cand_fp4263_u8: np.ndarray,
    cand_fp10226_u8: np.ndarray,
    device: torch.device,
    *,
    disable_neg_scans: bool = False,
    single_ce_ablation: bool = False,
) -> dict[str, np.ndarray]:
    """Canonical serving API sharing 100% identical `featurize_mol_spectra_v2` with training!"""
    model.eval()
    feats = featurize_mol_spectra_v2(
        query_spectra,
        max_specs=model.cfg.max_specs,
        max_peaks=model.cfg.max_peaks,
        rng=None,
        augment=False,
        filter_dimers=True,
        disable_neg_scans=disable_neg_scans,
        single_ce_ablation=single_ce_ablation,
    )
    n_c = len(cand_smiles)
    if feats is None or n_c == 0:
        z = np.zeros(n_c, dtype=np.float32)
        return {"gine_cos": z, "fp4k_bce": z, "fp10k_bce": z, "blend_z": z}

    so = model.encode_spectra(
        torch.from_numpy(feats["peaks"][None]).to(device),
        torch.from_numpy(feats["peak_mzs"][None]).to(device),
        torch.from_numpy(feats["peak_lens"][None]).to(device),
        torch.from_numpy(feats["spec_meta"][None]).to(device),
        torch.from_numpy(feats["iso_feats"][None]).to(device),
        torch.from_numpy(feats["adduct_id"][None]).to(device),
        torch.from_numpy(feats["spec_valid"][None]).to(device),
        torch.from_numpy(feats["mol_global"][None]).to(device),
    )
    z_spec = so["z_spec"][0].float().cpu().numpy()
    fp4_lg = so["fp4263_logits"][0].float().cpu().numpy()
    fp10_lg = so["fp10226_logits"][0].float().cpu().numpy()

    gs = [smiles_to_graph(s) for s in cand_smiles]
    valid_i = [i for i, g in enumerate(gs) if g is not None]
    gine_cos = np.full(n_c, -1.0, dtype=np.float32)
    if valid_i:
        gb = collate_graphs([gs[i] for i in valid_i])
        zm = model.encode_molecules(
            gb["x"].to(device), gb["edge_index"].to(device), gb["edge_attr"].to(device),
            gb["batch"].to(device), int(gb["num_graphs"]),
        ).float().cpu().numpy()
        gine_cos[valid_i] = (zm @ z_spec).astype(np.float32)

    fp4_bce = _fp_neg_bce(fp4_lg, cand_fp4263_u8).astype(np.float32)
    fp10_bce = _fp_neg_bce(fp10_lg, cand_fp10226_u8).astype(np.float32)
    blend_z = (0.40 * _zscore_1d(gine_cos) + 0.30 * _zscore_1d(fp4_bce) + 0.30 * _zscore_1d(fp10_bce)).astype(np.float32)
    return {
        "gine_cos": gine_cos,
        "fp4k_bce": fp4_bce,
        "fp10k_bce": fp10_bce,
        "blend_z": blend_z,
        "z_spec": z_spec,
        "fp4263_logits": fp4_lg,
        "fp10226_logits": fp10_lg,
    }


# ==============================================================================
# 7. Astra §4.5 Held-Out Validation Suite (Same-Formula MRR + Real Neg-Acq Delta!)
# ==============================================================================
class ValFoldBenchmarkV2:
    """Prebuilt strictly held-out `val_fold` benchmark for live evaluation every 2,000 steps:
      1. `sf_all` & `sf_nonenv_np` & `sf_e180`: clean same-formula hard-isomer MRR@25 (5..64 isomers/mol!)
      2. `dual_paired`: EXACT SAME dual-polarity molecules scored with `pos_only` vs `dual (pos+real neg)` ->
         measures exact real negative-acquisition paired delta `MRR(dual) - MRR(pos_only)`!
      3. `neg_only`: held-out molecules scored using ONLY real negative scans (`[M-H]-`/`[M+HCOO]-`/etc.)!
      4. `val_np250_dev` clean `bitorder='little'` FP-4263 Tier-1 MRR@25 (if present in `pack_dir`).
    """

    def __init__(
        self,
        pack_dir: Path,
        mol_folds: np.ndarray,
        val_fold: int,
        *,
        max_specs: int = 12,
        max_peaks: int = 64,
        n_sf_np: int = 128,
        n_sf_e180: int = 64,
        n_sf_oth: int = 64,
        n_dual_paired: int = 128,
        n_neg_only: int = 128,
        max_pool_size: int = 64,
        seed: int = 2026,
    ) -> None:
        self.pack_dir = Path(pack_dir)
        self.val_fold = int(val_fold)
        self.max_specs = int(max_specs)
        self.max_peaks = int(max_peaks)

        mol_smiles_b = np.load(self.pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
        mol_smiles_p = np.load(self.pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
        mol_fm_b = np.load(self.pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
        mol_fm_p = np.load(self.pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
        mol_np = np.load(self.pack_dir / "mol_np_flag.npy", mmap_mode="r")
        mol_mass = np.load(self.pack_dir / "mol_exact_mass.npy", mmap_mode="r")
        mol_spec_ind = np.load(self.pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
        mol_fp4 = np.load(self.pack_dir / "mol_fp4263_packed.npy", mmap_mode="r")
        mol_fp10 = np.load(self.pack_dir / "mol_fp10226_packed.npy", mmap_mode="r")

        spec_prec = np.load(self.pack_dir / "spec_prec_mz.npy", mmap_mode="r")
        spec_ad = np.load(self.pack_dir / "spec_adduct_id.npy", mmap_mode="r")
        spec_mode = np.load(self.pack_dir / "spec_mode.npy", mmap_mode="r")
        spec_env = np.load(self.pack_dir / "spec_is_enveda.npy", mmap_mode="r")
        spec_ce = np.load(self.pack_dir / "spec_ce_ev.npy", mmap_mode="r")
        spec_ramp = np.load(self.pack_dir / "spec_is_ramp.npy", mmap_mode="r")
        spec_pk_ind = np.load(self.pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
        peak_mz_q = np.load(self.pack_dir / "peak_mz_q.npy", mmap_mode="r")
        peak_it_q = np.load(self.pack_dir / "peak_it_q.npy", mmap_mode="r")

        val_mols = np.flatnonzero(mol_folds == val_fold)
        dimer_arr = np.array(sorted(DIMER_ADDUCT_IDS), dtype=np.int64)

        by_fm: dict[str, list[int]] = defaultdict(list)
        meta_by_mi: dict[int, tuple[int, bool, bool, float]] = {}  # src_cls, has_pos, has_neg, mass
        for mi in val_mols.tolist():
            s0, s1 = int(mol_spec_ind[mi]), int(mol_spec_ind[mi + 1])
            if s1 <= s0:
                continue
            ads = spec_ad[s0:s1]
            mon = ~np.isin(ads, dimer_arr)
            if not mon.any():
                continue
            mds = spec_mode[s0:s1][mon]
            hp = bool(np.any(mds == MODE_POS))
            hn = bool(np.any(mds == MODE_NEG))
            he = bool(np.any(spec_env[s0:s1] > 0))
            sc = 1 if he else (0 if int(mol_np[mi]) > 0 else 2)
            fm = read_varlen_str(mol_fm_b, mol_fm_p, mi)
            if fm:
                by_fm[fm].append(mi)
            meta_by_mi[mi] = (sc, hp, hn, float(mol_mass[mi]))

        # Eligible queries: >= 5 same-formula isomers inside val_fold (clean low-prior isomer difficulty!)
        rng = np.random.default_rng(seed + val_fold * 31)
        np_cands, e180_cands, oth_cands, dual_cands, neg_cands = [], [], [], [], []
        for fm, pool in by_fm.items():
            if len(pool) < 5 or len(pool) > 250:  # exclude degenerate 900-isomer combinatorial lipid clusters
                continue
            for mi in pool:
                sc, hp, hn, mw = meta_by_mi[mi]
                if sc == 0 and mw <= 850.0:
                    np_cands.append((mi, fm))
                elif sc == 1:
                    e180_cands.append((mi, fm))
                elif sc == 2:
                    oth_cands.append((mi, fm))
                if hp and hn and mw <= 850.0:
                    dual_cands.append((mi, fm, sc))
                if hn and mw <= 850.0:
                    neg_cands.append((mi, fm, sc))

        def _pick(lst: list, k: int) -> list:
            if len(lst) <= k:
                return list(lst)
            idx = rng.choice(len(lst), size=k, replace=False)
            return [lst[int(i)] for i in idx]

        # Prioritize non-E180 biological molecules in dual_paired & neg_only (50%+ non-E180!)
        dual_nonenv = [x for x in dual_cands if x[2] != 1]
        dual_env = [x for x in dual_cands if x[2] == 1]
        sel_dual = _pick(dual_nonenv, min(len(dual_nonenv), int(n_dual_paired * 0.65)))
        sel_dual += _pick(dual_env, max(0, n_dual_paired - len(sel_dual)))

        neg_nonenv = [x for x in neg_cands if x[2] != 1]
        neg_env = [x for x in neg_cands if x[2] == 1]
        sel_neg = _pick(neg_nonenv, min(len(neg_nonenv), int(n_neg_only * 0.65)))
        sel_neg += _pick(neg_env, max(0, n_neg_only - len(sel_neg)))

        sel_sf_np = _pick(np_cands, n_sf_np)
        sel_sf_e180 = _pick(e180_cands, n_sf_e180)
        sel_sf_oth = _pick(oth_cands, n_sf_oth)

        def _load_specs(mi: int, mode_filter: int | None = None) -> list[dict[str, Any]]:
            s0, s1 = int(mol_spec_ind[mi]), int(mol_spec_ind[mi + 1])
            out = []
            for sid in range(s0, s1):
                md = int(spec_mode[sid])
                if mode_filter is not None and md != mode_filter:
                    continue
                p0, p1 = int(spec_pk_ind[sid]), int(spec_pk_ind[sid + 1])
                if p1 <= p0:
                    continue
                out.append({
                    "mz": peak_mz_q[p0:p1].astype(np.float32) * np.float32(1e-4),
                    "it": peak_it_q[p0:p1].astype(np.float32),
                    "prec_mz": float(spec_prec[sid]),
                    "adduct_id": int(spec_ad[sid]),
                    "mode": md,
                    "ce_ev": float(spec_ce[sid]),
                    "is_ramp": bool(spec_ramp[sid] > 0),
                })
            return out

        def _make_pool(mi: int, fm: str) -> list[int]:
            pool = [x for x in by_fm[fm] if x != mi]
            if len(pool) > max_pool_size - 1:
                idx = rng.choice(len(pool), size=max_pool_size - 1, replace=False)
                pool = [pool[int(i)] for i in idx]
            return [mi] + pool  # index 0 is ALWAYS ground truth!

        # Build queries & collect all unique candidate molecules once
        self.sf_queries: list[dict[str, Any]] = []
        self.dual_queries: list[dict[str, Any]] = []
        self.neg_queries: list[dict[str, Any]] = []
        uniq_cands: set[int] = set()

        for grp, lst in (("nonEnv_NP", sel_sf_np), ("E180", sel_sf_e180), ("nonEnv_other", sel_sf_oth)):
            for mi, fm in lst:
                ft = featurize_mol_spectra_v2(_load_specs(mi), max_specs=max_specs, max_peaks=max_peaks, augment=False)
                if ft is None:
                    continue
                pl = _make_pool(mi, fm)
                uniq_cands.update(pl)
                self.sf_queries.append({"mi": mi, "grp": grp, "feats": ft, "pool": pl})

        for mi, fm, sc in sel_dual:
            ft_dual = featurize_mol_spectra_v2(_load_specs(mi), max_specs=max_specs, max_peaks=max_peaks, augment=False)
            ft_pos = featurize_mol_spectra_v2(_load_specs(mi, MODE_POS), max_specs=max_specs, max_peaks=max_peaks, augment=False)
            if ft_dual is None or ft_pos is None:
                continue
            pl = _make_pool(mi, fm)
            uniq_cands.update(pl)
            self.dual_queries.append({"mi": mi, "src_cls": sc, "feats_dual": ft_dual, "feats_pos": ft_pos, "pool": pl})

        for mi, fm, sc in sel_neg:
            ft_neg = featurize_mol_spectra_v2(_load_specs(mi, MODE_NEG), max_specs=max_specs, max_peaks=max_peaks, augment=False)
            if ft_neg is None:
                continue
            pl = _make_pool(mi, fm)
            uniq_cands.update(pl)
            self.neg_queries.append({"mi": mi, "src_cls": sc, "feats_neg": ft_neg, "pool": pl})

        # Precompute candidate graphs & bit-exact unpacked FPs once (huge speedup across evals!)
        self.cand_list: list[int] = sorted(uniq_cands)
        self.cand_to_pos: dict[int, int] = {mi: i for i, mi in enumerate(self.cand_list)}
        self.cand_graphs: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [
            smiles_to_graph(read_varlen_str(mol_smiles_b, mol_smiles_p, mi)) for mi in self.cand_list
        ]
        self.cand_fp4: np.ndarray = np.stack([unpack_fp4263(mol_fp4[mi]).astype(np.uint8) for mi in self.cand_list], axis=0)
        self.cand_fp10: np.ndarray = np.stack([unpack_fp10226(mol_fp10[mi]).astype(np.uint8) for mi in self.cand_list], axis=0)

    @torch.no_grad()
    def evaluate(self, model: MIST2026v2MultiSpecGINE, device: torch.device) -> dict[str, float]:
        model.eval()
        # 1. Encode all unique val candidate graphs once via Spec-GINE
        n_c = len(self.cand_list)
        z_cands = np.zeros((n_c, model.cfg.emb_dim), dtype=np.float32)
        valid_pos = [i for i, g in enumerate(self.cand_graphs) if g is not None]
        for i0 in range(0, len(valid_pos), 256):
            sl = valid_pos[i0 : i0 + 256]
            gb = collate_graphs([self.cand_graphs[i] for i in sl])
            zm = model.encode_molecules(
                gb["x"].to(device), gb["edge_index"].to(device), gb["edge_attr"].to(device),
                gb["batch"].to(device), int(gb["num_graphs"]),
            ).float().cpu().numpy()
            z_cands[sl] = zm

        def _encode_feats(f_list: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            zs, f4s, f10s = [], [], []
            for i0 in range(0, len(f_list), 32):
                ch = f_list[i0 : i0 + 32]
                out = model.encode_spectra(
                    torch.from_numpy(np.stack([x["peaks"] for x in ch])).to(device),
                    torch.from_numpy(np.stack([x["peak_mzs"] for x in ch])).to(device),
                    torch.from_numpy(np.stack([x["peak_lens"] for x in ch])).to(device),
                    torch.from_numpy(np.stack([x["spec_meta"] for x in ch])).to(device),
                    torch.from_numpy(np.stack([x["iso_feats"] for x in ch])).to(device),
                    torch.from_numpy(np.stack([x["adduct_id"] for x in ch])).to(device),
                    torch.from_numpy(np.stack([x["spec_valid"] for x in ch])).to(device),
                    torch.from_numpy(np.stack([x["mol_global"] for x in ch])).to(device),
                )
                zs.append(out["z_spec"].float().cpu().numpy())
                f4s.append(out["fp4263_logits"].float().cpu().numpy())
                f10s.append(out["fp10226_logits"].float().cpu().numpy())
            return np.concatenate(zs, 0), np.concatenate(f4s, 0), np.concatenate(f10s, 0)

        def _rank_pool(zq: np.ndarray, lg4: np.ndarray, lg10: np.ndarray, pool: list[int]) -> dict[str, float]:
            pidx = np.array([self.cand_to_pos[m] for m in pool], dtype=np.int64)
            s_g = z_cands[pidx] @ zq
            s_4 = _fp_neg_bce(lg4, self.cand_fp4[pidx])
            s_10 = _fp_neg_bce(lg10, self.cand_fp10[pidx])
            s_b = 0.40 * _zscore_1d(s_g) + 0.30 * _zscore_1d(s_4) + 0.30 * _zscore_1d(s_10)
            res = {}
            for k, sc in (("gine", s_g), ("fp4", s_4), ("fp10", s_10), ("blend", s_b)):
                rk = int(np.flatnonzero(np.argsort(-sc) == 0)[0]) + 1  # index 0 is ground truth!
                res[k] = 1.0 / rk if rk <= 25 else 0.0
                res[k + "_t1"] = 1.0 if rk == 1 else 0.0
            return res

        out_m: dict[str, float] = {}

        # A. Same-Formula Clean Isomer Panel
        if self.sf_queries:
            zs, f4, f10 = _encode_feats([q["feats"] for q in self.sf_queries])
            by_g: dict[str, list[dict[str, float]]] = defaultdict(list)
            all_r = []
            for i, q in enumerate(self.sf_queries):
                r = _rank_pool(zs[i], f4[i], f10[i], q["pool"])
                all_r.append(r)
                by_g[q["grp"]].append(r)
            for k in ("gine", "fp4", "fp10", "blend"):
                out_m[f"sf_all_{k}_mrr"] = float(np.mean([r[k] for r in all_r]))
            out_m["sf_all_blend_t1"] = float(np.mean([r["blend_t1"] for r in all_r]))
            for grp in ("nonEnv_NP", "E180", "nonEnv_other"):
                if by_g[grp]:
                    out_m[f"sf_{grp}_blend_mrr"] = float(np.mean([r["blend"] for r in by_g[grp]]))
                    out_m[f"sf_{grp}_gine_mrr"] = float(np.mean([r["gine"] for r in by_g[grp]]))
                    out_m[f"sf_{grp}_fp10_mrr"] = float(np.mean([r["fp10"] for r in by_g[grp]]))

        # B. Real Negative-Acquisition Paired Delta (DUAL vs POS_ONLY on exact same molecules!)
        if self.dual_queries:
            zd, f4d, f10d = _encode_feats([q["feats_dual"] for q in self.dual_queries])
            zp, f4p, f10p = _encode_feats([q["feats_pos"] for q in self.dual_queries])
            d_blend, d_gine, d_fp10 = [], [], []
            m_dual, m_pos = [], []
            wins = losses = 0
            for i, q in enumerate(self.dual_queries):
                rd = _rank_pool(zd[i], f4d[i], f10d[i], q["pool"])
                rp = _rank_pool(zp[i], f4p[i], f10p[i], q["pool"])
                m_dual.append(rd["blend"])
                m_pos.append(rp["blend"])
                db = rd["blend"] - rp["blend"]
                d_blend.append(db)
                d_gine.append(rd["gine"] - rp["gine"])
                d_fp10.append(rd["fp10"] - rp["fp10"])
                if db > 1e-6:
                    wins += 1
                elif db < -1e-6:
                    losses += 1
            out_m["dual_pos_only_mrr"] = float(np.mean(m_pos))
            out_m["dual_with_neg_mrr"] = float(np.mean(m_dual))
            out_m["neg_acq_delta_blend"] = float(np.mean(d_blend))
            out_m["neg_acq_delta_gine"] = float(np.mean(d_gine))
            out_m["neg_acq_delta_fp10"] = float(np.mean(d_fp10))
            out_m["neg_acq_wins"] = float(wins)
            out_m["neg_acq_losses"] = float(losses)

        # C. Authentic NEG_ONLY Same-Formula Panel
        if self.neg_queries:
            zn, f4n, f10n = _encode_feats([q["feats_neg"] for q in self.neg_queries])
            rn_all = [_rank_pool(zn[i], f4n[i], f10n[i], q["pool"]) for i, q in enumerate(self.neg_queries)]
            for k in ("gine", "fp4", "fp10", "blend"):
                out_m[f"neg_only_{k}_mrr"] = float(np.mean([r[k] for r in rn_all]))

        # D. Optional clean `val_np250_dev` Tier-1 FP-4263 MRR@25 (FIXED `bitorder='little'`!)
        vp = self.pack_dir / "val_np250_dev.npz"
        cp = self.pack_dir / "val_np250_tier1_fp4263_cache.npz"
        if vp.is_file() and cp.is_file():
            zv = np.load(vp, allow_pickle=False)
            zc = np.load(cp, allow_pickle=False)
            n_m = len(zv["mol_v13_key"])
            m_ind, p_ind = zv["mol_spec_indptr"], zv["spec_peak_indptr"]
            f_list = []
            valid_mi = []
            for mi in range(n_m):
                s0, s1 = int(m_ind[mi]), int(m_ind[mi + 1])
                sds = []
                for sid in range(s0, s1):
                    p0, p1 = int(p_ind[sid]), int(p_ind[sid + 1])
                    if p1 <= p0:
                        continue
                    sds.append({
                        "mz": zv["peak_mz_q"][p0:p1].astype(np.float32) * np.float32(1e-4),
                        "it": zv["peak_it_q"][p0:p1].astype(np.float32),
                        "prec_mz": float(zv["spec_prec_mz"][sid]),
                        "adduct_id": int(zv["spec_adduct_id"][sid]),
                        "mode": int(zv["spec_mode"][sid]),
                        "ce_ev": float(zv["spec_ce_ev"][sid]),
                        "is_ramp": bool(zv["spec_is_ramp"][sid] > 0),
                    })
                ft = featurize_mol_spectra_v2(sds, max_specs=self.max_specs, max_peaks=self.max_peaks, augment=False)
                if ft is not None:
                    f_list.append(ft)
                    valid_mi.append(mi)
            if f_list:
                _, f4_np, _ = _encode_feats(f_list)
                uniq_fp_clean = np.unpackbits(zc["uniq_fp_packed"], axis=1, bitorder="little")[:, :FP4263_BITS].astype(np.uint8)
                c_ind, c_u, c_true = zc["cand_indptr"], zc["cand_u_idx"], zc["cand_is_true"]
                mrr_bce, mrr_cos = [], []
                for out_i, mi in enumerate(valid_mi):
                    a, b_ = int(c_ind[mi]), int(c_ind[mi + 1])
                    tr = c_true[a:b_]
                    if b_ <= a or tr.sum() == 0:
                        continue
                    cfp = uniq_fp_clean[c_u[a:b_]]
                    sc_bce = _fp_neg_bce(f4_np[out_i], cfp)
                    p_prob = 1.0 / (1.0 + np.exp(-np.clip(f4_np[out_i], -15.0, 15.0)))
                    sc_cos = (cfp.astype(np.float32) @ p_prob) / (np.maximum(np.linalg.norm(cfp, axis=1), 1e-6) * max(float(np.linalg.norm(p_prob)), 1e-6))
                    for sc, arr in ((sc_bce, mrr_bce), (sc_cos, mrr_cos)):
                        rk = int(np.flatnonzero(tr[np.argsort(-sc)] > 0)[0]) + 1
                        arr.append(1.0 / rk if rk <= 25 else 0.0)
                out_m["np250_fp4k_clean_bce_mrr"] = float(np.mean(mrr_bce)) if mrr_bce else 0.0
                out_m["np250_fp4k_clean_cos_mrr"] = float(np.mean(mrr_cos)) if mrr_cos else 0.0

        # Composite checkpoint selection score (clean biological NP + overall SF + NEG_ONLY!)
        out_m["select_score"] = (
            0.50 * out_m.get("sf_nonEnv_NP_blend_mrr", 0.0)
            + 0.30 * out_m.get("sf_all_blend_mrr", 0.0)
            + 0.20 * out_m.get("neg_only_blend_mrr", 0.0)
        )
        model.train()
        return out_m


def save_fp16_ckpt_v2(
    model: MIST2026v2MultiSpecGINE,
    ema_sd: dict[str, torch.Tensor] | None,
    path: Path,
    meta: dict[str, Any],
) -> None:
    sd_src = ema_sd if ema_sd is not None else model.state_dict()
    buf_names = {k for k, _ in model.named_buffers()}
    sd_fp16 = {
        k: (
            v.detach().cpu().float() if k in buf_names
            else (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        )
        for k, v in sd_src.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "MIST2026v2MultiSpecGINE", "cfg": asdict(model.cfg), "state_dict": sd_fp16, "meta": meta}, path)


# ==============================================================================
# 8. Local CPU 50-Step Sanity Proof (Zero CU, Loss Drop + Parity + Zero-Leak!)
# ==============================================================================
def run_sanity_50(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    print("=== MIST-2026-v2 LOCAL 50-STEP SANITY PROOF (CPU, 0 COLAB CU) ===", flush=True)
    verify_fp4263_bitorder_clean(args.pack_dir)
    print("[BITORDER] PASS: fp4263 (bitorder='little') verified 0 bit error vs fresh RDKit!", flush=True)

    folds, audit = verify_and_mask_zero_leak_v2(
        args.pack_dir,
        extra_exclude_csvs=[Path(p) for p in args.exclude_csvs] if args.exclude_csvs else (),
        dmitrii_fold_npz=args.dmitrii_fold_npz,
        structures_5fold_pq=args.structures_5fold_pq,
    )
    print(f"[ZERO-LEAK] PASS: {json.dumps(audit)}", flush=True)
    assert audit["forbidden_overlap"] == 0 and audit["cross_fold_leak"] == 0 and audit["synthetic_spectra_count"] == 0
    v13_chk = np.load(args.pack_dir / "mol_v13_key.npy")
    ph_idx = np.flatnonzero(v13_chk == b"PHDYQKJVCGRFFH")
    assert len(ph_idx) == 0 or bool(np.all(folds[ph_idx] == -1))

    # Use 6,000 representative train molecules spanning all 3 strata (nonEnv_NP, E180, nonEnv_other)
    tr_all = np.flatnonzero((folds >= 0) & (folds != 0))
    rng_s = np.random.default_rng(42)
    tr_sub = np.sort(rng_s.choice(tr_all, size=min(12000, len(tr_all)), replace=False))
    ds = MIST2026v2Dataset(
        args.pack_dir,
        tr_sub,
        max_specs=args.max_specs,
        max_peaks=args.max_peaks,
        k_hard=args.k_hard,
        p_nonenv_np=args.p_nonenv_np,
        p_e180=args.p_e180,
        p_nonenv_other=args.p_nonenv_other,
        disable_neg_scans=args.disable_neg_scans,
        single_ce_ablation=args.single_ce_ablation,
        augment=True,
        seed=42,
    )
    print(f"[SAMPLER] Expected mix: {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in ds.expected_mix.items()})}", flush=True)

    cfg = MIST2026v2Config(
        d_model=args.d_model,
        n_heads=args.n_heads,
        peak_layers=args.peak_layers,
        spec_layers=args.spec_layers,
        gine_layers=args.gine_layers,
        max_specs=args.max_specs,
        max_peaks=args.max_peaks,
    )
    model = MIST2026v2MultiSpecGINE(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] MIST2026v2MultiSpecGINE: {n_params/1e6:.2f}M params (d={cfg.d_model}, L_pk={cfg.peak_layers}, L_sp={cfg.spec_layers}, L_gine={cfg.gine_layers})", flush=True)

    # Run 50 real optimization steps on CPU (batch_size=8 for ~30-60s turnaround on CPU!)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98))
    it = iter(DataLoader(ds, batch_size=args.sanity_batch_size, num_workers=0, collate_fn=collate_mist2026_v2))

    losses: list[float] = []
    total_collisions = 0
    src_cnt = Counter()
    pol_cnt = Counter()
    ad_cnt = Counter()
    dimer_seen = 0

    n_steps = int(args.sanity_steps)
    t_loop = time.perf_counter()
    for step in range(1, n_steps + 1):
        batch = next(it)
        total_collisions += assert_zero_pos_neg_collisions(batch)
        src_cnt.update(batch["src_cls"])
        pol_cnt.update(batch["obs_pol"])
        va = batch["adduct_id"][batch["spec_valid"]].tolist()
        ad_cnt.update(va)
        dimer_seen += sum(1 for a in va if a in DIMER_ADDUCT_IDS)

        opt.zero_grad(set_to_none=True)
        so = model.encode_spectra(
            batch["peaks"], batch["peak_mzs"], batch["peak_lens"],
            batch["spec_meta"], batch["iso_feats"], batch["adduct_id"],
            batch["spec_valid"], batch["mol_global"],
        )
        gp, gh = batch["g_pos"], batch["g_hard"]
        bsz = batch["peaks"].shape[0]
        zp = model.encode_molecules(gp["x"], gp["edge_index"], gp["edge_attr"], gp["batch"], int(gp["num_graphs"]))
        zh = model.encode_molecules(gh["x"], gh["edge_index"], gh["edge_attr"], gh["batch"], int(gh["num_graphs"])).view(bsz, batch["k_hard"], -1)
        loss, m = compute_mist2026_v2_loss(model, so, zp, zh, batch["fp4263"], batch["fp10226"], batch["elem10"])
        assert math.isfinite(m["loss"]), f"Non-finite loss at step {step}: {m}"
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        assert math.isfinite(gn), f"Non-finite grad_norm at step {step}: {gn}"
        opt.step()
        losses.append(m["loss"])
        if step in (1, 10, 25, n_steps):
            print(
                f"  [SANITY step {step:2d}/{n_steps}] loss={m['loss']:.4f} h_nce={m['hard_nce']:.3f} "
                f"h@1={m['hard_acc1']:.3f} bce4k={m['bce4k']:.4f} bce10k={m['bce10k']:.4f} gn={gn:.2f}",
                flush=True,
            )

    dt_loop = time.perf_counter() - t_loop
    first5 = float(np.mean(losses[:5]))
    last5 = float(np.mean(losses[-5:]))
    assert last5 < first5, f"Loss did not decrease! first5={first5:.4f} vs last5={last5:.4f}"
    assert total_collisions == 0 and dimer_seen == 0

    tot_s = max(1, sum(src_cnt.values()))
    tot_p = max(1, sum(pol_cnt.values()))
    print(
        f"[50-STEP PROOF] PASS ({dt_loop:.1f}s): loss {first5:.4f} -> {last5:.4f} (delta={last5-first5:+.4f}) | "
        f"collisions={total_collisions} | dimers_seen={dimer_seen}",
        flush=True,
    )
    print(
        f"  Observed batch mix (n={tot_s}): nonEnv_NP={100*src_cnt[0]/tot_s:.1f}% | "
        f"E180={100*src_cnt[1]/tot_s:.1f}% | nonEnv_oth={100*src_cnt[2]/tot_s:.1f}% | "
        f"pol: pos_only={100*pol_cnt[0]/tot_p:.1f}% neg_only={100*pol_cnt[1]/tot_p:.1f}% dual={100*pol_cnt[2]/tot_p:.1f}%",
        flush=True,
    )
    print(f"  Top monomer adducts: {[(ADDUCT_SPEC[a][0], c) for a, c in ad_cnt.most_common(6)]}", flush=True)

    # Exact train-serve inference parity check (`max_abs_diff <= 1e-5`!)
    model.eval()
    ds_det = MIST2026v2Dataset(args.pack_dir, tr_sub[:64], max_specs=cfg.max_specs, max_peaks=cfg.max_peaks, k_hard=args.k_hard, augment=False, seed=42)
    rng_p = np.random.default_rng(7)
    sample_item = None
    sample_li = 0
    for li in range(len(ds_det.mol_indices)):
        it_p = ds_det.build_sample(li, rng_p)
        if it_p is not None:
            sample_item = it_p
            sample_li = li
            break
    assert sample_item is not None
    mi_p = int(ds_det.mol_indices[sample_li])
    spec_dicts = ds_det._load_mol_spectra_dicts(mi_p)
    cand_smis = [read_varlen_str(ds_det.mol_smiles_bytes, ds_det.mol_smiles_ptr, mi_p)]
    cand_fp4 = np.stack([unpack_fp4263(ds_det.mol_fp4263[mi_p]).astype(np.uint8)], axis=0)
    cand_fp10 = np.stack([unpack_fp10226(ds_det.mol_fp10226[mi_p]).astype(np.uint8)], axis=0)
    with torch.no_grad():
        out_train_path = model.encode_spectra(
            torch.from_numpy(sample_item["peaks"][None]),
            torch.from_numpy(sample_item["peak_mzs"][None]),
            torch.from_numpy(sample_item["peak_lens"][None]),
            torch.from_numpy(sample_item["spec_meta"][None]),
            torch.from_numpy(sample_item["iso_feats"][None]),
            torch.from_numpy(sample_item["adduct_id"][None]),
            torch.from_numpy(sample_item["spec_valid"][None]),
            torch.from_numpy(sample_item["mol_global"][None]),
        )
    out_serve_path = score_candidates_v2(model, spec_dicts, cand_smis, cand_fp4, cand_fp10, torch.device("cpu"))
    diff_z = float(np.abs(out_train_path["z_spec"][0].numpy() - out_serve_path["z_spec"]).max())
    diff_f4 = float(np.abs(out_train_path["fp4263_logits"][0].numpy() - out_serve_path["fp4263_logits"]).max())
    diff_f10 = float(np.abs(out_train_path["fp10226_logits"][0].numpy() - out_serve_path["fp10226_logits"]).max())
    max_diff = max(diff_z, diff_f4, diff_f10)
    assert max_diff <= 1e-5, f"Train-serve parity FAIL: max_diff={max_diff}"
    print(f"[TRAIN-SERVE PARITY] PASS: max_abs_diff={max_diff:.2e} (z={diff_z:.2e}, fp4k={diff_f4:.2e}, fp10k={diff_f10:.2e}) <= 1e-5!", flush=True)

    # Live Astra §4.5 Validation Callback smoke check (mini val panel on Fold 0)
    t_val = time.perf_counter()
    vbench = ValFoldBenchmarkV2(
        args.pack_dir, folds, val_fold=0,
        max_specs=cfg.max_specs, max_peaks=cfg.max_peaks,
        n_sf_np=16, n_sf_e180=8, n_sf_oth=8, n_dual_paired=16, n_neg_only=16,
    )
    ev = vbench.evaluate(model, torch.device("cpu"))
    print(f"[VAL CALLBACK] PASS ({time.perf_counter()-t_val:.1f}s): {json.dumps({k: round(v, 4) for k, v in ev.items()})}", flush=True)

    # Save + reload fp16 checkpoint check + CPU bf16 autocast forward/backward check
    ckpt_p = args.out_dir / "sanity50_mist2026_v2_fp16.pt"
    save_fp16_ckpt_v2(model, None, ckpt_p, {"sanity50": True, "audit": audit, "eval": ev})
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    m2 = MIST2026v2MultiSpecGINE(MIST2026v2Config(**ck["cfg"]))
    m2.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    m2.train()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        so_bf = m2.encode_spectra(
            batch["peaks"], batch["peak_mzs"], batch["peak_lens"],
            batch["spec_meta"], batch["iso_feats"], batch["adduct_id"],
            batch["spec_valid"], batch["mol_global"],
        )
        gp, gh = batch["g_pos"], batch["g_hard"]
        bsz = batch["peaks"].shape[0]
        zp_bf = m2.encode_molecules(gp["x"], gp["edge_index"], gp["edge_attr"], gp["batch"], int(gp["num_graphs"]))
        zh_bf = m2.encode_molecules(gh["x"], gh["edge_index"], gh["edge_attr"], gh["batch"], int(gh["num_graphs"])).view(bsz, batch["k_hard"], -1)
        l_bf, m_bf = compute_mist2026_v2_loss(m2, so_bf, zp_bf, zh_bf, batch["fp4263"], batch["fp10226"], batch["elem10"])
    l_bf.backward()
    assert math.isfinite(m_bf["loss"]), f"bf16 autocast failed: {m_bf}"
    size_mb = ckpt_p.stat().st_size / (1024 * 1024)
    print(f"[FP16 CKPT + BF16 AUTOCAST] PASS: ckpt={size_mb:.1f} MB | bf16_loss={m_bf['loss']:.4f}", flush=True)
    print(f"=== MIST-2026-v2 50-STEP SANITY PROOF 100% PASSED in {time.perf_counter()-t0:.1f}s ===", flush=True)


# ==============================================================================
# 9. Production Training Loop (`train_fold`)
# ==============================================================================
def train_fold(
    fold_id: int,
    folds: np.ndarray,
    audit: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() and (not args.cpu) else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    train_idx = np.flatnonzero((folds >= 0) & (folds != fold_id))
    print(f"\n[MIST-2026-v2 Fold {fold_id}] train_mols={len(train_idx):,} device={device} amp={amp_dtype}", flush=True)
    ds = MIST2026v2Dataset(
        args.pack_dir,
        train_idx,
        max_specs=args.max_specs,
        max_peaks=args.max_peaks,
        k_hard=args.k_hard,
        p_nonenv_np=args.p_nonenv_np,
        p_e180=args.p_e180,
        p_nonenv_other=args.p_nonenv_other,
        neg_pol_boost=args.neg_pol_boost,
        e180_np_boost=args.e180_np_boost,
        filter_dimers=True,
        disable_neg_scans=args.disable_neg_scans,
        single_ce_ablation=args.single_ce_ablation,
        augment=True,
        seed=args.seed + 100 * fold_id + (9991 if args.start_step > 0 else 0),
    )
    print(f"  [SAMPLER MIX] {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in ds.expected_mix.items()})}", flush=True)

    # Prebuild Astra §4.5 held-out validation benchmark on `val_fold == fold_id`!
    t_vb = time.perf_counter()
    vbench = ValFoldBenchmarkV2(
        args.pack_dir, folds, val_fold=fold_id,
        max_specs=args.max_specs, max_peaks=args.max_peaks,
        seed=args.seed + 777,
    )
    print(
        f"  [VAL BENCHMARK] Built Fold-{fold_id} OOF suite in {time.perf_counter()-t_vb:.1f}s: "
        f"sf_queries={len(vbench.sf_queries)}, dual_paired={len(vbench.dual_queries)}, "
        f"neg_only={len(vbench.neg_queries)}, uniq_cands={len(vbench.cand_list):,}",
        flush=True,
    )

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.workers,
        collate_fn=collate_mist2026_v2,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )

    cfg = MIST2026v2Config(
        d_model=args.d_model,
        n_heads=args.n_heads,
        peak_layers=args.peak_layers,
        spec_layers=args.spec_layers,
        gine_layers=args.gine_layers,
        max_specs=args.max_specs,
        max_peaks=args.max_peaks,
        dropout=args.dropout,
        hard_margin=args.hard_margin,
    )
    model = MIST2026v2MultiSpecGINE(cfg).to(device)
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
        best_sc = float(rm.get("eval", {}).get("select_score", -1.0))
        best_meta = dict(rm)
        print(f"  [RESUME] Loaded {args.resume_ckpt} at start_step={start_step} (preserving fp32 named_buffers, prev best SELECT={best_sc:.4f})!", flush=True)
    ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    it = iter(dl)
    t_start = time.perf_counter()
    t_log = t_start
    acc: dict[str, float] = defaultdict(float)
    acc_n = 0
    win_src = Counter()
    win_pol = Counter()
    win_ads = Counter()

    for step in range(start_step + 1, args.steps + 1):
        if step <= args.warmup_steps:
            lr_now = args.lr * (step / max(1, args.warmup_steps))
        else:
            prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr_now = args.lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        if start_step > 0 and (step - start_step) <= 250:
            # Gentle 250-step AdamW moment warmup when resuming from EMA checkpoint
            lr_now *= 0.10 + 0.90 * ((step - start_step) / 250.0)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        step_metrics: dict[str, float] = defaultdict(float)
        for _ga in range(args.grad_accum):
            batch = next(it)
            assert_zero_pos_neg_collisions(batch)
            win_src.update(batch["src_cls"])
            win_pol.update(batch["obs_pol"])
            win_ads.update(batch["adduct_id"][batch["spec_valid"]].tolist())

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                spec_out = model.encode_spectra(
                    batch["peaks"].to(device, non_blocking=True),
                    batch["peak_mzs"].to(device, non_blocking=True),
                    batch["peak_lens"].to(device, non_blocking=True),
                    batch["spec_meta"].to(device, non_blocking=True),
                    batch["iso_feats"].to(device, non_blocking=True),
                    batch["adduct_id"].to(device, non_blocking=True),
                    batch["spec_valid"].to(device, non_blocking=True),
                    batch["mol_global"].to(device, non_blocking=True),
                )
                gp = batch["g_pos"]
                gh = batch["g_hard"]
                bsz = batch["peaks"].shape[0]
                z_pos = model.encode_molecules(
                    gp["x"].to(device, non_blocking=True),
                    gp["edge_index"].to(device, non_blocking=True),
                    gp["edge_attr"].to(device, non_blocking=True),
                    gp["batch"].to(device, non_blocking=True),
                    int(gp["num_graphs"]),
                )
                z_hard = model.encode_molecules(
                    gh["x"].to(device, non_blocking=True),
                    gh["edge_index"].to(device, non_blocking=True),
                    gh["edge_attr"].to(device, non_blocking=True),
                    gh["batch"].to(device, non_blocking=True),
                    int(gh["num_graphs"]),
                ).view(bsz, batch["k_hard"], -1)
                loss, m_ga = compute_mist2026_v2_loss(
                    model, spec_out, z_pos, z_hard,
                    batch["fp4263"].to(device, non_blocking=True),
                    batch["fp10226"].to(device, non_blocking=True),
                    batch["elem10"].to(device, non_blocking=True),
                )
                loss_scaled = loss / float(args.grad_accum)

            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            for mk, mv in m_ga.items():
                step_metrics[mk] += mv / float(args.grad_accum)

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

        for mk, mv in step_metrics.items():
            acc[mk] += mv
        acc_n += 1

        if step % args.log_every == 0 or step == 1:
            dt = max(time.perf_counter() - t_log, 1e-6)
            ts_w = max(1, sum(win_src.values()))
            tp_w = max(1, sum(win_pol.values()))
            top_ads = ",".join(f"{ADDUCT_SPEC[a][0]}:{c}" for a, c in win_ads.most_common(4))
            print(
                f"  [f={fold_id} step {step:5d}/{args.steps}] lr={lr_now:.2e} {acc_n/dt:.2f} st/s | "
                f"loss={acc['loss']/acc_n:.4f} h_nce={acc['hard_nce']/acc_n:.3f} h@1={acc['hard_acc1']/acc_n:.3f} "
                f"bce4={acc['bce4k']/acc_n:.4f} bce10={acc['bce10k']/acc_n:.4f} bt4={acc['btan4k']/acc_n:.3f} bt10={acc['btan10k']/acc_n:.3f} | "
                f"mix(NP/E180/Oth)={100*win_src[0]/ts_w:.0f}/{100*win_src[1]/ts_w:.0f}/{100*win_src[2]/ts_w:.0f}% "
                f"pol(P/N/D)={100*win_pol[0]/tp_w:.0f}/{100*win_pol[1]/tp_w:.0f}/{100*win_pol[2]/tp_w:.0f}% [{top_ads}]",
                flush=True,
            )
            acc.clear()
            acc_n = 0
            win_src.clear()
            win_pol.clear()
            win_ads.clear()
            t_log = time.perf_counter()

        if step % args.eval_every == 0 or step == args.steps:
            ema_m = MIST2026v2MultiSpecGINE(cfg).to(device)
            ema_m.load_state_dict({k: v.to(device) for k, v in ema_sd.items()})
            ev = vbench.evaluate(ema_m, device)
            sc = float(ev.get("select_score", 0.0))
            print(
                f"  [EVAL f={fold_id} step={step}] SELECT={sc:.4f} | "
                f"SF_ALL(blend={ev.get('sf_all_blend_mrr',0):.4f} gine={ev.get('sf_all_gine_mrr',0):.4f} "
                f"fp4={ev.get('sf_all_fp4_mrr',0):.4f} fp10={ev.get('sf_all_fp10_mrr',0):.4f}) | "
                f"SF_NP={ev.get('sf_nonEnv_NP_blend_mrr',0):.4f} SF_E180={ev.get('sf_E180_blend_mrr',0):.4f} | "
                f"NEG_ONLY={ev.get('neg_only_blend_mrr',0):.4f} | "
                f"REAL_NEG_DELTA={ev.get('neg_acq_delta_blend',0):+.4f} "
                f"({ev.get('dual_pos_only_mrr',0):.4f}->{ev.get('dual_with_neg_mrr',0):.4f}, "
                f"{int(ev.get('neg_acq_wins',0))}W/{int(ev.get('neg_acq_losses',0))}L) | "
                f"NP250_T1_FP4_BCE={ev.get('np250_fp4k_clean_bce_mrr',0):.4f}",
                flush=True,
            )
            meta_now = {
                "fold": fold_id,
                "step": step,
                "eval": ev,
                "expected_mix": ds.expected_mix,
                "wall_sec": round(time.perf_counter() - t_start, 1),
                "audit": audit,
            }
            hist_p = args.out_dir / f"mist2026_v2_411k_fold{fold_id}_eval_history.jsonl"
            with hist_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": step, "wall_sec": meta_now["wall_sec"], "eval": ev}) + "\n")
            if sc >= best_sc:
                best_sc = sc
                best_meta = meta_now
                save_fp16_ckpt_v2(ema_m, None, args.out_dir / f"mist2026_v2_411k_fold{fold_id}_best_fp16.pt", best_meta)
                (args.out_dir / f"mist2026_v2_411k_fold{fold_id}_metrics.json").write_text(
                    json.dumps(best_meta, indent=2), encoding="utf-8"
                )
            save_fp16_ckpt_v2(ema_m, None, args.out_dir / f"mist2026_v2_411k_fold{fold_id}_last_fp16.pt", meta_now)
            del ema_m

    rep_p = args.out_dir / f"mist2026_v2_411k_fold{fold_id}_metrics.json"
    rep_p.write_text(json.dumps(best_meta, indent=2), encoding="utf-8")
    return best_meta


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Clean-Room Pillar 5 Trainer: MIST-2026-v2 Dual-Polarity Multi-CE Hard-Isomer")
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./runs/mist2026_v2_411k"))
    ap.add_argument("--exclude-csvs", nargs="*", default=[])
    ap.add_argument("--dmitrii-fold-npz", type=Path, default=None)
    ap.add_argument("--structures-5fold-pq", type=Path, default=None)
    ap.add_argument("--folds", type=str, default="0")
    ap.add_argument("--resume-ckpt", type=Path, default=None, help="Optional fp16/fp32 ckpt to resume training from")
    ap.add_argument("--start-step", type=int, default=0, help="Starting step offset when resuming")
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--warmup-steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--hard-margin", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--peak-layers", type=int, default=4)
    ap.add_argument("--spec-layers", type=int, default=3)
    ap.add_argument("--gine-layers", type=int, default=6)
    ap.add_argument("--max-specs", type=int, default=12)
    ap.add_argument("--max-peaks", type=int, default=64)
    ap.add_argument("--k-hard", type=int, default=8)
    # Clean 3-stratum source balancing (NO loss double-weighting!)
    ap.add_argument("--p-nonenv-np", type=float, default=0.50)
    ap.add_argument("--p-e180", type=float, default=0.35)
    ap.add_argument("--p-nonenv-other", type=float, default=0.15)
    ap.add_argument("--neg-pol-boost", type=float, default=2.00)
    ap.add_argument("--e180-np-boost", type=float, default=4.00)
    # First-class Astra §4.5 ablation switches
    ap.add_argument("--disable-neg-scans", action="store_true")
    ap.add_argument("--single-ce-ablation", action="store_true")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--sanity-50", action="store_true", help="Run 50-step local CPU sanity proof (0 CU)")
    ap.add_argument("--sanity-steps", type=int, default=50)
    ap.add_argument("--sanity-batch-size", type=int, default=8)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.sanity_50:
        run_sanity_50(args)
        return
    verify_fp4263_bitorder_clean(args.pack_dir)
    folds, audit = verify_and_mask_zero_leak_v2(
        args.pack_dir,
        extra_exclude_csvs=[Path(p) for p in args.exclude_csvs] if args.exclude_csvs else (),
        dmitrii_fold_npz=args.dmitrii_fold_npz,
        structures_5fold_pq=args.structures_5fold_pq,
    )
    print(f"[ZERO-LEAK AUDIT PASS] {json.dumps(audit)}", flush=True)
    fold_list = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    summary = {}
    for fi in fold_list:
        summary[f"fold{fi}"] = train_fold(fi, folds, audit, args)
    (args.out_dir / "mist2026_v2_411k_all_folds_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
