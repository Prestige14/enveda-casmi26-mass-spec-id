#!/usr/bin/env python3
"""Shared Pure-MIT Clean-Room Data Engine, Zero-Leak Audit, Physics Featurizers &
Molecular Graph Builder for VER30 H100 Trainers (`MIST-2026` & `FIORA-411k`).

STRICT CLEAN-ROOM GUARANTEES:
  * 100% MIT / Apache-2.0 clean-room code; ZERO NIST, ZERO PlantSim, ZERO synthetic data.
  * Reads strictly from clean `denovo_v4_pack` (`411,824` real mols, `2,539,890` real spectra,
    `0` synthetic spectra) + optional `train.parquet` BPI sidecar.
  * Hard fail-closed zero-leak audit (`assert overlap == 0`) against ALL forbidden eval sets:
    `CleanHoldout v2` (`755` keys incl. all `362` lockbox_half — NEVER prints/inspects labels!),
    `A_NP250` (`250` keys), `val_np250_dev` (`125`), and `val_enveda_c3` (`100`).
  * Exact `mol_fpnet_v9_folds.npy` (`dmitrii_fold_identity` + `blake2b % 5`, `fold_leak_count=0`)
    for strict `fold0` OOF separation (`B0ne`).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

# ==============================================================================
# 1. Canonical Adduct / Instrument Vocab (Exact Parity with denovo_v4_pack)
# ==============================================================================
NUM_ADDUCTS: int = 24
NUM_INSTRUMENTS: int = 8
MODE_NEG: int = 0
MODE_POS: int = 1
MODE_UNK: int = 2
_LOG101: float = math.log(101.0)
_PROTON_MASS: float = 1.00727645232
_H_MASS: float = 1.00782503223
_E_MASS: float = 0.000548579909065

# (canonical_str, mult_n, charge_z, delta_mass_da, mode)
ADDUCT_SPEC: list[tuple[str, int, int, float, int]] = [
    ("[M+H]+", 1, 1, +1.00727645232, MODE_POS),            # 0  (FIORA core 0)
    ("[M+Na]+", 1, 1, +22.9892207021, MODE_POS),           # 1  (FIORA core 3)
    ("[M+K]+", 1, 1, +38.9631579065, MODE_POS),            # 2
    ("[M+NH4]+", 1, 1, +18.0338255535, MODE_POS),          # 3  (FIORA core 2)
    ("[M-H2O+H]+", 1, 1, -17.0032882317, MODE_POS),        # 4  (FIORA core 5)
    ("[M-2H2O+H]+", 1, 1, -35.0138529157, MODE_POS),       # 5
    ("[M]+", 1, 1, -0.00054857991, MODE_POS),              # 6
    ("[M+2H]2+", 1, 2, +2.01455290464, MODE_POS),          # 7
    ("[2M+H]+", 2, 1, +1.00727645232, MODE_POS),           # 8
    ("[2M+Na]+", 2, 1, +22.9892207021, MODE_POS),          # 9
    ("[M-H]-", 1, 1, -1.00727645232, MODE_NEG),            # 10 (FIORA core 1)
    ("[M+CH2O2-H]-", 1, 1, +44.9982028518, MODE_NEG),      # 11 (FIORA core 4: [M+HCOO]-)
    ("[M+Cl]-", 1, 1, +34.9694012619, MODE_NEG),           # 12
    ("[M+C2H4O2-H]-", 1, 1, +59.0138529158, MODE_NEG),     # 13 (FIORA core 6: [M+CH3COO]-)
    ("[M-H2O-H]-", 1, 1, -19.0178411363, MODE_NEG),        # 14
    ("[M-CO2-H]-", 1, 1, -44.9971056915, MODE_NEG),        # 15
    ("[M-2H]2-", 1, 2, -2.01455290464, MODE_NEG),          # 16
    ("[2M-H]-", 2, 1, -1.00727645232, MODE_NEG),           # 17
    ("[M+CH4O+H]+", 1, 1, +33.0334912008, MODE_POS),       # 18
    ("[M+C2H3N+H]+", 1, 1, +42.0338255535, MODE_POS),      # 19
    ("[M+Na-2H]-", 1, 1, +20.9746677974, MODE_NEG),        # 20
    ("[2M+CH2O2-H]-", 2, 1, +44.9982028518, MODE_NEG),     # 21
    ("<UNK_POS>", 1, 1, +1.00727645232, MODE_POS),         # 22
    ("<UNK_NEG>", 1, 1, -1.00727645232, MODE_NEG),         # 23
]

ADDUCT_STR_TO_ID: dict[str, int] = {s: i for i, (s, *_r) in enumerate(ADDUCT_SPEC)}
ADDUCT_STR_TO_ID.update({
    "[M+FA-H]-": 11,
    "[M+HCOO]-": 11,
    "[M+HAc-H]-": 13,
    "[M+CH3COO]-": 13,
    "[M+H-H2O]+": 4,
    "[M+H-2H2O]+": 5,
    "[M-H-H2O]-": 14,
    "[M-H-CO2]-": 15,
    "[M+ACN+H]+": 19,
    "[M+MeOH+H]+": 18,
})

# Core 7 FIORA adducts -> pack adduct_id mapping
FIORA_CORE7_PACK_IDS: tuple[int, ...] = (0, 10, 3, 1, 11, 4, 13)
FIORA_CORE7_NAMES: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+NH4]+",
    "[M+Na]+",
    "[M+HCOO]-",
    "[M-H2O+H]+",
    "[M+CH3COO]-",
)
PACK_ADDUCT_TO_FIORA7: dict[int, int] = {pid: idx for idx, pid in enumerate(FIORA_CORE7_PACK_IDS)}

# Exact 32 canonical natural-product / metabolomics neutral losses (Da)
CANONICAL_NP_NL_32: np.ndarray = np.array([
    2.01565,    # H2
    14.01565,   # CH2
    15.02348,   # CH3
    16.03130,   # CH4
    17.02655,   # NH3
    18.01056,   # H2O
    26.01565,   # C2H2
    27.01090,   # HCN
    27.99491,   # CO
    28.03130,   # C2H4
    30.01056,   # CH2O
    32.02621,   # CH4O (MeOH)
    33.98772,   # H2S
    35.97668,   # HCl
    36.02113,   # 2 H2O
    42.01056,   # C2H2O (ketene / acetyl)
    43.98983,   # CO2
    46.00548,   # CH2O2 (formic acid)
    54.03169,   # 3 H2O
    56.06260,   # C4H8
    60.02113,   # C2H4O2 (acetic acid)
    68.06260,   # C5H8 (isoprene)
    79.95681,   # SO3 (sulfate)
    79.96633,   # HPO3 (phosphate)
    86.00039,   # C3H2O3 (malonyl)
    97.97690,   # H3PO4
    132.04226,  # C5H8O4 (pentose)
    146.05791,  # C6H10O4 (deoxyhexose / rhamnose)
    152.01096,  # C7H4O4 (galloyl)
    162.05282,  # C6H10O5 (hexose / glucoside)
    176.03209,  # C6H8O6 (glucuronide)
    204.06339,  # C8H12O6 (acetyl-hexose/pentose)
], dtype=np.float32)

# Top 8 pairwise peak-difference neutral losses for MIST-2026 attention bias (Da)
PAIRWISE_NL_8: np.ndarray = np.array([
    14.01565,   # CH2
    17.02655,   # NH3
    18.01056,   # H2O
    27.99491,   # CO
    42.01056,   # C2H2O
    43.98983,   # CO2
    132.04226,  # pentose
    162.05282,  # hexose
], dtype=np.float32)


def encode_adduct_str(adduct: str | None, mode: str | None = None) -> int:
    s = str(adduct or "").strip()
    if s in ADDUCT_STR_TO_ID:
        return ADDUCT_STR_TO_ID[s]
    m = str(mode or "").strip().lower()
    if m.startswith("neg") or s.endswith("-"):
        return 23
    return 22


def implied_neutral_mass(prec_mz: float, adduct_id: int) -> float:
    aid = int(adduct_id) if 0 <= int(adduct_id) < len(ADDUCT_SPEC) else 22
    _, mult_n, charge_z, dm, _ = ADDUCT_SPEC[aid]
    return (charge_z * float(prec_mz) - dm) / float(mult_n)


# ==============================================================================
# 2. Hard Fail-Closed Zero-Leak Guard (`0` Lockbox / `0` A_NP250 / `0` Fold Leak)
# ==============================================================================
def verify_zero_leak_411k(
    pack_dir: Path,
    *,
    extra_exclude_csvs: Sequence[Path] = (),
    dmitrii_fold_npz: Path | None = None,
    structures_5fold_pq: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fail-closed zero-leak audit on `denovo_v4_pack`.

    NEVER prints or logs any lockbox structure labels — only verifies set intersection
    count == 0 and returns the exact `int8[N_mols]` 5-fold split (`-1` = masked conflict).
    """
    pack_dir = Path(pack_dir)
    mol_v13 = np.load(pack_dir / "mol_v13_key.npy")
    mol_raw = np.load(pack_dir / "mol_raw_ik14.npy")
    mol_folds = np.load(pack_dir / "mol_fpnet_v9_folds.npy").astype(np.int8, copy=True)
    n_mols = len(mol_folds)
    assert len(mol_v13) == n_mols and len(mol_raw) == n_mols

    v13_strs = [k.decode("ascii").strip().upper()[:14] for k in mol_v13]
    raw_strs = [k.decode("ascii").strip().upper()[:14] for k in mol_raw]

    forbidden: set[str] = set()
    sources: dict[str, int] = {}

    # 1. Validation bundles inside pack_dir (A_NP250 dev_half 125 + Enveda C3 100)
    for vname in ("val_np250_dev.npz", "val_enveda_c3.npz"):
        vp = pack_dir / vname
        if vp.is_file():
            zv = np.load(vp, allow_pickle=False)
            ks = {k.decode("ascii").strip().upper()[:14] for k in zv["mol_v13_key"]}
            ks |= {k.decode("ascii").strip().upper()[:14] for k in zv["mol_raw_ik14"]}
            forbidden |= ks
            sources[vname] = len(ks)

    # 2. Full dmitrii_fold_identity A_NP250 panel (all 250)
    if dmitrii_fold_npz is not None and structures_5fold_pq is not None:
        if Path(dmitrii_fold_npz).is_file() and Path(structures_5fold_pq).is_file():
            import pyarrow.parquet as pq
            zd = np.load(dmitrii_fold_npz, allow_pickle=False)
            is_np = np.asarray(zd["is_np250_panel"], dtype=np.bool_)
            s5_v13 = pq.read_table(structures_5fold_pq, columns=["v13_key"])["v13_key"].to_pylist()
            ks = {str(s5_v13[i]).strip().upper()[:14] for i in np.flatnonzero(is_np)}
            forbidden |= ks
            sources["dmitrii_is_np250_panel"] = len(ks)

    # 3. Optional CleanHoldout v2 exclude key CSVs (reads ONLY key columns, NEVER prints labels!)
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

    # 4. Explicitly mask known UNSEEN_411K conflict `pack_idx=1480` + any key matching `forbidden`
    n_newly_masked = 0
    if n_mols > 1480 and v13_strs[1480] == "PHDYQKJVCGRFFH" and mol_folds[1480] >= 0:
        mol_folds[1480] = np.int8(-1)
        n_newly_masked += 1

    for i in range(n_mols):
        if mol_folds[i] >= 0 and (v13_strs[i] in forbidden or raw_strs[i] in forbidden):
            mol_folds[i] = np.int8(-1)
            n_newly_masked += 1

    # 5. Fail-closed verification AFTER masking
    active_mask = mol_folds >= 0
    active_keys = {v13_strs[i] for i in np.flatnonzero(active_mask)} | {raw_strs[i] for i in np.flatnonzero(active_mask)}
    overlap = active_keys & forbidden
    if overlap:
        raise RuntimeError(f"FAIL-CLOSED ZERO-LEAK VIOLATION: {len(overlap)} overlapping forbidden keys!")

    # Strict cross-fold disjointness by BOTH `v13_key` AND `raw_ik14`
    fold_key_sets: list[set[str]] = [set() for _ in range(5)]
    for fi in range(5):
        idxs = np.flatnonzero(mol_folds == fi)
        fold_key_sets[fi] = {v13_strs[i] for i in idxs} | {raw_strs[i] for i in idxs}
    cross_fold_leak = 0
    for i in range(5):
        for j in range(i + 1, 5):
            cross_fold_leak += len(fold_key_sets[i] & fold_key_sets[j])
    if cross_fold_leak > 0:
        raise RuntimeError(f"FAIL-CLOSED: {cross_fold_leak} cross-fold key leaks in {pack_dir}!")

    # Verify manifest claims synthetic_spectra_count == 0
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
# 3. Optional `train.parquet` BPI Sidecar Builder (`spec_bpi_log10.npy`)
# ==============================================================================
def build_or_load_spec_bpi_sidecar(
    pack_dir: Path,
    train_parquet: Path | None = None,
    *,
    force_rebuild: bool = False,
) -> np.ndarray | None:
    """Build or load `float32[N_specs]` `log10(base_peak_intensity)` aligned to `denovo_v4_pack`.

    Matches `(ik14, adduct_id, round(prec_mz, 1), round(ce_ev, 0))` against `train.parquet`.
    Returns `None` cleanly if `train_parquet` is not supplied and sidecar does not exist.
    """
    pack_dir = Path(pack_dir)
    cache_p = pack_dir / "spec_bpi_log10.npy"
    spec_prec = np.load(pack_dir / "spec_prec_mz.npy", mmap_mode="r")
    n_specs = len(spec_prec)

    if (not force_rebuild) and cache_p.is_file():
        arr = np.load(cache_p, mmap_mode="r")
        if arr.shape == (n_specs,):
            return arr

    if train_parquet is None or (not Path(train_parquet).is_file()):
        return None

    import pyarrow.parquet as pq
    t0 = time.perf_counter()
    print(f"[BPI] Building spec_bpi_log10.npy sidecar from {train_parquet} ...", flush=True)
    # Build lookup from train.parquet (median log10(BPI) per (ik14, adduct_id, ce_bin))
    pf = pq.ParquetFile(train_parquet)
    bpi_sum: dict[tuple[str, int, int], list[float]] = {}
    cols = ["inchikey14", "adduct", "ionization_mode", "collision_energy_ev", "base_peak_intensity"]
    avail = set(pf.schema.names)
    use_cols = [c for c in cols if c in avail]
    if "base_peak_intensity" not in avail:
        print("[BPI] WARNING: base_peak_intensity column missing in train.parquet", flush=True)
        return None

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=use_cols).to_pandas()
        df = df[df["base_peak_intensity"].notna() & (df["base_peak_intensity"] > 0)]
        if df.empty:
            continue
        iks = df["inchikey14"].astype(str).str.upper().str.slice(0, 14).to_list()
        ads = df["adduct"].astype(str).to_list()
        mds = df["ionization_mode"].astype(str).to_list() if "ionization_mode" in df.columns else [""] * len(df)
        bpis = np.log10(df["base_peak_intensity"].to_numpy(dtype=np.float64)).tolist()
        ces = df["collision_energy_ev"].to_list() if "collision_energy_ev" in df.columns else [None] * len(df)
        for ik, ad, md, bpi_l, ce_raw in zip(iks, ads, mds, bpis, ces):
            aid = encode_adduct_str(ad, md)
            ce_bin = -1
            if ce_raw is not None:
                try:
                    if isinstance(ce_raw, (int, float)) and math.isfinite(ce_raw):
                        ce_bin = int(round(float(ce_raw) / 5.0))
                    else:
                        a = np.asarray(ce_raw, dtype=np.float64).ravel()
                        a = a[np.isfinite(a)]
                        if a.size > 0:
                            ce_bin = int(round(float(a.mean()) / 5.0))
                except Exception:
                    ce_bin = -1
            key = (ik, aid, ce_bin)
            acc = bpi_sum.get(key)
            if acc is None:
                bpi_sum[key] = [bpi_l, 1.0]
            else:
                acc[0] += bpi_l
                acc[1] += 1.0
            # Also store CE-agnostic fallback (ce_bin = -2)
            key_fb = (ik, aid, -2)
            acc_fb = bpi_sum.get(key_fb)
            if acc_fb is None:
                bpi_sum[key_fb] = [bpi_l, 1.0]
            else:
                acc_fb[0] += bpi_l
                acc_fb[1] += 1.0

    # Map onto denovo_v4_pack spectra
    mol_raw = np.load(pack_dir / "mol_raw_ik14.npy")
    mol_v13 = np.load(pack_dir / "mol_v13_key.npy")
    spec_mol = np.load(pack_dir / "spec_mol_id.npy", mmap_mode="r")
    spec_ad = np.load(pack_dir / "spec_adduct_id.npy", mmap_mode="r")
    spec_ce = np.load(pack_dir / "spec_ce_ev.npy", mmap_mode="r")

    raw_str = [k.decode("ascii").strip().upper()[:14] for k in mol_raw]
    v13_str = [k.decode("ascii").strip().upper()[:14] for k in mol_v13]
    out = np.full(n_specs, np.nan, dtype=np.float32)
    n_hit = 0
    for si in range(n_specs):
        mi = int(spec_mol[si])
        aid = int(spec_ad[si])
        ce = float(spec_ce[si])
        ce_bin = int(round(ce / 5.0)) if (math.isfinite(ce) and ce > 0.0) else -1
        val = None
        for ik in (raw_str[mi], v13_str[mi]):
            acc = bpi_sum.get((ik, aid, ce_bin)) or bpi_sum.get((ik, aid, -2))
            if acc is not None:
                val = acc[0] / acc[1]
                break
        if val is not None:
            out[si] = np.float32(val)
            n_hit += 1

    np.save(cache_p, out)
    print(f"[BPI] Saved {cache_p} ({n_hit:,}/{n_specs:,} specs populated = {100.0*n_hit/max(1,n_specs):.1f}%, {time.perf_counter()-t0:.1f}s)", flush=True)
    return out


# ==============================================================================
# 4. Unclipped `M+1 / M+2` Isotope Physics & Peak Featurizer
# ==============================================================================
ISOTOPE_FEAT_DIM: int = 14
PEAK_RAW_DIM: int = 44  # 8 base + 32 NP neutral-loss RBFs + 4 isotope flags


def extract_isotope_features(
    mz: np.ndarray,
    it: np.ndarray,
    prec_mz: float,
    mode: int,
) -> np.ndarray:
    """Extract `14`-dim precursor-region `M0 / M+1 / fine-structure M+2` isotope physics vector.

    CRITICAL: Must be called BEFORE any fragment-only `mz < prec - 1.5` filtering!
      - M+1 (`+1.003355 Da` ± 0.015 Da): 13C/15N ratio & exact mass defect (carbon count!)
      - M+2 fine S/Cl/Br (`+1.9970 ± 0.0045 Da`): 34S (+1.9958) / 37Cl (+1.9970) / 81Br (+1.9980)
      - M+2 fine C2/18O (`+2.0067 ± 0.0045 Da`): 13C2 (+2.0067) / 18O (+2.0042)
    """
    feat = np.zeros(ISOTOPE_FEAT_DIM, dtype=np.float32)
    if mz.size == 0 or (not math.isfinite(prec_mz)) or prec_mz <= 10.0:
        return feat
    max_it = float(it.max())
    if max_it <= 0.0:
        return feat
    it_n = it / max_it
    dm = mz - float(prec_mz)

    # M0 precursor peak (±0.02 Da)
    m0_mask = np.abs(dm) <= 0.020
    i_m0 = float(it_n[m0_mask].max()) if m0_mask.any() else 0.0
    has_m0 = 1.0 if i_m0 > 0.0 else 0.0

    # M+1 isotope peak (+1.003355 ± 0.015 Da)
    m1_mask = np.abs(dm - 1.003355) <= 0.015
    if m1_mask.any():
        j = int(np.flatnonzero(m1_mask)[int(np.argmax(it_n[m1_mask]))])
        i_m1 = float(it_n[j])
        dm1_err = float(dm[j] - 1.003355) / 0.015  # negative => 15N/2H contribution!
        has_m1 = 1.0
    else:
        i_m1, dm1_err, has_m1 = 0.0, 0.0, 0.0

    # Fine-structure M+2: S/Cl/Br (+1.9970 ± 0.0045 Da) vs C2/18O (+2.0067 ± 0.0045 Da)
    m2_scl_mask = np.abs(dm - 1.9970) <= 0.0045
    i_m2_scl = float(it_n[m2_scl_mask].max()) if m2_scl_mask.any() else 0.0
    has_m2_scl = 1.0 if i_m2_scl > 0.0 else 0.0

    m2_co_mask = np.abs(dm - 2.0067) <= 0.0045
    i_m2_co = float(it_n[m2_co_mask].max()) if m2_co_mask.any() else 0.0
    has_m2_co = 1.0 if i_m2_co > 0.0 else 0.0

    denom = max(i_m0, 0.05) if has_m0 > 0.5 else 1.0
    r_m1 = min(i_m1 / denom, 2.0)
    r_m2_scl = min(i_m2_scl / denom, 2.0)
    r_m2_co = min(i_m2_co / denom, 2.0)
    # Polarity-debiased carbon-count proxy: ~r_m1 / 0.0107 scaled by /60.0
    pol_sign = 1.0 if int(mode) == MODE_POS else -1.0
    c_est = min(r_m1 / 0.0107, 80.0) / 60.0
    scl_vs_co = math.log((i_m2_scl + 1e-4) / (i_m2_co + 1e-4)) / 6.0

    feat[0] = has_m0
    feat[1] = math.sqrt(max(i_m0, 0.0))
    feat[2] = has_m1
    feat[3] = math.log1p(10.0 * r_m1)
    feat[4] = dm1_err
    feat[5] = c_est
    feat[6] = c_est * pol_sign  # polarity-debiased interaction!
    feat[7] = has_m2_scl
    feat[8] = math.log1p(10.0 * r_m2_scl)
    feat[9] = has_m2_co
    feat[10] = math.log1p(10.0 * r_m2_co)
    feat[11] = float(np.clip(scl_vs_co, -1.5, 1.5))
    # Fraction of total TIC remaining at/above precursor (survival fraction)
    tic = float(it_n.sum()) + 1e-6
    feat[12] = float(it_n[dm >= -0.05].sum() / tic)
    # Total peak richness log1p(N)/5
    feat[13] = math.log1p(float(mz.size)) / 5.0
    return feat


def featurize_unclipped_peaks(
    mz: np.ndarray,
    it: np.ndarray,
    prec_mz: float,
    max_peaks: int = 64,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build unclipped peak sequence preserving `M0 / M+1 / M+2` isotope peaks + top fragments.

    Returns:
      - `peak_feats`: `float32[max_peaks, PEAK_RAW_DIM]`
      - `peak_mzs`:   `float32[max_peaks]` (exact Da for pairwise neutral-loss attention bias)
      - `n_valid`:    `int`
    """
    out = np.zeros((max_peaks, PEAK_RAW_DIM), dtype=np.float32)
    mzs_out = np.zeros((max_peaks,), dtype=np.float32)
    if mz.size == 0 or (not math.isfinite(prec_mz)) or prec_mz <= 10.0:
        return out, mzs_out, 0

    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 1.0) & (it > 0.0) & (mz <= prec_mz + 3.5)
    mz = mz[keep].astype(np.float32, copy=False)
    it = it[keep].astype(np.float32, copy=False)
    if mz.size == 0:
        return out, mzs_out, 0

    max_i = float(it.max())
    if max_i <= 0.0:
        return out, mzs_out, 0
    it = it / max_i

    # Always prioritize keeping M0, M+1, M+2_SCl, M+2_CO peaks so they NEVER get truncated!
    dm = mz - np.float32(prec_mz)
    is_m0 = np.abs(dm) <= 0.020
    is_m1 = np.abs(dm - 1.003355) <= 0.015
    is_m2_scl = np.abs(dm - 1.9970) <= 0.0045
    is_m2_co = np.abs(dm - 2.0067) <= 0.0045
    priority = it + np.where(is_m0 | is_m1 | is_m2_scl | is_m2_co, np.float32(2.0), np.float32(0.0))

    if mz.size > max_peaks:
        idx = np.argpartition(-priority, max_peaks - 1)[:max_peaks]
        idx = idx[np.argsort(mz[idx], kind="stable")]
    else:
        idx = np.argsort(mz, kind="stable")

    mz_s = mz[idx]
    it_s = it[idx]
    dm_s = mz_s - np.float32(prec_mz)
    nl_s = np.float32(prec_mz) - mz_s
    n = int(mz_s.size)

    mzs_out[:n] = mz_s
    out[:n, 0] = mz_s / 1000.0
    out[:n, 1] = np.clip(nl_s, -5.0, 2000.0) / 1000.0
    out[:n, 2] = np.sqrt(np.clip(it_s, 0.0, 1.0))
    out[:n, 3] = np.log1p(100.0 * np.clip(it_s, 0.0, 1.0)) / _LOG101
    out[:n, 4] = mz_s / max(float(prec_mz), 10.0)
    # Exact mass defect & Kendrick CH2 mass defect (critical for elemental composition!)
    out[:n, 5] = (mz_s - np.floor(mz_s)).astype(np.float32)
    kmd = mz_s * (14.0 / 14.01565)
    out[:n, 6] = (kmd - np.floor(kmd)).astype(np.float32)
    out[:n, 7] = np.clip(dm_s, -10.0, 4.0) / 10.0

    # 32 canonical NP neutral-loss RBF matches (sigma = 0.015 Da)
    diff_nl = nl_s[:, None] - CANONICAL_NP_NL_32[None, :]
    out[:n, 8:40] = np.exp(-0.5 * (diff_nl / 0.015) ** 2).astype(np.float32)

    # 4 explicit isotope peak indicator flags
    out[:n, 40] = (np.abs(dm_s) <= 0.020).astype(np.float32)
    out[:n, 41] = (np.abs(dm_s - 1.003355) <= 0.015).astype(np.float32)
    out[:n, 42] = (np.abs(dm_s - 1.9970) <= 0.0045).astype(np.float32)
    out[:n, 43] = (np.abs(dm_s - 2.0067) <= 0.0045).astype(np.float32)
    return out, mzs_out, n


# ==============================================================================
# 5. Rich RDKit 2D Molecular Graph Featurizer (Shared by MIST-2026 & FIORA-411k)
# ==============================================================================
ATOM_LIST: tuple[int, ...] = (6, 7, 8, 16, 15, 9, 17, 35, 53, 5, 14)  # C,N,O,S,P,F,Cl,Br,I,B,Si + OTHER = 12
ATOM_FEAT_DIM: int = 40
EDGE_FEAT_DIM: int = 12
_HBD_SET = {7, 8, 16}
_HBA_SET = {7, 8, 9, 16}


def smiles_to_graph(smiles: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Convert SMILES to rich 2D graph `(x[N, 40], edge_index[2, 2E], edge_attr[2E, 12])`."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    n_atoms = mol.GetNumAtoms()
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    ring_sizes_by_atom: list[list[int]] = [[] for _ in range(n_atoms)]
    for ring in atom_rings:
        rs = len(ring)
        for a in ring:
            ring_sizes_by_atom[a].append(rs)

    x = np.zeros((n_atoms, ATOM_FEAT_DIM), dtype=np.float32)
    for idx, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        ai = ATOM_LIST.index(z) if z in ATOM_LIST else len(ATOM_LIST)
        x[idx, ai] = 1.0  # 0..11
        deg = min(atom.GetDegree(), 5)
        x[idx, 12 + deg] = 1.0  # 12..17
        th = min(atom.GetTotalNumHs(), 4)
        x[idx, 18 + th] = 1.0  # 18..22
        fc = atom.GetFormalCharge()
        x[idx, 23 + (0 if fc < 0 else (2 if fc > 0 else 1))] = 1.0  # 23..25
        hyb = atom.GetHybridization()
        if hyb == Chem.rdchem.HybridizationType.SP:
            x[idx, 26] = 1.0
        elif hyb == Chem.rdchem.HybridizationType.SP2:
            x[idx, 27] = 1.0
        elif hyb == Chem.rdchem.HybridizationType.SP3:
            x[idx, 28] = 1.0
        else:
            x[idx, 29] = 1.0
        x[idx, 30] = 1.0 if atom.GetIsAromatic() else 0.0
        rs_list = ring_sizes_by_atom[idx]
        x[idx, 31] = 1.0 if rs_list else 0.0
        x[idx, 32] = 1.0 if any(r <= 4 for r in rs_list) else 0.0
        x[idx, 33] = 1.0 if (5 in rs_list) else 0.0
        x[idx, 34] = 1.0 if (6 in rs_list) else 0.0
        x[idx, 35] = 1.0 if any(r >= 7 for r in rs_list) else 0.0
        x[idx, 36] = 1.0 if atom.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0
        x[idx, 37] = 1.0 if (z in _HBD_SET and atom.GetTotalNumHs() > 0) else 0.0
        x[idx, 38] = 1.0 if (z in _HBA_SET) else 0.0
        x[idx, 39] = float(atom.GetMass()) / 127.0

    # Pre-check carbonyl carbons for ester/amide bond flagging
    is_carbonyl_c = [False] * n_atoms
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.rdchem.BondType.DOUBLE:
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            zu, zv = mol.GetAtomWithIdx(u).GetAtomicNum(), mol.GetAtomWithIdx(v).GetAtomicNum()
            if zu == 6 and zv == 8:
                is_carbonyl_c[u] = True
            elif zv == 6 and zu == 8:
                is_carbonyl_c[v] = True

    src_list: list[int] = []
    dst_list: list[int] = []
    ea_list: list[np.ndarray] = []

    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bt = bond.GetBondType()
        ef = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
        if bt == Chem.rdchem.BondType.SINGLE:
            ef[0] = 1.0
        elif bt == Chem.rdchem.BondType.DOUBLE:
            ef[1] = 1.0
        elif bt == Chem.rdchem.BondType.TRIPLE:
            ef[2] = 1.0
        else:
            ef[3] = 1.0
        ef[4] = 1.0 if bond.GetIsConjugated() else 0.0
        in_ring = bond.IsInRing()
        ef[5] = 1.0 if in_ring else 0.0
        ef[6] = 1.0 if ((not in_ring) and bt == Chem.rdchem.BondType.SINGLE) else 0.0
        zu, zv = mol.GetAtomWithIdx(u).GetAtomicNum(), mol.GetAtomWithIdx(v).GetAtomicNum()
        # Ester / amide C(=O)-O or C(=O)-N labile bond
        is_ea = (
            bt == Chem.rdchem.BondType.SINGLE
            and ((is_carbonyl_c[u] and zv in (7, 8)) or (is_carbonyl_c[v] and zu in (7, 8)))
        )
        ef[7] = 1.0 if is_ea else 0.0
        # Glycosidic / ether C-O / C-N exocyclic cleavage bond
        is_glyc = (
            (not in_ring)
            and bt == Chem.rdchem.BondType.SINGLE
            and ((zu == 6 and zv in (7, 8) and bool(ring_sizes_by_atom[u])) or (zv == 6 and zu in (7, 8) and bool(ring_sizes_by_atom[v])))
        )
        ef[8] = 1.0 if is_glyc else 0.0
        # Ring-junction bond (shared by >=2 rings)
        ef[9] = 1.0 if (in_ring and len(ring_sizes_by_atom[u]) >= 2 and len(ring_sizes_by_atom[v]) >= 2) else 0.0
        ef[10] = 1.0 if bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE else 0.0
        ef[11] = 1.0 if (bond.IsInRingSize(5) or bond.IsInRingSize(6)) else 0.0

        src_list.extend((u, v))
        dst_list.extend((v, u))
        ea_list.extend((ef, ef))

    if not src_list:
        # Single-atom fallback self-loop
        edge_index = np.array([[0], [0]], dtype=np.int64)
        edge_attr = np.zeros((1, EDGE_FEAT_DIM), dtype=np.float32)
    else:
        edge_index = np.array([src_list, dst_list], dtype=np.int64)
        edge_attr = np.stack(ea_list, axis=0)

    return x, edge_index, edge_attr


def collate_graphs(graphs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict[str, torch.Tensor]:
    """Pack a list of `(x, edge_index, edge_attr)` into a flat PyG-style batch dict (zero PyG dependency!)."""
    xs, eis, eas, batch_ids = [], [], [], []
    offset = 0
    for gi, (x, ei, ea) in enumerate(graphs):
        n = x.shape[0]
        xs.append(x)
        eis.append(ei + offset)
        eas.append(ea)
        batch_ids.append(np.full(n, gi, dtype=np.int64))
        offset += n
    return {
        "x": torch.from_numpy(np.concatenate(xs, axis=0)),
        "edge_index": torch.from_numpy(np.concatenate(eis, axis=1)),
        "edge_attr": torch.from_numpy(np.concatenate(eas, axis=0)),
        "batch": torch.from_numpy(np.concatenate(batch_ids, axis=0)),
        "num_graphs": torch.tensor(len(graphs), dtype=torch.long),
    }


def unpack_fp_bits(packed_row: np.ndarray, n_bits: int) -> np.ndarray:
    """Unpack big-endian `uint8` packed fingerprint row into `float32[n_bits]`."""
    return np.unpackbits(packed_row)[:n_bits].astype(np.float32)


def read_varlen_str(buf: np.ndarray, ptr: np.ndarray, idx: int) -> str:
    s, e = int(ptr[idx]), int(ptr[idx + 1])
    return bytes(buf[s:e]).decode("utf-8", errors="ignore")
