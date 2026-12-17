#!/usr/bin/env python3
"""Pure-MIT Clean-Room Streaming Builder for `data/clean_pack` (`train.parquet` -> VER30 Pack).

STRICT CLEAN-ROOM & ZERO-LEAK GUARANTEES:
  * Built strictly from official competition `data/train.parquet`, CC0 LOTUS flags from
    `data/natural_products.parquet` (`in_lotus == True` ONLY; NEVER `in_npatlas`), and
    zero-leak forbidden key exclusions (`src/frontier/zero_leak_forbidden_keys.csv` +
    `enveda-np-examples` + `PHDYQKJVCGRFFH`).
  * ZERO NIST, ZERO PlantSim, ZERO AnalytiCon, ZERO synthetic spectra (`synthetic_spectra_count == 0`).
  * Memory-safe 2-Pass Streaming Row-Group Architecture (< 6 GB peak RAM on 16 GB Windows hosts):
      Pass 1: Read metadata columns only -> canonicalize molecules, compute RDKit props/FPs via
              worker pool, compute Union-Find identity-disjoint 5-fold splits, mask forbidden keys,
              order spectra by `mol_id`, and write `mol_*.npy` + `spec_*.npy`.
      Pass 2: Pre-allocate `peak_mz_q.npy` & `peak_it_q.npy` via `open_memmap` -> stream
              `ms2_mzs` / `ms2_normalized_intensities` row group by row group directly to disk.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
FRONTIER_DIR = ROOT / "src" / "frontier"
if str(FRONTIER_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTIER_DIR))

from train_mist2026_v2_multispec_gine import (  # noqa: E402
    ENVEDA_POS_MZ_SHIFT_DA,
    FP4263_BITS,
    FP10226_BITS,
    verify_and_mask_zero_leak_v2,
)
from ver30_common import (  # noqa: E402
    MODE_NEG,
    MODE_POS,
    MODE_UNK,
    encode_adduct_str,
)

RDLogger.DisableLog("rdApp.*")

ELEM10_Z: tuple[int, ...] = (6, 1, 7, 8, 15, 16, 9, 17, 35, 53)  # C, H, N, O, P, S, F, Cl, Br, I
FOLD_SEED: int = 20260930
NUM_FOLDS: int = 5
HARD_EXCLUDED_V13: tuple[str, ...] = ("PHDYQKJVCGRFFH",)

# Module-level worker state for Windows ProcessPoolExecutor
_WK: dict[str, Any] = {}


def _init_worker(fp_bits: np.ndarray) -> None:
    RDLogger.DisableLog("rdApp.*")
    _WK["fp_bits"] = np.asarray(fp_bits, dtype=np.int64)
    _WK["taut"] = rdMolStandardize.TautomerEnumerator()
    _WK["g2_2k"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _WK["g3_2k"] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    _WK["raw_gens"] = (
        ("ecfp4", rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)),
        ("ecfp6", rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)),
        ("fcfp4", rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen())),
        ("rdk6", rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)),
        ("ap", rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)),
        ("tt", rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)),
    )


def _encode_mol_worker(
    items: list[tuple[int, str, str, str | None]],
) -> list[tuple[int, str, str, str, float, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute `(mol_idx, v13_key, raw_ik14, formula, exact_mass, elem10, fp4263_u8, fp10226_u8)`."""
    fp_bits = _WK["fp_bits"]
    taut = _WK["taut"]
    g2_2k = _WK["g2_2k"]
    g3_2k = _WK["g3_2k"]
    raw_gens = _WK["raw_gens"]

    out = []
    z_to_col = {z: idx for idx, z in enumerate(ELEM10_Z)}
    for mol_idx, smiles, stored_ik14, ref_v13 in items:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            out.append((
                mol_idx,
                stored_ik14[:14],
                stored_ik14[:14],
                "",
                0.0,
                np.zeros(10, dtype=np.uint16),
                np.zeros(533, dtype=np.uint8),
                np.zeros(1279, dtype=np.uint8),
            ))
            continue

        try:
            raw_ik = (Chem.MolToInchiKey(mol) or stored_ik14)[:14].upper()
        except Exception:
            raw_ik = stored_ik14[:14].upper()

        if ref_v13:
            v13 = ref_v13[:14].upper()
        else:
            try:
                cm = taut.Canonicalize(mol)
                v13 = (Chem.MolToInchiKey(cm) or raw_ik)[:14].upper()
            except Exception:
                v13 = raw_ik

        formula = rdMolDescriptors.CalcMolFormula(mol)
        exact_mass = float(Descriptors.ExactMolWt(mol))

        elem10 = np.zeros(10, dtype=np.uint16)
        h_total = 0
        for atom in mol.GetAtoms():
            z = int(atom.GetAtomicNum())
            col = z_to_col.get(z)
            if col is not None:
                elem10[col] += 1
            h_total += int(atom.GetTotalNumHs(includeNeighbors=True))
        elem10[1] = min(h_total, 65535)

        # 10,226-bit FP matching `casmi26-v3-models/code/casmi/chem.py` (big-endian packed)
        parts = [gen.GetFingerprintAsNumPy(mol).astype(np.uint8) for _, gen in raw_gens]
        ma167 = np.zeros(167, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), ma167)
        parts.append((ma167 > 0).astype(np.uint8))
        raw_fp = np.concatenate(parts)
        fp10226_u8 = np.packbits(raw_fp[fp_bits], bitorder="big")

        # 4,263-bit FP matching `train_isocross_v1_set_isomer.smiles_to_packed_fp4263` (little-endian, no stereo)
        mol_nostereo = Chem.Mol(mol)
        Chem.RemoveStereochemistry(mol_nostereo)
        bits4263 = np.zeros(FP4263_BITS, dtype=np.uint8)
        bits4263[:2048] = g2_2k.GetFingerprintAsNumPy(mol_nostereo)
        bits4263[2048:4096] = g3_2k.GetFingerprintAsNumPy(mol_nostereo)
        ma_ns = np.zeros(167, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol_nostereo), ma_ns)
        bits4263[4096:] = (ma_ns > 0).astype(np.uint8)
        fp4263_u8 = np.packbits(bits4263, bitorder="little")

        out.append((mol_idx, v13, raw_ik, formula, exact_mass, elem10, fp4263_u8, fp10226_u8))
    return out


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int32)

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = int(p[x])
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def assign_identity_disjoint_folds(
    v13_keys: list[str],
    raw_keys: list[str],
    has_enveda: np.ndarray,
    is_forbidden: np.ndarray,
    *,
    n_folds: int = NUM_FOLDS,
    seed: int = FOLD_SEED,
) -> np.ndarray:
    """Assign greedy stratified 5-fold IDs with Union-Find closure over `v13_key` & `raw_ik14`.

    Any connected component containing a forbidden molecule is masked to `-1` in full so no
    forbidden identity can leak through tautomer aliases.
    """
    n = len(v13_keys)
    uf = _UnionFind(n)
    for arr in (v13_keys, raw_keys):
        first: dict[str, int] = {}
        for i, key in enumerate(arr):
            if not key:
                continue
            j = first.setdefault(key, i)
            if j != i:
                uf.union(i, j)

    roots = np.array([uf.find(i) for i in range(n)], dtype=np.int32)
    uniq_roots, comp_ids = np.unique(roots, return_inverse=True)
    n_comps = len(uniq_roots)

    comp_forbidden = np.zeros(n_comps, dtype=bool)
    comp_strata = np.zeros(n_comps, dtype=np.int8)
    comp_size = np.bincount(comp_ids, minlength=n_comps)
    np.logical_or.at(comp_forbidden, comp_ids, is_forbidden)
    comp_has_env = np.zeros(n_comps, dtype=bool)
    np.logical_or.at(comp_has_env, comp_ids, has_enveda)
    comp_strata[comp_has_env] = 1

    rng = np.random.default_rng(seed)
    comp_fold = np.full(n_comps, -1, dtype=np.int8)
    for stratum in (0, 1):
        idxs = np.flatnonzero((~comp_forbidden) & (comp_strata == stratum))
        if idxs.size == 0:
            continue
        idxs = idxs[rng.permutation(len(idxs))]
        idxs = idxs[np.argsort(-comp_size[idxs], kind="stable")]
        load = np.zeros(n_folds, dtype=np.int64)
        for cid in idxs:
            f = int(np.argmin(load))
            comp_fold[cid] = np.int8(f)
            load[f] += int(comp_size[cid])

    return comp_fold[comp_ids]


def _pack_varlen_strings(strings: list[str]) -> tuple[np.ndarray, np.ndarray]:
    encoded = [s.encode("utf-8") for s in strings]
    ptrs = np.zeros(len(encoded) + 1, dtype=np.int64)
    total = 0
    for i, b in enumerate(encoded):
        total += len(b)
        ptrs[i + 1] = total
    buf = np.empty(total, dtype=np.uint8)
    pos = 0
    for b in encoded:
        if b:
            buf[pos : pos + len(b)] = np.frombuffer(b, dtype=np.uint8)
            pos += len(b)
    return buf, ptrs


def _load_lotus_np_keys(np_parquet: Path | None, lotus_keys_txt: Path | None = None) -> set[str]:
    """Load CC0 LOTUS (`in_lotus == True`) keys ONLY — never `in_npatlas`."""
    keys: set[str] = set()
    if lotus_keys_txt is not None and lotus_keys_txt.is_file():
        for line in lotus_keys_txt.read_text(encoding="utf-8").splitlines():
            k = line.strip().upper()[:14]
            if len(k) == 14:
                keys.add(k)
    if np_parquet is not None and np_parquet.is_file():
        t = pq.read_table(np_parquet, columns=["ik14", "scorer_key", "in_lotus"])
        df = t.to_pandas()
        df = df[df["in_lotus"].fillna(False).astype(bool)]
        for col in ("ik14", "scorer_key"):
            for v in df[col].dropna().astype(str):
                k = v.strip().upper()[:14]
                if len(k) == 14:
                    keys.add(k)
    return keys


def _load_forbidden_keys(exclude_csvs: Sequence[Path]) -> set[str]:
    forbidden: set[str] = set(HARD_EXCLUDED_V13)
    for ep in exclude_csvs:
        if not ep.is_file():
            raise FileNotFoundError(f"Exclude CSV not found: {ep}")
        with ep.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                for col in ("v13_key", "inchikey14", "ik14", "raw_ik14"):
                    v = (row.get(col) or "").strip().upper()[:14]
                    if len(v) == 14:
                        forbidden.add(v)
    return forbidden


def _load_folds_ref_map(folds_ref: Path | None) -> dict[tuple[str, str], str]:
    """Load `(smiles, inchikey14) -> scorer_key` reference map when available."""
    if folds_ref is None or not folds_ref.is_file():
        return {}
    t = pq.read_table(folds_ref, columns=["smiles", "inchikey14", "scorer_key"])
    df = t.to_pandas()
    out: dict[tuple[str, str], str] = {}
    for smi, ik, sk in zip(df["smiles"], df["inchikey14"], df["scorer_key"]):
        if smi and ik and sk:
            out[(str(smi), str(ik).strip().upper()[:14])] = str(sk).strip().upper()[:14]
    return out


def _parse_ce_list(val: Any) -> tuple[float, int]:
    if val is None or len(val) == 0:
        return -1.0, 0
    if len(val) == 1:
        x = float(val[0])
        return (x if np.isfinite(x) else -1.0), 0
    arr = np.asarray(val, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return -1.0, 1
    return float(arr.mean()), 1


def _mode_from_str(mode_str: str | None) -> int:
    s = (mode_str or "").strip().lower()
    if s in ("positive", "pos", "+"):
        return MODE_POS
    if s in ("negative", "neg", "-"):
        return MODE_NEG
    return MODE_UNK


def build_clean_train_pack(
    *,
    train_parquet: Path,
    fp_bits_path: Path,
    out_dir: Path,
    natural_products_parquet: Path | None = None,
    lotus_keys_txt: Path | None = None,
    exclude_csvs: Sequence[Path] = (),
    folds_ref_parquet: Path | None = None,
    workers: int = 8,
    limit_rows: int | None = None,
) -> dict[str, Any]:
    """Stream `train.parquet` in two low-RAM passes and materialize a verified VER30 pack."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    fp_bits = np.asarray(np.load(fp_bits_path), dtype=np.int64)
    if fp_bits.shape != (FP10226_BITS,):
        raise ValueError(f"Expected fp_bits shape ({FP10226_BITS},), got {fp_bits.shape}")

    lotus_np_keys = _load_lotus_np_keys(natural_products_parquet, lotus_keys_txt)
    forbidden_keys = _load_forbidden_keys(exclude_csvs)
    ref_v13_map = _load_folds_ref_map(folds_ref_parquet)

    pf = pq.ParquetFile(train_parquet)
    meta_cols = [
        "ingest_lib",
        "normalized_smiles",
        "inchikey14",
        "ionization_mode",
        "adduct",
        "precursor_mz",
        "collision_energy_ev",
        "num_peaks",
    ]

    # Pass 1: Metadata-only row-group scan
    mol_dict: dict[tuple[str, str], int] = {}
    mol_smiles: list[str] = []
    mol_stored_ik14: list[str] = []
    mol_has_env: list[bool] = []
    mol_is_np_example: list[bool] = []

    raw_mol_id: list[int] = []
    raw_prec_mz: list[float] = []
    raw_adduct_id: list[int] = []
    raw_mode: list[int] = []
    raw_is_enveda: list[int] = []
    raw_pos_shift: list[bool] = []
    raw_ce_ev: list[float] = []
    raw_is_ramp: list[int] = []
    raw_num_peaks: list[int] = []

    rows_seen = 0
    for rg_idx in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg_idx, columns=meta_cols)
        n_rg = tbl.num_rows
        if limit_rows is not None:
            rem = limit_rows - rows_seen
            if rem <= 0:
                break
            if n_rg > rem:
                tbl = tbl.slice(0, rem)
                n_rg = rem

        libs = tbl["ingest_lib"].to_pylist()
        smis = tbl["normalized_smiles"].to_pylist()
        ik14s = tbl["inchikey14"].to_pylist()
        modes = tbl["ionization_mode"].to_pylist()
        adds = tbl["adduct"].to_pylist()
        pmzs = tbl["precursor_mz"].to_pylist()
        ces = tbl["collision_energy_ev"].to_pylist()
        npks = tbl["num_peaks"].to_pylist()

        for i in range(n_rg):
            lib = str(libs[i] or "")
            smi = str(smis[i] or "")
            ik = str(ik14s[i] or "").strip().upper()[:14]
            md = _mode_from_str(modes[i])
            aid = int(encode_adduct_str(adds[i], modes[i]))
            is_env = 1 if lib == "enveda-180" else 0
            pos_shift = bool(lib.startswith("enveda") and md == MODE_POS)
            pmz = float(pmzs[i]) + (ENVEDA_POS_MZ_SHIFT_DA if pos_shift else 0.0)
            ce_val, is_rmp = _parse_ce_list(ces[i])
            npk = int(npks[i] or 0)

            mkey = (smi, ik)
            mid = mol_dict.get(mkey)
            if mid is None:
                mid = len(mol_smiles)
                mol_dict[mkey] = mid
                mol_smiles.append(smi)
                mol_stored_ik14.append(ik)
                mol_has_env.append(bool(is_env))
                mol_is_np_example.append(lib == "enveda-np-examples")
            else:
                if is_env:
                    mol_has_env[mid] = True
                if lib == "enveda-np-examples":
                    mol_is_np_example[mid] = True

            raw_mol_id.append(mid)
            raw_prec_mz.append(pmz)
            raw_adduct_id.append(aid)
            raw_mode.append(md)
            raw_is_enveda.append(is_env)
            raw_pos_shift.append(pos_shift)
            raw_ce_ev.append(ce_val)
            raw_is_ramp.append(is_rmp)
            raw_num_peaks.append(npk)

        rows_seen += n_rg
        if limit_rows is not None and rows_seen >= limit_rows:
            break

    n_mols = len(mol_smiles)
    n_specs = len(raw_mol_id)
    print(f"[build_clean_train_pack] Pass 1 scanned {n_specs:,} spectra across {n_mols:,} unique structures in {time.perf_counter() - t0:.1f}s")

    # Sanity-check folds_ref consistency against RDKit TautomerEnumerator on 200 sampled ref structures
    if ref_v13_map:
        taut = rdMolStandardize.TautomerEnumerator()
        checked = 0
        for mid in range(min(n_mols, 2000)):
            ref = ref_v13_map.get((mol_smiles[mid], mol_stored_ik14[mid]))
            if ref:
                m = Chem.MolFromSmiles(mol_smiles[mid])
                if m is not None:
                    got = (Chem.MolToInchiKey(taut.Canonicalize(m)) or "")[:14].upper()
                    if got != ref:
                        raise RuntimeError(f"folds_ref mismatch at mol {mid}: RDKit={got} vs ref={ref}")
                    checked += 1
                    if checked >= 200:
                        break
        print(f"[build_clean_train_pack] Verified folds_ref RDKit parity on {checked} structures (100% match)")

    # Compute RDKit per-molecule arrays via multiprocessing
    t_rd = time.perf_counter()
    mol_v13: list[str] = [""] * n_mols
    mol_raw: list[str] = [""] * n_mols
    mol_formulas: list[str] = [""] * n_mols
    mol_exact_mass = np.zeros(n_mols, dtype=np.float64)
    mol_elem10 = np.zeros((n_mols, 10), dtype=np.uint16)
    mol_fp4263 = np.zeros((n_mols, 533), dtype=np.uint8)
    mol_fp10226 = np.zeros((n_mols, 1279), dtype=np.uint8)

    work_items = [
        (i, mol_smiles[i], mol_stored_ik14[i], ref_v13_map.get((mol_smiles[i], mol_stored_ik14[i])))
        for i in range(n_mols)
    ]
    chunk_sz = 256 if n_mols > 2000 else max(1, (n_mols + max(1, workers) - 1) // max(1, workers))
    chunks = [work_items[i : i + chunk_sz] for i in range(0, n_mols, chunk_sz)]

    if workers <= 1 or n_mols < 128:
        _init_worker(fp_bits)
        results = [_encode_mol_worker(ch) for ch in chunks]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(fp_bits,)) as ex:
            results = list(ex.map(_encode_mol_worker, chunks))

    for res_chunk in results:
        for mid, v13, rik, fm, mw, el10, fp4, fp10 in res_chunk:
            mol_v13[mid] = v13
            mol_raw[mid] = rik
            mol_formulas[mid] = fm
            mol_exact_mass[mid] = mw
            mol_elem10[mid] = el10
            mol_fp4263[mid] = fp4
            mol_fp10226[mid] = fp10

    print(f"[build_clean_train_pack] RDKit features built for {n_mols:,} mols in {time.perf_counter() - t_rd:.1f}s")

    mol_np_flag = np.array(
        [1 if (mol_v13[i] in lotus_np_keys or mol_raw[i] in lotus_np_keys) else 0 for i in range(n_mols)],
        dtype=np.uint8,
    )
    is_forbidden = np.array(
        [
            bool(mol_is_np_example[i] or (mol_v13[i] in forbidden_keys) or (mol_raw[i] in forbidden_keys))
            for i in range(n_mols)
        ],
        dtype=bool,
    )
    mol_folds = assign_identity_disjoint_folds(
        mol_v13,
        mol_raw,
        np.asarray(mol_has_env, dtype=bool),
        is_forbidden,
    )

    # Save molecule arrays
    np.save(out_dir / "mol_v13_key.npy", np.array([s.encode("ascii") for s in mol_v13], dtype="S14"))
    np.save(out_dir / "mol_raw_ik14.npy", np.array([s.encode("ascii") for s in mol_raw], dtype="S14"))
    smi_buf, smi_ptr = _pack_varlen_strings(mol_smiles)
    fm_buf, fm_ptr = _pack_varlen_strings(mol_formulas)
    np.save(out_dir / "mol_smiles_bytes.npy", smi_buf)
    np.save(out_dir / "mol_smiles_ptr.npy", smi_ptr)
    np.save(out_dir / "mol_formula_bytes.npy", fm_buf)
    np.save(out_dir / "mol_formula_ptr.npy", fm_ptr)
    np.save(out_dir / "mol_exact_mass.npy", mol_exact_mass)
    np.save(out_dir / "mol_np_flag.npy", mol_np_flag)
    np.save(out_dir / "mol_elem10.npy", mol_elem10)
    np.save(out_dir / "mol_fp4263_packed.npy", mol_fp4263)
    np.save(out_dir / "mol_fp10226_packed.npy", mol_fp10226)
    np.save(out_dir / "mol_fpnet_v9_folds.npy", mol_folds)

    # Sort spectra contiguously by mol_id
    raw_mol_arr = np.asarray(raw_mol_id, dtype=np.int32)
    order = np.argsort(raw_mol_arr, kind="mergesort")
    row_to_spec_idx = np.empty(n_specs, dtype=np.int32)
    row_to_spec_idx[order] = np.arange(n_specs, dtype=np.int32)

    spec_mol_id = raw_mol_arr[order]
    mol_counts = np.bincount(spec_mol_id, minlength=n_mols)
    mol_spec_indptr = np.zeros(n_mols + 1, dtype=np.int64)
    np.cumsum(mol_counts, out=mol_spec_indptr[1:])
    np.save(out_dir / "mol_spec_indptr.npy", mol_spec_indptr)

    np.save(out_dir / "spec_mol_id.npy", spec_mol_id)
    np.save(out_dir / "spec_prec_mz.npy", np.asarray(raw_prec_mz, dtype=np.float64)[order])
    np.save(out_dir / "spec_adduct_id.npy", np.asarray(raw_adduct_id, dtype=np.int16)[order])
    np.save(out_dir / "spec_mode.npy", np.asarray(raw_mode, dtype=np.uint8)[order])
    np.save(out_dir / "spec_is_enveda.npy", np.asarray(raw_is_enveda, dtype=np.uint8)[order])
    np.save(out_dir / "spec_ce_ev.npy", np.asarray(raw_ce_ev, dtype=np.float32)[order])
    np.save(out_dir / "spec_is_ramp.npy", np.asarray(raw_is_ramp, dtype=np.uint8)[order])

    sorted_num_peaks = np.asarray(raw_num_peaks, dtype=np.int64)[order]
    spec_peak_indptr = np.zeros(n_specs + 1, dtype=np.int64)
    np.cumsum(sorted_num_peaks, out=spec_peak_indptr[1:])
    np.save(out_dir / "spec_peak_indptr.npy", spec_peak_indptr)
    total_peaks = int(spec_peak_indptr[-1])

    # Pass 2: Stream peaks directly into memmapped `peak_mz_q.npy` and `peak_it_q.npy`
    t_pk = time.perf_counter()
    peak_mz_mm = np.lib.format.open_memmap(out_dir / "peak_mz_q.npy", mode="w+", dtype=np.int32, shape=(total_peaks,))
    peak_it_mm = np.lib.format.open_memmap(out_dir / "peak_it_q.npy", mode="w+", dtype=np.float32, shape=(total_peaks,))

    row_cursor = 0
    for rg_idx in range(pf.num_row_groups):
        if limit_rows is not None and row_cursor >= n_specs:
            break
        tbl = pf.read_row_group(rg_idx, columns=["ms2_mzs", "ms2_normalized_intensities"])
        n_rg = tbl.num_rows
        if limit_rows is not None and row_cursor + n_rg > n_specs:
            n_rg = n_specs - row_cursor
            tbl = tbl.slice(0, n_rg)

        mzs_col = tbl["ms2_mzs"].to_pylist()
        its_col = tbl["ms2_normalized_intensities"].to_pylist()
        for i in range(n_rg):
            row_i = row_cursor + i
            sid = int(row_to_spec_idx[row_i])
            p0 = int(spec_peak_indptr[sid])
            p1 = int(spec_peak_indptr[sid + 1])
            expected_len = p1 - p0
            if expected_len <= 0:
                continue
            mz_arr = np.asarray(mzs_col[i], dtype=np.float64)
            it_arr = np.asarray(its_col[i], dtype=np.float32)
            if mz_arr.size != expected_len or it_arr.size != expected_len:
                raise RuntimeError(
                    f"Peak count mismatch at row {row_i}: expected={expected_len}, mz={mz_arr.size}, it={it_arr.size}"
                )
            if raw_pos_shift[row_i]:
                mz_arr = mz_arr + ENVEDA_POS_MZ_SHIFT_DA
            peak_mz_mm[p0:p1] = np.rint(mz_arr * 1e4).astype(np.int32)
            peak_it_mm[p0:p1] = it_arr

        row_cursor += n_rg

    peak_mz_mm.flush()
    peak_it_mm.flush()
    del peak_mz_mm, peak_it_mm
    print(f"[build_clean_train_pack] Pass 2 streamed {total_peaks:,} peaks in {time.perf_counter() - t_pk:.1f}s")

    manifest = {
        "schema_version": "clean_pack_v1_mit",
        "synthetic_spectra_count": 0,
        "train_parquet": str(train_parquet),
        "fp_bits_sha256": hashlib.sha256(fp_bits.tobytes()).hexdigest(),
        "n_mols": int(n_mols),
        "n_specs": int(n_specs),
        "n_peaks": int(total_peaks),
        "lotus_np_flagged_mols": int(mol_np_flag.sum()),
        "masked_forbidden_mols": int((mol_folds < 0).sum()),
        "fold_counts": {str(f): int((mol_folds == f).sum()) for f in range(NUM_FOLDS)},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "pack_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Fail-closed zero-leak audit after materializing pack
    verified_folds, audit = verify_and_mask_zero_leak_v2(out_dir, extra_exclude_csvs=exclude_csvs)
    if not np.array_equal(verified_folds, mol_folds):
        np.save(out_dir / "mol_fpnet_v9_folds.npy", verified_folds)
    manifest["zero_leak_audit"] = audit
    (out_dir / "pack_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[build_clean_train_pack] COMPLETE: {manifest}")
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Pure-MIT 2-pass streaming VER30 clean_pack from train.parquet")
    p.add_argument("--train-parquet", type=Path, default=ROOT / "data" / "train.parquet")
    p.add_argument("--fp-bits", type=Path, default=ROOT / "data" / "fp_bits.npy")
    p.add_argument("--natural-products", type=Path, default=ROOT / "data" / "natural_products.parquet")
    p.add_argument("--lotus-keys-txt", type=Path, default=ROOT / "data" / "lotus_cc0_train_ik14.txt")
    p.add_argument("--exclude-csvs", type=Path, nargs="*", default=[FRONTIER_DIR / "zero_leak_forbidden_keys.csv"])
    p.add_argument("--folds-ref", type=Path, default=ROOT / "data" / "folds_ref" / "structures.parquet")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "clean_pack")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit-rows", type=int, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    folds_ref = args.folds_ref if (args.folds_ref is not None and args.folds_ref.is_file()) else None
    nat_prod = args.natural_products if (args.natural_products is not None and args.natural_products.is_file()) else None
    lotus_txt = args.lotus_keys_txt if (args.lotus_keys_txt is not None and args.lotus_keys_txt.is_file()) else None
    build_clean_train_pack(
        train_parquet=args.train_parquet,
        fp_bits_path=args.fp_bits,
        out_dir=args.out_dir,
        natural_products_parquet=nat_prod,
        lotus_keys_txt=lotus_txt,
        exclude_csvs=args.exclude_csvs,
        folds_ref_parquet=folds_ref,
        workers=args.workers,
        limit_rows=args.limit_rows,
    )


if __name__ == "__main__":
    main()
