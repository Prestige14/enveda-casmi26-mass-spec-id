"""Tests for pure-MIT clean_pack builder, zero-leak invariants, FP parity, and frontier trainers."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
FRONTIER_DIR = ROOT / "src" / "frontier"
for d in (SCRIPTS_DIR, FRONTIER_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from build_clean_train_pack import build_clean_train_pack  # noqa: E402
from train_isocross_v1_set_isomer import smiles_to_packed_fp4263  # noqa: E402
from train_mist2026_v2_multispec_gine import (  # noqa: E402
    ENVEDA_POS_MZ_SHIFT_DA,
    FP10226_BITS,
    verify_and_mask_zero_leak_v2,
)
from ver30_common import read_varlen_str  # noqa: E402


def _make_synthetic_parquet(parquet_path: Path) -> list[str]:
    """Create a synthetic micro-train.parquet with >=4 same-formula isomers in train folds, tautomers, and forbidden key."""
    # Includes 10 distinct C8H8O3 isomers so >=4 remain in train_mols (folds != 0) for IsoCross-v1,
    # plus 4 C15H10O7 flavonoids, keto-enol tautomer pair, and forbidden dopamine.
    smiles_list = [
        "Cc1cccc(C(=O)O)c1O",                       # C8H8O3 3-methylsalicylic acid
        "Cc1ccc(C(=O)O)c(O)c1",                     # C8H8O3 4-methylsalicylic acid
        "Cc1ccc(O)c(C(=O)O)c1",                     # C8H8O3 5-methylsalicylic acid
        "Cc1cccc(O)c1C(=O)O",                       # C8H8O3 6-methylsalicylic acid
        "Cc1cc(O)cc(C(=O)O)c1",                     # C8H8O3 3-hydroxy-5-methylbenzoic acid
        "Cc1cc(C(=O)O)ccc1O",                       # C8H8O3 4-hydroxy-3-methylbenzoic acid
        "COC(=O)c1ccccc1O",                         # C8H8O3 methyl salicylate
        "COC(=O)c1cccc(O)c1",                       # C8H8O3 methyl 3-hydroxybenzoate
        "COC(=O)c1ccc(O)cc1",                       # C8H8O3 methyl 4-hydroxybenzoate
        "COc1ccccc1C(=O)O",                         # C8H8O3 2-methoxybenzoic acid
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",   # C15H10O7 quercetin
        "O=c1c(O)c(-c2ccc(O)cc2O)oc2cc(O)cc(O)c12",     # C15H10O7 morin
        "O=c1c(O)c(-c2cc(O)c(O)c(O)c2)oc2cc(O)ccc12",   # C15H10O7 robinetin
        "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)c(O)c(O)c12",   # C15H10O7 6-OH-luteolin
        "NCCc1ccc(O)c(O)c1",                        # index 14: forbidden via CSV
        # Keto-enol tautomer pair sharing v13_key
        "O=C1C=CC(=O)c2ccccc12",
        "Oc1ccc(O)c2ccccc12",
        "CC(C)(C)c1ccc(O)cc1",
    ]
    from rdkit import Chem
    rows = []
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        ik14 = Chem.MolToInchiKey(mol)[:14]
        is_env = (idx % 2 == 0)
        mzs = [93.0335, 121.0284, 153.0182, 229.0501, 257.0444]
        its = [0.25, 0.55, 1.0, 0.35, 0.45]
        rows.append({
            "ingest_lib": "enveda-180" if is_env else "gnps",
            "normalized_smiles": smi,
            "inchikey14": ik14,
            "ionization_mode": "positive",
            "adduct": "[M+H]+",
            "precursor_mz": 303.050 + (idx % 3) * 0.001,
            "collision_energy_ev": [20.0, 40.0, 60.0] if idx % 3 == 0 else [35.0],
            "num_peaks": len(mzs),
            "ms2_mzs": mzs,
            "ms2_normalized_intensities": its,
        })
        if idx % 2 == 1:
            rows.append({
                "ingest_lib": "gnps",
                "normalized_smiles": smi,
                "inchikey14": ik14,
                "ionization_mode": "negative",
                "adduct": "[M-H]-",
                "precursor_mz": 301.035 + (idx % 3) * 0.001,
                "collision_energy_ev": None,
                "num_peaks": 3,
                "ms2_mzs": [93.0335, 151.003, 178.998],
                "ms2_normalized_intensities": [0.4, 1.0, 0.6],
            })

    tbl = pa.Table.from_pylist(rows)
    pq.write_table(tbl, parquet_path)
    return smiles_list


@pytest.fixture(scope="module")
def synthetic_pack(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str, list[str]]:
    tmp_dir = tmp_path_factory.mktemp("clean_pack_mod")
    pq_path = tmp_dir / "mini_train.parquet"
    smiles_list = _make_synthetic_parquet(pq_path)

    fp_bits = np.load(ROOT / "data" / "fp_bits.npy")
    fp_bits_path = tmp_dir / "fp_bits.npy"
    np.save(fp_bits_path, fp_bits)

    from rdkit import Chem
    forb_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles_list[14]))[:14]
    forb_csv = tmp_dir / "forbidden.csv"
    with forb_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["v13_key"])
        w.writerow([forb_ik])

    out_dir = tmp_dir / "clean_pack"
    build_clean_train_pack(
        train_parquet=pq_path,
        fp_bits_path=fp_bits_path,
        out_dir=out_dir,
        exclude_csvs=[forb_csv],
        workers=1,
    )
    return out_dir, forb_csv, forb_ik, smiles_list


def test_clean_pack_builder_zero_leak_and_fp_parity(synthetic_pack: tuple[Path, Path, str, list[str]]) -> None:
    out_dir, forb_csv, forb_ik, smiles_list = synthetic_pack
    folds, audit = verify_and_mask_zero_leak_v2(out_dir, extra_exclude_csvs=[forb_csv])
    assert audit["cross_fold_leak"] == 0
    assert audit["forbidden_overlap"] == 0

    mol_v13 = np.load(out_dir / "mol_v13_key.npy")
    assert len(mol_v13) == len(smiles_list)
    for idx, k in enumerate(mol_v13):
        if k.decode("ascii") == forb_ik:
            assert folds[idx] == -1

    fp4 = np.load(out_dir / "mol_fp4263_packed.npy")
    fp10 = np.load(out_dir / "mol_fp10226_packed.npy")
    assert fp10.shape == (len(smiles_list), 1279)
    smi_buf = np.load(out_dir / "mol_smiles_bytes.npy")
    smi_ptr = np.load(out_dir / "mol_smiles_ptr.npy")
    for idx in range(len(smiles_list)):
        smi = read_varlen_str(smi_buf, smi_ptr, idx)
        assert np.array_equal(fp4[idx], smiles_to_packed_fp4263(smi)), f"FP4263 mismatch on {smi}"

    s_env = np.load(out_dir / "spec_is_enveda.npy")
    s_prec = np.load(out_dir / "spec_prec_mz.npy")
    assert s_env.sum() > 0
    assert np.isfinite(s_prec).all()
    assert np.isclose(s_prec[0], 303.050 + ENVEDA_POS_MZ_SHIFT_DA, atol=1e-7)


@pytest.mark.parametrize(
    "script_name,extra_args",
    [
        ("train_fpnet_v9_v2_clean.py", ["--k-hard", "3", "--d-model", "64"]),
        ("train_isocross_v1_set_isomer.py", ["--k-cands", "4", "--d-model", "64"]),
        ("train_fiora_v2_bondcleave.py", ["--k-hard", "3", "--d-model", "64", "--n-layers", "2"]),
    ],
)
def test_frontier_trainers_smoke_test(
    synthetic_pack: tuple[Path, Path, str, list[str]],
    script_name: str,
    extra_args: list[str],
    tmp_path: Path,
) -> None:
    pack_dir, forb_csv, _, _ = synthetic_pack
    out_dir = tmp_path / script_name.replace(".py", "")
    cmd = [
        sys.executable,
        str(FRONTIER_DIR / script_name),
        "--pack-dir",
        str(pack_dir),
        "--exclude-csvs",
        str(forb_csv),
        "--out-dir",
        str(out_dir),
        *extra_args,
        "--smoke-test",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, f"{script_name} --smoke-test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_rtx5060_cuda_bf16_sanity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not active under current interpreter")
    x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = (x @ w).pow(2).mean()
    y.backward()
    assert torch.isfinite(y).item()
    assert x.grad is not None and torch.isfinite(x.grad).all().item()


def test_kaggle_train_notebook_generation_and_syntax(tmp_path: Path) -> None:
    import ast
    import nbformat
    from build_kaggle_train_notebook import build_notebook

    out_nb = tmp_path / "train_frontier_t4x2.ipynb"
    p = build_notebook(out_nb)
    assert p.is_file()
    assert p.stat().st_size < 950_000

    nb = nbformat.read(str(p), as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) == 5
    for idx, c in enumerate(code_cells):
        ast.parse("".join(c.source), filename=f"cell_{idx}.py")

    assert "rdkit==2026.03.3" in "".join(code_cells[0].source)
    assert "/tmp/clean_pack" in "".join(code_cells[2].source)
    assert nb.metadata["kaggle"]["isInternetEnabled"] is True
    assert nb.metadata["kaggle"]["isGpuEnabled"] is True

