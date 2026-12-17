"""Official CASMI 2026 MRR@25 evaluation metric extracted from casmi-mean-reciprocal-rank.ipynb.

Matches the competition metric notebook (V14) verbatim for local validation under pinned rdkit==2026.3.3.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

EXPECTED_RDKIT_VERSION = "2026.03.3"
RDKIT_REQUIREMENT = "rdkit==2026.3.3"
RDKIT_WHEEL_DIR = "/kaggle/input/datasets/metric/rdkit-2026-3-3-wheel"

Chem = None
_tautomer_canonicalizer = None


class HostVisibleError(Exception):
    pass


class ParticipantVisibleError(Exception):
    pass


def install_dependencies() -> None:
    """Make RDKit importable, installing from RDKIT_WHEEL_DIR only if not already installed."""
    global Chem, _tautomer_canonicalizer
    if Chem is not None:
        return

    try:
        import rdkit
    except ImportError:
        if not os.path.isdir(RDKIT_WHEEL_DIR):
            raise HostVisibleError(
                f"{RDKIT_WHEEL_DIR} does not exist, so {RDKIT_REQUIREMENT} cannot be installed. "
                "Attach the wheel dataset to the metric notebook as an input."
            )
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            f"--find-links={RDKIT_WHEEL_DIR}",
            RDKIT_REQUIREMENT,
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            available = sorted(os.listdir(RDKIT_WHEEL_DIR))
            raise HostVisibleError(
                f'{" ".join(command)} exited {result.returncode}. '
                f"Python {sys.version_info.major}.{sys.version_info.minor}; "
                f"{RDKIT_WHEEL_DIR} contains {available}. "
                f"stderr: {result.stderr[-1500:]} stdout: {result.stdout[-1500:]}"
            )
        importlib.invalidate_caches()
        try:
            import rdkit
        except ImportError as err:
            raise HostVisibleError(f"{RDKIT_REQUIREMENT} installed but still not importable: {err}")

    from rdkit import Chem as _Chem
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    if rdkit.__version__ != EXPECTED_RDKIT_VERSION:
        warnings.warn(
            f"RDKit version mismatch: solution={EXPECTED_RDKIT_VERSION}, scoring={rdkit.__version__}. Canonicalization may differ.",
            UserWarning,
        )
    Chem = _Chem
    _tautomer_canonicalizer = rdMolStandardize.TautomerEnumerator()


def canonicalize_smiles_to_ik14(smiles: str) -> str | None:
    """Canonicalize SMILES to InChIKey14 (stereo stripped BEFORE tautomer canonicalization), or None."""
    install_dependencies()
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        canonical_mol = _tautomer_canonicalizer.Canonicalize(mol)
        inchikey = Chem.MolToInchiKey(canonical_mol)
        return inchikey[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def heavy_atom_composition(smiles: str):
    """Heavy-atom element counts (excluding H, ignoring charge) as a hashable tuple, or None."""
    install_dependencies()
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    counts = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    return tuple(sorted(counts.items()))


def score(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str,
    max_rank: int = 25,
) -> float:
    """Score CASMI submissions using Mean Reciprocal Rank @ max_rank."""
    install_dependencies()
    if not isinstance(max_rank, (int, np.integer)) or max_rank < 1:
        raise ValueError(f"max_rank must be a positive integer, got {max_rank!r}")
    required = ["molecule_id", "smiles"]
    if not all(c in submission.columns for c in required):
        raise ParticipantVisibleError(f"Missing columns: {required}")
    if len(submission) == 0:
        raise ParticipantVisibleError("Submission is empty")
    if submission[required].isna().any().any():
        raise ParticipantVisibleError("NaN in required columns")
    if "smiles" not in solution.columns:
        raise ParticipantVisibleError("Solution missing smiles column")
    if submission["molecule_id"].duplicated().any():
        raise ParticipantVisibleError("Each molecule_id must appear exactly once")

    guesses_by_molecule = {}
    for molecule_id, raw_guesses in zip(submission["molecule_id"], submission["smiles"]):
        parsed = [candidate.strip() for candidate in str(raw_guesses).split(";")]
        parsed = [candidate for candidate in parsed if candidate]
        if not parsed:
            raise ParticipantVisibleError(f"No guesses for molecule_id {molecule_id}")
        if len(parsed) > max_rank:
            raise ParticipantVisibleError(
                f"At most {max_rank} semicolon-separated guesses per molecule_id, got {len(parsed)} for {molecule_id}"
            )
        guesses_by_molecule[molecule_id] = parsed

    gate_keys = {s: heavy_atom_composition(s) for guesses in guesses_by_molecule.values() for s in guesses}

    unknown_ids = set(submission["molecule_id"]) - set(solution["molecule_id"])
    if unknown_ids:
        print(f"Unknown molecule_ids: {sorted(unknown_ids)[:5]}{'...' if len(unknown_ids) > 5 else ''}")

    sol_dict = {}
    for _, row in solution.iterrows():
        molecule_id = row["molecule_id"]
        accept_smiles = row["smiles"] if isinstance(row["smiles"], str) else ""
        candidates = [s for s in accept_smiles.split(",") if s]
        if not candidates:
            raise HostVisibleError(f"Solution has no answer SMILES for molecule_id {molecule_id}")
        accept_ik14s = {k for k in map(canonicalize_smiles_to_ik14, candidates) if k}
        accept_keys = {k for k in map(heavy_atom_composition, candidates) if k}
        if not accept_ik14s or not accept_keys:
            raise HostVisibleError(f"Solution SMILES for molecule_id {molecule_id} could not be parsed: {accept_smiles!r}")
        sol_dict[molecule_id] = (accept_ik14s, accept_keys)

    canon_cache = {}

    def canon(smiles: str) -> str | None:
        if smiles not in canon_cache:
            canon_cache[smiles] = canonicalize_smiles_to_ik14(smiles)
        return canon_cache[smiles]

    scores = []
    for mol_id, (acceptable, accept_keys) in sol_dict.items():
        ap = 0.0
        for rank, guess in enumerate(guesses_by_molecule.get(mol_id, []), 1):
            if gate_keys[guess] not in accept_keys:
                continue
            if canon(guess) in acceptable:
                ap = 1.0 / rank
                break
        scores.append(ap)

    return float(np.mean(scores))
