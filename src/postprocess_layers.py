"""Upgraded post-processing layers for Enveda CASMI 2026.

Implements four targeted fixes/upgrades verified against the official metric:
1. Complete 10-adduct neutral mass conversion (including [M-2H2O+H]+ and [M-H2O-H]-).
2. Metric-exact canonicalization (RemoveStereochemistry BEFORE TautomerEnumerator.Canonicalize)
   and dual-key InChIKey-14 lookup (raw + metric-canonicalized).
3. E180X 1.1 multi-library exemption (>=2 public libraries) with dual-key NP protection.
4. Stage 9 final metric-exact submission sanitizer, duplicate-InChIKey14 reclaimer & backfill.
"""

from __future__ import annotations

import math
import os
import shutil
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

# Exact monoisotopic adduct mass shifts (precursor_mz - neutral_mass)
# Covers all 10 standardized test.parquet adducts + common external-library aliases.
ADDUCT_DELTA = {
    "[M+H]+": 1.00727647,
    "[M+NH4]+": 18.03382555,
    "[M-H2O+H]+": -17.00328822,
    "[M-2H2O+H]+": -35.01385290,
    "[M+Na]+": 22.98921873,
    "[M+K]+": 38.96315810,
    "[M-H]-": -1.00727647,
    "[M-H2O-H]-": -19.01784115,
    "[M+CH2O2-H]-": 44.99820285,
    "[M+Cl]-": 34.96940126,
    "[M+HCOO]-": 44.99820285,
    "[M+CHO2]-": 44.99820285,
    "[M+CH3COO]-": 59.01385100,
}

POS_COMPAT = frozenset({"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+"})
NEG_COMPAT = frozenset(
    {"[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+HCOO]-", "[M+CHO2]-", "[M+CH3COO]-"}
)


def compute_query_neutral_mass(
    precursor_mz: float, adduct: str = "", ionization_mode: str = "positive"
) -> float:
    """Recover neutral monoisotopic mass from precursor m/z, adduct, and polarity."""
    mode = 1 if "pos" in str(ionization_mode or "positive").lower() else -1
    adduct_str = str(adduct or "").strip()
    delta = ADDUCT_DELTA.get(adduct_str, 1.00727647 * mode)
    return float(precursor_mz) - delta


def make_ik14_keyers():
    """Return memoized (metric_ik14, dual_ik14) callables under RDKit."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    taut_enum = rdMolStandardize.TautomerEnumerator()
    metric_cache: dict[str, str | None] = {}
    dual_cache: dict[str, tuple[str | None, str | None]] = {}

    def metric_ik14(smi: str) -> str | None:
        if not isinstance(smi, str) or not smi or ";" in smi:
            return None
        if smi not in metric_cache:
            val = None
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    Chem.RemoveStereochemistry(mol)
                    canon = taut_enum.Canonicalize(mol)
                    ik = Chem.MolToInchiKey(canon)
                    val = ik[:14] if ik else None
            except Exception:
                val = None
            metric_cache[smi] = val
        return metric_cache[smi]

    def dual_ik14(smi: str) -> tuple[str | None, str | None]:
        if not isinstance(smi, str) or not smi or ";" in smi:
            return (None, None)
        if smi not in dual_cache:
            raw_k = None
            met_k = None
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    ik_raw = Chem.MolToInchiKey(mol)
                    raw_k = ik_raw[:14] if ik_raw else None
                    Chem.RemoveStereochemistry(mol)
                    canon = taut_enum.Canonicalize(mol)
                    ik_met = Chem.MolToInchiKey(canon)
                    met_k = ik_met[:14] if ik_met else None
            except Exception:
                raw_k, met_k = None, None
            dual_cache[smi] = (raw_k, met_k)
        return dual_cache[smi]

    return metric_ik14, dual_ik14


def is_in_key_set(dual_pair: tuple[str | None, str | None], key_set: set[str]) -> bool:
    """Return True if either raw or metric-canonicalized InChIKey-14 hits key_set."""
    raw_k, met_k = dual_pair
    return bool((raw_k and raw_k in key_set) or (met_k and met_k in key_set))


def blend_multi_scorer_z(
    score_frames_with_weights: list[tuple[pd.DataFrame, float]],
) -> pd.DataFrame:
    """Blend multiple scorer feature DataFrames via within-molecule z-score fusion.

    Renormalizes weights dynamically per row across models with finite scores and neural_ok == True.
    Expects each DataFrame to contain ['molecule_id', 'smiles', 'neural_score', 'neural_ok'].
    """
    if not score_frames_with_weights:
        raise ValueError("score_frames_with_weights must not be empty")

    base = score_frames_with_weights[0][0].copy()
    base["molecule_id"] = base["molecule_id"].astype(str)
    base["smiles"] = base["smiles"].astype(str)
    idx_cols = ["molecule_id", "smiles"]
    base_idx = base.set_index(idx_cols)

    num = pd.Series(0.0, index=base_idx.index, dtype=float)
    den = pd.Series(0.0, index=base_idx.index, dtype=float)
    cos_num = pd.Series(0.0, index=base_idx.index, dtype=float)
    fp_num = pd.Series(0.0, index=base_idx.index, dtype=float)
    std_num = pd.Series(0.0, index=base_idx.index, dtype=float)
    aux_den = pd.Series(0.0, index=base_idx.index, dtype=float)

    for df, weight in score_frames_with_weights:
        w = float(weight)
        if w <= 0.0 or df is None or df.empty:
            continue
        cur = df.copy()
        cur["molecule_id"] = cur["molecule_id"].astype(str)
        cur["smiles"] = cur["smiles"].astype(str)
        cur = cur.drop_duplicates(subset=idx_cols).set_index(idx_cols).reindex(base_idx.index)

        sc = pd.to_numeric(cur["neural_score"], errors="coerce").astype(float)
        ok = cur["neural_ok"].fillna(False).astype(bool) & np.isfinite(sc)
        valid_sc = sc.where(ok)
        grp = valid_sc.groupby(level=0)
        z = ((valid_sc - grp.transform("mean")) / grp.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)).fillna(0.0)

        num = num + (w * z).where(ok, 0.0)
        den = den + pd.Series(np.where(ok, w, 0.0), index=base_idx.index, dtype=float)

        if "neural_cos" in cur.columns and "neural_fp" in cur.columns:
            has_fp = ok & np.isfinite(pd.to_numeric(cur["neural_fp"], errors="coerce"))
            if has_fp.any():
                cos_v = pd.to_numeric(cur["neural_cos"], errors="coerce").fillna(0.0)
                fp_v = pd.to_numeric(cur["neural_fp"], errors="coerce").fillna(0.0)
                std_v = (
                    pd.to_numeric(cur["neural_std"], errors="coerce").fillna(0.0)
                    if "neural_std" in cur.columns
                    else pd.Series(0.0, index=base_idx.index)
                )
                cos_num = cos_num + (w * cos_v).where(has_fp, 0.0)
                fp_num = fp_num + (w * fp_v).where(has_fp, 0.0)
                std_num = std_num + (w * std_v).where(has_fp, 0.0)
                aux_den = aux_den + pd.Series(np.where(has_fp, w, 0.0), index=base_idx.index, dtype=float)

    has_any = den > 0.0
    base_idx["neural_score"] = np.where(has_any, num / den.clip(lower=1e-9), 0.0)
    has_aux = aux_den > 0.0
    if "neural_cos" in base_idx.columns:
        base_idx["neural_cos"] = np.where(has_aux, cos_num / aux_den.clip(lower=1e-9), 0.0)
    if "neural_fp" in base_idx.columns:
        base_idx["neural_fp"] = np.where(has_aux, fp_num / aux_den.clip(lower=1e-9), 0.0)
    if "neural_std" in base_idx.columns:
        base_idx["neural_std"] = np.where(has_aux, std_num / aux_den.clip(lower=1e-9), 0.0)
    base_idx["neural_ok"] = has_any
    return base_idx.reset_index()


def refx_scores(keys: list[str | None], ref_of: dict[str, float]) -> np.ndarray:
    """Per-list log1p(n_references), z-scored within the candidate list."""
    v = np.array([ref_of.get(k, 0.0) if k else 0.0 for k in keys], dtype=float)
    if v.size < 2:
        return v
    sd = float(v.std())
    if sd <= 1e-12:
        return np.zeros(v.size, dtype=float)
    return (v - v.mean()) / sd


def refx_reorder(
    cands: list[str],
    score: list[float] | np.ndarray,
    lam: float = 0.18,
) -> list[str]:
    """Rank 1 strictly locked; Ranks 2-25 sorted by 1/(pos+1) + lam * z_ref."""
    n = len(cands)
    if n < 3:
        return list(cands)
    rest = sorted(
        range(1, n),
        key=lambda i: (-(1.0 / (i + 1) + float(lam) * float(score[i])), i),
    )
    return [cands[0]] + [cands[i] for i in rest]


def axv_select_c1(
    delta_ll: float | None,
    base_c1: float = 1.5,
    fav_c1: float = 1.25,
    against_c1: float = 2.0,
    fav_thresh: float = 0.5,
    against_thresh: float = -1.5,
) -> float:
    """Select VT Rank-1 merge margin c1 conditioned on APRIOR adduct log-likelihood delta."""
    if delta_ll is None:
        return float(base_c1)
    d = float(delta_ll)
    if d >= fav_thresh:
        return float(fav_c1)
    if d <= against_thresh:
        return float(against_c1)
    return float(base_c1)


def merge_frigid_candidates(
    lists_map: dict[str, list[str]],
    frigid_records: dict[str, dict],
    query_nm_map: dict[str, list[float]],
    lib_max_map: dict[str, float],
    restpos_set: set[str],
    frag_scorer=None,
    max_ppm: float = 8.0,
    max_heavy_atoms: int = 45,
) -> tuple[dict[str, list[str]], dict]:
    """Merge mass-gated FRIGID de novo candidates ONLY into Ranks 4+ of restpos weak molecules."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    del frag_scorer  # Unused when Ranks 1-3 are strictly locked
    RDLogger.DisableLog("rdApp.*")
    metric_ik14, _ = make_ik14_keyers()

    mw_cache: dict[str, float | None] = {}
    valid_cache: dict[str, tuple[bool, int]] = {}

    def _validate(smi: str) -> tuple[bool, int]:
        if smi not in valid_cache:
            ok, ha = False, 0
            try:
                m = Chem.MolFromSmiles(smi)
                if (
                    m is not None
                    and len(Chem.GetMolFrags(m)) == 1
                    and not any(a.GetNumRadicalElectrons() > 0 for a in m.GetAtoms())
                ):
                    ha = int(m.GetNumHeavyAtoms())
                    if 1 <= ha <= max_heavy_atoms:
                        mw_cache[smi] = float(CalcExactMolWt(m))
                        ok = True
            except Exception:
                ok = False
            valid_cache[smi] = (ok, ha)
        return valid_cache[smi]

    def _passes_ppm(mid: str, smi: str) -> bool:
        nms = query_nm_map.get(mid)
        if not nms:
            return True
        mw = mw_cache.get(smi)
        if mw is None or mw <= 0:
            return False
        return any(abs(mw - nm) / nm * 1e6 <= max_ppm for nm in nms)

    out_map: dict[str, list[str]] = {}
    stats = dict(
        total=len(lists_map),
        with_frigid=0,
        skipped_lib=0,
        skipped_notrestpos=0,
        restpos_touched=0,
        notrestpos_touched=0,
        inserted=0,
        mass_rejected=0,
        dup_rejected=0,
    )

    for mid, orig in lists_map.items():
        lst = list(orig)
        rec = frigid_records.get(mid)
        lib_val = float(lib_max_map.get(mid, 0.0))
        if not rec or len(lst) < 3:
            out_map[mid] = lst[:25]
            continue
        if lib_val >= 0.825:
            stats["skipped_lib"] += 1
            out_map[mid] = lst[:25]
            continue
        if mid not in restpos_set:
            stats["skipped_notrestpos"] += 1
            out_map[mid] = lst[:25]
            continue

        stats["with_frigid"] += 1
        existing_keys = {k for k in (metric_ik14(s) for s in lst) if k}

        accepted: list[tuple[str, float, str]] = []
        seen_new_keys: set[str] = set()
        for pred in rec.get("preds", []):
            if not isinstance(pred, (list, tuple)) or len(pred) < 3:
                continue
            smi, sim = str(pred[0]).strip(), float(pred[2])
            if not smi or ";" in smi:
                continue
            ok, _ = _validate(smi)
            if not ok:
                continue
            if not _passes_ppm(mid, smi):
                stats["mass_rejected"] += 1
                continue
            k14 = metric_ik14(smi)
            if k14 is None or k14 in existing_keys or k14 in seen_new_keys:
                stats["dup_rejected"] += 1
                continue
            seen_new_keys.add(k14)
            accepted.append((smi, sim, k14))

        if not accepted or accepted[0][1] < 0.74:
            out_map[mid] = lst[:25]
            continue

        cur = list(lst)
        # Strictly protect Ranks 1-3 (indices 0, 1, 2): insert at Ranks 4, 7, 11 (indices 3, 6, 10)
        cur.insert(min(3, len(cur)), accepted[0][0])
        stats["inserted"] += 1
        for (smi, sim, _), slot in zip(accepted[1:], (6, 10)):
            if sim < 0.71:
                break
            cur.insert(min(slot, len(cur)), smi)
            stats["inserted"] += 1
        stats["restpos_touched"] += 1

        final_lst: list[str] = []
        seen_out: set[str] = set()
        for s in cur:
            k14 = metric_ik14(s)
            if k14 and k14 not in seen_out and s not in final_lst:
                seen_out.add(k14)
                final_lst.append(s)
                if len(final_lst) >= 25:
                    break
        lock_n = min(3, len(lst), len(final_lst))
        assert final_lst[:lock_n] == lst[:lock_n], f"FRIGID violated Ranks 1-3 lock for {mid}"
        out_map[mid] = final_lst if final_lst else lst[:25]

    return out_map, stats


def npx_reorder(
    cands: list[str],
    p: list[float | None],
    in_table: list[bool],
    lam: float = 0.35,
    gamma: float = 1.5,
    clip: float = 4.0,
    lead_max: float = 0.02,
    alt_min: float = 0.60,
    alt_depth: int = 5,
    rank1: bool = True,
) -> list[str]:
    """Reorder candidates using NPX log-odds prior with gated Rank-1 NP promotion."""
    n = len(cands)
    if n < 2:
        return list(cands)

    def logit(x: float | None) -> float:
        if x is None:
            return 0.0
        xc = min(max(float(x), 1e-6), 1.0 - 1e-6)
        return max(-clip, min(clip, math.log(xc / (1.0 - xc))))

    order = list(range(n))
    if rank1 and p[0] is not None and p[0] < lead_max and not in_table[0]:
        alt = [
            i
            for i in range(1, min(alt_depth, n))
            if in_table[i] and p[i] is not None and p[i] > alt_min
        ]
        if alt:
            j = alt[0]
            order = [j, 0] + [i for i in range(1, n) if i != j]
    head, rest = order[0], order[1:]
    rest = sorted(rest, key=lambda i: (-(-gamma * math.log(i + 1) + lam * logit(p[i])), i))
    return [cands[head]] + [cands[i] for i in rest]


def ex_sets_v11(
    train_path: str | Path,
    inp: str | Path,
    common_min: int = 2,
    solo_a: tuple[str, ...] = (),
) -> tuple[set[str], set[str], set[str], set[str], dict]:
    """Build E180X 1.0-Safe Tier A, Tier B, NP set, and common-library exemption set.

    Default solo_a=() keeps pluskal_ms2 out of Tier A (226/250 panel NPs appear in pluskal_ms2)
    while retaining common_min=2 multi-library exemption so uncatalogued common metabolites are safe.
    """
    import pyarrow.parquet as pq

    tbl = pq.read_table(train_path, columns=["ingest_lib", "inchikey14"]).to_pandas().drop_duplicates()
    e180 = set(tbl.loc[tbl["ingest_lib"] == "enveda-180", "inchikey14"].dropna().astype(str))
    other = set(
        tbl.loc[~tbl["ingest_lib"].isin(["enveda-180", "enveda-np-examples"]), "inchikey14"]
        .dropna()
        .astype(str)
    )
    nat: set[str] = set()
    found: list[str] = []

    def _find_first(name: str) -> Path | None:
        hits = sorted(
            (p for p in Path(inp).rglob(name) if "sample_submission" not in p.parts),
            key=lambda p: len(str(p)),
        )
        return hits[0] if hits else None

    pool = _find_first("pool_meta.parquet")
    if pool is not None:
        pm = pq.read_table(pool, columns=["key", "src"]).to_pandas()
        nat |= set(pm.loc[pm["src"] >= 2, "key"].dropna().astype(str))
        found.append("pool_meta")

    npt = _find_first("natural_products.parquet")
    if npt is not None:
        cols = pq.read_schema(npt).names
        read_cols = [c for c in ("ik14", "scorer_key") if c in cols]
        if read_cols:
            df = pq.read_table(npt, columns=read_cols).to_pandas()
            for c in df.columns:
                nat |= set(df[c].dropna().astype(str))
        found.append("natural_products")

    lot = _find_first("candidates_lotus.parquet")
    if lot is not None:
        try:
            ldf = pq.read_table(lot, columns=["inchikey14"]).to_pandas()
            nat |= set(ldf["inchikey14"].dropna().astype(str))
            found.append("lotus")
        except Exception:
            pass

    if not found:
        raise FileNotFoundError("no natural-product key table found")

    o = tbl.loc[~tbl["ingest_lib"].isin(["enveda-180", "enveda-np-examples"])].dropna(
        subset=["inchikey14"]
    )
    nlib = o.groupby("inchikey14")["ingest_lib"].nunique()
    common = set(nlib.index[nlib >= common_min].astype(str))
    solo = (
        set(
            o.loc[
                o["ingest_lib"].isin(solo_a) & o["inchikey14"].isin(set(nlib.index[nlib == 1])),
                "inchikey14",
            ].astype(str)
        )
        if solo_a
        else set()
    )
    tier_a = ((e180 - nat) | ((solo - e180) - nat)) - common
    tier_b = ((other - e180) - nat) - common - tier_a
    info = dict(
        e180=len(e180),
        other=len(other),
        natural=len(nat),
        tier_a=len(tier_a),
        tier_b=len(tier_b),
        common_exempt=len(common - nat),
        solo_to_a=len((solo - e180) - nat),
        tables=found,
    )
    return tier_a, tier_b, nat, common, info


def npf_family(v) -> str | None:
    """Extract the primary biosynthetic pathway name from np_pathway values."""
    import re

    if v is None:
        return None
    if not isinstance(v, str):
        try:
            seq = list(v)
            v = seq[0] if seq else None
        except TypeError:
            v = str(v)
    if v is None:
        return None
    txt = str(v).strip()
    if not txt or txt.lower() in ("nan", "none", "unknown", "[]"):
        return None
    head = re.split(r"[|;,]", txt.strip("[]'\" "))[0].strip(" '\"")
    return head or None


def npf_reorder(
    cands: list[str],
    fam_scores: list[float | None],
    lam: float = 0.35,
    gamma: float = 1.5,
) -> list[str]:
    """Reorder Ranks 2-25 by biosynthetic family log-odds with Rank 1 strictly locked."""
    if len(cands) < 3:
        return list(cands)
    rest = sorted(
        range(1, len(cands)),
        key=lambda i: (-(-float(gamma) * math.log(i + 1) + float(lam) * float(fam_scores[i] or 0.0)), i),
    )
    return [cands[0]] + [cands[i] for i in rest]


def vt_nb_rerank_scores(
    base_s: np.ndarray | list[float],
    neural_scores_and_weights: list[tuple[np.ndarray | list[float], float]],
    nb_tanimoto: np.ndarray | list[float] | None,
    best_edge_cos: float | None,
    nb_w: float = 0.20,
) -> np.ndarray:
    """Compute VT top-K joint rerank score including confidence-gated NB neighbour anchors."""
    comb = np.asarray(base_s, dtype=np.float64).copy()

    def _zs(arr: np.ndarray) -> np.ndarray:
        ok = np.isfinite(arr)
        out = np.full(len(arr), -5.0, dtype=np.float64)
        if ok.sum() > 1:
            sd = float(arr[ok].std()) or 1.0
            out[ok] = (arr[ok] - float(arr[ok].mean())) / sd
        return out

    for sc, w in neural_scores_and_weights:
        arr = np.asarray(sc, dtype=np.float64)[: len(comb)]
        comb += float(w) * _zs(arr)

    if nb_tanimoto is not None and len(nb_tanimoto) == len(comb):
        nb_arr = np.asarray(nb_tanimoto, dtype=np.float64)
        if np.any(nb_arr > 0):
            conf_cos = 0.6 if best_edge_cos is None else float(best_edge_cos)
            eff_w = float(nb_w) * min(1.0, (conf_cos / 0.9) ** 4)
            comb += eff_w * _zs(nb_arr)
    return comb


def ex_reorder_dual(
    cands: list[str],
    dual_keys: list[tuple[str | None, str | None]],
    tier_a: set[str],
    tier_b: set[str],
    nat: set[str],
    common: set[str],
    use_b: bool = True,
) -> list[str]:
    """Stable E180X 1.1 demotion using dual InChIKey-14 lookup and NP/common protection."""
    protected = [is_in_key_set(dk, nat) or is_in_key_set(dk, common) for dk in dual_keys]
    a = [not prot and is_in_key_set(dk, tier_a) for dk, prot in zip(dual_keys, protected)]
    b = [
        use_b and not prot and not is_a and is_in_key_set(dk, tier_b)
        for dk, prot, is_a in zip(dual_keys, protected, a)
    ]
    if not any(a) and not any(b):
        return list(cands)
    idx = list(range(len(cands)))
    head = [] if a[0] else [0]
    rest = idx[1:] if head else idx
    order = (
        head
        + [i for i in rest if not a[i] and not b[i]]
        + [i for i in rest if b[i]]
        + [i for i in rest if a[i]]
    )
    return [cands[i] for i in order]


def sanitize_and_backfill_submission(
    work_dir: str | Path,
    sample_submission_path: str | Path,
    test_parquet_path: str | Path | None = None,
    max_rank: int = 25,
    max_ppm: float = 15.0,
    desalt_single_fragment: bool = True,
    purge_impossible_mass_ppm: float | None = None,
    purge_impossible_mass_da: float = 0.005,
) -> dict:
    """Stage 9 fail-closed metric-exact InChIKey-14 sanitizer, desalting, mass purge, dedup & backfill."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    RDLogger.DisableLog("rdApp.*")
    work = Path(work_dir)
    sub_path = work / "submission.csv"
    if not sub_path.is_file():
        raise FileNotFoundError(sub_path)

    backup_path = work / "submission_pre_stage9.csv"
    shutil.copy2(sub_path, backup_path)

    try:
        sample = pd.read_csv(sample_submission_path, dtype=str, keep_default_na=False)
        sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        if not {"molecule_id", "smiles"}.issubset(sub.columns):
            raise ValueError("submission.csv missing required columns")
        if not sub["molecule_id"].is_unique:
            raise ValueError("submission.csv has duplicate molecule_id")

        sub_map = dict(zip(sub["molecule_id"].astype(str), sub["smiles"].astype(str)))
        expected_ids = sample["molecule_id"].astype(str).tolist()
        if set(expected_ids) - set(sub_map):
            missing = len(set(expected_ids) - set(sub_map))
            raise ValueError(f"submission.csv missing {missing} molecule_ids from sample_submission")

        metric_ik14, _ = make_ik14_keyers()
        largest_frag = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)

        # Load backup pools in reverse pipeline order (newest pre-overlay first)
        backup_maps: list[dict[str, list[str]]] = []
        for fname in (
            "submission_pre_frontier.csv",
            "submission_pre_icegl2.csv",
            "submission_pre_overlay.csv",
            "submission_before_vt.csv",
            "submission_pre_e180x.csv",
            "submission_pre_npf.csv",
            "submission_pre_npx.csv",
        ):
            bp = work / fname
            if bp.is_file():
                try:
                    bdf = pd.read_csv(bp, dtype=str, keep_default_na=False)
                    backup_maps.append(
                        {
                            str(m): [c.strip() for c in str(s).split(";") if c.strip()]
                            for m, s in zip(bdf["molecule_id"], bdf["smiles"])
                        }
                    )
                except Exception:
                    pass

        # Load outsiders sorted by neural_score descending
        outsider_map: dict[str, list[str]] = {}
        out_path = work / "outsider_neural_features.parquet"
        if out_path.is_file():
            try:
                odf = pd.read_parquet(out_path)
                if {"molecule_id", "smiles", "neural_score"}.issubset(odf.columns):
                    odf = odf.sort_values(
                        ["molecule_id", "neural_score"], ascending=[True, False], kind="stable"
                    )
                    for mid, grp in odf.groupby("molecule_id", sort=False):
                        outsider_map[str(mid)] = grp["smiles"].astype(str).tolist()
            except Exception:
                pass

        # Optional query neutral mass estimates for mass gates
        query_nm: dict[str, list[float]] = {}
        if test_parquet_path is not None and Path(test_parquet_path).is_file():
            try:
                te = pd.read_parquet(
                    test_parquet_path, columns=["molecule_id", "precursor_mz", "adduct", "ionization_mode"]
                )
                for r in te.itertuples(index=False):
                    nm = compute_query_neutral_mass(r.precursor_mz, r.adduct, r.ionization_mode)
                    if np.isfinite(nm) and nm > 0:
                        query_nm.setdefault(str(r.molecule_id), []).append(nm)
            except Exception:
                pass

        parent_cache: dict[str, str] = {}
        mw_cache: dict[str, tuple[float | None, int]] = {}

        def _desalt(smi: str) -> str:
            if not desalt_single_fragment:
                return smi
            if smi not in parent_cache:
                res_smi = smi
                try:
                    m = Chem.MolFromSmiles(smi)
                    if m is not None and len(Chem.GetMolFrags(m)) > 1:
                        pm = largest_frag.choose(m)
                        if pm is not None and len(Chem.GetMolFrags(pm)) == 1:
                            p_s = Chem.MolToSmiles(pm)
                            if p_s:
                                res_smi = p_s
                except Exception:
                    pass
                parent_cache[smi] = res_smi
            return parent_cache[smi]

        def _exact_mw_and_frags(smi: str) -> tuple[float | None, int]:
            if smi not in mw_cache:
                try:
                    m = Chem.MolFromSmiles(smi)
                    if m is None:
                        mw_cache[smi] = (None, 0)
                    else:
                        nfrag = len(Chem.GetMolFrags(m))
                        charged = any(a.GetFormalCharge() != 0 for a in m.GetAtoms())
                        mw = None
                        if nfrag == 1 and not charged:
                            mi = Chem.Mol(m)
                            for a in mi.GetAtoms():
                                a.SetIsotope(0)
                            mw = float(CalcExactMolWt(mi))
                        mw_cache[smi] = (mw, nfrag)
                except Exception:
                    mw_cache[smi] = (None, 0)
            return mw_cache[smi]

        def _passes_mass_gate(mid: str, smi: str, ppm: float = max_ppm, da: float = 0.0) -> bool:
            nms = query_nm.get(mid)
            if not nms:
                return True
            mw, _ = _exact_mw_and_frags(smi)
            if mw is None or mw <= 0:
                return True if da > 0 else False
            return any(abs(mw - nm) <= nm * ppm * 1e-6 + da for nm in nms)

        invalid_dropped = 0
        duplicates_reclaimed = 0
        salts_replaced = 0
        mass_purged = 0
        backfilled_slots = 0
        fallback_used = 0
        cleaned_rows: list[tuple[str, str]] = []
        guess_counts: list[int] = []

        for mid in expected_ids:
            raw_list = [c.strip() for c in sub_map[mid].split(";") if c.strip()]
            kept: list[str] = []
            seen_k14: set[str] = set()
            seen_smi: set[str] = set()

            for cand in raw_list:
                desalted = _desalt(cand)
                k14 = metric_ik14(desalted)
                if k14 is None:
                    invalid_dropped += 1
                    continue
                if k14 in seen_k14 or desalted in seen_smi:
                    duplicates_reclaimed += 1
                    continue
                if desalted != cand:
                    salts_replaced += 1
                seen_k14.add(k14)
                seen_smi.add(desalted)
                kept.append(desalted)
                if len(kept) >= max_rank:
                    break

            if purge_impossible_mass_ppm is not None and mid in query_nm and kept:
                good_mask = [
                    _passes_mass_gate(mid, c, ppm=purge_impossible_mass_ppm, da=purge_impossible_mass_da)
                    for c in kept
                ]
                if any(good_mask) and not all(good_mask):
                    purged_here = good_mask.count(False)
                    mass_purged += purged_here
                    kept = [c for c, ok in zip(kept, good_mask) if ok]
                    seen_k14 = {k for k in (metric_ik14(c) for c in kept) if k}
                    seen_smi = set(kept)

            if len(kept) < max_rank:
                for bmap in backup_maps:
                    for cand in bmap.get(mid, []):
                        if len(kept) >= max_rank:
                            break
                        desalted = _desalt(cand)
                        k14 = metric_ik14(desalted)
                        if k14 is None or k14 in seen_k14 or desalted in seen_smi:
                            continue
                        if (
                            purge_impossible_mass_ppm is not None
                            and mid in query_nm
                            and not _passes_mass_gate(mid, desalted, ppm=purge_impossible_mass_ppm, da=purge_impossible_mass_da)
                        ):
                            continue
                        seen_k14.add(k14)
                        seen_smi.add(desalted)
                        kept.append(desalted)
                        backfilled_slots += 1
                    if len(kept) >= max_rank:
                        break

            if len(kept) < max_rank and mid in outsider_map:
                for cand in outsider_map[mid]:
                    if len(kept) >= max_rank:
                        break
                    desalted = _desalt(cand)
                    k14 = metric_ik14(desalted)
                    if k14 is None or k14 in seen_k14 or desalted in seen_smi:
                        continue
                    if not _passes_mass_gate(mid, desalted, ppm=max_ppm, da=0.0):
                        continue
                    seen_k14.add(k14)
                    seen_smi.add(desalted)
                    kept.append(desalted)
                    backfilled_slots += 1

            if not kept:
                kept = ["CCO"]
                fallback_used += 1

            guess_counts.append(len(kept))
            cleaned_rows.append((mid, ";".join(kept)))

        res = pd.DataFrame(cleaned_rows, columns=["molecule_id", "smiles"])
        assert list(res.columns) == ["molecule_id", "smiles"]
        assert len(res) == len(expected_ids)
        assert res["molecule_id"].tolist() == expected_ids
        assert not res.isna().any().any()
        assert res["smiles"].str.split(";").map(len).between(1, max_rank).all()
        assert res["smiles"].str.split(";").map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()

        tmp = work / f"submission.csv.stage9_{uuid.uuid4().hex}"
        res.to_csv(tmp, index=False)
        reread = pd.read_csv(tmp, dtype=str, keep_default_na=False)
        if not reread.equals(res):
            raise AssertionError("Stage 9 CSV roundtrip check failed")
        os.replace(tmp, sub_path)

        return dict(
            status="applied",
            rows=len(res),
            invalid_dropped=invalid_dropped,
            duplicates_reclaimed=duplicates_reclaimed,
            salts_replaced=salts_replaced,
            mass_purged=mass_purged,
            backfilled_slots=backfilled_slots,
            fallback_used=fallback_used,
            min_guesses=int(min(guess_counts)),
            median_guesses=float(np.median(guess_counts)),
            max_guesses=int(max(guess_counts)),
        )
    except Exception as exc:
        if backup_path.is_file():
            shutil.copy2(backup_path, sub_path)
        return dict(status="failed_closed_restored", error=repr(exc)[:400])
