#!/usr/bin/env python3
"""Zero-Leak CPU CV Calibration & Ablation Harness for V13 (0% Laptop GPU Load).

Evaluates strictly out-of-fold Fold-0 Enveda timsTOF molecules from `data/clean_pack`
across POS-only, NEG-only, and Dual POS+NEG regimes using the exact compressed inference
bundle embedded in `scripts/build_notebooks.py`.

Outputs `reports/v13_cv_calibration.json`:
1. Per-pillar MRR@25 & Top-1 across POS-only / NEG-only / Dual.
2. Optimal polarity-specific pillar weights (MIST, FPNet-v9-v2, FIORA-v2, IsoCross-v1).
3. Base rank prior ablation: `zscore(1/rank)` vs `1/(k_off + rank)` (`k_off` in {3, 4, 6, 8, 12}) + `wf`.
4. Unlocked Rank-1 swap margin & vote calibration (`dz_front`, `min_votes`) targeting >=75% swap precision.
5. Top-25-anchored z-score Outsider/Pool rescue calibration (`T_rescue_enter`, `T_rescue_r1`).
"""
from __future__ import annotations

import base64
import json
import lzma
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

torch.cuda.is_available = lambda: False  # Strictly enforce CPU execution (0% laptop GPU load)

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
FRONTIER_DIR = ROOT / "src" / "frontier"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(FRONTIER_DIR))

from build_notebooks import _extract_frontier_infer_payload  # noqa: E402
from ver30_common import ADDUCT_SPEC, MODE_NEG, MODE_POS, read_varlen_str  # noqa: E402
from train_mist2026_v2_multispec_gine import ENVEDA_POS_MZ_SHIFT_DA, verify_and_mask_zero_leak_v2  # noqa: E402


def _mrr_at_25(pred_keys: list[str], true_key: str) -> float:
    for r, k in enumerate(pred_keys[:25], 1):
        if k == true_key:
            return 1.0 / float(r)
    return 0.0


def _sim_baseline_order(
    rng: np.random.Generator,
    true_smi: str,
    decoy_smis: list[str],
    *,
    outsider_mode: bool,
    noise_sigma: float = 0.85,
) -> tuple[list[str], list[str], float]:
    """Simulate a ~0.50 MRR baseline top-25 + 15 outsiders list with known ground truth."""
    pool_all = list(decoy_smis[:39])
    if len(pool_all) < 39:
        pool_all = pool_all + decoy_smis[: max(0, 39 - len(pool_all))]

    if outsider_mode and len(pool_all) >= 25:
        top25 = list(pool_all[:25])
        rest = list(pool_all[25:39]) + [true_smi]
        rng.shuffle(rest)
        outsiders = rest[:15]
        return top25, outsiders, 0.0

    # In-Top-25 regime: place true_smi mostly in ranks 1..8 (~0.52 MRR realistic 0.531 baseline)
    base_25 = list(pool_all[:24])
    u = float(rng.random())
    if u < 0.36:
        pos = 0
    elif u < 0.62:
        pos = int(rng.integers(1, 3))
    elif u < 0.84:
        pos = int(rng.integers(3, 8))
    else:
        pos = int(rng.integers(8, min(25, len(base_25) + 1)))
    top25 = base_25[:pos] + [true_smi] + base_25[pos:]
    outsiders = list(pool_all[24:39])
    return top25[:25], outsiders[:15], 1.0 / float(pos + 1)


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(max(2, min(8, (os.cpu_count() or 4))))

    # Extract exact V13 frontier inference payload into temp dir
    inf_dir = Path(tempfile.mkdtemp(prefix="v13_cv_inf_"))
    bundle = json.loads(lzma.decompress(base64.b85decode(_extract_frontier_infer_payload())).decode("utf-8"))
    for fn, txt in bundle.items():
        (inf_dir / fn).write_text(txt, encoding="utf-8")
    sys.path.insert(0, str(inf_dir))

    from mist_infer import FP4263_BITS, FP10226_BITS, MIST2026v2Config, MIST2026v2MultiSpecGINE, _fp_neg_bce, _zscore_1d, score_candidates_v2
    from fpnet_infer import FPNetV9v2Config, FPNetV9v2PeakTF, predict_fpv9_v2_logits
    from fiora_infer import FIORAv2Config, FIORAv2BondCleaveNet, score_fiora_v2_candidates
    from isocross_infer import IsoCrossV1Config, IsoCrossV1Net, score_isocross_v1_candidates

    def _load_ckpt(path: Path, cfg_cls, net_cls):
        if not path.is_file():
            return None
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        net = net_cls(cfg_cls(**ck["cfg"]))
        net.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=True)
        return net.eval()

    import os
    dl_dir = Path(os.environ.get("CASMI26_DOWNLOAD_DIR", str(ROOT / "models" / "frontier")))
    fiora_candidates = [
        ROOT / "runs" / "fiora_v2_f0" / "fiora_v2_fold0_best_fp16.pt",
        ROOT / "models" / "frontier" / "wave5" / "fiora_v2_fold0_best_fp16.pt",
        dl_dir / "fiora_v2_fold0_best_fp16.pt",
    ]
    fiora_path = next((p for p in fiora_candidates if p.is_file()), None)

    mist_m = _load_ckpt(ROOT / "runs" / "mist2026_v2_f0" / "mist2026_v2_411k_fold0_best_fp16.pt", MIST2026v2Config, MIST2026v2MultiSpecGINE)
    fpv9_m = _load_ckpt(ROOT / "runs" / "fpnet_v9_v2_f0" / "fpnet_v9_v2_fold0_best_fp16.pt", FPNetV9v2Config, FPNetV9v2PeakTF)
    iso_m = _load_ckpt(ROOT / "runs" / "isocross_v1_f0" / "isocross_v1_fold0_best_fp16.pt", IsoCrossV1Config, IsoCrossV1Net)
    fiora_m = _load_ckpt(fiora_path, FIORAv2Config, FIORAv2BondCleaveNet) if fiora_path else None

    print(
        f"Loaded OOF Fold-0 CPU models: MIST={mist_m is not None}, FPNetV9={fpv9_m is not None}, "
        f"IsoCross={iso_m is not None}, FIORA={fiora_m is not None}",
        flush=True,
    )
    assert mist_m is not None and fpv9_m is not None and iso_m is not None

    pack_dir = ROOT / "data" / "clean_pack"
    mol_folds, _ = verify_and_mask_zero_leak_v2(
        pack_dir, extra_exclude_csvs=[FRONTIER_DIR / "zero_leak_forbidden_keys.csv"]
    )
    mol_sb = np.load(pack_dir / "mol_smiles_bytes.npy", mmap_mode="r")
    mol_sp = np.load(pack_dir / "mol_smiles_ptr.npy", mmap_mode="r")
    mol_fb = np.load(pack_dir / "mol_formula_bytes.npy", mmap_mode="r")
    mol_fp = np.load(pack_dir / "mol_formula_ptr.npy", mmap_mode="r")
    mol_mass = np.load(pack_dir / "mol_exact_mass.npy", mmap_mode="r")
    mol_k14 = np.load(pack_dir / "mol_v13_key.npy", mmap_mode="r")
    mol_sind = np.load(pack_dir / "mol_spec_indptr.npy", mmap_mode="r")
    s_env = np.load(pack_dir / "spec_is_enveda.npy", mmap_mode="r")
    s_prec = np.load(pack_dir / "spec_prec_mz.npy", mmap_mode="r")
    s_md = np.load(pack_dir / "spec_mode.npy", mmap_mode="r")
    s_ad = np.load(pack_dir / "spec_adduct_id.npy", mmap_mode="r")
    s_ce = np.load(pack_dir / "spec_ce_ev.npy", mmap_mode="r")
    s_rmp = np.load(pack_dir / "spec_is_ramp.npy", mmap_mode="r")
    s_pind = np.load(pack_dir / "spec_peak_indptr.npy", mmap_mode="r")
    p_mz = np.load(pack_dir / "peak_mz_q.npy", mmap_mode="r")
    p_it = np.load(pack_dir / "peak_it_q.npy", mmap_mode="r")
    fp_bits = np.asarray(np.load(ROOT / "data" / "fp_bits.npy"), dtype=np.int64)

    raw_gens = (
        rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096),
        rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096),
        rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()),
        rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6),
        rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048),
        rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048),
    )
    te_canon = rdMolStandardize.TautomerEnumerator()
    fp10_cache: dict[str, np.ndarray] = {}
    k14_cache: dict[str, str] = {}

    def _featurize_fp10(smi: str) -> np.ndarray:
        if smi not in fp10_cache:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                fp10_cache[smi] = np.zeros(FP10226_BITS, dtype=np.uint8)
            else:
                parts = [g.GetFingerprintAsNumPy(m).astype(np.uint8) for g in raw_gens]
                ma167 = np.zeros(167, dtype=np.int8)
                DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), ma167)
                parts.append((ma167 > 0).astype(np.uint8))
                fp10_cache[smi] = np.concatenate(parts)[fp_bits].astype(np.uint8)
        return fp10_cache[smi]

    def _metric_k14(smi: str) -> str:
        if smi not in k14_cache:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                k14_cache[smi] = ""
            else:
                Chem.RemoveStereochemistry(m)
                k14_cache[smi] = Chem.MolToInchiKey(te_canon.Canonicalize(m))[:14].upper()
        return k14_cache[smi]

    # Index clean_pack molecules by formula and sorted exact mass for fast decoy construction
    by_fm: dict[str, list[int]] = {}
    mass_order = np.argsort(mol_mass)
    mass_sorted = mol_mass[mass_order]
    for mi in range(len(mol_folds)):
        if mol_folds[mi] < 0:
            continue
        fm = read_varlen_str(mol_fb, mol_fp, mi)
        if fm:
            by_fm.setdefault(fm, []).append(mi)

    # Sample stratified Fold-0 Enveda timsTOF molecules: 35 POS-only, 35 NEG-only, 35 Dual POS+NEG
    fold0_mols = np.where(mol_folds == 0)[0]
    rng = np.random.default_rng(20261209)
    rng.shuffle(fold0_mols)
    buckets: dict[str, list[int]] = {"pos": [], "neg": [], "dual": []}
    for mi in fold0_mols:
        if all(len(v) >= 35 for v in buckets.values()):
            break
        s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
        env_sids = [sid for sid in range(s0, s1) if int(s_env[sid]) == 1 and int(s_pind[sid + 1]) - int(s_pind[sid]) >= 4]
        if not env_sids:
            continue
        modes = {int(s_md[sid]) for sid in env_sids}
        if MODE_POS in modes and MODE_NEG in modes:
            reg = "dual"
        elif MODE_POS in modes:
            reg = "pos"
        elif MODE_NEG in modes:
            reg = "neg"
        else:
            continue
        if len(buckets[reg]) >= 35:
            continue
        fm = read_varlen_str(mol_fb, mol_fp, int(mi))
        if len(by_fm.get(fm, [])) < 12:
            continue
        buckets[reg].append(int(mi))

    print({k: len(v) for k, v in buckets.items()}, flush=True)

    dev = torch.device("cpu")
    fiora_cc, iso_cc = {}, {}
    records = []

    for reg, mis in buckets.items():
        for idx_in_reg, mi in enumerate(mis):
            true_smi = read_varlen_str(mol_sb, mol_sp, mi)
            true_k14 = _metric_k14(true_smi)
            if not true_k14:
                continue
            fm = read_varlen_str(mol_fb, mol_fp, mi)
            tmass = float(mol_mass[mi])

            # Collect up to 39 unique-k14 decoys (same formula first, then <= 10 ppm mass window)
            decoys: list[str] = []
            seen_k = {true_k14}
            fm_cands = [ci for ci in by_fm.get(fm, []) if ci != mi]
            rng.shuffle(fm_cands)
            for ci in fm_cands:
                cs = read_varlen_str(mol_sb, mol_sp, ci)
                ck = _metric_k14(cs)
                if ck and ck not in seen_k:
                    seen_k.add(ck)
                    decoys.append(cs)
                if len(decoys) >= 39:
                    break
            if len(decoys) < 39:
                tol = max(tmass * 10e-6, 0.005)
                lo = int(np.searchsorted(mass_sorted, tmass - tol, "left"))
                hi = int(np.searchsorted(mass_sorted, tmass + tol, "right"))
                w_idx = mass_order[lo:hi].copy()
                rng.shuffle(w_idx)
                for ci in w_idx:
                    if int(ci) == mi or mol_folds[int(ci)] < 0:
                        continue
                    cs = read_varlen_str(mol_sb, mol_sp, int(ci))
                    ck = _metric_k14(cs)
                    if ck and ck not in seen_k:
                        seen_k.add(ck)
                        decoys.append(cs)
                    if len(decoys) >= 39:
                        break
            if len(decoys) < 30:
                continue

            # Build Enveda query spectra (median ~3 spectra, capped at 8)
            s0, s1 = int(mol_sind[mi]), int(mol_sind[mi + 1])
            env_sids = [sid for sid in range(s0, s1) if int(s_env[sid]) == 1 and int(s_pind[sid + 1]) - int(s_pind[sid]) >= 4][:8]
            q_specs = []
            for sid in env_sids:
                mz_arr = p_mz[int(s_pind[sid]) : int(s_pind[sid + 1])].astype(np.float64) * 1e-4
                it_arr = p_it[int(s_pind[sid]) : int(s_pind[sid + 1])].astype(np.float64)
                q_specs.append({
                    "mz": mz_arr,
                    "it": it_arr,
                    "prec_mz": float(s_prec[sid]),
                    "adduct_id": int(s_ad[sid]),
                    "mode": int(s_md[sid]),
                    "ce_ev": float(s_ce[sid]),
                    "is_ramp": bool(s_rmp[sid]),
                })

            outsider_mode = (idx_in_reg % 4 == 0)  # 25% missing from initial Top-25, hiding in Outsiders/Pool
            top25, outsiders, base_mrr = _sim_baseline_order(rng, true_smi, decoys, outsider_mode=outsider_mode)
            all_cands = top25 + outsiders
            all_keys = [_metric_k14(s) for s in all_cands]

            fp10 = np.stack([_featurize_fp10(s) for s in all_cands], axis=0)
            fp4_z = np.zeros((len(all_cands), FP4263_BITS), dtype=np.uint8)

            s_mist = score_candidates_v2(mist_m, q_specs, all_cands, fp4_z, fp10, dev)["gine_cos"].astype(np.float64)
            lg = predict_fpv9_v2_logits([fpv9_m], q_specs, dev)
            s_fpv9 = _fp_neg_bce(lg, fp10).astype(np.float64)
            s_iso = score_isocross_v1_candidates([iso_m], q_specs, all_cands, dev, cleav_cache=iso_cc).astype(np.float64)
            s_fiora = (
                score_fiora_v2_candidates([fiora_m], q_specs, all_cands, dev, cleav_cache=fiora_cc)["blend"].astype(np.float64)
                if fiora_m is not None
                else np.zeros(len(all_cands), dtype=np.float64)
            )

            records.append({
                "mi": mi,
                "reg": reg,
                "n25": len(top25),
                "n_all": len(all_cands),
                "outsider_mode": outsider_mode,
                "base_mrr": base_mrr,
                "true_k14": true_k14,
                "keys": all_keys,
                "mist": s_mist,
                "fpv9": s_fpv9,
                "iso": s_iso,
                "fiora": s_fiora,
            })

            if len(records) % 15 == 0:
                print(f"Scored {len(records)} Fold-0 molecules in {time.time() - t0:.1f}s", flush=True)

    print(f"Total evaluated Fold-0 molecules: {len(records)} in {time.time() - t0:.1f}s", flush=True)

    # 1. Per-pillar MRR@25 (over top-25 for fair in-list discrimination, and over all-40 recall)
    pillar_names = ["mist", "fpv9", "iso"] + (["fiora"] if fiora_m is not None else [])
    per_pillar = {}
    for pname in pillar_names:
        per_pillar[pname] = {}
        for reg in ("pos", "neg", "dual", "all"):
            sub = [r for r in records if (reg == "all" or r["reg"] == reg) and not r["outsider_mode"]]
            mrrs = [_mrr_at_25([r["keys"][i] for i in np.argsort(-r[pname][: r["n25"]], kind="stable")], r["true_k14"]) for r in sub]
            t1s = [float(r["keys"][int(np.argmax(r[pname][: r["n25"]]))] == r["true_k14"]) for r in sub]
            per_pillar[pname][reg] = {"n": len(sub), "mrr25": float(np.mean(mrrs)), "top1": float(np.mean(t1s))}

    # Top-25-anchored z-score helper
    def _anch_z(vals: np.ndarray, n25: int) -> np.ndarray:
        mu = float(np.mean(vals[:n25]))
        sd = float(np.std(vals[:n25]))
        if sd < 1e-8:
            return np.zeros_like(vals, dtype=np.float64)
        return np.clip((vals - mu) / sd, -4.0, 4.5)

    # 2. Polarity-specific weight calibration over in-Top-25 molecules
    best_weights = {}
    for reg in ("pos", "neg", "dual"):
        sub = [r for r in records if r["reg"] == reg and not r["outsider_mode"]]
        best_cfg, best_mrr = None, -1.0
        w_f_grid = [0.22, 0.28, 0.34] if fiora_m is not None else [0.0]
        for wm in (0.14, 0.20, 0.28):
            for wp in (0.14, 0.20, 0.26):
                for wi in (0.28, 0.36, 0.44):
                    for wf_m in w_f_grid:
                        mrrs = []
                        for r in sub:
                            n25 = r["n25"]
                            zf = wm * _anch_z(r["mist"][:n25], n25) + wp * _anch_z(r["fpv9"][:n25], n25) + wi * _anch_z(r["iso"][:n25], n25)
                            if fiora_m is not None:
                                zf = zf + wf_m * _anch_z(r["fiora"][:n25], n25)
                            ord_idx = np.argsort(-zf, kind="stable")
                            mrrs.append(_mrr_at_25([r["keys"][i] for i in ord_idx], r["true_k14"]))
                        m = float(np.mean(mrrs))
                        if m > best_mrr:
                            best_mrr = m
                            s = wm + wp + wi + wf_m
                            best_weights[reg] = {
                                "w_mist": round(wm / s, 3),
                                "w_fpv9": round(wp / s, 3),
                                "w_iso": round(wi / s, 3),
                                "w_fiora": round(wf_m / s, 3),
                                "pure_ensemble_mrr25": round(best_mrr, 4),
                            }

    # Precompute _z_front and pillar z-arrays per record using calibrated weights
    for r in records:
        n25 = r["n25"]
        w = best_weights[r["reg"]]
        r["z_p"] = {p: _anch_z(r[p], n25) for p in pillar_names}
        zf = w["w_mist"] * r["z_p"]["mist"] + w["w_fpv9"] * r["z_p"]["fpv9"] + w["w_iso"] * r["z_p"]["iso"]
        if fiora_m is not None:
            zf = zf + w["w_fiora"] * r["z_p"]["fiora"]
        r["z_front"] = zf

    # 3. Base rank prior ablation (`zscore(1/r)` vs smooth `1/(k_off + r)`) + `wf`
    prior_ablation = []
    in25 = [r for r in records if not r["outsider_mode"]]
    base_mean_in25 = float(np.mean([r["base_mrr"] for r in in25]))
    for kind, k_off in [("inv_rank_v12", None), ("smooth_4", 4.0), ("smooth_6", 6.0), ("smooth_8", 8.0), ("smooth_12", 12.0)]:
        for wf in (0.25, 0.35, 0.45, 0.55):
            mrrs = []
            for r in in25:
                n25 = r["n25"]
                ranks = np.arange(1, n25 + 1, dtype=np.float64)
                raw_p = (1.0 / ranks) if k_off is None else (1.0 / (k_off + ranks))
                zb = _zscore_1d(raw_p.astype(np.float32)).astype(np.float64)
                tot = (1.0 - wf) * zb + wf * r["z_front"][:n25]
                ord_idx = np.argsort(-tot, kind="stable")
                mrrs.append(_mrr_at_25([r["keys"][i] for i in ord_idx], r["true_k14"]))
            prior_ablation.append({
                "prior": kind,
                "wf": wf,
                "mrr25": round(float(np.mean(mrrs)), 4),
                "delta_vs_base": round(float(np.mean(mrrs)) - base_mean_in25, 4),
            })
    prior_ablation.sort(key=lambda x: -x["mrr25"])

    # 4. Unlocked Rank-1 Swap margin & vote calibration on top of best smooth prior
    best_p = prior_ablation[0]
    k_opt = {"inv_rank_v12": None, "smooth_4": 4.0, "smooth_6": 6.0, "smooth_8": 8.0, "smooth_12": 12.0}[best_p["prior"]]
    wf_opt = best_p["wf"]

    swap_sweep = []
    n_req_total = len(pillar_names)
    min_votes_grid = [n_req_total - 1, n_req_total] if n_req_total >= 3 else [n_req_total]
    for min_v in min_votes_grid:
        for min_dz in (0.25, 0.40, 0.55, 0.70, 0.90):
            n_swaps, n_wins, n_losses = 0, 0, 0
            mrrs = []
            for r in in25:
                n25 = r["n25"]
                ranks = np.arange(1, n25 + 1, dtype=np.float64)
                raw_p = (1.0 / ranks) if k_opt is None else (1.0 / (k_opt + ranks))
                zb = _zscore_1d(raw_p.astype(np.float32)).astype(np.float64)
                tot = (1.0 - wf_opt) * zb + wf_opt * r["z_front"][:n25]
                best_k, best_dz = None, -1.0
                for k in range(1, min(15, n25)):
                    v = sum(1 for p in pillar_names if r["z_p"][p][k] > r["z_p"][p][0])
                    dz = float(r["z_front"][k] - r["z_front"][0])
                    if v >= min_v and dz >= min_dz and dz > best_dz:
                        best_dz = dz
                        best_k = k
                if best_k is not None:
                    n_swaps += 1
                    rest = [i for i in range(n25) if i != best_k]
                    rest.sort(key=lambda i: (-float(tot[i]) if i != 0 else -1e9, i))
                    # Push old leader to rank 2 (`0`), then rest by tot
                    rest_non0 = [i for i in rest if i != 0]
                    order = [best_k, 0] + rest_non0
                    if r["keys"][best_k] == r["true_k14"]:
                        n_wins += 1
                    elif r["keys"][0] == r["true_k14"]:
                        n_losses += 1
                else:
                    rest = sorted(range(1, n25), key=lambda i: (-float(tot[i]), i))
                    order = [0] + rest
                mrrs.append(_mrr_at_25([r["keys"][i] for i in order], r["true_k14"]))
            prec = (float(n_wins) / float(n_wins + n_losses)) if (n_wins + n_losses) > 0 else 1.0
            swap_sweep.append({
                "min_votes": f"{min_v}/{n_req_total}",
                "min_dz": min_dz,
                "swaps": n_swaps,
                "wins": n_wins,
                "losses": n_losses,
                "precision": round(prec, 3),
                "mrr25": round(float(np.mean(mrrs)), 4),
                "delta_vs_base": round(float(np.mean(mrrs)) - base_mean_in25, 4),
            })
    swap_sweep.sort(key=lambda x: -x["mrr25"])

    # 5. Top-25-Anchored Outsider/Pool Rescue Calibration across ALL records (including outsider_mode=True)
    rescue_sweep = []
    all_base_mrr = float(np.mean([r["base_mrr"] for r in records]))
    for t_enter in (0.60, 0.90, 1.20):
        for t_r1 in (0.80, 1.10, 1.40):
            mrrs = []
            rescued_entered, rescued_true, r1_rescues, r1_rescue_wins = 0, 0, 0, 0
            for r in records:
                n25, n_all = r["n25"], r["n_all"]
                ranks = np.arange(1, n25 + 1, dtype=np.float64)
                raw_p = (1.0 / ranks) if k_opt is None else (1.0 / (k_opt + ranks))
                zb25 = _zscore_1d(raw_p.astype(np.float32)).astype(np.float64)
                tot_all = np.empty(n_all, dtype=np.float64)
                tot_all[:n25] = (1.0 - wf_opt) * zb25 + wf_opt * r["z_front"][:n25]
                # Rescues compete using Top-25-anchored z_front, penalized by base prior (-1.0)
                tot_all[n25:] = (1.0 - wf_opt) * (-1.0) + wf_opt * r["z_front"][n25:]

                eligible = list(range(n25))
                for j in range(n25, n_all):
                    votes_pos = sum(1 for p in pillar_names if r["z_p"][p][j] > 0.25)
                    if votes_pos >= max(2, n_req_total - 1) and float(r["z_front"][j]) >= t_enter:
                        eligible.append(j)
                        rescued_entered += 1
                        if r["keys"][j] == r["true_k14"]:
                            rescued_true += 1

                # Rank-1 Swap over Top-25 + high-bar rescue challenger
                best_k, best_dz = None, -1.0
                for k in eligible:
                    if k == 0:
                        continue
                    v = sum(1 for p in pillar_names if r["z_p"][p][k] > r["z_p"][p][0])
                    dz = float(r["z_front"][k] - r["z_front"][0])
                    if k < 15:
                        if v >= min_votes_grid[0] and dz >= 0.45 and dz > best_dz:
                            best_dz, best_k = dz, k
                    elif k >= n25:
                        min_p_dz = min(float(r["z_p"][p][k] - r["z_p"][p][0]) for p in pillar_names)
                        if v == n_req_total and dz >= t_r1 and min_p_dz >= 0.25 and dz > best_dz:
                            best_dz, best_k = dz, k

                if best_k is not None:
                    if best_k >= n25:
                        r1_rescues += 1
                        if r["keys"][best_k] == r["true_k14"]:
                            r1_rescue_wins += 1
                    rest = [i for i in eligible if i not in (best_k, 0)]
                    rest.sort(key=lambda i: (-float(tot_all[i]), i))
                    order = ([best_k, 0] + rest)[:25]
                else:
                    rest = sorted([i for i in eligible if i != 0], key=lambda i: (-float(tot_all[i]), i))
                    order = ([0] + rest)[:25]
                mrrs.append(_mrr_at_25([r["keys"][i] for i in order], r["true_k14"]))

            m = float(np.mean(mrrs))
            rescue_sweep.append({
                "t_enter": t_enter,
                "t_r1": t_r1,
                "rescued_entered": rescued_entered,
                "rescued_true_hits": rescued_true,
                "r1_rescues": r1_rescues,
                "r1_rescue_wins": r1_rescue_wins,
                "mrr25": round(m, 4),
                "delta_vs_base": round(m - all_base_mrr, 4),
            })
    rescue_sweep.sort(key=lambda x: -x["mrr25"])

    report = {
        "n_records": len(records),
        "n_in25": len(in25),
        "n_outsider_mode": len(records) - len(in25),
        "models_loaded": {p: True for p in pillar_names},
        "base_mrr_in25": round(base_mean_in25, 4),
        "base_mrr_all": round(all_base_mrr, 4),
        "per_pillar": per_pillar,
        "best_weights_by_polarity": best_weights,
        "prior_ablation_top5": prior_ablation[:5],
        "prior_v12_baseline": [x for x in prior_ablation if x["prior"] == "inv_rank_v12" and x["wf"] == 0.25],
        "swap_sweep_top5": swap_sweep[:5],
        "rescue_sweep_top5": rescue_sweep[:5],
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_path = ROOT / "reports" / "v13_cv_calibration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== V13 CV CALIBRATION SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
