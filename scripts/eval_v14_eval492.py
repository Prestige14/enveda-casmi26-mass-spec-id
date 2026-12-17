#!/usr/bin/env python3
"""Zero-Leak CPU CV Calibration & Ablation Harness for V14 on eval492_bundle.json.

Strictly CPU-only (0% laptop GPU load), strictly zero-leak (only queries with
truth_ik14 unrepresented in training folds: clean_pack_fold < 0, covering
natural + eval190_unseen + multims).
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

torch.cuda.is_available = lambda: False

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
from magma_v2_kit import enumerate_cleavage_v2, score_spectrum_magma_v2  # noqa: E402
from train_mist2026_v2_multispec_gine import ENVEDA_POS_MZ_SHIFT_DA, verify_and_mask_zero_leak_v2  # noqa: E402
from ver30_common import MODE_NEG, MODE_POS, encode_adduct_str  # noqa: E402


def _mrr_at_25(pred_keys: list[str], true_key: str) -> float:
    for r, k in enumerate(pred_keys[:25], 1):
        if k == true_key:
            return 1.0 / float(r)
    return 0.0


def _anch_z(vals: np.ndarray) -> np.ndarray:
    if len(vals) == 0:
        return vals.astype(np.float64)
    sd = float(np.std(vals))
    if sd < 1e-8:
        return np.zeros_like(vals, dtype=np.float64)
    mu = float(np.mean(vals))
    return np.clip((vals.astype(np.float64) - mu) / sd, -4.0, 4.5)


def _rrf_z(vals: np.ndarray, k_rrf: float = 4.0) -> np.ndarray:
    n = len(vals)
    if n == 0 or float(np.std(vals)) < 1e-8:
        return np.zeros_like(vals, dtype=np.float64)
    order = np.argsort(-vals, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    raw = 1.0 / (k_rrf + ranks)
    sd = float(np.std(raw))
    if sd < 1e-8:
        return np.zeros_like(vals, dtype=np.float64)
    return (raw - float(np.mean(raw))) / sd


def _hybrid_z(vals: np.ndarray, alpha_z: float = 0.75, k_rrf: float = 4.0) -> np.ndarray:
    z = _anch_z(vals)
    if alpha_z >= 0.999:
        return z
    return alpha_z * z + (1.0 - alpha_z) * _rrf_z(vals, k_rrf=k_rrf)


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(max(2, min(8, (os.cpu_count() or 4))))

    raw_cache_path = ROOT / "reports" / "v14_eval492_raw_scores.json"
    cal_out_path = ROOT / "reports" / "v14_eval492_calibration.json"
    raw_cache_path.parent.mkdir(parents=True, exist_ok=True)

    if raw_cache_path.is_file() and os.environ.get("V14_RECOMPUTE", "0") != "1":
        print(f"Loading cached raw scores from {raw_cache_path}", flush=True)
        records = json.loads(raw_cache_path.read_text(encoding="utf-8"))
    else:
        inf_dir = Path(tempfile.mkdtemp(prefix="v14_cv_inf_"))
        bundle = json.loads(lzma.decompress(base64.b85decode(_extract_frontier_infer_payload())).decode("utf-8"))
        for fn, txt in bundle.items():
            (inf_dir / fn).write_text(txt, encoding="utf-8")
        sys.path.insert(0, str(inf_dir))

        from mist_infer import FP4263_BITS, FP10226_BITS, MIST2026v2Config, MIST2026v2MultiSpecGINE, _fp_neg_bce, score_candidates_v2
        from fpnet_infer import FPNetV9v2Config, FPNetV9v2PeakTF, predict_fpv9_v2_logits
        from fiora_infer import FIORAv2Config, FIORAv2BondCleaveNet, score_fiora_v2_candidates
        from isocross_infer import IsoCrossV1Config, IsoCrossV1Net, score_isocross_v1_candidates

        def _load_list(paths: list[Path], cfg_cls, net_cls):
            ms = []
            for p in paths:
                if p.is_file():
                    ck = torch.load(str(p), map_location="cpu", weights_only=False)
                    net = net_cls(cfg_cls(**ck["cfg"]))
                    net.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=True)
                    ms.append(net.eval())
            return ms

        mist_models = _load_list(
            [ROOT / "runs" / "mist2026_v2_f0" / "mist2026_v2_411k_fold0_best_fp16.pt"],
            MIST2026v2Config,
            MIST2026v2MultiSpecGINE,
        )
        fpv9_models = _load_list(
            [
                ROOT / "runs" / "fpnet_v9_v2_f0" / "fpnet_v9_v2_fold0_best_fp16.pt",
                ROOT / "runs" / "fpnet_v9_v2_f1" / "fpnet_v9_v2_fold1_best_fp16.pt",
                ROOT / "runs" / "fpnet_v9_v2_f2" / "fpnet_v9_v2_fold2_best_fp16.pt",
            ],
            FPNetV9v2Config,
            FPNetV9v2PeakTF,
        )
        fiora_models = _load_list(
            [
                ROOT / "runs" / "fiora_v2_f0" / "fiora_v2_fold0_best_fp16.pt",
                ROOT / "runs" / "fiora_v2_f1" / "fiora_v2_fold1_best_fp16.pt",
            ],
            FIORAv2Config,
            FIORAv2BondCleaveNet,
        )
        iso_models = _load_list(
            [ROOT / "runs" / "isocross_v1_f0" / "isocross_v1_fold0_best_fp16.pt"],
            IsoCrossV1Config,
            IsoCrossV1Net,
        )
        print(
            f"CPU models loaded: mist={len(mist_models)} fpv9={len(fpv9_models)} fiora={len(fiora_models)} iso={len(iso_models)}",
            flush=True,
        )
        assert mist_models and fpv9_models and fiora_models and iso_models

        # Build exact clean_pack zero-leak fold map
        pack_dir = ROOT / "data" / "clean_pack"
        mol_folds, _ = verify_and_mask_zero_leak_v2(
            pack_dir, extra_exclude_csvs=[FRONTIER_DIR / "zero_leak_forbidden_keys.csv"]
        )
        mol_k14 = np.load(pack_dir / "mol_v13_key.npy", mmap_mode="r")
        mol_raw = np.load(pack_dir / "mol_raw_ik14.npy", mmap_mode="r")
        k2f: dict[str, int] = {}
        cp_train_k14: set[str] = set()
        for i in range(len(mol_folds)):
            fval = int(mol_folds[i])
            k_v13 = bytes(mol_k14[i]).decode("ascii", "ignore").strip().upper()
            k_raw = bytes(mol_raw[i]).decode("ascii", "ignore").strip().upper()
            if k_v13:
                k2f[k_v13] = fval
                if fval >= 0:
                    cp_train_k14.add(k_v13)
            if k_raw and fval >= 0:
                cp_train_k14.add(k_raw)

        bundle_eval = json.loads((ROOT / "data" / "eval492_bundle.json").read_text(encoding="utf-8"))
        unseen_by_ds: dict[str, list[dict]] = {"natural": [], "multims": [], "eval190": []}
        for q in bundle_eval["queries"]:
            ds = q["dataset"]
            if ds not in unseen_by_ds:
                continue
            if k2f.get(str(q["truth_ik14"]).upper(), -99) < 0:
                unseen_by_ds[ds].append(q)

        rng = np.random.default_rng(20261211)
        selected: list[dict] = []
        for ds, cap in (("natural", 50), ("multims", 37), ("eval190", 33)):
            pool = unseen_by_ds[ds]
            if len(pool) > cap:
                idx = rng.choice(len(pool), size=cap, replace=False)
                selected.extend([pool[int(i)] for i in sorted(idx)])
            else:
                selected.extend(pool)
        print(
            "Selected zero-leak queries:",
            {ds: sum(1 for q in selected if q["dataset"] == ds) for ds in ("natural", "multims", "eval190")},
            f"total={len(selected)}",
            flush=True,
        )

        fp_bits = np.asarray(np.load(ROOT / "data" / "fp_bits.npy"), dtype=np.int64)
        raw_gens = (
            rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096),
            rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096),
            rdFingerprintGenerator.GetMorganGenerator(
                radius=2, fpSize=2048, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
            ),
            rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6),
            rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048),
            rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048),
        )
        te_canon = rdMolStandardize.TautomerEnumerator()
        cand_cache: dict[str, tuple[np.ndarray, str, str, int]] = {}
        magma_cc: dict[str, dict | None] = {}
        fiora_cc, iso_cc = {}, {}

        def _get_cand(smi: str) -> tuple[np.ndarray, str, str, int]:
            if smi not in cand_cache:
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    cand_cache[smi] = (np.zeros(FP10226_BITS, dtype=np.uint8), "", "", 0)
                else:
                    parts = [g.GetFingerprintAsNumPy(m).astype(np.uint8) for g in raw_gens]
                    ma167 = np.zeros(167, dtype=np.int8)
                    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), ma167)
                    parts.append((ma167 > 0).astype(np.uint8))
                    fp10 = np.concatenate(parts)[fp_bits].astype(np.uint8)
                    raw_ik14 = (Chem.MolToInchiKey(m) or "")[:14].upper()
                    m_ns = Chem.Mol(m)
                    Chem.RemoveStereochemistry(m_ns)
                    v13_ik14 = (Chem.MolToInchiKey(te_canon.Canonicalize(m_ns)) or "")[:14].upper()
                    in_tr = int((raw_ik14 in cp_train_k14) or (v13_ik14 in cp_train_k14))
                    cand_cache[smi] = (fp10, raw_ik14, v13_ik14, in_tr)
            return cand_cache[smi]

        def _get_magma_info(smi: str) -> dict | None:
            if smi not in magma_cc:
                try:
                    magma_cc[smi] = enumerate_cleavage_v2(smi, return_masks=False)
                except Exception:
                    magma_cc[smi] = None
            return magma_cc[smi]

        dev = torch.device("cpu")
        records = []
        for qi, q in enumerate(selected, 1):
            ds = q["dataset"]
            top25_smis = list(q["candidates"][:25])
            top25_raw_iks = list(q["cand_ik14"][:25])
            n25 = len(top25_smis)

            # Build normalized query spectra; apply ENVEDA_POS_MZ_SHIFT_DA for raw timsTOF POS scans
            q_specs = []
            for s in q["scans"]:
                ad_s = str(s.get("adduct") or "[M+H]+")
                im_s = str(s.get("ionization_mode") or "")
                if not im_s:
                    im_s = "negative" if ad_s.endswith("-") else "positive"
                md = MODE_POS if im_s.strip().lower().startswith("pos") else MODE_NEG
                sh = ENVEDA_POS_MZ_SHIFT_DA if (md == MODE_POS and ds != "multims") else 0.0
                ce_raw = s.get("collision_energy_ev")
                ce_v = float(ce_raw) if isinstance(ce_raw, (int, float)) and np.isfinite(ce_raw) else -1.0
                mz = np.asarray(s["mzs"], dtype=np.float64) + sh
                it = np.asarray(s["intensities"], dtype=np.float64)
                if len(mz) == 0:
                    continue
                q_specs.append({
                    "mz": mz,
                    "it": it,
                    "prec_mz": float(s["precursor_mz"]) + sh,
                    "adduct_id": int(encode_adduct_str(ad_s, im_s)),
                    "adduct_str": ad_s,
                    "mode": md,
                    "ce_ev": ce_v,
                    "is_ramp": False,
                })
            if not q_specs:
                continue

            feats = [_get_cand(s) for s in top25_smis]
            fp10 = np.stack([f[0] for f in feats], axis=0)
            fp4_z = np.zeros((n25, FP4263_BITS), dtype=np.uint8)
            v13_iks = [f[2] or rik for f, rik in zip(feats, top25_raw_iks)]
            in_tr_vec = [f[3] for f in feats]

            # Metric canonical key: match against truth_ik14 using raw cand_ik14 (eval492 ground truth format)
            truth_k = str(q["truth_ik14"]).upper()
            base_mrr = _mrr_at_25([x.upper() for x in top25_raw_iks], truth_k)

            s_mist = np.zeros(n25, dtype=np.float64)
            for mm in mist_models:
                s_mist += score_candidates_v2(mm, q_specs, top25_smis, fp4_z, fp10, dev)["gine_cos"].astype(np.float64) / float(len(mist_models))

            lg = predict_fpv9_v2_logits(fpv9_models, q_specs, dev)
            s_fpv9 = _fp_neg_bce(lg, fp10).astype(np.float64)
            s_fiora = score_fiora_v2_candidates(fiora_models, q_specs, top25_smis, dev, cleav_cache=fiora_cc)["blend"].astype(np.float64)
            s_iso = score_isocross_v1_candidates(iso_models, q_specs, top25_smis, dev, cleav_cache=iso_cc).astype(np.float64)

            s_mag_cal = np.zeros(n25, dtype=np.float64)
            s_mag_raw = np.zeros(n25, dtype=np.float64)
            scan_ws = [max(float(np.sqrt(np.clip(sp["it"], 0.0, 1.0)).sum()), 1e-3) for sp in q_specs]
            w_tot = sum(scan_ws)
            for ci, smi in enumerate(top25_smis):
                info = _get_magma_info(smi)
                c_acc, r_acc = 0.0, 0.0
                for sp, sw in zip(q_specs, scan_ws):
                    pol = 1 if sp["mode"] == MODE_POS else -1
                    cal, raw, _, _ = score_spectrum_magma_v2(
                        sp["mz"], sp["it"], sp["prec_mz"], pol, sp["adduct_str"], info
                    )
                    c_acc += sw * cal
                    r_acc += sw * raw
                s_mag_cal[ci] = c_acc / w_tot
                s_mag_raw[ci] = r_acc / w_tot

            modes = {sp["mode"] for sp in q_specs}
            reg = "dual" if len(modes) == 2 else ("pos" if MODE_POS in modes else "neg")

            records.append({
                "uid": q["uid"],
                "dataset": ds,
                "reg": reg,
                "n25": n25,
                "truth_ik14": truth_k,
                "base_ik14": [x.upper() for x in top25_raw_iks],
                "v13_ik14": v13_iks,
                "in_train": in_tr_vec,
                "base_mrr": float(base_mrr),
                "mist": s_mist.tolist(),
                "fpv9": s_fpv9.tolist(),
                "fiora": s_fiora.tolist(),
                "iso": s_iso.tolist(),
                "magma": s_mag_cal.tolist(),
                "magma_raw": s_mag_raw.tolist(),
            })

            if qi % 20 == 0 or qi == len(selected):
                print(f"Scored {qi}/{len(selected)} zero-leak eval492 queries in {time.time() - t0:.1f}s", flush=True)

        raw_cache_path.write_text(json.dumps(records), encoding="utf-8")
        print(f"Saved raw scores to {raw_cache_path}", flush=True)

    # ---- Calibration & Ablation Sweep ----
    pillars = ["fiora", "iso", "fpv9", "mist", "magma", "magma_raw"]
    bias_stats: dict[str, dict] = {}
    for p in pillars:
        diffs = []
        for r in records:
            zp = _anch_z(np.asarray(r[p], dtype=np.float64))
            it = np.asarray(r["in_train"], dtype=np.int32)
            if np.any(it == 1) and np.any(it == 0):
                diffs.append(float(zp[it == 1].mean() - zp[it == 0].mean()))
        bias_stats[p] = {
            "n_mixed": len(diffs),
            "mean_bias_sigma": float(np.mean(diffs)) if diffs else 0.0,
            "median_bias_sigma": float(np.median(diffs)) if diffs else 0.0,
        }

    print("\n=== In-Train Memorization Bias on Zero-Leak Mixed Queries ===")
    for p, st in bias_stats.items():
        print(f"  {p:10s}: n_mixed={st['n_mixed']:3d}  mean_bias={st['mean_bias_sigma']:+.4f}σ  median={st['median_bias_sigma']:+.4f}σ")

    splits = {
        "ALL": records,
        "natural": [r for r in records if r["dataset"] == "natural"],
        "multims": [r for r in records if r["dataset"] == "multims"],
        "eval190": [r for r in records if r["dataset"] == "eval190"],
    }

    print("\n=== Single-Pillar MRR@25 (Raw vs 1.0x Debiased) ===")
    per_pillar_summary = {}
    for p in pillars:
        per_pillar_summary[p] = {}
        b_p = bias_stats[p]["mean_bias_sigma"]
        line = f"  {p:10s}:"
        for sname, sub in splits.items():
            raw_m, deb_m = [], []
            for r in sub:
                arr = np.asarray(r[p], dtype=np.float64)
                zp = _anch_z(arr)
                it = np.asarray(r["in_train"], dtype=np.float64)
                zdeb = zp - b_p * it
                ord_r = np.argsort(-zp, kind="stable")
                ord_d = np.argsort(-zdeb, kind="stable")
                raw_m.append(_mrr_at_25([r["base_ik14"][i] for i in ord_r], r["truth_ik14"]))
                deb_m.append(_mrr_at_25([r["base_ik14"][i] for i in ord_d], r["truth_ik14"]))
            mr, md = float(np.mean(raw_m)), float(np.mean(deb_m))
            per_pillar_summary[p][sname] = {"raw_mrr": mr, "deb_mrr": md}
            line += f"  {sname}={mr:.4f}->{md:.4f}"
        print(line)

    base_summary = {sn: float(np.mean([r["base_mrr"] for r in sub])) for sn, sub in splits.items()}
    print("\nBaseline MRR@25:", {k: round(v, 4) for k, v in base_summary.items()})

    # Sweep fusion configs
    best_results = []
    weight_presets = [
        ("v13_like",   dict(fiora=0.28, iso=0.36, fpv9=0.18, mist=0.18, magma=0.00)),
        ("fiora_45",   dict(fiora=0.45, iso=0.22, fpv9=0.12, mist=0.11, magma=0.10)),
        ("fiora_50",   dict(fiora=0.50, iso=0.20, fpv9=0.10, mist=0.10, magma=0.10)),
        ("fiora_52",   dict(fiora=0.52, iso=0.18, fpv9=0.10, mist=0.10, magma=0.10)),
        ("fiora_iso",  dict(fiora=0.46, iso=0.26, fpv9=0.08, mist=0.10, magma=0.10)),
        ("fiora_mag",  dict(fiora=0.44, iso=0.20, fpv9=0.10, mist=0.11, magma=0.15)),
        ("fiora_nat",  dict(fiora=0.42, iso=0.18, fpv9=0.20, mist=0.08, magma=0.12)),
        ("clean3_mag", dict(fiora=0.50, iso=0.22, fpv9=0.06, mist=0.12, magma=0.10)),
    ]

    for pname, wcfg in weight_presets:
        for fpv9_deb in (0.0, 0.30, 0.48):
            for alpha_z in (1.0, 0.75):
                for k_off in (3.0, 4.0, 6.0):
                    for base_w in (0.40, 0.55, 0.70, 0.85, 1.00):
                        res_by_split = {}
                        for sname, sub in splits.items():
                            mrrs = []
                            for r in sub:
                                n25 = r["n25"]
                                if n25 <= 1:
                                    mrrs.append(_mrr_at_25(r["base_ik14"], r["truth_ik14"]))
                                    continue
                                it = np.asarray(r["in_train"], dtype=np.float64)
                                zf = np.zeros(n25, dtype=np.float64)
                                for k, wt in wcfg.items():
                                    if wt <= 0:
                                        continue
                                    hk = _hybrid_z(np.asarray(r[k], dtype=np.float64), alpha_z=alpha_z, k_rrf=4.0)
                                    if k == "fpv9" and fpv9_deb > 0.0:
                                        hk = hk - fpv9_deb * it
                                    zf += wt * hk
                                ranks = np.arange(1, n25 + 1, dtype=np.float64)
                                bp = 1.0 / (k_off + ranks)
                                bp_z = (bp - float(np.mean(bp))) / max(float(np.std(bp)), 1e-8)
                                tot = zf + base_w * bp_z
                                ord_i = np.argsort(-tot, kind="stable")
                                mrrs.append(_mrr_at_25([r["base_ik14"][i] for i in ord_i], r["truth_ik14"]))
                            res_by_split[sname] = float(np.mean(mrrs))
                        delta_all = res_by_split["ALL"] - base_summary["ALL"]
                        min_split_delta = min(
                            res_by_split[sn] - base_summary[sn] for sn in ("natural", "multims", "eval190")
                        )
                        best_results.append({
                            "preset": pname,
                            "wcfg": wcfg,
                            "fpv9_deb": fpv9_deb,
                            "alpha_z": alpha_z,
                            "k_off": k_off,
                            "base_w": base_w,
                            "mrr": res_by_split,
                            "delta_all": delta_all,
                            "min_split_delta": min_split_delta,
                        })

    best_results.sort(key=lambda x: x["mrr"]["ALL"], reverse=True)
    print("\n=== Top 12 Pure-Score Configs (ALL zero-leak MRR@25) ===")
    for row in best_results[:12]:
        m = row["mrr"]
        print(
            f"  {row['preset']:10s} deb={row['fpv9_deb']:.2f} az={row['alpha_z']:.2f} "
            f"k={row['k_off']:.0f} bw={row['base_w']:.2f} | ALL={m['ALL']:.4f} ({row['delta_all']:+.4f}) "
            f"nat={m['natural']:.4f} mms={m['multims']:.4f} e190={m['eval190']:.4f} min_d={row['min_split_delta']:+.4f}"
        )

    pos_all_splits = [r for r in best_results if r["min_split_delta"] > 0]
    print("\n=== Top 8 Strictly-Positive-All-Splits Pure Configs ===")
    for row in pos_all_splits[:8]:
        m = row["mrr"]
        print(
            f"  {row['preset']:10s} deb={row['fpv9_deb']:.2f} az={row['alpha_z']:.2f} "
            f"k={row['k_off']:.0f} bw={row['base_w']:.2f} | ALL={m['ALL']:.4f} ({row['delta_all']:+.4f}) "
            f"nat={m['natural']:.4f} mms={m['multims']:.4f} e190={m['eval190']:.4f} min_d={row['min_split_delta']:+.4f}"
        )

    top_cfg = pos_all_splits[0] if pos_all_splits else best_results[0]
    wcfg = top_cfg["wcfg"]
    fpv9_deb = top_cfg["fpv9_deb"]
    alpha_z = top_cfg["alpha_z"]
    k_off = top_cfg["k_off"]
    base_w = top_cfg["base_w"]

    gate_grid = []
    for bw_g in (0.45, 0.65, 0.85, base_w):
        for dz_thr in (0.0, 0.35, 0.55, 0.75, 0.95):
            for min_votes in (1, 2, 3):
                if dz_thr == 0.0 and min_votes != 1:
                    continue
                res_g = {}
                swaps_n, wins_n, losses_n = 0, 0, 0
                for sname, sub in splits.items():
                    mrrs = []
                    for r in sub:
                        n25 = r["n25"]
                        if n25 <= 1:
                            mrrs.append(_mrr_at_25(r["base_ik14"], r["truth_ik14"]))
                            continue
                        it = np.asarray(r["in_train"], dtype=np.float64)
                        zf = np.zeros(n25, dtype=np.float64)
                        hks = {}
                        for k, wt in wcfg.items():
                            hk = _hybrid_z(np.asarray(r[k], dtype=np.float64), alpha_z=alpha_z, k_rrf=4.0)
                            if k == "fpv9" and fpv9_deb > 0.0:
                                hk = hk - fpv9_deb * it
                            hks[k] = hk
                            if wt > 0:
                                zf += wt * hk
                        ranks = np.arange(1, n25 + 1, dtype=np.float64)
                        bp = 1.0 / (k_off + ranks)
                        bp_z = (bp - float(np.mean(bp))) / max(float(np.std(bp)), 1e-8)
                        tot = zf + bw_g * bp_z
                        tail = sorted(range(1, n25), key=lambda i: -tot[i])
                        if dz_thr == 0.0:
                            ord_i = list(np.argsort(-tot, kind="stable"))
                            if sname == "ALL" and ord_i[0] != 0:
                                swaps_n += 1
                                if r["base_ik14"][ord_i[0]] == r["truth_ik14"]:
                                    wins_n += 1
                                elif r["base_ik14"][0] == r["truth_ik14"]:
                                    losses_n += 1
                        else:
                            best_ch = max(range(1, n25), key=lambda i: zf[i])
                            dz = float(zf[best_ch] - zf[0])
                            votes = sum(1 for k in ("fiora", "iso", "fpv9", "mist", "magma") if hks[k][best_ch] > hks[k][0] + 0.10)
                            if dz >= dz_thr and votes >= min_votes:
                                ord_i = [best_ch] + [0] + [i for i in tail if i != best_ch]
                                if sname == "ALL":
                                    swaps_n += 1
                                    if r["base_ik14"][best_ch] == r["truth_ik14"]:
                                        wins_n += 1
                                    elif r["base_ik14"][0] == r["truth_ik14"]:
                                        losses_n += 1
                            else:
                                ord_i = [0] + tail
                        mrrs.append(_mrr_at_25([r["base_ik14"][i] for i in ord_i], r["truth_ik14"]))
                    res_g[sname] = float(np.mean(mrrs))
                min_sd = min(res_g[sn] - base_summary[sn] for sn in ("natural", "multims", "eval190"))
                gate_grid.append({
                    "bw": bw_g,
                    "dz_thr": dz_thr,
                    "min_votes": min_votes,
                    "mrr": res_g,
                    "min_split_delta": min_sd,
                    "swaps": swaps_n,
                    "wins": wins_n,
                    "losses": losses_n,
                    "prec": float(wins_n / max(wins_n + losses_n, 1)),
                })

    print(f"\n=== Gate Calibration on {top_cfg['preset']} (deb={fpv9_deb}, az={alpha_z}, k={k_off}) ===")
    for g in sorted(gate_grid, key=lambda x: (x["min_split_delta"] > 0, x["mrr"]["ALL"]), reverse=True)[:12]:
        m = g["mrr"]
        print(
            f"  bw={g['bw']:.2f} dz>={g['dz_thr']:.2f} v>={g['min_votes']} | ALL={m['ALL']:.4f} ({m['ALL']-base_summary['ALL']:+.4f}) "
            f"nat={m['natural']:.4f} mms={m['multims']:.4f} e190={m['eval190']:.4f} min_d={g['min_split_delta']:+.4f} | "
            f"swaps={g['swaps']} w/l={g['wins']}/{g['losses']} prec={g['prec']:.2%}"
        )

    out = {
        "n_queries": len(records),
        "splits_n": {k: len(v) for k, v in splits.items()},
        "baseline_mrr": base_summary,
        "bias_stats": bias_stats,
        "per_pillar": per_pillar_summary,
        "top_10_configs": best_results[:10],
        "pos_all_splits_top5": pos_all_splits[:5],
        "best_gate_configs": sorted(gate_grid, key=lambda x: (x["min_split_delta"] > 0, x["mrr"]["ALL"]), reverse=True)[:12],
    }
    cal_out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote calibration report to {cal_out_path} (total elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
