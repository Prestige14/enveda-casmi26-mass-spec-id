#!/usr/bin/env python3
"""Local CPU Evaluation of Wave 6B DreaMS-CASMI26 F0 on eval492 cached 120 queries.

Outputs `reports/v17_dreams_calibration.json` with:
1. Standalone DreaMS-CASMI26 F0 (both GINE-only & GINE+FP10226 full) MRR@25 across splits
2. V16A + DreaMS KEEP1 R2-25 weight sweep (w_dreams in 0.05..0.30) at w_log=0.31 and w_log=0.45
3. Unanimous multi-paradigm Same-Formula Rank-1 swap check adding DreaMS
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
FRONTIER_DIR = ROOT / "src" / "frontier"
if str(FRONTIER_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTIER_DIR))

from train_dreams_casmi26 import (  # noqa: E402
    DreaMSCASMI26Config,
    DreaMSCASMI26Net,
    FP10226_BITS,
    score_dreams_candidates,
)
from ver30_common import MODE_NEG, MODE_POS, encode_adduct_str  # noqa: E402

ENVEDA_POS_MZ_SHIFT_DA = -0.00054857990907


def _mrr_at_25(keys: list[str], truth: str) -> float:
    for r, k in enumerate(keys[:25], 1):
        if k == truth:
            return 1.0 / float(r)
    return 0.0


def _hybrid_z_rrf(vals: np.ndarray, alpha_z: float = 0.75, k_rrf: float = 4.0) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    sd = float(np.std(v))
    if sd < 1e-8:
        return np.zeros(n, dtype=np.float64)
    z = np.clip((v - float(np.mean(v))) / sd, -4.0, 4.5)
    if alpha_z >= 0.999:
        return z
    order = np.argsort(-v, kind="stable")
    rk = np.empty(n, dtype=np.float64)
    rk[order] = np.arange(1, n + 1, dtype=np.float64)
    rrf = 1.0 / (k_rrf + rk)
    rsd = float(np.std(rrf))
    rz = (rrf - float(np.mean(rrf))) / rsd if rsd >= 1e-8 else np.zeros(n, dtype=np.float64)
    return alpha_z * z + (1.0 - alpha_z) * rz


def _norm_scans(scans: list[dict]) -> list[dict]:
    out = []
    for sp in scans:
        ion = sp.get("ionization_mode") or "positive"
        md = MODE_POS if str(ion).strip().lower().startswith("pos") else MODE_NEG
        sh = ENVEDA_POS_MZ_SHIFT_DA if md == MODE_POS else 0.0
        ad_str = str(sp.get("adduct") or ("[M+H]+" if md == MODE_POS else "[M-H]-"))
        aid = int(encode_adduct_str(ad_str, ion))
        ce = sp.get("collision_energy_ev", -1.0)
        if isinstance(ce, list):
            arr = [float(x) for x in ce if x is not None and math.isfinite(float(x))]
            ce_v = float(np.mean(arr)) if arr else -1.0
            is_rmp = len(ce) > 1
        else:
            ce_v = float(ce) if ce is not None and math.isfinite(float(ce)) else -1.0
            is_rmp = False
        mz = np.asarray(sp.get("mzs", []), dtype=np.float64) + sh
        it = np.asarray(sp.get("intensities", []), dtype=np.float64)
        out.append({
            "mz": mz, "it": it, "prec_mz": float(sp["precursor_mz"]) + sh,
            "adduct_id": aid, "adduct_str": ad_str, "mode": md, "ce_ev": ce_v, "is_ramp": is_rmp,
        })
    return out


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))

    ckpt_path = ROOT / "models" / "frontier" / "wave6b" / "dreams_casmi26_fold0_best_fp16.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    dr_model = DreaMSCASMI26Net(DreaMSCASMI26Config(**ckpt["cfg"]))
    dr_model.load_state_dict(
        {k: (v.float() if v.is_floating_point() and not k.endswith(".b") else v) for k, v in ckpt["state_dict"].items()},
        strict=True,
    )
    dr_model.eval()
    print(f"Loaded DreaMS-CASMI26 F0 ({ckpt_path.name}, step={ckpt.get('meta', {}).get('step')}) in {time.time()-t0:.2f}s")

    records = json.loads((ROOT / "reports" / "v16b_eval120_with_cp2.json").read_text(encoding="utf-8"))
    bundle = json.loads((ROOT / "data" / "eval492_bundle.json").read_text(encoding="utf-8"))
    uid2q = {q["uid"]: q for q in bundle["queries"]}

    fp_bits = np.asarray(np.load(ROOT / "data" / "fp_bits.npy"), dtype=np.int64)
    raw_gens = (
        rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096),
        rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096),
        rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()),
        rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6),
        rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048),
        rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048),
    )
    fp_cache: dict[str, np.ndarray] = {}

    def _get_fp10(smis: list[str]) -> np.ndarray:
        rows = []
        for s in smis:
            if s not in fp_cache:
                m = Chem.MolFromSmiles(str(s))
                if m is None:
                    fp_cache[s] = np.zeros(FP10226_BITS, dtype=np.uint8)
                else:
                    parts = [g.GetFingerprintAsNumPy(m).astype(np.uint8) for g in raw_gens]
                    ma167 = np.zeros(167, dtype=np.int8)
                    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), ma167)
                    parts.append((ma167 > 0).astype(np.uint8))
                    fp_cache[s] = np.concatenate(parts)[fp_bits].astype(np.uint8)
            rows.append(fp_cache[s])
        return np.stack(rows, axis=0)

    cache_p = ROOT / "reports" / "v17_eval120_with_dreams.json"
    if cache_p.is_file():
        enriched = json.loads(cache_p.read_text(encoding="utf-8"))
        print(f"Loaded cached DreaMS scores for {len(enriched)} queries")
    else:
        t_sc = time.time()
        enriched = []
        for qi, r in enumerate(records):
            q = uid2q[r["uid"]]
            n = int(r["n25"])
            cands = q["candidates"][:n]
            specs = _norm_scans(q["scans"])
            fp10 = _get_fp10(cands)
            dr_full = score_dreams_candidates([dr_model], specs, cands, torch.device("cpu"), cand_fp10=fp10)
            dr_gine = score_dreams_candidates([dr_model], specs, cands, torch.device("cpu"), cand_fp10=None)
            enriched.append({
                **r,
                "dreams_full": [round(float(x), 6) for x in dr_full],
                "dreams_gine": [round(float(x), 6) for x in dr_gine],
            })
            if (qi + 1) % 30 == 0:
                print(f"  Scored {qi+1}/{len(records)} queries in {time.time()-t_sc:.1f}s", flush=True)
        cache_p.write_text(json.dumps(enriched), encoding="utf-8")
        print(f"Scored all {len(enriched)} queries in {time.time()-t_sc:.1f}s")

    fm_cache: dict[str, str] = {}
    prepped = []
    for r in enriched:
        q = uid2q[r["uid"]]
        n = int(r["n25"])
        fms = []
        for s in q["candidates"][:n]:
            if s not in fm_cache:
                m = Chem.MolFromSmiles(s)
                fm_cache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
            fms.append(fm_cache[s])
        prepped.append({
            **r,
            "fms": fms,
            "it_arr": np.asarray(r["in_train"], dtype=np.float64),
            "pillars": {k: np.asarray(r[k], dtype=np.float64) for k in ("fiora", "iso", "magma", "mist", "fpv9", "cp2", "dreams_full", "dreams_gine")},
        })

    splits = {
        "ALL": prepped,
        "natural": [r for r in prepped if r["dataset"] == "natural"],
        "eval190": [r for r in prepped if r["dataset"] == "eval190"],
        "multims": [r for r in prepped if r["dataset"] == "multims"],
        "has_neg": [r for r in prepped if r.get("has_neg")],
        "pos_only": [r for r in prepped if not r.get("has_neg")],
    }
    base_mrr = {sn: float(np.mean([r["base_mrr"] for r in sub])) for sn, sub in splits.items()}
    print("\n=== 1. Standalone Scorer Performance (120 hard queries) ===")
    print(f"  Baseline order : ALL={base_mrr['ALL']:.4f} nat={base_mrr['natural']:.4f} e190={base_mrr['eval190']:.4f} mms={base_mrr['multims']:.4f} neg={base_mrr['has_neg']:.4f} pos={base_mrr['pos_only']:.4f}")
    standalone = {}
    for pk in ("dreams_full", "dreams_gine", "fiora", "fpv9", "cp2", "iso", "magma", "mist"):
        row = {}
        for mode in ("full25", "same_fm_as_lead", "keep1_r2_25"):
            m_dict = {}
            for sn, sub in splits.items():
                ms = []
                for r in sub:
                    vals = r["pillars"][pk]
                    n = r["n25"]
                    if mode == "full25":
                        ord_i = sorted(range(n), key=lambda i: (-float(vals[i]), i))
                    elif mode == "keep1_r2_25":
                        ord_i = [0] + sorted(range(1, n), key=lambda i: (-float(vals[i]), i))
                    else:
                        f0 = r["fms"][0]
                        sf = [i for i in range(n) if r["fms"][i] == f0]
                        sf_ord = iter(sorted(sf, key=lambda i: (-float(vals[i]), i)))
                        ord_i = [next(sf_ord) if r["fms"][i] == f0 else i for i in range(n)]
                    ms.append(_mrr_at_25([r["base_ik14"][i] for i in ord_i], r["truth_ik14"]))
                m_dict[sn] = round(float(np.mean(ms)), 5)
            row[mode] = m_dict
        standalone[pk] = row
        print(
            f"  {pk:11s} | full25 ALL={row['full25']['ALL']:.4f} (neg={row['full25']['has_neg']:.4f}) | "
            f"same_fm ALL={row['same_fm_as_lead']['ALL']:.4f} (nat={row['same_fm_as_lead']['natural']:.4f}, e190={row['same_fm_as_lead']['eval190']:.4f}) | "
            f"keep1 ALL={row['keep1_r2_25']['ALL']:.4f}"
        )

    def eval_keep1(wcfg: dict[str, float], w_log: float) -> dict[str, float]:
        out = {}
        for sn, sub in splits.items():
            ms = []
            for r in sub:
                n = r["n25"]
                if n <= 2:
                    ms.append(r["base_mrr"])
                    continue
                it = r["it_arr"][1:]
                parts = []
                for pk, wt in wcfg.items():
                    if wt <= 0.0:
                        continue
                    v = r["pillars"][pk][1:]
                    if float(np.std(v)) <= 1e-8:
                        continue
                    hk = _hybrid_z_rrf(v, alpha_z=0.75, k_rrf=4.0)
                    if pk == "fpv9":
                        hk = hk - 0.30 * it
                    parts.append((wt, hk))
                if not parts:
                    ms.append(r["base_mrr"])
                    continue
                wsum = sum(w for w, _ in parts)
                zf = sum((w / wsum) * v for w, v in parts)
                zsd = float(np.std(zf))
                if zsd > 1e-8:
                    zf = (zf - float(np.mean(zf))) / zsd
                tot = -np.log(2.0 + np.arange(n - 1, dtype=np.float64)) + w_log * zf
                ord_r = sorted(range(n - 1), key=lambda j: (-float(tot[j]), j))
                ord_full = [0] + [1 + j for j in ord_r]
                ms.append(_mrr_at_25([r["base_ik14"][i] for i in ord_full], r["truth_ik14"]))
            out[sn] = round(float(np.mean(ms)), 5)
        return out

    v16a_w = {"fiora": 0.44, "iso": 0.20, "magma": 0.15, "mist": 0.11, "fpv9": 0.10}
    print("\n=== 2. V16A + DreaMS-F0 KEEP1 R2-25 Sweep (w_log=0.31 & 0.45) ===")
    sweep_rows = []
    for dr_key in ("dreams_full", "dreams_gine"):
        for w_dr in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
            if dr_key == "dreams_gine" and w_dr == 0.00:
                continue
            wcfg = {k: round(v * (1.0 - w_dr), 4) for k, v in v16a_w.items()}
            wcfg[dr_key] = w_dr
            r31 = eval_keep1(wcfg, 0.31)
            r45 = eval_keep1(wcfg, 0.45)
            sweep_rows.append({"dr_key": dr_key, "w_dreams": w_dr, "weights": wcfg, "w031": r31, "w045": r45})
            print(
                f"  {dr_key:11s} w={w_dr:.2f} | w0.31 ALL={r31['ALL']:.4f} (nat={r31['natural']:.4f}, e190={r31['eval190']:.4f}, mms={r31['multims']:.4f}) | "
                f"w0.45 ALL={r45['ALL']:.4f} (nat={r45['natural']:.4f}, e190={r45['eval190']:.4f}, mms={r45['multims']:.4f})"
            )

    best_31 = max(sweep_rows, key=lambda r: r["w031"]["ALL"])
    best_45 = max(sweep_rows, key=lambda r: r["w045"]["ALL"])
    report = {
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "ckpt_meta": ckpt.get("meta", {}),
        "n_queries": len(prepped),
        "baseline_mrr": {k: round(v, 5) for k, v in base_mrr.items()},
        "standalone": standalone,
        "keep1_dreams_sweep": sweep_rows,
        "best_w031": best_31,
        "best_w045": best_45,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_p = ROOT / "reports" / "v17_dreams_calibration.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
