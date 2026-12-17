#!/usr/bin/env python3
"""Local CPU Calibration of Wave 6 CrossPhys-v2 F0 on eval492 cached 120 queries.

Outputs `reports/v16b_crossphys_calibration.json` with:
1. Standalone CrossPhys-v2 F0 vs FIORA-v2 / IsoCross-v1 / MAGMa-v2 / MIST / FPNet-v9
2. V16B 6-pillar KEEP1 R2-25 Hybrid Z-RRF weight optimization
3. Multi-Paradigm Unanimous Same-Formula Rank-1 Swap precision & MRR table (for V17A)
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
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
FRONTIER_DIR = ROOT / "src" / "frontier"
if str(FRONTIER_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTIER_DIR))

from train_crossphys_v2_magma import (  # noqa: E402
    CrossPhysV2Config,
    CrossPhysV2Net,
    score_crossphys_v2_candidates,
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
    ckpt_path = ROOT / "models" / "frontier" / "wave6" / "crossphys_v2_fold0_best_fp16.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cp2_model = CrossPhysV2Net(CrossPhysV2Config(**ckpt["cfg"]))
    cp2_model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()})
    cp2_model.eval()
    print(f"Loaded CrossPhys-v2 F0 ({ckpt_path.name}, step={ckpt.get('meta', {}).get('step')}) in {time.time()-t0:.2f}s")

    records = json.loads((ROOT / "reports" / "v14_eval492_raw_scores.json").read_text(encoding="utf-8"))
    bundle = json.loads((ROOT / "data" / "eval492_bundle.json").read_text(encoding="utf-8"))
    uid2q = {q["uid"]: q for q in bundle["queries"]}

    cache_p = ROOT / "reports" / "v16b_eval120_with_cp2.json"
    cleav_cc: dict = {}
    fm_cache: dict[str, str] = {}
    enriched = []
    if cache_p.is_file():
        enriched = json.loads(cache_p.read_text(encoding="utf-8"))
        print(f"Loaded cached CrossPhys-v2 scores for {len(enriched)} queries")
    else:
        t_sc = time.time()
        for qi, r in enumerate(records):
            q = uid2q[r["uid"]]
            n = int(r["n25"])
            cands = q["candidates"][:n]
            specs = _norm_scans(q["scans"])
            cp2_sc = score_crossphys_v2_candidates([cp2_model], specs, cands, torch.device("cpu"), cleav_cache=cleav_cc)
            has_neg = any(s["mode"] == MODE_NEG for s in specs)
            enriched.append({**r, "cp2": [round(float(x), 6) for x in cp2_sc], "has_neg": has_neg})
            if (qi + 1) % 30 == 0:
                print(f"  Scored {qi+1}/{len(records)} queries in {time.time()-t_sc:.1f}s", flush=True)
        cache_p.write_text(json.dumps(enriched), encoding="utf-8")
        print(f"Scored all {len(enriched)} queries in {time.time()-t_sc:.1f}s")

    # Precompute formulas and numpy arrays
    prepped = []
    for r in enriched:
        q = uid2q[r["uid"]]
        n = int(r["n25"])
        smis = q["candidates"][:n]
        fms = []
        for s in smis:
            if s not in fm_cache:
                m = Chem.MolFromSmiles(s)
                fm_cache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
            fms.append(fm_cache[s])
        # Simulate V66AG/e160 base prior over ranks 1..n (and synthetic weak vs strong)
        prepped.append({
            **r,
            "fms": fms,
            "it_arr": np.asarray(r["in_train"], dtype=np.float64),
            "pillars": {k: np.asarray(r[k], dtype=np.float64) for k in ("fiora", "iso", "magma", "mist", "fpv9", "cp2")},
        })

    # 1. Standalone MRR@25 (reranking all n25, and reranking R2..25 keeping rank 1, and pure same-formula as leader)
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
    for pk in ("cp2", "fiora", "iso", "magma", "mist", "fpv9"):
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
                        rest_ord = sorted(range(1, n), key=lambda i: (-float(vals[i]), i))
                        ord_i = [0] + rest_ord
                    else:
                        f0 = r["fms"][0]
                        sf = [i for i in range(n) if r["fms"][i] == f0]
                        sf_ord = sorted(sf, key=lambda i: (-float(vals[i]), i))
                        it_sf = iter(sf_ord)
                        ord_i = [next(it_sf) if r["fms"][i] == f0 else i for i in range(n)]
                    ms.append(_mrr_at_25([r["base_ik14"][i] for i in ord_i], r["truth_ik14"]))
                m_dict[sn] = round(float(np.mean(ms)), 5)
            row[mode] = m_dict
        standalone[pk] = row
        print(
            f"  {pk:6s} | full25 ALL={row['full25']['ALL']:.4f} (neg={row['full25']['has_neg']:.4f}) | "
            f"same_fm ALL={row['same_fm_as_lead']['ALL']:.4f} (nat={row['same_fm_as_lead']['natural']:.4f}, e190={row['same_fm_as_lead']['eval190']:.4f}, neg={row['same_fm_as_lead']['has_neg']:.4f}) | "
            f"keep1_pure ALL={row['keep1_r2_25']['ALL']:.4f}"
        )

    # 2. V16B KEEP1 R2-25 Hybrid Z-RRF Weight Search (matching V16A exact equation over R2..25!)
    # Compare weightings: V16A baseline weights vs adding CrossPhys-v2 F0
    def eval_keep1_v16(wcfg: dict[str, float], w_base: float = 0.0, w_log: float = 0.31) -> dict[str, float]:
        # Note: in V16A, sig = 0.55 * z_front + 0.45 * z_e160 over R2..25, score = -log(2+j) + w_log * sig.
        # On eval492 without cached e160, test w_front=1.0 vs simulated rank decay prior.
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
                if w_base > 0.0:
                    b_pri = _hybrid_z_rrf(1.0 / (2.0 + np.arange(n - 1, dtype=np.float64)), alpha_z=0.75, k_rrf=4.0)
                    sig = (1.0 - w_base) * zf + w_base * b_pri
                    ssd = float(np.std(sig))
                    if ssd > 1e-8:
                        sig = (sig - float(np.mean(sig))) / ssd
                else:
                    sig = zf
                base_log = -np.log(2.0 + np.arange(n - 1, dtype=np.float64))
                tot = base_log + w_log * sig
                ord_r = sorted(range(n - 1), key=lambda j: (-float(tot[j]), j))
                ord_full = [0] + [1 + j for j in ord_r]
                ms.append(_mrr_at_25([r["base_ik14"][i] for i in ord_full], r["truth_ik14"]))
            out[sn] = round(float(np.mean(ms)), 5)
        return out

    v16a_w = {"fiora": 0.44, "iso": 0.20, "magma": 0.15, "mist": 0.11, "fpv9": 0.10, "cp2": 0.00}
    candidates_w = [
        ("V16A (0% cp2)", v16a_w),
        ("cp2=0.18", {"fiora": 0.35, "cp2": 0.18, "iso": 0.17, "magma": 0.12, "mist": 0.10, "fpv9": 0.08}),
        ("cp2=0.22", {"fiora": 0.33, "cp2": 0.22, "iso": 0.16, "magma": 0.12, "mist": 0.09, "fpv9": 0.08}),
        ("cp2=0.26", {"fiora": 0.30, "cp2": 0.26, "iso": 0.15, "magma": 0.12, "mist": 0.09, "fpv9": 0.08}),
        ("cp2=0.30", {"fiora": 0.28, "cp2": 0.30, "iso": 0.14, "magma": 0.11, "mist": 0.09, "fpv9": 0.08}),
        ("cp2=0.35", {"fiora": 0.25, "cp2": 0.35, "iso": 0.13, "magma": 0.11, "mist": 0.08, "fpv9": 0.08}),
    ]
    print("\n=== 2. V16B KEEP1 R2-25 Weight Sweep (V16A formula w_log=0.31 & w_log=0.55) ===")
    sweep_rows = []
    for name, wcfg in candidates_w:
        r31 = eval_keep1_v16(wcfg, w_base=0.0, w_log=0.31)
        r55 = eval_keep1_v16(wcfg, w_base=0.0, w_log=0.55)
        sweep_rows.append({"name": name, "weights": wcfg, "wlog_031": r31, "wlog_055": r55})
        print(f"  {name:14s} | w0.31 ALL={r31['ALL']:.4f} (nat={r31['natural']:.4f}, mms={r31['multims']:.4f}) | w0.55 ALL={r55['ALL']:.4f} (nat={r55['natural']:.4f}, e190={r55['eval190']:.4f})")

    best_w_row = max(sweep_rows, key=lambda r: (r["wlog_031"]["ALL"], r["wlog_055"]["ALL"]))

    # 3. Unanimous Multi-Paradigm Same-Formula Rank-1 Swap Calibration (for V17A!)
    # Require unanimous beat across CrossPhys-v2 + FIORA-v2 + IsoCross-v1 (optionally + MAGMa-v2)
    print("\n=== 3. Unanimous Multi-Paradigm Same-Formula Rank-1 Swap Sweep (V17A) ===")
    w_opt = best_w_row["weights"]
    swap_rows = []
    for req_set_name, req_keys in [
        ("cp2+fiora+iso", ("cp2", "fiora", "iso")),
        ("cp2+fiora+iso+magma", ("cp2", "fiora", "iso", "magma")),
    ]:
        for tau in (0.3, 0.5, 0.7, 0.9, 1.1, 1.3):
            sw, wn, ls, d_tot = 0, 0, 0, 0.0
            for r in prepped:
                n = r["n25"]
                if n < 2:
                    continue
                f0 = r["fms"][0]
                same_idx = [i for i in range(1, n) if r["fms"][i] == f0 and r["base_ik14"][i] != r["base_ik14"][0]]
                if not same_idx:
                    continue
                # Full-list Z-RRF per pillar over all n25
                z_p = {k: _hybrid_z_rrf(r["pillars"][k], alpha_z=0.75, k_rrf=4.0) for k in w_opt}
                sig_f = sum(w_opt[k] * z_p[k] for k in w_opt)
                sig_f = sig_f / max(float(np.std(sig_f)), 1e-8)

                best_c, best_margin = None, -1e9
                for ci in same_idx:
                    if all(float(z_p[k][ci]) > float(z_p[k][0]) for k in req_keys):
                        margin = float(sig_f[ci] - sig_f[0])
                        min_gap = min(float(z_p[k][ci] - z_p[k][0]) for k in req_keys)
                        if margin >= tau and min_gap > 0.0 and margin > best_margin:
                            best_margin = margin
                            best_c = ci
                if best_c is not None:
                    sw += 1
                    wn += int(r["base_ik14"][best_c] == r["truth_ik14"])
                    ls += int(r["base_ik14"][0] == r["truth_ik14"])
                    ord_new = [best_c, 0] + [i for i in range(1, n) if i != best_c]
                    new_m = _mrr_at_25([r["base_ik14"][i] for i in ord_new], r["truth_ik14"])
                    d_tot += (new_m - r["base_mrr"])
            prec = float(wn / max(wn + ls, 1)) if sw > 0 else 1.0
            row = {
                "req": req_set_name, "tau": tau, "swaps": sw, "wins": wn, "losses": ls,
                "prec": round(prec, 4), "net_delta_mrr_all120": round(d_tot / len(prepped), 5),
            }
            swap_rows.append(row)
            print(f"  {req_set_name:20s} tau>={tau:.1f}: swaps={sw:2d} (W={wn:2d}, L={ls:2d}, prec={prec:.3f}) net_dMRR={d_tot/len(prepped):+.5f}")

    report = {
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "ckpt_meta": ckpt.get("meta", {}),
        "n_queries": len(prepped),
        "baseline_mrr": {k: round(v, 5) for k, v in base_mrr.items()},
        "standalone": standalone,
        "keep1_weight_sweep": sweep_rows,
        "recommended_v16b_weights": best_w_row["weights"],
        "unanimous_r1_swap_sweep": swap_rows,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_p = ROOT / "reports" / "v16b_crossphys_calibration.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
