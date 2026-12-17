#!/usr/bin/env python3
"""Fast CPU Calibration of Strict Same-Formula-Group Slot-Preserving Fusion (V15).

Reads cached `reports/v14_eval492_raw_scores.json` and `data/eval492_bundle.json`,
precomputes RDKit molecular formulas once per query, and sweeps:
- Pure clipped Z (alpha_z=1.0) vs Hybrid Z-RRF (alpha_z=0.75, k_rrf=4.0) inside formula groups
- Base prior 1 / (k_off + orig_rank_1based) for k_off in (3.0, 5.0, 8.0)
- Frontier weight wf in (0.30, 0.45, 0.55, 0.65) vs (1 - wf) base prior
- Same-formula Rank-1 guard: SF_KEEP1 vs SF_UNLOCK (votes >= 3, fiora+, dz_thr in (0.55, 0.65, 0.80))
- fpv9_deb in (0.0, 0.30) applied strictly within same-formula slots
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]


def _mrr_at_25(keys: list[str], truth: str) -> float:
    for r, k in enumerate(keys[:25], 1):
        if k == truth:
            return 1.0 / float(r)
    return 0.0


def _norm_loc(vals: np.ndarray, alpha_z: float = 1.0, k_rrf: float = 4.0) -> np.ndarray:
    n = len(vals)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    sd = float(np.std(vals))
    if sd < 1e-8:
        return np.zeros(n, dtype=np.float64)
    z = np.clip((vals - float(np.mean(vals))) / sd, -4.0, 4.5)
    if alpha_z >= 0.999:
        return z
    order = np.argsort(-vals, kind="stable")
    rk = np.empty(n, dtype=np.float64)
    rk[order] = np.arange(1, n + 1, dtype=np.float64)
    rrf = 1.0 / (k_rrf + rk)
    rsd = float(np.std(rrf))
    rz = (rrf - float(np.mean(rrf))) / rsd if rsd >= 1e-8 else np.zeros(n, dtype=np.float64)
    return alpha_z * z + (1.0 - alpha_z) * rz


def main() -> None:
    t0 = time.time()
    records = json.loads((ROOT / "reports" / "v14_eval492_raw_scores.json").read_text(encoding="utf-8"))
    bundle = json.loads((ROOT / "data" / "eval492_bundle.json").read_text(encoding="utf-8"))
    uid2q = {q["uid"]: q for q in bundle["queries"]}

    # Precompute RDKit formulas & formula groups ONCE per query
    fm_cache: dict[str, str] = {}
    prepped = []
    for r in records:
        n = int(r["n25"])
        q = uid2q[r["uid"]]
        smis = q["candidates"][:n]
        fms = []
        for s in smis:
            if s not in fm_cache:
                m = Chem.MolFromSmiles(s)
                fm_cache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
            fms.append(fm_cache[s])
        by_fm: dict[str, list[int]] = {}
        for idx, fm in enumerate(fms):
            if fm:
                by_fm.setdefault(fm, []).append(idx)
        groups = [slots for slots in by_fm.values() if len(slots) >= 2]
        prepped.append({
            **r,
            "fms": fms,
            "groups": groups,
            "it_arr": np.asarray(r["in_train"], dtype=np.float64),
            "pillars": {k: np.asarray(r[k], dtype=np.float64) for k in ("fiora", "iso", "magma", "mist", "fpv9")},
        })

    wcfg = {"fiora": 0.44, "iso": 0.20, "magma": 0.15, "mist": 0.11, "fpv9": 0.10}
    splits = {
        "ALL": prepped,
        "natural": [r for r in prepped if r["dataset"] == "natural"],
        "eval190": [r for r in prepped if r["dataset"] == "eval190"],
        "multims": [r for r in prepped if r["dataset"] == "multims"],
    }
    base_mrr = {sn: float(np.mean([r["base_mrr"] for r in sub])) for sn, sub in splits.items()}
    print("Baseline MRR@25:", {k: round(v, 4) for k, v in base_mrr.items()})

    keep1_results = []
    unlock_results = []

    gate_modes: list[tuple[str, float | None]] = [("KEEP1", None), ("UNLOCK", 0.55), ("UNLOCK", 0.65), ("UNLOCK", 0.80)]

    for alpha_z in (1.0, 0.75):
        for k_off in (3.0, 5.0, 8.0):
            for wf in (0.30, 0.45, 0.55, 0.65):
                for fpv9_deb in (0.0, 0.30):
                    for mode_name, dz_thr in gate_modes:
                        res_m = {}
                        sw, wn, ls, cross_fm = 0, 0, 0, 0
                        for sn, sub in splits.items():
                            ms = []
                            for r in sub:
                                n = r["n25"]
                                order = list(range(n))
                                it = r["it_arr"]
                                for slots in r["groups"]:
                                    m_sz = len(slots)
                                    # Build base prior within same-formula group
                                    b_raw = 1.0 / (k_off + np.array([i + 1 for i in slots], dtype=np.float64))
                                    zb = _norm_loc(b_raw, alpha_z=1.0)
                                    # Normalize each active pillar strictly within slots
                                    zf = np.zeros(m_sz, dtype=np.float64)
                                    loc_p: dict[str, np.ndarray] = {}
                                    w_sum = 0.0
                                    for pk, wt in wcfg.items():
                                        sub_vals = r["pillars"][pk][slots]
                                        if float(np.std(sub_vals)) <= 1e-8:
                                            continue
                                        zk = _norm_loc(sub_vals, alpha_z=alpha_z, k_rrf=4.0)
                                        if pk == "fpv9" and fpv9_deb > 0.0:
                                            zk = zk - fpv9_deb * it[slots]
                                        loc_p[pk] = zk
                                        zf += wt * zk
                                        w_sum += wt
                                    if w_sum > 0.0:
                                        zf = zf / w_sum
                                    tot = (1.0 - wf) * zb + wf * zf
                                    new_loc = sorted(range(m_sz), key=lambda j: (-float(tot[j]), j))
                                    if slots[0] == 0 and new_loc[0] != 0:
                                        top_j = new_loc[0]
                                        if dz_thr is None:
                                            new_loc = [0] + [j for j in new_loc if j != 0]
                                        else:
                                            votes = sum(1 for zk in loc_p.values() if float(zk[top_j]) > float(zk[0]))
                                            fok = ("fiora" not in loc_p) or (float(loc_p["fiora"][top_j]) > float(loc_p["fiora"][0]))
                                            dz_val = float(zf[top_j] - zf[0])
                                            if votes >= min(3, len(loc_p)) and fok and dz_val >= dz_thr:
                                                if sn == "ALL":
                                                    sw += 1
                                                    wn += int(r["base_ik14"][slots[top_j]] == r["truth_ik14"])
                                                    ls += int(r["base_ik14"][0] == r["truth_ik14"])
                                                    if r["fms"][slots[top_j]] != r["fms"][0]:
                                                        cross_fm += 1
                                            else:
                                                new_loc = [0] + [j for j in new_loc if j != 0]
                                    for dst_s, src_j in zip(slots, new_loc):
                                        order[dst_s] = slots[src_j]
                                ms.append(_mrr_at_25([r["base_ik14"][i] for i in order], r["truth_ik14"]))
                            res_m[sn] = float(np.mean(ms))

                        min_d = min(res_m[s] - base_mrr[s] for s in ("natural", "eval190", "multims"))
                        row = {
                            "mode": mode_name,
                            "dz_thr": dz_thr,
                            "alpha_z": alpha_z,
                            "k_off": k_off,
                            "wf": wf,
                            "fpv9_deb": fpv9_deb,
                            "mrr": res_m,
                            "delta_all": res_m["ALL"] - base_mrr["ALL"],
                            "min_split_delta": min_d,
                            "swaps": sw,
                            "wins": wn,
                            "losses": ls,
                            "prec": float(wn / max(wn + ls, 1)) if sw > 0 else 1.0,
                            "cross_fm": cross_fm,
                        }
                        if dz_thr is None:
                            keep1_results.append(row)
                        else:
                            unlock_results.append(row)

    keep1_results.sort(key=lambda r: (r["min_split_delta"] > 0, r["mrr"]["ALL"]), reverse=True)
    unlock_100 = [r for r in unlock_results if r["losses"] == 0 and r["cross_fm"] == 0 and r["min_split_delta"] > 0]
    unlock_100.sort(key=lambda r: r["mrr"]["ALL"], reverse=True)

    print("\n=== Top 8 SF_KEEP1 Configs ===")
    for r in keep1_results[:8]:
        m = r["mrr"]
        print(
            f"  az={r['alpha_z']:.2f} k={r['k_off']:.0f} wf={r['wf']:.2f} deb={r['fpv9_deb']:.2f} | "
            f"ALL={m['ALL']:.4f} ({r['delta_all']:+.4f}) nat={m['natural']:.4f} e190={m['eval190']:.4f} mms={m['multims']:.4f} min_d={r['min_split_delta']:+.4f}"
        )

    print("\n=== Top 10 SF_UNLOCK Configs (100% R1 Prec, 0 losses, 0 cross_fm, strictly positive all splits) ===")
    for r in unlock_100[:10]:
        m = r["mrr"]
        print(
            f"  az={r['alpha_z']:.2f} k={r['k_off']:.0f} wf={r['wf']:.2f} deb={r['fpv9_deb']:.2f} dz>={r['dz_thr']:.2f} | "
            f"ALL={m['ALL']:.4f} ({r['delta_all']:+.4f}) nat={m['natural']:.4f} e190={m['eval190']:.4f} mms={m['multims']:.4f} "
            f"min_d={r['min_split_delta']:+.4f} | sw={r['swaps']} w/l={r['wins']}/{r['losses']}"
        )

    out_path = ROOT / "reports" / "v15_sf_calibration.json"
    out = {
        "n_queries": len(prepped),
        "baseline_mrr": base_mrr,
        "best_sf_keep1": keep1_results[0] if keep1_results else None,
        "best_sf_unlock_100": unlock_100[0] if unlock_100 else None,
        "top_keep1": keep1_results[:8],
        "top_unlock_100": unlock_100[:10],
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
