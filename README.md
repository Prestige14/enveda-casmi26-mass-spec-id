# Enveda CASMI 2026 — Clean-Room Multi-Paradigm MS/MS Molecular Identification

Clean-room, zero-leakage multi-paradigm neural and fragmentation-physics research stack for the Kaggle **[Enveda CASMI 2026 - Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)** challenge (`MRR@25`, `RDKit 2026.03.3`, `7,275` finalized teams).

> **Post-Competition Takeaway:** Our public leaderboard (`~125` molecules) peak (`0.534`, `#587` Public) used a `KEEP1`-locked blend atop public community pipelines, which dropped to `0.373` Private (`#840 / 7,275`). Meanwhile, unlocking Rank-1 with our zero-leakage debiased **Frontier ensemble** reached **`0.396` Private** (`V14`, unselected) — matching our local CV signal and demonstrating `+0.027` Private LB lift over `KEEP1` (`0.369`).

---

## Core Architecture (`src/frontier/`)

All core models are trained **from random initialization** strictly on our identity-disjoint, tautomer-canonicalized training pack (`scripts/build_clean_train_pack.py`), using only open, commercially permissible data sources (see [reports/external_data_disclosure_dec7.md](reports/external_data_disclosure_dec7.md)).

| Component | Paradigm | Role & Key Mechanism | Script |
|---|---|---|---|
| **FIORA-v2** | Bond-Cleavage GNN | Predicts bond cleavage & peak intensities over molecular graphs with CE/adduct conditioning; strongest standalone CV pillar (`0.524` MRR@25 on `eval120`). | [`src/frontier/train_fiora_v2_bondcleave.py`](src/frontier/train_fiora_v2_bondcleave.py) |
| **IsoCross-v1** | Same-Formula Isomer Set Transformer | Jointly compares competing same-formula isomer candidates via cross-isomer attention and spectral peak context. | [`src/frontier/train_isocross_v1_set_isomer.py`](src/frontier/train_isocross_v1_set_isomer.py) |
| **MAGMa-v2** | Pure-Physics Substructure Cleavage | Exact-mass bond-cleavage enumeration & combinatorial subformula peak matching engine (zero learned weights). | [`src/frontier/magma_v2_kit.py`](src/frontier/magma_v2_kit.py) |
| **MIST-2026-v2** | Multi-Spectrum GINE | Graph Isomorphism Network with Edge features encoding chemical formulas, multi-CE scans, and dual-polarity embeddings. | [`src/frontier/train_mist2026_v2_multispec_gine.py`](src/frontier/train_mist2026_v2_multispec_gine.py) |
| **FPNet-v9-v2** | 10,226-bit Fingerprint Peak Transformer | Predicts packed `10,226`-bit structural fingerprints from MS/MS spectra, paired with `in_train` memorization debiasing at rerank time. | [`src/frontier/train_fpnet_v9_v2_clean.py`](src/frontier/train_fpnet_v9_v2_clean.py) |
| **CrossPhys-v2** *(exp.)* | Physics-Guided Cross-Attention | MAGMa-aligned cross-attention between peaks and molecular fragments (`0.410` standalone CV; correlated with MAGMa-v2, excluded from final blend). | [`src/frontier/train_crossphys_v2_magma.py`](src/frontier/train_crossphys_v2_magma.py) |
| **DreaMS-CASMI26** *(exp.)* | Self-Supervised Spectral Backbone | Adapted pre-trained spectral peak transformer for molecular graph alignment (`4k`-step early run undertrained, excluded from final blend). | [`src/frontier/train_dreams_casmi26.py`](src/frontier/train_dreams_casmi26.py) |

### Zero-Leakage Protocol & Metric Enforcement
- **Canonical Identity Disjointness:** Training splits use union-find over tautomer-canonical `InChIKey[:14]` (`rdMolStandardize.TautomerEnumerator()` after stereochemistry removal) + raw `InChIKey[:14]`, with explicit exclusion of forbidden held-out keys in [`src/frontier/zero_leak_forbidden_keys.csv`](src/frontier/zero_leak_forbidden_keys.csv).
- **Exact Competition Metric & Sanitization:** [`src/casmi_metric.py`](src/casmi_metric.py) and [`src/postprocess_layers.py`](src/postprocess_layers.py) replicate `MRR@25` tautomer-canonical deduplication and enforce 25 unique valid guesses per molecule.

---

## Verified Public vs. Private Leaderboard Results & Post-Mortem

The competition experienced a severe **Public (`~31%`) vs. Private (`~69%`) shakeup** driven by Class 2B/Class 3 natural products that broke `PubChem Popularity Prior` and `KEEP1` Rank-1 heuristics:

| Version | Strategy | Public LB (`~31%`) | Private LB (`~69%`) | Selected | Notes |
|---|---|---:|---:|---|---|
| **`V14`** | **17M / 11P Debiased Z-RRF + MAGMa v2 (Rank-1 Unlocked)** | `0.507` | **`0.396`** | — | **Best Private score (`+0.027` vs `V16A`)**; penalized on Public LB because unlocking Rank-1 overrode popularity bias. |
| **`V15`** | **19M / 11P Same-Formula Fusion + Wave 5 (Rank-1 Unlocked)** | `0.527` | **`0.386`** | — | Second-best Private score; clean CV-aligned Rank-1 consensus. |
| **`V13`** | `10P MetaFusion + FPNet-v9` | `0.528` | **`0.379`** | — | Strong multi-paradigm lift before heavy `KEEP1` tuning. |
| **`V17A`** | `19M / 11P SuperConsensus R1 ArmA+B` | `0.534` | `0.373` | Auto | Tight R1 gating kept most public Rank-1 predictions intact (`#840 / 7,275`). |
| **`V17B_TRIPLE_R1`** | `26M / 19P Triple-Ecosystem R1 + Rescue` | `0.528` | `0.372` | — | Finished scoring post-deadline. |
| **`V16C`** | `V16A w_log=0.45 (KEEP1)` | `0.533` | `0.372` | — | Ranks `2–25` only (`KEEP1=True`). |
| **`V17B_K1`** | `26M / 19P KEEP1 + 8-Arch + Rescue` | `0.532` | `0.370` | — | Finished scoring post-deadline. |
| **`V16A`** | `19M / 11P KEEP1 R2–25 Hybrid Z-RRF (w_log=0.31)` | `0.534` | `0.369` | Auto | Tied Public personal best, but `KEEP1` ceiling capped Private LB. |

### Key Takeaways & Gaps vs. Top Solutions (`0.486–0.509` Private)
1. **Trust CV Over a 125-Molecule Public Split:** On `eval120` (`reports/v14_eval492_calibration.json`), unlocking Rank-1 with `FIORA-v2 + IsoCross-v1 + MAGMa-v2 + MIST-v2 + debiased FPNet-v9` lifted MRR@25 from `0.708` to **`0.806` (`+0.098`)**. Following Public LB (`0.534` vs `0.507`) led auto-selection into `KEEP1` instead of our true CV winners (`V14 = 0.396`, `V15 = 0.386`).
2. **De Novo Generation for Class 3 Molecules:** Top-2 solutions (`0.486–0.509`) paired fragmentation physics with **end-to-end de novo SMILES generators** (sampling novel compounds absent from PubChem/COCONUT/LOTUS), whereas retrieval-only pools cannot score `>0` on truly uncatalogued Class 3 natural products.
3. **Large-Scale Spectral Simulation:** Simulating tens of millions of timsTOF spectra across `COCONUT`/`PubChem`/`LOTUS` (`>29M` spectra in 2nd place) dramatically improved generalization on rare natural-product scaffolds compared to training strictly on `train.parquet`.

---

## Repository Structure

```text
.
├── src/
│   ├── casmi_metric.py                      # Official MRR@25 RDKit InChIKey-14 tautomer evaluator
│   ├── postprocess_layers.py                # Top-25 deduplication & fallback sanitization
│   └── frontier/
│       ├── ver30_common.py                  # Shared spectral/graph featurization & pack reader
│       ├── magma_v2_kit.py                  # Combinatorial bond-cleavage physics engine
│       ├── train_fiora_v2_bondcleave.py     # FIORA-v2 trainer & scorer
│       ├── train_isocross_v1_set_isomer.py  # IsoCross-v1 same-formula set transformer
│       ├── train_mist2026_v2_multispec_gine.py # MIST-2026-v2 multi-spectrum GINE + zero-leak masking
│       ├── train_fpnet_v9_v2_clean.py       # 10,226-bit fingerprint peak transformer
│       ├── train_crossphys_v2_magma.py      # Experimental CrossPhys-v2
│       ├── train_dreams_casmi26.py          # Experimental DreaMS adapter
│       └── zero_leak_forbidden_keys.csv     # Held-out / benchmark tautomer keys
├── scripts/
│   ├── build_clean_train_pack.py            # Memory-mapped clean training pack builder
│   └── eval_*.py                            # CPU-reproducible CV & calibration scripts
├── tests/
│   └── test_clean_pack_and_frontier.py      # Zero-leak invariants, FP parity, & smoke tests
└── reports/
    ├── external_data_disclosure_dec7.md     # Prize-compliant open data provenance audit
    └── *_calibration.json                   # Summarized CV & calibration reports
```

---

## Running Verification Tests (CPU)

```bash
# Using the project environment with CUDA disabled for deterministic CPU checks:
CUDA_VISIBLE_DEVICES="" pytest -q tests/test_clean_pack_and_frontier.py
```

*Requires `rdkit==2026.03.3`, `torch`, `numpy`, `pandas`, `pyarrow`, `pytest`, and a local `data/fp_bits.npy` vector from the open competition candidate mask (`ahmedberatozer/casmi26-v2-pool`).*
