# Enveda CASMI 2026 — External Data & Open Pretrained Assets Disclosure

*(Draft prepared for posting in the Kaggle Competition Discussion / External Data Thread prior to the **Dec 7, 2026 23:59 UTC** deadline, in accordance with Competition Rules §1.6, §2.5, §2.6, and Host Clarification #750330.)*

---

## Summary of External Data & Open Tools Used (Prize-Compliant Clean-Room Track)

All training data, candidate retrieval libraries, molecular metadata flags, and model training pipelines in our prize-eligible submission track use strictly **open, commercially permissible / MIT-compatible licenses** with **ZERO NIST MS/MS data, ZERO NIST-derived weights, ZERO AnalytiCon MEGx, and ZERO NPAtlas (CC BY-NC)**.

### 1. Official Competition Data
- **Source:** Enveda CASMI 2026 (`train.parquet`, `test.parquet`, `sample_submission.csv`)
- **Usage:** Primary MS/MS training dataset (`2,539,608` spectra across `277,566` canonical structures; identity-disjoint 5-fold cross-validation via union-find over tautomer-canonical RDKit `2026.03.3` `InChIKey14` and raw `InChIKey14`, with strict masking of all panel/held-out keys). Zero synthetic spectra generated (`synthetic_spectra_count = 0`).

### 2. Open Candidate & Fingerprint Index (`keithtyser/casmi26-open-pubchem-tier-v1`)
- **Kaggle Dataset URL:** `https://www.kaggle.com/datasets/keithtyser/casmi26-open-pubchem-tier-v1`
- **License / Provenance:** U.S. NLM Public Domain (NCBI PubChem), CC0 (LOTUS), CC BY 4.0 (COCONUT), and MIT code (`94,275,722` structures, `10,226`-bit big-endian packed fingerprints). Explicitly excludes NPAtlas (CC BY-NC), AnalytiCon MEGx, `dmitriigluzdov/casmi26-pubchem-popularity-prior`, and `ahmedberatozer/casmi26-pubchem-tier`.
- **Usage:** Open exact-mass candidate lookup and `10,226`-bit fingerprint scoring (`FingerprintIndex`).

### 3. Open Bit-Selection Mask (`ahmedberatozer/casmi26-v2-pool`) & Chemistry Utilities (`ahmedberatozer/casmi26-v3-models`)
- **Kaggle Dataset URLs:**
  - `https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v2-pool` (`fp_bits.npy` bit-selection vector)
  - `https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v3-models` (`code/casmi/chem.py`, MIT License)
- **License / Provenance:** Built strictly from competition `train.parquet` and COCONUT (`CC BY 4.0`); `code/casmi/` utilities licensed under MIT.
- **Usage:** `fp_bits.npy` maps the `16,551`-bit RDKit fingerprint (`ecfp4`, `ecfp6`, `fcfp4`, `rdk6`, `ap`, `tt`, `maccs`) to the exact `10,226` bit indices indexed by `casmi26-open-pubchem-tier-v1`.

### 4. Natural Product Taxonomy Prior (`LOTUS`, CC0 Only)
- **Source:** LOTUS Initiative natural-product occurrence records (`in_lotus == True` subset only; CC0 1.0 Universal).
- **Compliance Note:** All NPAtlas fields (`in_npatlas`, `npatlas_*`) and any non-commercial subsets are strictly excluded and never used in training stratification or inference features.

### 5. Reproducibility & Model Architecture (Pure-MIT Clean-Room)
- **Trained Models:** All neural architectures (`FPNet-v9-v2`, `MIST-2026-v2`, `IsoCross-v1`, `FIORA-v2`) are trained **from random initialization** strictly on the clean-room competition pack (`data/clean_pack`), using RDKit `2026.03.3` and PyTorch (`CUDA`), under `GPU T4 x2` <= 9h inference constraints (`Internet: Off`).
- Full MIT-licensed training, pack-building, validation, and Kaggle inference source code will be provided upon competition conclusion for end-to-end winner verification.
