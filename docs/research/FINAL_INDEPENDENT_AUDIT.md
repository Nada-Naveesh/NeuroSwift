# Stage 9: Final Independent Research Audit Report

**Project:** NEURALIS (NeuroSwift) — Motor Imagery EEG Classification  
**Audit Date:** December 18, 2026  
**Scope:** End-to-end verification of source code, data leakage controls, experiment outputs (`E1`–`E9`), checkpoints (`checkpoints/final/`), unit tests (`pytest`), exported tables/figures, and IEEE paper deliverables (`NEURALIS_IEEE_Paper.tex`, `NEURALIS_IEEE_Paper.pdf`, `references.bib`).

---

## 1. Automated Test & Reproducibility Verification

- **Unit Test Suite (`python -m pytest -v`):** **28 / 28 tests PASSED** (`6.87s`), covering:
  - `tests/test_leakage_and_ea.py` (4 tests): SHA-256 deduplication, zero train/val/test hash overlap, train-only channel scaler invariance, Tikhonov-regularized Euclidean Alignment covariance whitening, and BCI LOSO/within-subject manifest integrity.
  - `tests/test_neuralis_v2.py` (3 tests): `TemporalAttentionBlock`, variable-length forward pass in `NEURALISNet`, 8–30 Hz filtering & sliding crops.
  - `tests/test_final_pipeline.py` (4 tests): deterministic multi-crop logit extraction, trial-wise evaluation preprocessing independence, covariance drift alignment, and validation-only calibrators.
  - Legacy regression tests (`test_bci_iv_2a.py`, `test_model.py`, `test_preprocess.py`, `test_demo.py`): 17 / 17 passing unchanged.
- **Untouched Historical Evidence Preserved:** `git status` confirms legacy checkpoints (`checkpoints/best_model_*.pt`, `checkpoints/model_ensemble_*.pt`, `checkpoints/ensemble_calibrator.pt`), legacy data stores (`data/processed/*`, `data/processed_bci/*`), and legacy reports (`reports/evaluation.json`, `reports/bci_iv_2a_results/*`, `scripts/evaluate_bci_iv_2a.py`) remain unmodified.

---

## 2. Independent Verification of Final Experimental Results (`E8` & `E9`)

Re-running `scripts/evaluate_physionet.py --n-ensemble 5` and `scripts/evaluate_bci_clean.py --mode all --n-ensemble 5` directly against `checkpoints/final/` produced bit-exact reproduction of `train_neuroswift.py` logs:

1. **PhysioNet EEGMMIDB (5-Class, 1,267 Unique Trials, 3 Stratified Splits × 191 Untouched Test Trials):**
   - `E1` Baseline (`NeuroSwiftModel`, 332,426 params): `69.98 ± 2.47%` (Macro F1: `70.21%`, κ: `0.624`)
   - `E8` Final Single `NEURALISNet` (142,616 params, 50.24M MACs, `1.91 ± 0.41 ms` CPU): `70.51 ± 3.56%` (Macro F1: `70.96%`, κ: `0.631`)
   - **`E9` 5-Seed Soft-Vote Ensemble (`NEURALISNet`, 713,080 params):** **`75.92 ± 0.91%`** (`95% CI ±1.03%`; Split 42: `76.96%`, Split 123: `75.39%`, Split 456: `75.39%`; Balanced Acc: `76.00%`; Macro F1: `76.36%`; κ: `0.698`).
2. **BCI Competition IV Dataset 2a — Protocol A (9-Fold LOSO, 2,592 Held-Out Trials):**
   - `E1` Baseline (`BCINeuroSwiftModel`, 291,849 params): `32.56 ± 9.54%` (Macro F1: `26.63%`, κ: `0.101`)
   - `E4` (`NEURALISNet` + ECA, No EA): `33.60 ± 9.37%` (Macro F1: `26.22%`)
   - `E7` (`NEURALISNet` + ECA + Unsupervised Target EA): `40.01 ± 8.08%` (Macro F1: `38.12%`, κ: `0.200`)
   - `E8` Final Single (100,359 params, 23.36M MACs, `1.39 ± 0.17 ms` CPU): `39.89 ± 11.28%`
   - **`E9` 5-Seed Soft-Vote Ensemble:** **`43.06 ± 12.88%`** (Macro F1: `40.12%`, κ: `0.241`; top subjects: `A03=63.89%`, `A01=61.46%`, `A08=50.69%`).
3. **BCI Competition IV Dataset 2a — Protocol B (Within-Subject Chronological Run-6 Hold-Out):**
   - `E1` Baseline: `45.83 ± 12.28%` (Macro F1: `44.70%`, κ: `0.278`)
   - **`E8` Final Within-Subject `NEURALISNet`:** **`50.46 ± 12.36%`** (Macro F1: `46.95%`, κ: `0.340`; `A03=70.83%`, `A08=62.50%`, `A01=60.42%`).

---

## 3. Manuscript & Deliverable Audit

- **Paper Sources:** [NEURALIS_IEEE_Paper.tex](docs/conference_paper/NEURALIS_IEEE_Paper.tex), [references.bib](docs/conference_paper/references.bib), and [NEURALIS_IEEE_Paper.pdf](docs/conference_paper/NEURALIS_IEEE_Paper.pdf) (`2,006,968` bytes, 10 pages, two-column IEEEtran layout, 16 verified bibliography entries with verified DOIs, zero unrendered TeX commands).
- **Author & Affiliation Check:** N. Naveesh (Corresponding), R. Sudha Sree, V. Tejeswi, V. HariPriya; Guide: Mrs. Veena Talasila; Dept. of CSE (AI & ML), Seshadri Rao Gudlavalleru Engineering College, Gudlavalleru, AP, India; email placeholders cleanly retained without fabrication.
- **Unresolved Gaps Requiring Future Work (Not Hidden):**
  1. Original PhysioNet subject IDs are absent from `data/processed/X.npy` and 38/44 EDFs are OneDrive cloud placeholders, preventing subject-disjoint LOSO on PhysioNet locally.
  2. Official BCI Competition IV 2a evaluation files (`A01E`–`A09E`) are not present on disk, precluding direct session `T → E` replication.
  3. Real institutional email addresses for authors and guide should be substituted into `NEURALIS_IEEE_Paper.tex` before camera-ready PDF submission.
