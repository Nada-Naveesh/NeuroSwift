# NEURALIS — Paper Gaps, Threats to Validity & Pre-Submission Action Plan

This document identifies all experimental weaknesses, missing evidence, unsupported claims from existing repository documentation (`README.md`, `docs/PAPER_MANUSCRIPT.md`, `docs/PRESENTATION_DECK.md`), and concrete improvements required before peer-reviewed IEEE/Elsevier conference submission.

---

## 1. Critical Experimental Weaknesses & Leakage Risks (Must Fix Before Submission)

### Gap 1: PhysioNet Pre-Split Trial Duplication & Split Mismatch
- **Observed Issue:** `data/processed/X.npy` contains 1,500 trials (`300` per class), of which only **1,267** are unique trials (`Classes 0–3` have `237, 236, 249, 245` unique trials). Duplication occurred *before* `train_test_split`, causing **38 / 150 (25.33%)** test trials in `X_test.npy` to duplicate training/validation trials. Additionally, `scripts/train_ensemble_fast.py` split at `test_size=0.15` while `X_test.npy` reflects a `0.2 -> 0.5` (`10%`) split.
- **Reviewer Impact:** Immediate desk-reject or major revision if undisclosed, because reported `91.33%` drops to `88.39%` (`84.82%` uncalibrated soft vote) on the 112 strictly unseen unique trials.
- **Required Fix:** Deduplicate `data/processed/X.npy` first, perform a strict **subject-disjoint** or **deduplicated trial-level stratified split** *before* oversampling/augmentation, and retrain the 5 ensemble models strictly on the training fold.

### Gap 2: Unverified Calibrator Provenance (`ensemble_calibrator.pt`)
- **Observed Issue:** `checkpoints/ensemble_calibrator.pt` (357 params) boosts PhysioNet test accuracy from `88.67%` (uncalibrated soft vote) to `91.33%`, while validation accuracy rises only from `88.00%` to `88.67%`. No script in `scripts/` trains or saves `ensemble_calibrator.pt`.
- **Reviewer Impact:** Reviewers will reject post-hoc calibration that improves test accuracy disproportionately over validation accuracy unless trained cleanly on an out-of-fold / dedicated validation split with documented code.
- **Required Fix:** Add an explicit calibration training script fitting the calibrator solely on the validation fold (or out-of-fold CV logits) and never on test logits.

### Gap 3: BCI Competition IV 2a Checkpoint Split Anomaly & Missing `E`-Session Evaluation
- **Observed Issue:** `best_model_bci.pt` scores **85.60%** on the 389-trial test partition (`X_te_b`), **33.13%** on train (`X_tr_b`), and **34.70%** on validation (`X_va_b`). Furthermore, `data/bci_iv_2a/` only contains training sessions (`A01T.mat`–`A09T.mat`) and lacks evaluation sessions (`A01E.mat`–`A09E.mat`).
- **Reviewer Impact:** Reviewers familiar with BCI Competition IV 2a expect official **session-to-session (`T -> E`)** or **Leave-One-Subject-Out (LOSO)** evaluation and will question a checkpoint whose test accuracy exceeds its training/validation accuracy by >50 percentage points.
- **Required Fix:** Re-run `scripts/run_bci_iv_2a.py` cleanly from scratch (without post-hoc test calibration) across multiple random seeds (`>= 5` seeds), and ideally download `A01E.mat`–`A09E.mat` for official session-transfer evaluation as well as subject-wise LOSO evaluation.

### Gap 4: Euclidean Alignment Claim vs. Active Codebase
- **Observed Issue:** `README.md` and `docs/PAPER_MANUSCRIPT.md` claim Euclidean Alignment ($\tilde{X}_i = \bar{R}^{-1/2} X_i$) is part of the BCI IV 2a pipeline, and `data/processed_bci/X_bci_ea.npy` exists on disk, but `preprocessing/bci_iv_2a_processor.py`, `scripts/run_bci_iv_2a.py`, and `scripts/evaluate_bci_iv_2a.py` neither compute nor load EA features.
- **Reviewer Impact:** Claiming an algorithm in the paper that does not execute in the submitted pipeline violates reproducibility rules.
- **Required Fix:** Either implement `apply_euclidean_alignment()` cleanly inside `BCIIV2aProcessor` and run controlled ablations (`Without EA` vs. `With EA`), or omit EA from the claimed implemented methodology until integrated and re-evaluated. *(In Stage 2 deliverables below, we follow the strict audit rule: describe EA only as an offline experimental artifact not executed by the active pipeline.)*

---

## 2. Unsupported Claims in Existing Repo Docs (Removed from IEEE Draft)

| Claim in Legacy Docs (`README.md` / `PAPER_MANUSCRIPT.md`) | Verification Status | Disposition in IEEE Paper |
|---|---|---|
| PhysioNet trained/evaluated across 109 subjects | **Unsupported** (`data/raw/` has 4 subjects: `S001, S002, S003, S005`) | Explicitly corrected to 4-subject pooled corpus (1,500 trials / 1,267 unique) |
| Ablation table (`74.22%`, `78.67%`, `80.44%`, `82.67%`) & bias collapse (`92.4%`) | **Unverified** (no ablation training script or log outputs in repo) | Removed fabricated numbers; flagged as missing ablation experiments |
| 5-Fold CV accuracy and `97.39%` peak validation | **Unverified** (no CV result log exists on disk) | Omitted from verified results tables |
| RTX 30/40-series GPU throughput (`1.1 ms`, `1,758.2 trials/s`) | **Unverified** (`CUDA: False` on audit hardware) | Replaced with empirically measured 12-core Intel CPU timings |
| Parameter count `338k` & `-72%` reduction vs. Lian et al. | **Partially inaccurate** (single model = `332,426`, 5-model ensemble = `1,662,487` > 1.2M) | Corrected to exact `332,426` (single) / `1,662,487` (5-model ensemble) / `291,849` (BCI) |
| Lian et al. (2025) article number `825` | **Inaccurate** (verified *Brain Sciences* Vol. 15, No. 8, Article `877`, DOI `10.3390/brainsci15080877`) | Corrected to Article `877` |
| `train_summary.json` (`98%` accuracy) | **Synthetic/small demo run** (`n_train=800, n_val=50, n_test=50`) | Excluded from real-EEG benchmark claims |

---

## 3. Recommended Pre-Submission Experiments (Priority Order)

1. **Deduplicated 5-Seed Subject-Independent (LOSO) Evaluation on PhysioNet (High Priority):**
   - Download at least 20–109 subjects from PhysioNet EEGMMIDB, remove exact duplicates before splitting, and report mean ± std accuracy across 5 seeds and LOSO folds.
2. **Clean Multi-Seed & Session-Transfer (`T -> E`) Training on BCI IV 2a (High Priority):**
   - Train `BCINeuroSwiftModel` strictly on `A01T–A09T` (within-subject and cross-subject LOSO) and evaluate on official `A01E–A09E` sessions without any test-set calibration.
3. **Controlled Ablation Matrix (Medium Priority):**
   - Run controlled experiments on identical splits with identical random seeds comparing:
     1. Single-scale `Conv1d(k=5)` vs. Multi-scale `k=[3,5,7]`
     2. No attention vs. `SEBlock` (already in `models/attention.py`) vs. `ECABlock`
     3. Without Z-score vs. Per-channel Z-score
     4. Without Euclidean Alignment vs. With Euclidean Alignment (integrated into `BCIIV2aProcessor`)
     5. Single `NeuroSwiftModel` vs. 5-Model Uncalibrated Ensemble vs. Validation-Calibrated Ensemble
4. **Statistical Significance & Baseline Reproduction (Medium Priority):**
   - Train reference implementations of `EEGNet`, `ShallowConvNet`, and `EEG-TCNet` under the exact same preprocessing and splits, and compute McNemar's test or paired Wilcoxon signed-rank $p$-values instead of comparing solely against published numbers obtained under different protocols.
5. **Overwritten Checkpoint Hygiene (Low Priority):**
   - Update `scripts/train_synthetic_demo.py` so demo weights do not overwrite `best_model_improved.pt` / `checkpoints/best_model_final.pt`, and delete leftover `.tmp` file `data/raw/S003R14.edf0mhk7o68.tmp`.
