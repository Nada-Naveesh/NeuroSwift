# NEURALIS — Stage 2–9 Controlled Experimental Plan

**Design Principles:**
1. **Zero Data Leakage:** Deduplicate before splitting; split by subject (LOSO) or chronological run (within-subject) or deduplicated trial IDs (PhysioNet 1,267 unique); fit all normalization, Euclidean Alignment, oversampling, and augmentations on training data only (or unsupervised label-free per-subject EA evaluated explicitly as an ablation). Never select checkpoints or tune thresholds on test data.
2. **Memory & Disk Efficiency:** Load `X.npy` and `X_bci.npy` via `np.load(..., mmap_mode="r")` + index-based `Subset`/dataset slicing; store split manifests as small JSON files under `reports/experiments/manifests/`.
3. **Resumable Execution:** Each experiment `E1`–`E9` writes `config.json`, `split_manifest.json`, `train_log.csv`, `val_metrics.json`, `test_metrics.json`, and checkpoint to `reports/experiments/<exp_id>/`, skipping already-completed runs unless `--force` is passed.

---

## 1. Benchmark Protocols (Never Mixed)

1. **Protocol A — BCI Competition IV 2a Cross-Subject LOSO (Primary Generalization Benchmark):**
   - 9 folds (`s = 1..9`): Fold $s$ holds out Subject $s$ (`288` trials) untouched for test; remaining 8 subjects (`2,304` trials) split cleanly (`7` train subjects = `2,016` trials, `1` deterministic validation subject = `288` trials, zero subject overlap between train, val, and test!).
   - Clean `artifacts == 0` vs. all-trial comparison tracked in preprocessing audit (`E2`).
2. **Protocol B — BCI Competition IV 2a Within-Subject Chronological Run Split:**
   - Per subject (`s = 1..9`): Runs 1–4 (`192` trials) train, Run 5 (`48` trials) val, Run 6 (`48` trials) test. Models trained/evaluated per subject and averaged across 9 subjects (mean $\pm$ std). *(Explicitly noted as within-subject run-holdout on `T` sessions because `A01E–A09E` are absent.)*
3. **Protocol C — PhysioNet EEGMMIDB Deduplicated 5-Class Benchmark:**
   - First deduplicate `data/processed/X.npy` from `1,500` to **`1,267` strictly unique trials** (`0` duplicates).
   - Fixed stratified `70 / 15 / 15` split (`886` train / `190` val / `191` test) across 3 random seeds (`42, 123, 456`) with **training-only** class balancing/augmentation (`y_train` only). Reported explicitly as a deduplicated pooled trial-level benchmark due to missing `subjects.npy` and OneDrive-dehydrated raw EDFs.

---

## 2. Controlled Experiment Matrix (`E1`–`E9`)

All ablations `E1`–`E9` will run cleanly under controlled seeds (`[42, 123, 456]` for pooled/within-subject; full 9-fold LOSO for cross-subject) so every architectural and preprocessing change is isolated:

| ID | Experiment | Independent Variable / Change Tested | Hypothesis |
|---|---|---|---|
| **E1** | Baseline Architecture | Original `NeuroSwiftModel` / `BCINeuroSwiftModel` on clean deduplicated / LOSO splits (`7–30 Hz` Z-score) | Establishes leak-free baseline (replacing contaminated `91.33%` / `85.60%` and checking vs. `49.10%`) |
| **E2** | Improved Preprocessing | Training-set channel standardization + `4–38 Hz` or `8–30 Hz` sensorimotor band + artifact filtering (`artifacts == 0` on BCI) + baseline correction | Tests whether cleaner mu/beta isolation & artifact removal improve validation/LOSO generalization |
| **E3** | Multi-Scale Temporal CNN | Single-scale `Conv1d(k=5)` vs. `k=[3,5,7]` vs. wider EEG temporal scales `k=[3,7,15]` + depthwise spatial convolution (`EEGNet`-inspired spatial mixing) | Isolates multi-scale temporal receptive field & spatial filtering gain |
| **E4** | Channel Attention | No attention vs. `SEBlock(r=16)` vs. `ECABlock(gamma=2,b=1)` | Verifies whether non-reductive ECA outperforms SE and no-attention under clean splits |
| **E5** | Temporal Attention | Multi-Scale + Channel Attention + Lightweight Temporal Attention / Multi-Head Temporal Pooling (vs. plain `GAP`) | Tests weighting informative ERD time windows within the 4.0 s epoch |
| **E6** | EEG Augmentation | Training-only augmentations: Gaussian noise (`sigma=0.02`), amplitude scaling (`[0.9, 1.1]`), temporal cropping/shift, channel-dropout / Spec-style time masking | Tests variance reduction & class-balanced generalization without leakage |
| **E7** | Euclidean Alignment | Training-only per-subject EA ($\bar{R}_s^{-1/2} X$) and label-free test-subject covariance EA (per He & Wu, 2020) vs. No EA | Quantifies cross-subject covariance shift reduction on BCI IV 2a 9-fold LOSO |
| **E8** | Best Validated Combined Model | Combines only components from `E2`–`E7` that improved **validation** balanced accuracy / macro F1 | Produces final `NEURALIS v2` single model (`checkpoints/final/`) |
| **E9** | Single vs. Ensemble Comparison | Best `E8` single model vs. 5-seed `E8` ensemble (uncalibrated soft vote vs. validation-only temperature/logistic calibration) | Quantifies genuine ensemble variance reduction and calibration effect without test leakage |

---

## 3. Metrics & Statistical Rigor

Every experiment logs: Accuracy, Balanced Accuracy, Macro F1-Score, Weighted Precision/Recall, Cohen's Kappa ($\kappa$), Confusion Matrix, Per-Subject Mean $\pm$ Std (for BCI LOSO & within-subject), 95% Bootstrap/t-Confidence Intervals, Trainable Parameter Count, MACs, Wall-Clock Training Time, and CPU Inference Latency (`B=1` and `B=32`).
