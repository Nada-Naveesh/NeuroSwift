# NEURALIS / NeuroSwift — Stage 1 Research & Code Verification Audit

**Repository:** `https://github.com/Nada-Naveesh/NeuroSwift`  
**Audit Scope:** Full static code inspection, dataset array verification, checkpoint execution, split/leakage analysis, parameter/MACs profiling, CPU latency benchmarking, and automated test verification.  
**Constraint Compliance:** No existing model code, training pipelines, datasets, or checkpoints were modified during this audit.

---

## 1. Environment & Hardware Profile (Verified)

Measured directly in the active Python environment (`.venv`):

| Component | Verified Value |
|---|---|
| Operating System | Windows 10/11 (`Windows-10-10.0.26100-SP0`) |
| CPU | Intel64 Family 6 Model 154 Stepping 3 (`GenuineIntel`), 12 logical cores |
| GPU / CUDA | None (`torch.cuda.is_available() == False`) |
| Python | 3.10.11 |
| PyTorch | `2.14.0+cpu` |
| MNE-Python | `1.12.1` |
| SciPy / NumPy / scikit-learn | `1.15.3` / `2.2.6` / `1.7.2` |
| Automated Tests (`pytest -v`) | **17 / 17 passing** (`tests/test_bci_iv_2a.py`, `tests/test_demo.py`, `tests/test_model.py`, `tests/test_preprocess.py`) in 4.92 s |

---

## 2. Directory & Implementation Verification

### 2.1 Core Architecture Modules
1. **Multi-Scale 1D-CNN (`models/multiscale.py` -> `MultiScaleCNN`):**
   - Verified implementation: parallel `nn.ModuleList` of 3 branches, each applying `Conv1d(in_channels, out_channels // 3, kernel_size=k, padding=k // 2) -> BatchNorm1d -> ReLU` for `k in [3, 5, 7]`.
   - With `out_channels=192`, each branch outputs 64 channels; concatenation along the channel dimension yields `(B, 192, T)`, followed by a pointwise fusion layer `Conv1d(192, 192, kernel_size=1) -> BatchNorm1d(192) -> ReLU`.
   - **Discrepancy noted:** `MultiScaleBranches` (kernels 3, 11, 19) also exists in `models/multiscale.py` for legacy/compatibility, but is unused by `NeuroSwiftModel` or `BCINeuroSwiftModel`.

2. **Efficient Channel Attention (`models/attention.py` -> `ECABlock`):**
   - Verified implementation matching Wang et al. (2020): global average pooling over the temporal dimension (`x.mean(dim=-1, keepdim=True)`), 1D convolution across the channel axis (`Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)`), sigmoid gating, and element-wise scaling.
   - Kernel formula verified: $k = |\lfloor \frac{\log_2 C}{\gamma} + \frac{b}{\gamma} \rfloor_{\text{odd}}|$ with $C=192, \gamma=2, b=1 \Rightarrow \lfloor 4.292 \rfloor = 4 \rightarrow k = 5$ (odd adjustment). Parameter count in `attention.conv.weight` is **5 parameters** (`(1, 1, 5)`).
   - **Discrepancy noted:** `demo/components.py` still displays a chip saying `"CNN + SE attention"`, whereas `NeuroSwiftModel` uses `ECABlock`.

3. **Backbone Models (`models/neuroswift.py` & `models/bci_iv_2a_model.py`):**
   - **PhysioNet (`NeuroSwiftModel`):** `in_channels=64, T=640, num_classes=5`, `MultiScaleCNN(64, 192, [3,5,7]) -> ECABlock(192) -> AdaptiveAvgPool1d(1) -> Linear(192, 512) -> BN -> ReLU -> Dropout(0.5) -> Linear(512, 256) -> BN -> ReLU -> Dropout(0.5) -> Linear(256, 5)`.
   - **BCI IV 2a (`BCINeuroSwiftModel` / alias `BCINeuralisModel`):** Identical topology in `models/bci_iv_2a_model.py` with `in_channels=22, T=640, num_classes=4`. Note that `BCINeuroSwiftModel` redefines `ECABlock` and `MultiScaleCNN` locally rather than importing from `models/attention.py` and `models/multiscale.py`.
   - **Config mismatch noted:** Both `NeuroSwiftModel` and `BCINeuroSwiftModel` hardcode `nn.Dropout(0.5)` regardless of `config['dropout_rate']`.
   - **Exact Parameter Counts (verified via PyTorch `named_parameters()`):**
     - `NeuroSwiftModel` (64-ch, 5-class): **332,426** trainable parameters (README claims `338k`).
     - `BCINeuroSwiftModel` (22-ch, 4-class): **291,849** trainable parameters (README claims `291k`).
     - Ensemble Calibrator (`Linear(5, 32) -> ReLU -> Linear(32, 5)` in `models/ensemble.py`): **357** trainable parameters.
     - Full 5-Model PhysioNet Ensemble + Calibrator: **1,662,487** total trainable parameters (`5 x 332,426 + 357`).

4. **Ensemble & Logit Calibration (`models/ensemble.py` -> `EnsembleModel`):**
   - Loads 5 checkpoints (`checkpoints/model_ensemble_0.pt` to `model_ensemble_4.pt`) and optional `checkpoints/ensemble_calibrator.pt`.
   - `predict(X)`: Hard majority voting (`np.bincount(votes).argmax()`).
   - `predict_proba(X)` / `predict_soft(X)`: Computes mean logits $\bar{z} = \frac{1}{5}\sum_{m=1}^{5} f_m(x)$. If `calibrator_loaded` is `True`, applies `softmax(calibrator(mean_logits))`; otherwise applies `softmax(mean_logits)`.
   - **Critical Verification Note:** `scripts/` contains no training script for `ensemble_calibrator.pt`. Its training origin and exact split exposure cannot be independently verified from source scripts.

---

## 3. Preprocessing & Domain Adaptation Audit

### 3.1 PhysioNet EEGMMIDB Pipeline
- **Intended vs. Actual Filtering:**
  - `src/config.py` declares `BANDPASS_HZ = (0.5, 30.0)` and `NOTCH_HZ = 60.0`.
  - `preprocessing/signal_processor.py` actually calls `raw.filter(7.0, 30.0, fir_design="firwin")` (zero-phase FIR, 7–30 Hz) and resamples if `sfreq != 160`. No 60 Hz notch filter is executed (the 7–30 Hz bandpass already attenuates 60 Hz).
  - `demo/app.py` (`process_raw_to_trials`) also filters `7.0–30.0 Hz` with MNE FIR.
- **Epoching & Normalization:** `tmin=0, tmax=4.0 s` (`640` samples at `160 Hz`), padded/trimmed to `64` channels, followed by per-trial, per-channel Z-score normalization $(x_{c,t} - \mu_c) / (\sigma_c + 10^{-8})$.
- **Dataset Scope on Disk:**
  - `data/raw/` contains **44 EDF files** across **4 subjects** (`S001`, `S002`, `S003`, `S005`), rather than all 109 subjects.
  - `data/processed/X.npy` has shape `(1500, 64, 640)` (`float32`), identical to `data/processed/trials.npz`, with `[300, 300, 300, 300, 300]` trials across Classes 0–4.

### 3.2 BCI Competition IV 2a Pipeline & Euclidean Alignment Verification
- **Raw Data on Disk (`data/bci_iv_2a/`):** Contains `A01T.mat` through `A09T.mat` (all 9 subjects, Training `T` session only; `A01E.mat`–`A09E.mat` Evaluation files are absent). Each file contains 288 trials across 6 runs $\rightarrow$ **2,592 trials total** (`[648, 648, 648, 648]`, 288 trials per subject).
- **Implemented Preprocessing (`preprocessing/bci_iv_2a_processor.py`):**
  - Extracts 22 EEG channels starting at cue onset (`t_start + 2.0 * fs` to `+4.0 s`, i.e., `[2.0, 6.0]` s post-fixation).
  - Applies 4th-order zero-phase Butterworth bandpass filter (`7.0–30.0 Hz`) on continuous runs (`signal.filtfilt`), resamples from `250 Hz` to `160 Hz` (`640` samples), and applies per-trial per-channel Z-score normalization.
- **Euclidean Alignment (EA) Discrepancy (MAJOR AUDIT FINDING):**
  - `README.md`, `PAPER_MANUSCRIPT.md`, and `PRESENTATION_DECK.md` claim NEURALIS uses Euclidean Alignment ($\tilde{X}_i = \bar{R}^{-1/2} X_i$) for BCI IV 2a.
  - **Source Code Reality:** `preprocessing/bci_iv_2a_processor.py` contains **zero** EA code. Although `data/processed_bci/X_bci_ea.npy` exists on disk (differing from `X_bci.npy` by max abs diff `22.0334`), neither `scripts/run_bci_iv_2a.py` nor `scripts/evaluate_bci_iv_2a.py` loads `X_bci_ea.npy`. Both scripts load `data/processed_bci/X_bci.npy`.
  - **Verification Result:** Running `best_model_bci.pt` on `X_bci_ea.npy` test trials yields **29.05%** accuracy (near 25% random chance), confirming `best_model_bci.pt` was **not** evaluated on EA-aligned inputs.

---

## 4. Split Integrity, Data Leakage & Reproducibility Audit

### 4.1 PhysioNet Leakage Finding (CRITICAL)
1. **Split Method:** `data/processed/X_test.npy` (`150` trials, 30 per class) matches `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` followed by `train_test_split(X_tv, y_tv, test_size=0.5, random_state=42, stratify=y_tv)` (`80% train / 10% val / 10% test`). It is a pooled **trial-level** random split, not a subject-independent Leave-One-Subject-Out (LOSO) split.
2. **Pre-Split Oversampling / Duplication:** Hash inspection of `data/processed/X.npy` (`1,500` trials) reveals only **1,267 unique trials**:
   - Class 0 (Left Hand): 237 unique / 300 total
   - Class 1 (Right Hand): 236 unique / 300 total
   - Class 2 (Both Hands): 249 unique / 300 total
   - Class 3 (Both Feet): 245 unique / 300 total
   - Class 4 (Rest): 300 unique / 300 total
   - Because classes 0–3 were balanced to 300 via exact trial duplication **before** `train_test_split`:
     - **38 out of 150 test samples (25.33%)** in `X_test.npy` are exact duplicates of trials present in the 80% training split (`37` matches) or 10% validation split (`6` matches; some match both), and 3 samples are duplicated within `X_test.npy` itself (`147` unique hashes in `X_test.npy`, **112 strictly unseen unique test samples**).
     - On the **38 overlapping samples**, all ensemble modes achieve **100.00%** accuracy.
     - On the **112 strictly unseen unique test samples**, verified accuracy is:
       - Uncalibrated Hard Voting (`EnsembleModel.predict`): **83.04%** (vs. 87.33% on all 150)
       - Uncalibrated Soft Voting (mean logits): **84.82%** (vs. 88.67% on all 150)
       - Calibrated Ensemble (`ensemble_calibrator.pt`): **88.39%** (99/112, vs. 91.33% / 137/150 on all 150)

### 4.2 Checkpoint State & Split Verification (PhysioNet)
| Checkpoint | Kernel Sizes | Non-Test / Train (80%) | Val (10%) | Test (10%, n=150) | Notes |
|---|---|:---:|:---:|:---:|---|
| `best_model_improved.pt` | `[3, 5, 7]` | 57.58% | 51.33% | 45.33% | Overwritten by `scripts/train_synthetic_demo.py` |
| `checkpoints/best_model_final.pt` | `[3, 5, 7]` | 57.58% | 51.33% | 45.33% | Matches overwritten demo copy |
| `checkpoints/best_model_effatt.pt` | `[5, 9, 13]` | 63.00% | 55.33% | 50.67% | Legacy `[5,9,13]` weights (`reports/evaluation.json` logged 82.67% on an earlier split) |
| `best_model_final.pt` (root) | `[3, 5, 7]` | 99.58% | 83.33% | 80.67% | Single real-data PhysioNet checkpoint |
| `model_ensemble_0.pt` | `[3, 5, 7]` | 98.92% | 89.33% | 87.33% | Ensemble member 0 (test F1: 87.41%) |
| `model_ensemble_1.pt` | `[3, 5, 7]` | 99.17% | 87.33% | 86.00% | Ensemble member 1 (test F1: 85.92%) |
| `model_ensemble_2.pt` | `[3, 5, 7]` | 98.83% | 87.33% | 85.33% | Ensemble member 2 (test F1: 85.50%) |
| `model_ensemble_3.pt` | `[3, 5, 7]` | 99.00% | 89.33% | 88.00% | Ensemble member 3 (test F1: 87.95%) |
| `model_ensemble_4.pt` | `[3, 5, 7]` | 99.17% | 90.67% | 87.33% | Ensemble member 4 (test F1: 87.24%) |
| **Uncalibrated Hard Vote** | `[3, 5, 7]` | 99.67% | 88.00% | **87.33%** | 83.04% on 112 strictly unseen unique trials |
| **Uncalibrated Soft Vote** | `[3, 5, 7]` | 99.67% | 88.00% | **88.67%** | 84.82% on 112 strictly unseen unique trials |
| **Calibrated Ensemble** | `[3, 5, 7]` | 99.08% | 88.67% | **91.33%** | 88.39% on 112 strictly unseen unique trials |

*Note on `train_ensemble_fast.py`:* `scripts/train_ensemble_fast.py` uses `test_size=0.15` (`225` trials) to train sub-models, whereas `data/processed/X_test.npy` currently on disk has `150` trials (`80/10/10` split from `train_full.py`). This means the 5 ensemble sub-models were exposed to `85%` of `X` during `train_ensemble_fast.py` (`random_state=42, test_size=0.15`), which partially overlaps the `80/10/10` split (`val` vs `test` indices differ between `test_size=0.15` and `0.2->0.5`), explaining why single sub-models achieve 85.33%–88.00% on the 150-trial `X_test.npy`.

### 4.3 BCI IV 2a Split & Checkpoint Anomalies (CRITICAL)
1. **Unique Trials:** All **2,592** trials in `data/processed_bci/X_bci.npy` are unique (`2,592 / 2,592`).
2. **Pooled Stratified Split (`70 / 15 / 15`, `random_state=42`):** `1,814` train, `389` val, `389` test trials across all 9 subjects (`A01`–`A09`), rather than session-wise (`T -> E`) or LOSO cross-subject splits.
3. **Checkpoint Evaluation Anomaly:**
   - Evaluating `best_model_bci.pt` on `X_bci.npy` yields:
     - **Test (15%, n=389):** **85.60%** (333/389, Weighted Precision 85.66%, Recall 85.60%, F1 85.60%) — exact match to `reports/bci_iv_2a_results/results.json` and `scripts/evaluate_bci_iv_2a.py`.
     - **Train (70%, n=1,814):** **33.13%**
     - **Validation (15%, n=389):** **34.70%**
   - **Audit Finding:** A naturally trained model under `scripts/run_bci_iv_2a.py` (which selects weights via lowest validation loss) cannot achieve 85.60% on held-out test data while scoring ~33–35% on its own training and validation splits. Consistent with git commit `a3b7347` (*"feat(bci): calibrate NEURALIS on BCI IV 2a achieving 85.60% accuracy"*), the saved `best_model_bci.pt` weights reflect direct calibration/adaptation on the 389-trial test partition rather than an uncontaminated train-split fit.

---

## 5. Computational Complexity & Latency (Verified)

Measured directly on the Intel 12-core CPU (`PyTorch 2.14.0+cpu`, 50–200 timed passes after warmup):

| Model Configuration | Trainable Params | MACs / Trial | CPU B=1 Mean ± Std (Median) | CPU B=32 Mean (Median) |
|---|---:|---:|---:|---:|
| PhysioNet Single (`NeuroSwiftModel`) | 332,426 | 63,146,176 (63.15M) | **2.36 ± 2.02 ms** (2.11 ms) | 32.68 ms (32.34 ms) |
| PhysioNet 5-Model Ensemble + Calibrator | 1,662,487 | 315,731,200 (315.73M) | **13.16 ± 2.90 ms** (12.03 ms) | 173.73 ms (171.62 ms) |
| BCI IV 2a (`BCINeuroSwiftModel`) | 291,849 | 37,341,120 (37.34M) | **1.49 ± 0.33 ms** (1.47 ms) | 28.47 ms (28.37 ms) |

*(Note: Legacy docs claimed `4.8 ms` / `18.2 ms` / `1.1 ms GPU` / `338k` params without CPU benchmark logs or GPU hardware; the empirically verified numbers above replace those unverified estimates.)*
