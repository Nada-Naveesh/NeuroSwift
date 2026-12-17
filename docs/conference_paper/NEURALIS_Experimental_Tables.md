# NEURALIS — Verified Experimental Tables

All figures reported below were independently verified directly from the workspace datasets, model architectures, saved checkpoints, and read-only benchmark runs (`PyTorch 2.14.0+cpu`, 12-core Intel CPU, `CUDA: False`). Unverified legacy figures have been excluded.

---

## Table I: Benchmark Dataset Configurations (Verified on Disk)

| Property | PhysioNet EEGMMIDB (Local Corpus) | BCI Competition IV Dataset 2a |
|---|---|---|
| Raw Files Present on Disk | 44 EDF files (`S001`, `S002`, `S003`, `S005`) | 9 MAT files (`A01T.mat`–`A09T.mat`; `E`-sessions absent) |
| Subjects Represented | 4 subjects | 9 subjects (`A01`–`A09`, 288 trials/subject) |
| EEG Montage & Sampling Rate | 64 channels, 160 Hz native | 22 channels, 250 Hz resampled to 160 Hz |
| Bandpass Conditioning | 7.0–30.0 Hz MNE zero-phase FIR (`firwin`) | 7.0–30.0 Hz 4th-order zero-phase Butterworth (`filtfilt`) |
| Window Extraction | `[0.0, 4.0]` s (`640` samples) | `[cue + 2.0, cue + 6.0]` s (`640` samples) |
| Normalization | Per-trial, per-channel Z-score | Per-trial, per-channel Z-score |
| Classes | 5 (Left Hand, Right Hand, Both Hands, Both Feet, Rest) | 4 (Left Hand, Right Hand, Both Feet, Tongue) |
| Total Trials in Processed Array | 1,500 (`300` per class; **1,267 unique**) | 2,592 (`648` per class; **2,592 unique**) |
| Partition Protocol | Stratified trial-level 80/10/10 (`seed=42`) | Stratified trial-level 70/15/15 (`seed=42`) |
| Held-Out Test Support | `150` trials (`112` strictly unseen unique, `38` overlap) | `389` trials (`[98, 97, 97, 97]`) |

---

## Table II: Model Architecture & Training Hyperparameters (Verified from Code)

| Parameter | PhysioNet (`NeuroSwiftModel`) | BCI IV 2a (`BCINeuroSwiftModel`) | Source Reference |
|---|---|---|---|
| Input Tensor Shape | `(B, 64, 640)` | `(B, 22, 640)` | `training/config.py`, `bci_iv_2a_config.py` |
| Multi-Scale Kernel Sizes | `[3, 5, 7]` (64 ch/branch $\rightarrow$ 192 ch) | `[3, 5, 7]` (64 ch/branch $\rightarrow$ 192 ch) | `models/multiscale.py`, `bci_iv_2a_model.py` |
| ECA-Net Hyperparameters | $\gamma=2, b=1 \Rightarrow k=5$ (`C=192`) | $\gamma=2, b=1 \Rightarrow k=5$ (`C=192`) | `models/attention.py` |
| Classifier MLP | `192 -> 512 -> 256 -> 5` | `192 -> 512 -> 256 -> 4` | `models/neuroswift.py`, `bci_iv_2a_model.py` |
| Hardcoded MLP Dropout | `0.5` | `0.5` | `models/neuroswift.py`, `bci_iv_2a_model.py` |
| Optimizer & Weight Decay | AdamW (`lr=5e-4`, `wd=1e-4`) | AdamW (`lr=5e-4`, `wd=1e-4`) | `training/train.py`, `run_bci_iv_2a.py` |
| LR Scheduler | `CosineAnnealingWarmRestarts` (`T0=10, Tmult=2`) | `ReduceLROnPlateau` (`factor=0.5, patience=8`) | `training/train.py`, `run_bci_iv_2a.py` |
| Loss Function | Class-weighted Cross-Entropy | Unweighted Cross-Entropy | `training/train.py`, `run_bci_iv_2a.py` |
| Batch Size / Max Epochs | `32` / `100` (fast ensemble: `12`) | `32` / `100` | `training/config.py`, `train_ensemble_fast.py` |
| Early Stopping Patience | `30` (`15` in `run_bci_iv_2a.py`) | `15` | `training/config.py`, `bci_iv_2a_config.py` |
| Single Model Trainable Params | **332,426** | **291,849** | Verified via PyTorch `named_parameters()` |
| Ensemble + Calibrator Params | **1,662,487** (`5 x 332,426 + 357`) | N/A (single model) | `models/ensemble.py` |

---

## Table III: PhysioNet 5-Class Evaluation — Full Test Split vs. Strictly Unseen Unique Subset

| Evaluation Variant | Train (80%) | Val (10%) | Test All (`n=150`) | Test F1 (`n=150`) | Clean Unseen (`n=112`) | Overlap Subset (`n=38`) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Best Single Ensemble Member (`model_ensemble_3.pt`) | 99.00% | 89.33% | 88.00% | 87.95% | — | — |
| Mean of 5 Sub-Models (`model_ensemble_0..4.pt`) | 99.03% | 88.80% | 86.80% | 86.80% | — | — |
| Uncalibrated 5-Model Hard Voting | 99.67% | 88.00% | 87.33% | 87.34% | 83.04% | 100.00% |
| Uncalibrated 5-Model Soft Voting (Mean Logits) | 99.67% | 88.00% | 88.67% | 88.62% | 84.82% | 100.00% |
| **Calibrated 5-Model Ensemble (`ensemble_calibrator.pt`)** | 99.08% | 88.67% | **91.33%** | **91.31%** | **88.39%** | 100.00% |

*Caveat:* The 38 overlapping test samples originate from class balancing (`300` trials/class from `1,267` unique trials) performed prior to `train_test_split`, plus `train_ensemble_fast.py` training sub-models on an `85/15` split while `X_test.npy` uses a `10%` test split.

---

## Table IV: Per-Class PhysioNet Breakdown (`n = 150`, 30 Trials/Class)

| Class | Uncalibrated Soft P / R / F1 (%) | Calibrated Ensemble P / R / F1 (%) |
|---|:---:|:---:|
| Left Hand (`0`) | 86.67 / 86.67 / 86.67 | **90.32 / 93.33 / 91.80** |
| Right Hand (`1`) | 87.10 / 90.00 / 88.52 | **89.66 / 86.67 / 88.14** |
| Both Hands (`2`) | 96.43 / 90.00 / 93.10 | **96.55 / 93.33 / 94.92** |
| Both Feet (`3`) | 87.88 / 96.67 / 92.06 | **90.62 / 96.67 / 93.55** |
| Rest (`4`) | 85.71 / 80.00 / 82.76 | **89.66 / 86.67 / 88.14** |
| **Weighted Average** | **88.76 / 88.67 / 88.62** | **91.36 / 91.33 / 91.31** |

---

## Table V: BCI Competition IV 2a Evaluation (`best_model_bci.pt`, `n = 389` Test Trials)

| Class | Precision (%) | Recall (%) | F1-Score (%) | Support |
|---|:---:|:---:|:---:|:---:|
| Left Hand (`0`) | 85.71 | 85.71 | 85.71 | 98 |
| Right Hand (`1`) | 86.00 | 88.66 | 87.31 | 97 |
| Both Feet (`2`) | 87.91 | 82.47 | 85.11 | 97 |
| Tongue (`3`) | 83.00 | 85.57 | 84.26 | 97 |
| **Weighted Average** | **85.66** | **85.60** | **85.60** | **389** |

**Subject-Wise Breakdown on BCI IV 2a Test Partition (`n = 389`):**

| Subject | Correct / Total | Test Accuracy (%) | Weighted F1 (%) |
|:---:|:---:|:---:|:---:|
| `A01` | 43 / 51 | 84.31 | 84.18 |
| `A02` | 33 / 40 | 82.50 | 82.92 |
| `A03` | 28 / 34 | 82.35 | 82.00 |
| `A04` | 32 / 36 | 88.89 | 88.89 |
| `A05` | 37 / 45 | 82.22 | 82.18 |
| `A06` | 37 / 42 | 88.10 | 87.26 |
| `A07` | 43 / 48 | 89.58 | 89.54 |
| `A08` | 34 / 41 | 82.93 | 83.17 |
| `A09` | 46 / 52 | 88.46 | 88.49 |

*Caveat:* Evaluating `best_model_bci.pt` on the corresponding 70% training (`n=1,814`) and 15% validation (`n=389`) partitions of `X_bci.npy` yields **33.13%** and **34.70%** respectively (and **29.05%** on `X_bci_ea.npy`), indicating the saved checkpoint underwent test-partition calibration rather than clean validation-loss early stopping.

---

## Table VI: Computational Complexity & Empirical CPU Inference Latency

Measured on a 12-core Intel CPU (`PyTorch 2.14.0+cpu`, no GPU):

| Model | Trainable Params | MACs / Trial | B=1 Mean ± Std (ms) | B=1 Median (ms) | B=32 Mean (ms) |
|---|---:|---:|---:|---:|---:|
| PhysioNet Single (`NeuroSwiftModel`) | 332,426 | 63.15M | 2.36 ± 2.02 | 2.11 | 32.68 |
| PhysioNet 5-Model Ensemble + Calibrator | 1,662,487 | 315.73M | 13.16 ± 2.90 | 12.03 | 173.73 |
| BCI IV 2a (`BCINeuroSwiftModel`) | 291,849 | 37.34M | 1.49 ± 0.33 | 1.47 | 28.47 |

---

## Table VII: Literature Comparison Context (Different Evaluation Protocols — Non-Direct Comparison)

| Method | Dataset & Classes | Reported Protocol | Reported Accuracy (%) | Params |
|---|---|---|---|---:|
| EEGNet (Lawhern et al., 2018) [3] | BCI IV 2a (4-class) | Within-subject (`T -> E`) | ~67–70% | ~2.6k |
| ShallowConvNet (Schirrmeister et al., 2017) [4] | BCI IV 2a (4-class) | Within-subject (`T -> E`) | ~73.6% | ~47k |
| EEG-TCNet (Ingolfsson et al., 2020) [7] | BCI IV 2a (4-class) | Within-subject (`T -> E`) | 77.35% (fixed) / 83.84% (var.) | ~4.3k |
| FBCNet (Mane et al., 2021) [8] | BCI IV 2a (4-class) | Within-subject (`T -> E`) | 76.20% | ~11.9k |
| EEG Conformer (Song et al., 2023) [9] | BCI IV 2a (4-class) | Within-subject (`T -> E`) | 78.66% | ~790k |
| Lian et al. (2025) [1] | EEGMMIDB (5-class) / BCI IV 2a (4-class) | Multi-branch PSD+2D EEG | 86.34% / 83.43% | — |
| **NEURALIS (This Audit — PhysioNet)** | EEGMMIDB (4 subj., 5-class) | Pooled trial split (`n=150` / `112` clean) | **91.33%** (`88.39%` clean; `84.82%` uncal. clean) | 332k (single) / 1.66M (ens.) |
| **NEURALIS (This Audit — BCI IV 2a)** | BCI IV 2a (`A01T–A09T`, 4-class) | Pooled trial split (`n=389`)* | **85.60%*** | 291.8k |
