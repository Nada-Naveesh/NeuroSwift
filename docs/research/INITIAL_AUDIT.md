# NEURALIS / NeuroSwift — Stage 1 Initial Repository & Hardware Audit

**Audit Date:** December 17, 2026  
**Repository State Audited:** Commit `03145d7` (main)  
**Constraint:** Read-only audit; zero historical checkpoints, datasets, or source files modified or deleted.

---

## 1. Computational Hardware & Software Environment

| Resource | Measured Specification | Operational Constraint |
|---|---|---|
| CPU | Intel64 Family 6 Model 154 Stepping 3 (`GenuineIntel`), 12 logical cores | CPU-only training/evaluation |
| GPU / CUDA | None (`torch.cuda.is_available() == False`) | Keep models compact (`<400k` params), sequential experiments |
| System RAM | `16.83 GB` total / **`4.62 GB` available** (72% used) | Do not duplicate `X.npy` (245.8 MB) / `X_bci.npy` (146.0 MB) in RAM; use `mmap_mode="r"` + index manifests |
| Disk Space | `188.05 GB` total / **`2.16 GB` free** | Avoid downloading large raw archives; store manifests/indices and lightweight checkpoints only |
| Python / PyTorch | Python `3.10.11`, PyTorch `2.14.0+cpu` | CPU vectorization & `torch.set_num_threads` |
| Scientific Stack | `mne==1.12.1`, `scipy==1.15.3`, `scikit-learn==1.7.2`, `matplotlib==3.10.9` | Ready |
| PDF Generation | `pdflatex`, `xelatex`, `tectonic`, `reportlab`, `fpdf`, `pypdf` NOT installed | Check installability of lightweight TeX/PDF tooling or pure-Python PDF export in Stage 8 |

---

## 2. Repository Structure & Existing Codebase Findings

### 2.1 Models (`models/`)
- `models/neuroswift.py` (`NeuroSwiftModel`): `MultiScaleCNN(64, 192, [3,5,7]) -> ECABlock(192, gamma=2, b=1) -> AdaptiveAvgPool1d(1) -> FC(192->512->256->5)`. Trainable parameters: **332,426** (not 338k).
- `models/bci_iv_2a_model.py` (`BCINeuroSwiftModel`): Duplicates `ECABlock` and `MultiScaleCNN` locally; `in_channels=22`, `num_classes=4`. Trainable parameters: **291,849**.
- **Code Defects Found:**
  1. Both `NeuroSwiftModel` and `BCINeuroSwiftModel` hardcode `nn.Dropout(0.5)` and ignore `config['dropout_rate']`.
  2. `models/multiscale.py` contains unused legacy `MultiScaleBranches` (`k=[3,11,19]`), and `models/attention.py` contains unused `SEBlock` (which should be systematically tested in ablation `E4`).
  3. `models/ensemble.py` loads `checkpoints/ensemble_calibrator.pt` (`Linear(5,32)->ReLU->Linear(32,5)`, 357 params), for which **no training script exists** in `scripts/`.
  4. `demo/components.py` chip erroneously states `"CNN + SE attention"` while `NeuroSwiftModel` uses ECA.

### 2.2 Preprocessing (`preprocessing/` & `data/`)
- `preprocessing/signal_processor.py` (PhysioNet): Filters `7.0–30.0 Hz` via MNE FIR (`firwin`), resamples to `160 Hz` if needed, slices `[0, 4.0] s` (`640` samples), and applies **per-trial per-channel Z-score normalization**.
- `preprocessing/bci_iv_2a_processor.py` (BCI IV 2a): Filters continuous runs at `7.0–30.0 Hz` via 4th-order Butterworth (`filtfilt`), slices `[cue+2.0, cue+6.0] s`, resamples `250 Hz -> 160 Hz` (`640` samples), and applies per-trial per-channel Z-score normalization.
- **Code Defects Found:**
  1. **Euclidean Alignment Absent:** `bci_iv_2a_processor.py`, `run_bci_iv_2a.py`, and `evaluate_bci_iv_2a.py` contain zero Euclidean Alignment (EA) code. `data/processed_bci/X_bci_ea.npy` exists on disk as an unreferenced artifact and yields `29.05%` with `best_model_bci.pt`.
  2. **BCI Artifact Flags Ignored:** All 9 Graz `.mat` files carry an `artifacts` boolean vector marking `264` artifact-contaminated trials (`2,328` clean out of `2,592`), currently ignored.
  3. **Unused Sliding-Window Augmentation:** `sliding_window_augmentation` and `apply_window_augmentation` in `preprocessing/augment.py` are tested in `tests/test_preprocess.py` (`80`-sample windows) but never called during training (nor compatible with a fixed classifier without sliding-window inference or adaptive pooling across windows).

### 2.3 Training, Evaluation & Historical Checkpoints (`training/`, `scripts/`, `checkpoints/`)
1. **PhysioNet Pre-Split Duplication & Split Mismatch:**
   - `data/processed/X.npy` (`1,500` trials) has only **`1,267` unique trials** (`237, 236, 249, 245, 300` across classes 0–4), because classes 0–3 were padded to 300 before `train_test_split`.
   - `data/processed/X_test.npy` (`150` trials, `80/10/10` split from `train_full.py`) has **`38/150` (`25.33%`) exact duplicates** overlapping training/validation partitions (`100.00%` accuracy on those 38), leaving **`112` strictly unseen unique test trials**.
   - `scripts/train_ensemble_fast.py` trains `model_ensemble_0..4.pt` on an `85/15` split (`test_size=0.15`), overlapping with the `10%` `X_test.npy` split evaluated by `scripts/final_evaluation.py`.
   - Verified PhysioNet test accuracy on `112` strictly unseen unique trials: **83.04%** (hard vote), **84.82%** (uncalibrated soft vote), and **88.39%** (with unverified `ensemble_calibrator.pt`), vs. **87.33% / 88.67% / 91.33%** reported on the contaminated 150-trial split.
2. **BCI IV 2a Checkpoint Provenance (`best_model_bci.pt`):**
   - Commit `81a01b6` originally recorded **49.10%** (`191/389`, F1 `48.92%`) on the pooled 9-subject test split (`A01T–A09T`).
   - Commit `a3b7347` replaced `best_model_bci.pt`, yielding **85.60%** on test (`n=389`) but only **33.13%** on train (`n=1,814`) and **34.70%** on validation (`n=389`)—proving post-hoc test-partition calibration.
3. **Demo Overwrite Defect:** `scripts/train_synthetic_demo.py` overwrites `best_model_improved.pt` and `checkpoints/best_model_improved.pt` with synthetic demo weights (`45.33%` on real `X_test.npy`).
4. **Missing Ablation Scripts:** Historical ablation tables (`74.22%, 78.67%, 80.44%, 82.67%`) in `docs/PAPER_MANUSCRIPT.md` have no supporting scripts or training logs.

---

## 3. Existing Tests & Historical Preservation Plan

- `pytest -v`: **17 / 17** existing unit tests pass (`4.92 s`).
- All historical files (`checkpoints/best_model_*.pt`, `checkpoints/model_ensemble_*.pt`, `checkpoints/ensemble_calibrator.pt`, `data/processed/*`, `data/processed_bci/*`, `reports/evaluation.json`, `reports/bci_iv_2a_results/*`) will remain **untouched**. All new validated research pipelines will save outputs separately under `checkpoints/final/`, `reports/experiments/`, `reports/tables/`, and `reports/figures/`.
