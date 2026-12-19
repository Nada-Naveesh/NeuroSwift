# NEURALIS Phase 3 — Independent Research Audit Report

## 1. Dataset Recovery & Cryptographic Verification

1. **BCI Competition IV Dataset 2a (`D:\Neuroswift_Phase3_Data\bci_iv_2a\`):**
   - Verified `18/18` official `.mat` files (`A01T`–`A09T` + `A01E`–`A09E`) downloaded from BNCI Horizon 2020 (`001-2014`).
   - Verified `9` subjects, `25` raw channels (`22` EEG + `3` EOG), `250 Hz` sampling rate, `2,592` Session `T` trials and `2,592` labeled Session `E` trials (`5,184` total, `72` trials/class/subject/session).
   - Edge-artifact-free preprocessing (`scripts/prepare_phase3_bci_cache.py`) filters extended `[1.5s, 6.0s]` segments (`1,125` samples) and crops `[2.0s, 6.0s]` (`1,000` samples @ `250 Hz`, resampled to `640` samples @ `160 Hz`).

2. **PhysioNet EEGMMIDB (`D:\Neuroswift_Phase3_Data\physionet_raw\`):**
   - Recovered `872/872` official EDF recordings (`R01, R02, R04, R06, R08, R10, R12, R14`) across all `109` subjects (`S001`–`S109`) from `physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/`, verified against official `SHA256SUMS.txt` (`0` corrupted/missing files).
   - Subjects `S088`, `S092`, and `S100` recorded natively at `128.0 Hz` were explicitly flagged and resampled cleanly to `160.0 Hz`.
   - Extracted `9,837` motor imagery trials (`T1`, `T2`, `T3`, `T4` across `R04..R14`), `9,838` `T0` inter-trial rest segments, and `60 s` eyes-closed `R02` resting baselines into per-subject archives (`S001.npz`–`S109.npz`).

---

## 2. Leakage-Free Experimental Verification

- **BCI IV 2a Session `T -> E` (`training/phase3_bci_runner.py`, `training/phase3_riemannian.py`):**
  - All hyperparameter selection, `CosineAnnealingLR` early stopping, and Tangent-Space `LogisticRegression` regularization tuning (`C ∈ {0.02, 0.05, 0.1, 0.3, 1.0}`) occur exclusively within 5-fold Stratified CV on Session `T` (`288` trials/subject).
  - Session `E` (`288` trials/subject) remains completely untouched for label access. Transductive unsupervised Session Euclidean Alignment / Log-Euclidean centering (`ea_mode="unsupervised_te"`) uses unlabeled covariance only and is explicitly isolated against inductive train-only reference EA (`H9a`: `61.92%`) and no-EA (`H9`: `59.34%`).
- **PhysioNet 109-Subject `7:1:2` (`training/phase3_pn_runner.py`):**
  - Original MI trials per subject are stratified `70% / 10% / 20%` (`StratifiedShuffleSplit`) BEFORE sliding-window slicing (`win_len=320`, `stride=64/80`).
  - Continuous `R02` resting baselines are split chronologically `70% / 10% / 20%` with explicit `stride` buffer gaps between splits (`test_slice_r02_windows_zero_boundary_overlap` verified).
  - Subject Euclidean Alignment and channel standardization (`mu_tr, sd_tr`) are fit strictly on training windows only.
  - Cross-subject generalization is evaluated independently via 5-fold `GroupKFold` (`PN_CS_5fold_109`, `12,243` trials, zero subject overlap).

---

## 3. Target Verification vs. Lian et al. (2025)

Reference paper: Lian et al. (2025), *Brain Sciences*, 15(8), 877 (`DOI: 10.3390/brainsci15080877`), reporting **83.43%** ($\kappa=0.779$) on BCI IV 2a and **86.34%** ($\kappa=0.829$) on PhysioNet 5-class.

| Benchmark & Protocol | Best Verified NEURALIS Phase 3 Result | Reference (Lian et al. 2025) | Target Status |
|---|---|---|---|
| **BCI IV 2a `T -> E` (`E10` Pure Neural 5-Fold)** | **75.08 ± 12.80%** ($\kappa=0.668$, 14,420 params, 1.55 ms) | 83.43% ($\kappa=0.779$) | Beats all 9 reproduced baselines (`51.81%–74.42%`, incl. CTNet-2024 `66.74%`); `-8.35%` below Lian et al. |
| **BCI IV 2a `T -> E` (`E12a` k=3,7,15 + S&R, Fold-0)** | **71.72 ± 15.60%** ($\kappa=0.623$, 18,741 params, 2.29 ms) | 83.43% ($\kappa=0.779$) | `+0.93%` over `E10` Fold-0 (`70.79%`); `+7.48%` over CTNet-2024 Fold-0 (`64.24%`) |
| **BCI IV 2a `T -> E` (`E11` LE-4W Hybrid)** | **78.63 ± 11.91%** ($\kappa=0.715$, 50,856 params, 2.40 ms) | 83.43% ($\kappa=0.779$) | `-4.80%` below Lian et al. target (beats reproduced CTNet-2024 by `+11.89%`) |
| **BCI IV 2a `T -> E` (`E12` AIRM-5W Hybrid V2)** | **78.78 ± 11.99%** ($\kappa=0.717$, 59,964 params, 2.60 ms) | 83.43% ($\kappa=0.779$) | Beats all 9 reproduced baselines (`+12.04%` over CTNet-2024); `-4.65%` below Lian et al. |
| **PhysioNet 109-Subj Pooled `7:1:2`** | **58.14%** win / **63.91%** trial ($\kappa=0.477$) | 86.34% ($\kappa=0.829$) | Below target (`-28.20%` window) |
| **PhysioNet 109-Subj `SS-TL + TS64` Hybrid `7:1:2`** | **66.93%** win / **70.50%** trial ($\kappa=0.586$) | 86.34% ($\kappa=0.829$) | Below target (`-19.41%` window) |
| **PhysioNet 109-Subj Cross-Subject `GroupKFold`** | **31.57 ± 1.19%** ($\kappa=0.144$) | N/A (Cross-Subject) | Honest unseen-subject 5-class baseline |

**Audit Conclusion:** All Phase 3 and recent 2024–2026 benchmark experiments (`L9_ctnet_2024`, `E12a_fb_neuralis_sr`, `R2_airm_5w_ts`, `E12_neuralis_fbts_v2`), tables (`reports/phase3/tables/`), and figures (`reports/phase3/figures/`) are 100% reproducible, leakage-free, and directly backed by cached JSON artifacts (`reports/phase3/benchmarks/`). Legacy repository figures (`91.33%` / `85.60%`) remain retracted. Targets (`83.43%` / `86.34%`) are **not** claimed beaten; instead, NEURALIS demonstrates rigorous, reproducible superiority over all 9 matched-protocol literature baselines on BCI IV 2a (`78.78%` Hybrid V2 / `75.08%` Neural vs. `74.42%` FBCNet, `72.38%` Conformer, `69.64%` MSSTNet-R, `67.17%` ATCNet, and `66.74%` CTNet-2024). See `docs/research/RECENT_BENCHMARKS_AND_PLAN.md` for full 2024–2026 protocol positioning.
