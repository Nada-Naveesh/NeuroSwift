# Table VIII: Protocol-Matched Literature Context (Non-Equivalent Protocols Separated)

| Study | Architecture | Dataset & Protocol | Reported Metric | Notes / Comparison Basis |
|---|---|---|---|---|
| Dose et al. (2018) [2] | 1D-CNN + Spatial Conv | PhysioNet EEGMMIDB (109 subj, 4-class) | 58.58% (global) / 68.51% (SS-TL) | Full 109-subject cohort; 5-fold CV & subject fine-tuning |
| Lawhern et al. (2018) [1] | EEGNet (depthwise + separable Conv) | EEG BCI paradigms (SMR, P300, ERN, MRCP) | Reference architecture | Canonical compact depthwise CNN baseline |
| He & Wu (2020) [10] | Euclidean Alignment + CSP/LDA | BCI IV 2a (Cross-Subject LOSO) | $\bar{R}_s^{-1/2}$ alignment | Unsupervised covariance alignment improving cross-subject decoding |
| Lian et al. (2025) [4] | Multi-Branch EEG CNN | PhysioNet / BCI IV 2a (within-session) | 86.34% / 83.43% (author-reported) | Different subject count, within-session T/E protocol; **not directly comparable** |
| Legacy Audit (Invalidated) | Undocumented Calibrator | PhysioNet (38/150 leaked test) / BCI 2a | 91.33% / 85.60% (**Retracted**) | Invalidated by Stage 1 audit due to duplicate-trial leakage |
| **NEURALIS `E9` (Ours)** | **Multi-Scale 1D-CNN + ECA (5x)** | **PhysioNet (1,267 unique, 3-seed)** | **75.92 ± 0.91%** | **Zero hash leakage; single-trial CPU 1.91 ms (`E8`)** |
| **NEURALIS `E9` (Ours)** | **Multi-Scale 1D-CNN + ECA + EA (5x)** | **BCI IV 2a (9-fold LOSO, 2,592 trials)** | **43.06 ± 12.88%** | **Beat `E1` LOSO baseline (32.56%) by +10.49%** |
| **NEURALIS `E8` (Ours)** | **Multi-Scale 1D-CNN + ECA (Single)** | **BCI IV 2a (Chronological Run 6)** | **50.46 ± 12.36%** | **No E-session available; beat `E1` (45.83%) by +4.63%** |
