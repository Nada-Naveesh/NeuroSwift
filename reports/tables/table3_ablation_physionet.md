# Table III: Controlled Ablation on Deduplicated PhysioNet EEGMMIDB (3 Seeds, 1,267 Unique Trials)

| Exp | Configuration | Params | Val Bal (%) | Test Acc (%) [95% CI] | Macro F1 (%) | Kappa |
|---|---|---|---|---|---|---|
| E1 | Baseline (`NeuroSwiftModel`, raw splits) | 332,426 | 73.39 ± 5.53 | 69.98 ± 2.47 [±2.80] | 70.21 ± 2.53 | 0.624 ± 0.032 |
| E2 | E1 + 8--30 Hz + Train Scaler | 332,426 | 75.40 ± 2.93 | 74.35 ± 2.28 [±2.58] | 74.83 ± 2.13 | 0.679 ± 0.029 |
| E3a | Single-Scale `NEURALISNet` ($k=[5]$) | 117,013 | 71.31 ± 5.57 | 70.68 ± 7.04 [±7.97] | 70.30 ± 7.73 | 0.634 ± 0.087 |
| E3 | Multi-Scale `NEURALISNet` ($k=[3,7,15]$) | 142,613 | 77.20 ± 0.81 | 73.47 ± 4.26 [±4.83] | 73.80 ± 4.45 | 0.668 ± 0.053 |
| E4a | Multi-Scale + SE Attention | 144,420 | 73.43 ± 3.01 | 69.46 ± 4.84 [±5.47] | 69.86 ± 5.06 | 0.619 ± 0.061 |
| E4 | Multi-Scale + ECA Attention | 142,616 | 73.40 ± 1.74 | 71.55 ± 3.16 [±3.57] | 71.91 ± 2.77 | 0.643 ± 0.041 |
| E5 | E4 + Temporal Attention (Rejected) | 142,630 | 68.29 ± 9.30 | 64.22 ± 7.86 [±8.89] | 64.74 ± 8.17 | 0.551 ± 0.098 |
| E6 | E4 + Train Stochastic Crops & Aug | 142,616 | 73.29 ± 1.54 | 74.52 ± 5.17 [±5.85] | 74.91 ± 5.29 | 0.681 ± 0.065 |
| E8 | Final Single `NEURALISNet` (8--30 Hz + MultiCrop) | 142,616 | -- | 70.51 ± 3.56 [±4.03] | 70.96 ± 3.47 | 0.631 ± 0.044 |
| E9-Cal | 5-Model Ensemble + Val Linear Calibration | 713,080 | -- | 74.69 ± 1.32 [±1.49] | 75.22 ± 1.66 | -- |
| **E9** | **5-Model Ensemble (Soft-Vote)** | **713,080** | -- | **75.92 ± 0.91 [±1.03]** | **76.36 ± 1.27** | **0.698 ± 0.011** |
