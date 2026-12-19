# Table IV: Controlled 9-Fold LOSO Ablation on BCI Competition IV Dataset 2a (2,592 Trials)

| Exp | Configuration | Params | Val Bal (%) | Test Acc (%) [95% CI] | Macro F1 (%) | Kappa |
|---|---|---|---|---|---|---|
| E1 | Baseline (`BCINeuroSwiftModel`, raw splits) | 291,849 | 40.59 ± 12.34 | 32.56 ± 9.54 [±6.23] | 26.63 ± 10.42 | 0.101 ± 0.127 |
| E2 | E1 + Clean Train Artifacts + Train Scaler | 291,849 | 40.28 ± 9.39 | 34.45 ± 9.39 [±6.13] | 26.30 ± 12.21 | 0.126 ± 0.125 |
| E3a | Single-Scale `NEURALISNet` ($k=[5]$) | 91,556 | 40.32 ± 11.75 | 30.44 ± 6.82 [±4.46] | 23.63 ± 9.11 | 0.073 ± 0.091 |
| E3 | Multi-Scale `NEURALISNet` ($k=[3,7,15]$) | 100,356 | 39.66 ± 11.67 | 33.68 ± 8.46 [±5.52] | 28.33 ± 10.08 | 0.116 ± 0.113 |
| E4a | Multi-Scale + SE Attention | 102,163 | 39.12 ± 10.85 | 32.91 ± 9.92 [±6.48] | 25.23 ± 13.93 | 0.105 ± 0.132 |
| E4 | Multi-Scale + ECA Attention | 100,359 | 40.24 ± 10.45 | 33.60 ± 9.37 [±6.12] | 26.22 ± 12.63 | 0.115 ± 0.125 |
| E5 | E4 + Temporal Attention (Rejected) | 100,373 | 36.65 ± 8.44 | 32.37 ± 7.78 [±5.08] | 24.85 ± 11.32 | 0.098 ± 0.104 |
| E6 | E4 + Train Stochastic Crops & Aug | 100,359 | 40.35 ± 11.78 | 34.22 ± 10.60 [±6.93] | 26.67 ± 12.09 | 0.123 ± 0.141 |
| E7-TR | E4 + Train-Ref EA (no target cov) | 100,359 | 39.04 ± 10.34 | 35.46 ± 8.45 [±5.52] | 30.16 ± 10.15 | 0.139 ± 0.113 |
| E7 | E4 + Unsupervised Target EA (He & Wu 2020) | 100,359 | 42.79 ± 10.81 | 40.01 ± 8.08 [±5.28] | 38.12 ± 7.46 | 0.200 ± 0.108 |
| E8 | Final Single `NEURALISNet` (EA + Aug + MultiCrop) | 100,359 | -- | 39.89 ± 11.28 [±7.37] | 36.53 ± 12.16 | 0.199 ± 0.150 |
| E9-Cal | 5-Model Ensemble + Val Linear Calibration | 501,795 | -- | 42.28 ± 12.48 [±8.15] | 41.23 ± 13.04 | -- |
| **E9** | **5-Model Ensemble (Soft-Vote)** | **501,795** | -- | **43.06 ± 12.88 [±8.42]** | **40.12 ± 14.13** | **0.241 ± 0.172** |
