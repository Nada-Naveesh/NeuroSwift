# Table V: BCI IV 2a Chronological Within-Subject Run-6 Hold-Out Progression (9 Subjects)

| Exp | Configuration | Test Acc (%) | Macro F1 (%) | Kappa |
|---|---|---|---|---|
| E1 | Baseline `BCINeuroSwiftModel` | 45.83 ± 12.28 | 44.70 ± 14.04 | 0.278 ± 0.164 |
| E3a | Single-Scale `NEURALISNet` ($k=[5]$) | 32.18 ± 10.11 | 23.72 ± 16.20 | 0.096 ± 0.135 |
| E3 | Multi-Scale `NEURALISNet` ($k=[3,7,15]$) | 36.57 ± 13.18 | 30.69 ± 17.39 | 0.154 ± 0.176 |
| E4a | Multi-Scale + SE Attention | 40.28 ± 15.38 | 34.49 ± 21.38 | 0.204 ± 0.205 |
| E4 | Multi-Scale + ECA Attention | 38.66 ± 14.17 | 31.89 ± 20.27 | 0.182 ± 0.189 |
| E5 | E4 + Temporal Attention (Rejected) | 30.09 ± 9.94 | 18.33 ± 15.44 | 0.068 ± 0.133 |
| E6 | E4 + Train Stochastic Crops & Aug | 46.30 ± 15.58 | 42.75 ± 18.26 | 0.284 ± 0.208 |
| E8 | Final Within-Subject `NEURALISNet` (bs=32, 8--30 Hz) | 50.46 ± 12.36 | 46.95 ± 15.39 | 0.340 ± 0.165 |
