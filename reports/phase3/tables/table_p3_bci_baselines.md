# Matched BCI IV 2a T->E Baseline Comparison

| Model | Params | CPU Lat | E-Acc (%) | Macro F1 (%) | Kappa |
| --- | --- | --- | --- | --- | --- |
| EEGNet (Lawhern 2018) | 3,444 | 2.58 ms | 61.00 ± 17.33 | 59.94 ± 17.33 | 0.480 |
| ShallowConvNet (Schirrmeister 2017) | 46,084 | 1.57 ms | 60.26 ± 14.24 | 59.70 ± 14.28 | 0.470 |
| DeepConvNet (Schirrmeister 2017) | 282,879 | 1.65 ms | 51.81 ± 16.99 | 47.65 ± 20.03 | 0.358 |
| EEG-TCNet (Ingolfsson 2020) | 5,748 | 1.36 ms | 57.68 ± 16.84 | 55.86 ± 16.82 | 0.436 |
| ATCNet (Altaheri 2022) | 39,860 | 13.40 ms | 67.17 ± 18.68 | 66.74 ± 18.75 | 0.562 |
| CTNet (Zhao 2024, 5-Fold Ens) | 22,372 | 3.02 ms | 66.74 ± 19.84 | 65.74 ± 20.47 | 0.557 |
| MSSTNet Reconstructed (Lian 2025) | 30,343 | 3.12 ms | 69.64 ± 12.94 | 69.32 ± 12.93 | 0.595 |
| EEG Conformer (Song 2023) | 106,484 | 2.51 ms | 72.38 ± 14.88 | 72.15 ± 14.99 | 0.632 |
| FBCNet (Mane 2021, 5-Fold Ens) | 11,524 | 1.42 ms | 74.42 ± 12.71 | 74.20 ± 12.90 | 0.659 |
| FB-NEURALISNet (Ours, 5-Fold Ens) | 14,420 | 1.55 ms | 75.08 ± 12.80 | 74.76 ± 13.04 | 0.668 |
| MW-LE-Tangent LR (Ours, Riemannian) | 36,436 | 2.40 ms | 76.12 ± 12.72 | 75.83 ± 12.76 | 0.682 |
| NEURALIS-FBTS Hybrid (Ours, E11) | 50,856 | 2.40 ms | 78.63 ± 11.91 | 78.38 ± 12.02 | 0.715 |
| NEURALIS-FBTS V2 AIRM (Ours, E12) | 59,964 | 2.60 ms | 78.78 ± 11.99 | 78.53 ± 12.15 | 0.717 |
| MSSTNet (Published Lian et al. 2025*) | Reported | -- | 83.43* | -- | 0.779* |
