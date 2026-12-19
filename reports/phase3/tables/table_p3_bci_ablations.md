# Phase 3 BCI IV 2a Component & Alignment Ablations (Session T -> E)

| Configuration / Component | Params | CPU Lat | E-Acc (%) | Macro F1 (%) | Kappa |
| --- | --- | --- | --- | --- | --- |
| H1: Original BCINeuroSwift (8--30 Hz, No EA) | 291,849 | 2.02 ms | 55.44 ± 15.43 | 52.21 ± 18.15 | 0.406 |
| H2: Band Energy Only (No Spatial Filter) | 4,108 | 0.95 ms | 31.13 ± 4.31 | 25.32 ± 6.76 | 0.082 |
| H3: + Depthwise Spatial Projection | 8,644 | 1.00 ms | 62.35 ± 16.41 | 61.38 ± 17.61 | 0.498 |
| H4: + Residual Multi-Scale Temporal (k=3,7) | 10,806 | 1.64 ms | 65.16 ± 13.68 | 64.72 ± 13.96 | 0.535 |
| H5a: + Squeeze-and-Excitation (SE, r=8) | 22,713 | 1.27 ms | 68.17 ± 13.67 | 67.63 ± 14.18 | 0.576 |
| H5: + Post-Pool ECA-Net (k=3) | 10,811 | 10.28 ms | 68.63 ± 14.70 | 67.87 ± 15.56 | 0.582 |
| H6: + Temporal MHSA (Excluded - Overfit) | 198,731 | 1.69 ms | 58.26 ± 15.28 | 57.53 ± 15.80 | 0.443 |
| H7: + Dilated TCN Block (Excluded - Overfit) | 759,035 | 2.24 ms | 52.89 ± 11.02 | 51.88 ± 11.30 | 0.372 |
| H9: Full FB-NEURALIS (No Euclidean Alignment) | 10,820 | 1.22 ms | 59.34 ± 13.80 | 58.31 ± 14.61 | 0.458 |
| H9a: + Inductive Train-Ref EA | 10,820 | 2.21 ms | 61.92 ± 16.98 | 60.78 ± 18.14 | 0.492 |
| H8/H9b: + Adaptive Freq Fusion & Unsup Session EA | 10,820 | 1.56 ms | 68.79 ± 14.86 | 68.20 ± 15.68 | 0.584 |
| E10: Full-Res FB-NEURALIS (M=32, Single Fold-0) | 14,420 | 1.55 ms | 70.79 ± 14.16 | 70.12 ± 14.64 | 0.611 |
| E10: Full-Res FB-NEURALIS (5-Fold T-CV Ensemble) | 14,420 | 1.55 ms | 75.08 ± 12.80 | 74.76 ± 13.04 | 0.668 |
| E12a: + S&R + Multi-Scale k=(3,7,15) (Fold-0) | 18,741 | 2.29 ms | 71.72 ± 15.60 | 71.18 ± 16.12 | 0.623 |
| R1: 9-Band Multi-Window Log-Euclidean TS LR | 36,436 | 2.40 ms | 76.12 ± 12.72 | 75.83 ± 12.76 | 0.682 |
| E11: Hybrid FB-NEURALIS (5x) + MW-LE-TS Fusion | 50,856 | 2.40 ms | 78.63 ± 11.91 | 78.38 ± 12.02 | 0.715 |
| E12: Hybrid FB-NEURALIS (5x) + AIRM-5W-TS V2 | 59,964 | 2.60 ms | 78.78 ± 11.99 | 78.53 ± 12.15 | 0.717 |
