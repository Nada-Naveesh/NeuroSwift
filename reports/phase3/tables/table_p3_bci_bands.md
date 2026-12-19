# Phase 3 BCI IV 2a Frequency-Band Ablation (Session T -> E, Fold 0)

| Frequency Configuration | Params | CPU Lat (B=1) | E-Acc (%) | Macro F1 (%) | Kappa |
| --- | --- | --- | --- | --- | --- |
| Mu Only (8--12 Hz, 1 band) | 1,609 | 1.28 ms | 54.67 ± 21.59 | 54.05 ± 21.94 | 0.396 |
| Beta Only (12--30 Hz, 1 band) | 1,609 | 1.45 ms | 65.82 ± 12.34 | 65.00 ± 12.52 | 0.544 |
| Full SMR (8--30 Hz, 1 band) | 1,609 | 1.16 ms | 67.71 ± 16.07 | 67.16 ± 16.26 | 0.569 |
| Filter-Bank Mu+Beta (8--32 Hz, 6 bands) | 9,617 | 1.63 ms | 69.68 ± 14.83 | 69.29 ± 14.97 | 0.596 |
| Filter-Bank Full (4--40 Hz, 9 bands @ 160 Hz) | 14,420 | 1.55 ms | 72.18 ± 12.98 | 71.72 ± 13.08 | 0.629 |
