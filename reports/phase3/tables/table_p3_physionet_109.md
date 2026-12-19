# Full 109-Subject PhysioNet 5-Class Benchmark (Zero Post-Split Leakage)

| Protocol / Model (N=109 Subjects) | Params | Window Acc (%) | Trial/Subj Acc (%) | Macro F1 (%) | Kappa |
| --- | --- | --- | --- | --- | --- |
| PN_POOL FB-NEURALIS (Global 109-Subj 7:1:2) | 82,190 | 58.14 | 63.91 ± 13.71 | 58.67 | 0.477 |
| PN_SSTL FB-NEURALIS (109-Subj SS-TL 7:1:2) | 82,190 | 65.40 ± 12.77 | 69.93 ± 14.69 | 65.20 | 0.567 |
| PN_SD Riemannian TS64 (109-Subj 7:1:2) | 41,605 | 59.30 ± 13.30 | 60.31 ± 16.21 | 58.53 | 0.491 |
| PN_SD Hybrid SS-TL + TS64 (109-Subj 7:1:2) | 123,795 | 66.93 ± 13.09 | 70.50 ± 15.94 | 66.67 | 0.586 |
| PN_CS 5-Fold GroupKFold (109 Unseen Subjects) | 142,616 | -- | 31.57 ± 1.19 | 29.41 | 0.144 |
| MSSTNet (Published Lian et al. 2025, 109-Subj 7:1:2*) | Reported | 86.34* | -- | -- | 0.829* |
