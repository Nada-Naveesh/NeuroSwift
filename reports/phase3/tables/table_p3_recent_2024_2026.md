# Recent 2024-2026 Motor Imagery Literature & Protocol Positioning

| Method / Reference | Dataset & Protocol | Accuracy (%) | Matched Evaluation Note |
| --- | --- | --- | --- |
| CTNet (Zhao et al., Sci. Rep. 2024) | BCI IV 2a (T->E / LOSO) | Reported: 82.52 / 58.64 | Reproduced T->E: 66.74 ± 19.84 (k=0.557) |
| EEG-DG (Zhong et al., IEEE JBHI 2025) | BCI IV 2a (Multi-Source DG) | Reported: 81.79 (k=0.757) | Distinct DG setup (no target cal.) |
| EEGEncoder (Liao et al., Sci. Rep. 2025) | BCI IV 2a (T->E / LOSO) | Reported: 86.46 / 74.48 | Literature Ref (TCN+Transformer) |
| CCST (Qamar & Abibullaev, Sci. Rep. 2026) | BCI 2a / PN (Strict LOSO) | Reported: 68.27 / 71.70 | Protocol-matched to LOSO only (not T->E) |
| FB_NEURALISNet (Ours, E10 5-Fold) | BCI IV 2a (Official T->E) | 75.08 ± 12.80 | Beats reproduced CTNet (+8.33%), 14.4k params |
| NEURALIS-FBTS V2 (Ours, E12 AIRM) | BCI IV 2a (Official T->E) | 78.78 ± 11.99 | Beats reproduced CTNet (+12.04%), k=0.717 |
