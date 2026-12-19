# Recent 2024-2026 Motor Imagery Literature & Protocol Positioning

| Method / Reference | Dataset & Protocol | Accuracy (%) | Matched Evaluation Note |
| --- | --- | --- | --- |
| CTNet (Zhao et al., Sci. Rep. 2024) | BCI IV 2a (T->E / LOSO) | Reported: 82.52 / 58.64 | Reproduced T->E: 66.74 ± 19.84 (k=0.557) |
| HA-FuseNet (Zhu et al., Front. Hum. Neurosci. 2025) | BCI IV 2a (T->E / LOSO) | Reported: 77.89 / 68.53 | Selected SD comparison (-0.89% vs. Hybrid V2) |
| CNN-TCN-SE (Bdaqli et al., Comput. Electr. Eng. 2026) | BCI IV 2a (Session T->E) | Reported: 78.12 | Selected SD comparison (-0.66% vs. Hybrid V2) |
| EEG-DG (Zhong et al., IEEE JBHI 2025) | BCI IV 2a (Multi-Source DG) | Reported: 81.79 (k=0.757) | Distinct DG setup (no target cal.) |
| EEGEncoder (Liao et al., Sci. Rep. 2025) | BCI IV 2a (T->E / LOSO) | Reported: 86.46 / 74.48 | Stronger SOTA literature Ref (TCN+Transformer) |
| AGTCNet (Lim et al., IEEE Access 2025) | BCI IV 2a (Subject-Indep.*) | Reported: 66.82* | *Cross-subject protocol; not directly comparable to T->E |
| CCST (Qamar & Abibullaev, Sci. Rep. 2026) | BCI 2a / PN (Strict LOSO*) | Reported: 68.27* / 71.70* | *Strict LOSO cross-subject; compared to LOSO only |
| FB_NEURALISNet (Ours, E10 5-Fold) | BCI IV 2a (Official T->E) | 75.08 ± 12.80 | Beats reproduced CTNet (+8.33%), 14.4k params |
| NEURALIS-FBTS V2 (Ours, E12 AIRM) | BCI IV 2a (Official T->E) | 78.78 ± 11.99 | Exceeds HA-FuseNet (77.89%) & CNN-TCN-SE (78.12%), k=0.717 |
