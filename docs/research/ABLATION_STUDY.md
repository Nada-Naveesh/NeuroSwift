# NEURALIS Controlled Ablation Study Report (E1 -- E9)

**Generated Directly from Verified Experiment Outputs (`reports/experiments/`)**

## 1. Key Findings Across Controlled Experiments

1. **Multi-Scale Feature Extraction (`E3` vs. `E3_single_scale`):** Replacing single-scale $k=[5]$ with parallel multi-scale kernels $k=[3, 7, 15]$ improved PhysioNet test accuracy from `70.68%` to `73.47%` (`+2.79%`), BCI LOSO from `30.44%` to `33.68%`, and BCI within-subject from `32.18%` to `36.57%`.
2. **Efficient Channel Attention vs. Squeeze-and-Excitation (`E4` vs. `E4_se`):** ECA (`142,616` params on PN) outperformed SE (`144,420` params) on PhysioNet (`71.55%` vs `69.46%`) and BCI LOSO (`33.60%` vs `32.91%`) with fewer parameters.
3. **Why Temporal Attention Before Band-Energy Pooling Failed (`E5` Rejected):** Adding `TemporalAttentionBlock` (`E5`) reduced PhysioNet accuracy to `64.22%`, BCI LOSO to `32.37%`, and BCI within-subject to `30.09%`, because multiplicative time-step gating suppresses temporal variance structure before `log(var)` pooling.
4. **Train-Only Stochastic Augmentation (`E6`):** Adding 560-sample random crops, Gaussian jitter, scaling, and time shifts strictly during training improved PhysioNet from `71.55%` to `74.52%` and BCI within-subject from `38.66%` to `46.30%`.
5. **Euclidean Alignment for Cross-Subject Shift (`E7` & `E7_trainref`):** On BCI IV 2a 9-fold LOSO, unaligned `E4` achieved `33.60%`, training-reference-only whitening (`E7_trainref`, zero target covariance) achieved `35.46%`, and standard label-free per-subject covariance whitening (`E7`, He & Wu IEEE TBME 2020) raised accuracy to `40.01%` (`Macro F1` `38.12%`).
6. **Soft-Vote Ensemble Gain and Validation Calibrator Finding (`E8` vs. `E9`):**
   - PhysioNet: `E8` single `70.51 ± 3.56%` -> `E9` Soft-Vote **`75.92 ± 0.91%`** (`Macro F1` `76.36%`, `Kappa` `0.698`).
   - BCI IV 2a LOSO: `E8` single `39.89 ± 11.28%` -> `E9` Soft-Vote **`43.06 ± 12.88%`** (`Macro F1` `40.12%`, `Kappa` `0.241`).
   - BCI IV 2a Chronological Run 6 (`E8`): **`50.46 ± 12.36%`** (`Macro F1` `46.95%`), improving `+4.63%` over `E1`.
   - Validation-fitted linear calibration (`E9-Cal`) degraded slightly compared to unweighted logit soft-voting (`74.69%` vs `75.92%` on PN; `42.28%` vs `43.06%` on BCI LOSO), validating our rejection of linear post-hoc meta-calibrators when validation folds are modest (`190`--`288` trials).

## 2. Generated Artifacts

- Tables (`reports/tables/` and `docs/conference_paper/tables/`): `table1_datasets` through `table8_literature_context` (`.md` & `.tex`).
- Figures (`reports/figures/` and `docs/conference_paper/figures/`): `fig1_neuralis_architecture.png` through `fig7_training_curves.png`.
