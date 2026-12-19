# Table II: Architecture and Training Hyperparameter Specification

| Parameter / Component | E1 Baseline (PN / BCI) | Final NEURALISNet (`E8` Single / `E9` 5-Ensemble) |
|---|---|---|
| Temporal Filter Bank | Depthwise k=[15,31,63], F=128 (`NeuroSwiftModel`) | Multi-scale parallel 1D-CNN k=[3, 7, 15], C=40/branch (120 ch) |
| Attention Mechanism | Squeeze-and-Excitation (r=8) | Efficient Channel Attention (1D conv k=3, no dim reduction) |
| Temporal Pooling | Global Avg + Max / Temporal Conv | Band-energy Mean + Log-Variance pooling (240 dims) |
| Parameters (Single) | 332,426 (PN) / 291,849 (BCI) | 142,616 (PN) / 100,359 (BCI) |
| Forward MACs (Single) | 63.15M (PN) / 37.34M (BCI) | 50.24M (PN) / 23.36M (BCI) |
| Band-pass Filter | Raw `X.npy` (PN) / 7--30 Hz (BCI) | Zero-phase 4th-order Butterworth 8--30 Hz (mu + beta) |
| Domain Alignment | None | Unsupervised per-subject covariance EA (BCI LOSO only) |
| Augmentation (Train Only) | None | Stochastic 560-pt crop, Gaussian jitter, gain scaling, time shift |
| Optimizer & Schedule | AdamW (lr=5e-4, bs=32/64) | AdamW (lr=1e-3, wd=1e-3), CosineAnnealing, label smoothing=0.05 |
| Checkpoint Selection | Validation loss / accuracy | Strictly validation balanced accuracy (zero test leakage) |
| Ensemble Strategy | Single model / undocumented calibrator | 5 independent seeds averaged in logit space (`E9` Soft-Vote) |
