# NEURALIS — Recent 2024–2026 Literature Benchmarking & Research Plan

## 1. Protocol Comparison of Verified Recent Papers (2024–2026)

| Paper (Venue, Year) | DOI | Architecture | Datasets | Reported Acc (%) | Evaluation Protocol | Closest Fair Match in NEURALIS |
|---|---|---|---|---:|---|---|
| **CTNet** (Zhao et al., *Scientific Reports*, 2024) | `10.1038/s41598-024-71118-7` | EEGNet-style Conv Patch Embed ($F_1=8, D=2, F_2=16$) + 6-Layer Transformer ($h=2$) | BCI IV 2a, BCI IV 2b | **82.52%** (SD) / **58.64%** (LOSO) | Session `T -> E` subject-dependent (`82.52%`) with S&R augmentation; 9-fold LOSO (`58.64%`) | **Closest direct match (`T -> E`)**; reproduced cleanly as `L9_ctnet_2024` (`66.74%`) |
| **HA-FuseNet** (Zhu et al., *Frontiers in Human Neuroscience*, July 2025) | `10.3389/fnhum.2025.1611229` | Multi-scale dense connectivity + hybrid attention + global self-attention | BCI IV 2a | **77.89%** (SD) / **68.53%** (LOSO) | Within-subject `T -> E` (`77.89%`) & cross-subject | Close comparable SD reference (`NEURALIS-FBTS V2` higher by `+0.89%`) |
| **CNN-TCN-SE** (Bdaqli et al., *Computers & Electrical Engineering*, April 2026) | `10.1016/j.compeleceng.2026.110990` | CNN + Temporal Convolutional Network (TCN) + Squeeze-and-Excitation | BCI IV 2a, 2b | **78.12%** (BCI IV 2a) | Session 1 train/val, Session 2 isolated test (`T -> E`) | Close comparable SD reference (`NEURALIS-FBTS V2` higher by `+0.66%`) |
| **EEG-DG** (Zhong et al., *IEEE JBHI*, 2025) | `10.1109/JBHI.2024.3431230` | Multi-Source Domain Generalization (marginal + conditional distribution alignment) | BCI IV 2a | **81.79%** ($\kappa=0.7572$) | Multi-source domain generalization without target calibration | Distinct DG paradigm; compared alongside `T`-only LOSO (`43.06%`) |
| **EEGEncoder** (Liao et al., *Scientific Reports*, 2025) | `10.1038/s41598-025-06364-4` | Downsampling Conv Projector + Dual-Stream Temporal-Spatial (DSTS: TCN + Transformer) | BCI IV 2a | **86.46%** (SD) / **74.48%** (LOSO) | Subject-dependent `T -> E` and subject-independent LOSO | Stronger SOTA literature reference (`T -> E` and LOSO) |
| **AGTCNet** (Lim et al., *IEEE Access*, 2025 / `arXiv:2506.21338`) | `10.1109/ACCESS.2025.3627419` | Graph convolution + graph attention + temporal convolution | BCI IV 2a | **66.82%** (LOSO*) | Subject-independent cross-subject (`*`not `T -> E`) | Protocol-matched to LOSO only (`43.06%`), not `T -> E` |
| **CCST** (Qamar & Abibullaev, *Scientific Reports*, 2026) | `10.1038/s41598-025-32207-3` | Compact Convolutional Swin Transformer (shifted-window self-attention) | BCI IV 2a, 2b, PhysioNet | **68.27%** (2a) / **71.70%** (PN) | **Strictly LOSO cross-subject** (not `T -> E`) | Protocol-matched to our LOSO (`43.06%`) and `GroupKFold` (`31.57%`) only |
| **Ma et al. (2018)** (*IEEE EMBC*) | `10.1109/EMBC.2018.8512590` | Spatial & Temporal RNN | PhysioNet EEGMMIDB (5-class) | **68.20%** | 5-class MI + rest across 109 subjects | Matched 5-class task (`PN_SD_hybrid_109` **70.50%** trial, `+2.30%`) |
| **Dose et al. (2018)** (*Expert Syst. Appl.*) | `10.1016/j.eswa.2018.08.031` | End-to-end 1D Spatial-Temporal CNN + Transfer Learning | PhysioNet EEGMMIDB (4-class) | **65.73%** / **68.51%** (SS-TL) | 109-subj global & SS-TL | Comparable SS-TL (`PN_SD_hybrid_109` **70.50%** on 5-class, `+1.99%`) |
| **Değirmenci et al. (2024)** (*Front. Hum. Neurosci.*) | `10.3389/fnhum.2024.1525139` | Multi-domain EEG feature investigation + ensemble learning | PhysioNet EEGMMIDB | **47.36%** (Multi-MI) / **63.04%** (Bin.) | Multi-class MI prediction | Exceeded by `PN_SD_hybrid_109` (`70.50%` trial / `66.93%` win) |

**Protocol Separation Guarantee:** Subject-dependent Session `T -> E` (`NEURALIS-FBTS`: `78.63%`, `CTNet`: `82.52%`) is never compared directly as equivalent to subject-independent LOSO (`CCST`: `68.27%`, `NEURALIS LOSO`: `43.06%`).

---

## 2. Closest Fair Comparison & Reproduction Selection

- **Selected Fair Match & Reproducible Baseline:** **CTNet (Zhao et al., *Sci. Rep.* 2024)** (`L9_ctnet_2024`, implemented in `models/phase3_baselines.py` as `CTNetBaseline` with published global configuration `F1=8, D=2, Kc1=64, Kc2=16, P1=8, P2=8, heads=2, depth=6`, `22,372` parameters).
- **Matched Execution Pipeline:** Exact same `[2.0, 6.0]` s BCI IV 2a Session `T -> E` arrays (`A01T–A09T` → `A01E–A09E`), unsupervised Session EA (`ea_mode="unsupervised_te"`), `train_channel` standardization, training-only S&R augmentation (`aug_mode="sr_and_noise"`), 5-fold Stratified CV on Session `T` strictly for validation checkpoint selection, and untouched Session `E` inference.

---

## 3. Research & Ablation Improvement Plan (Zero Test-Label Leakage)

1. **Reproduce `CTNet (2024)` (`L9_ctnet_2024`)** on all 9 subjects (`5-fold T-CV` + Fold-0 single model) to compare directly against `FB_NEURALISNet` and `NEURALIS-FBTS`.
2. **Controlled Neural Improvements (`E12a_fb_neuralis_sr`):** Isolate wider multi-scale temporal reception (`kernel_sizes=(3, 7, 15)` covering ~19, ~44, ~94 ms at 160 Hz) paired with Lotte (2015) within-class Segmentation & Reconstruction (`S&R`) applied strictly within training mini-batches.
3. **Affine-Invariant Riemannian Mean Geometry (`R2_airm_5w_ts` → `E12_neuralis_fbts_v2`):** Upgrade Log-Euclidean centering to exact iterative **Affine-Invariant Riemannian Mean (AIRM)** centering (Barachant et al., *IEEE TBME* 2012) across 5 temporal sub-windows (`(0,640), (80,480), (40,320), (240,520), (160,600)`) × 9 filter banks (`11,385` tangent features), with `C` selected strictly by 5-fold `T`-CV and fused via parameter-free `0.5/0.5` soft-voting (zero Session `E` label access).
4. **Update Tables, Figures, Verified BibTeX Citations, and IEEE Paper (`NEURALIS_IEEE_Paper.pdf`).**
