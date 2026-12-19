# 🧠 NEURALIS / NeuroSwift: Lightweight Multi-Scale Attention-Based Deep Learning Framework for EEG Motor Imagery Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PhysioNet E9](https://img.shields.io/badge/PhysioNet%20E9%20(Leak--Free)-75.92%25-brightgreen.svg)](reports/experiments/final_eval_physionet.json)
[![BCI IV 2a LOSO](https://img.shields.io/badge/BCI%20IV%202a%209--Fold%20LOSO-43.06%25-blue.svg)](reports/experiments/final_eval_bci.json)
[![BCI Within-Subject](https://img.shields.io/badge/BCI%20IV%202a%20Within--Subj-50.46%25-teal.svg)](reports/experiments/final_eval_bci.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **NEURALIS (NeuroSwift)** is a reproducible Brain-Computer Interface (BCI) research framework for decoding Motor Imagery EEG signals using **Parallel Multi-Scale 1D Convolutions ($k \in \{3, 7, 15\}$)**, **Efficient Channel Attention (ECA-Net, $k_{\text{eca}}=3$)**, **Mean + Log-Variance Band-Energy Pooling**, and **Unsupervised Euclidean Alignment ($\bar{R}_s^{-1/2}$)**.
>
> All results below are strictly audited against cryptographic SHA-256 deduplication, zero train/val/test hash overlap, training-only augmentations, and validation-balanced-accuracy checkpoint selection.
>
> ⚠️ **Scientific Audit Note (Errata):** Historical repository claims (`91.33%` on PhysioNet and `85.60%` on BCI IV 2a) were audited in [INITIAL_AUDIT.md](docs/research/INITIAL_AUDIT.md) and **retracted** after finding 233 duplicate PhysioNet trials (including 38 leaked test trials) and undocumented calibration artifacts. Historical checkpoints (`checkpoints/*.pt`) are archived untouched; verified final models are stored separately under `checkpoints/final/`.

---

## 📊 Verified Leak-Free Results (`E1` Baseline vs. Final `NEURALISNet`)

| Benchmark & Protocol | Baseline (`E1`) Test Acc | Final `NEURALISNet` (`E8` Single) | Final `NEURALISNet` (`E9` 5-Seed Soft-Vote) | Single-Model Params & CPU Latency |
|---|---:|---:|---:|---|
| **PhysioNet EEGMMIDB** *(64 ch, 5-class, 1,267 unique trials, 3-seed 70/15/15)* | `69.98 ± 2.47%` | `70.51 ± 3.56%` | **`75.92 ± 0.91%`** *(Macro F1: `76.36%`, κ: `0.698`)* | `142,616` params (`-57.1%`) · **`1.91 ms`** |
| **BCI Comp. IV 2a — 9-Fold LOSO** *(22 ch, 4-class, 2,592 trials, held-out subject)* | `32.56 ± 9.54%` | `39.89 ± 11.28%` | **`43.06 ± 12.88%`** *(Macro F1: `40.12%`, κ: `0.241`)* | `100,359` params (`-65.6%`) · **`1.39 ms`** |
| **BCI Comp. IV 2a — Within-Subject Run 6** *(chronological Run 1–4 train, Run 5 val, Run 6 test)* | `45.83 ± 12.28%` | **`50.46 ± 12.36%`** *(Macro F1: `46.95%`, κ: `0.340`)* | — | `100,359` params · **`1.39 ms`** |

### Phase 3: Full Recovered Dataset Benchmarks (`A01E`–`A09E` + All `109` PhysioNet Subjects)

| Benchmark & Protocol | Baseline / Competing Reference | `FB_NEURALISNet` / `SS-TL` | Hybrid (`NEURALIS-FBTS`) | Complexity |
|---|---|---|---|---|
| **BCI IV 2a — Official Session `T -> E`** *(22 ch, 4-class, 9 subjs, 2,592 untouched `E` trials)* | `55.44%` Orig · `61.00%` EEGNet · `66.74%` CTNet-2024 · `69.64%` MSSTNet-R · `72.38%` Conformer · `74.42%` FBCNet | **`75.08 ± 12.80%`** *(5-fold, κ: `0.668`)* | **`78.78 ± 11.99%`** *(V2 AIRM, κ: `0.717`, F1: `78.53%`)* | `14,420` (neural) · `1.55 ms` |
| **PhysioNet EEGMMIDB (109 Subj `7:1:2`)** *(64 ch, 5-class, post-split zero-overlap)* | `37.27%` EEGNet · `60.91%` FBCNet · `64.55%` MSSTNet-R · `68.20%` Ma et al. (2018) · `68.51%` Dose et al. (2018) · `47.36%` Değirmenci et al. (2024) | **`65.40%` Win / `69.93%` Trial** *(`SS-TL`, κ: `0.567`)* | **`66.93%` Win / `70.50%` Trial** *(κ: `0.586`, F1: `66.67%`)* | `82,190` + `41,605` |
| **PhysioNet 109-Subj Cross-Subject (`GroupKFold`)** *(12,243 trials, unseen test subjs)* | — | **`31.57 ± 1.19%`** *(κ: `0.144`)* | — | `142,616` |

*(Targets & Positioning: Under strictly leak-free evaluation across `2,042 / 2,592` correctly classified untouched Session `E` trials, `NEURALIS-FBTS V2` achieves `78.78 ± 11.99%`—beating all 9 locally reproduced baselines including `CTNet-2024` [`66.74%`] and exceeding comparable recent Session `T -> E` studies **HA-FuseNet** [Zhu et al., *Front. Hum. Neurosci.* 2025, `77.89%`, `+0.89%`, DOI `10.3389/fnhum.2025.1611229`] and **CNN–TCN–SE** [Bdaqli et al., *Comput. Electr. Eng.* 2026, `78.12%`, `+0.66%`, DOI `10.1016/j.compeleceng.2026.110990`], while remaining below stronger self-reported SOTA papers such as `CTNet` [`82.52%`], `Lian et al.` [`83.43%`], and `EEGEncoder` [`86.46%`]. On 109-subject 5-class PhysioNet under strict post-split `7:1:2`, `PN_SD_hybrid_109` reaches `70.50%` trial accuracy [`66.93%` window], exceeding Ma et al. [`68.20%` 5-class, `10.1109/EMBC.2018.8512590`], Dose et al. [`65.73% / 68.51%` 4-class, `10.1016/j.eswa.2018.08.031`], Değirmenci et al. [`47.36%` multi-class, `10.3389/fnhum.2024.1525139`], and matched-protocol `EEGNet` / `FBCNet` / `MSSTNet-R`; Lian et al.'s `86.34%` uses pre-split overlapping `1.5 s / 0.2 s` windows. Cross-subject papers such as `AGTCNet` [`66.82%` LOSO, `10.1109/ACCESS.2025.3627419`] and `CCST` [`68.27%` LOSO, `10.1038/s41598-025-32207-3`] use subject-independent LOSO and are tracked separately from `T -> E`.)*

### Reference Literature Comparisons (BCI Competition IV Dataset 2a, Verified 2024–2026)

| Method / Reference | Year & Venue | Architecture | Protocol | BCI IV 2a Acc (%) | DOI / Link |
|---|---|---|---|---:|---|
| **AGTCNet** (Lim et al.) | 2025, *IEEE Access* / `arXiv:2506.21338` | Graph Conv + Graph Attention + TCN | Subject-Independent (`LOSO*`) | `66.82%*` | [`10.1109/ACCESS.2025.3627419`](https://doi.org/10.1109/ACCESS.2025.3627419) |
| **CCST** (Qamar & Abibullaev) | 2026, *Scientific Reports* | Compact Convolutional Swin Transformer | Subject-Independent (`LOSO*`) | `68.27%*` | [`10.1038/s41598-025-32207-3`](https://doi.org/10.1038/s41598-025-32207-3) |
| **HA-FuseNet** (Zhu et al.) | 2025, *Frontiers in Human Neuroscience* | Multi-scale dense CNN + hybrid & self-attention | Official Session `T -> E` (SD) | `77.89%` | [`10.3389/fnhum.2025.1611229`](https://doi.org/10.3389/fnhum.2025.1611229) |
| **CNN–TCN–SE** (Bdaqli et al.) | 2026, *Computers & Electrical Engineering* | CNN + TCN + Squeeze-and-Excitation | Session 1 Train/Val → Session 2 Test (`T -> E`) | `78.12%` | [`10.1016/j.compeleceng.2026.110990`](https://doi.org/10.1016/j.compeleceng.2026.110990) |
| **`NEURALIS-FBTS V2` (`E12`, Ours)** | **2026 (Verified Leak-Free)** | **9-Band `FB_NEURALISNet` + ECA + 5-Win AIRM TS** | **Official Session `T -> E` (SD)** | **`78.78%`** | [E12 Summary](reports/phase3/benchmarks/E12_neuralis_fbts_v2/summary.json) |
| **EEG-DG** (Zhong et al.) | 2025, *IEEE JBHI* | Multi-Source Domain Generalization | Multi-Source DG (`*`distinct setup) | `81.79%*` | [`10.1109/JBHI.2024.3431230`](https://doi.org/10.1109/JBHI.2024.3431230) |
| **CTNet** (Zhao et al.) | 2024, *Scientific Reports* | EEGNet Conv Embed + 6-Layer Transformer | Official `T -> E` (`82.52%` rep. / `66.74%` repro.) | `82.52%` | [`10.1038/s41598-024-71118-7`](https://doi.org/10.1038/s41598-024-71118-7) |
| **MSSTNet** (Lian et al.) | 2025, *Brain Sciences* | Multi-branch Spatial-Spectral-Temporal CNN | Official `T -> E` (`83.43%` rep. / `69.64%` repro.) | `83.43%` | [`10.3390/brainsci15080877`](https://doi.org/10.3390/brainsci15080877) |
| **EEGEncoder** (Liao et al.) | 2025, *Scientific Reports* | Downsampling Conv + Dual-Stream TCN-Transformer | Official `T -> E` (`86.46%` SD / `74.48%` LOSO) | `86.46%` | [`10.1038/s41598-025-06364-4`](https://doi.org/10.1038/s41598-025-06364-4) |

*\*Different evaluation protocol (`LOSO` or multi-source domain generalization); do not treat as a direct like-for-like comparison with `T -> E`.*

---

## 🏛️ Architecture Overview (`models/neuralis_v2.py`)

```text
Input EEG (B, C, T) [C=64 PN / C=22 BCI; 8–30 Hz 4th-order Butterworth + per-trial Z-score; EA R_s^{-1/2} for BCI LOSO]
  ├── Branch k=3:  Conv1d(C -> 40, k=3)  -> BN -> GELU
  ├── Branch k=7:  Conv1d(C -> 40, k=7)  -> BN -> GELU
  └── Branch k=15: Conv1d(C -> 40, k=15) -> BN -> GELU
        │
        ▼ Concatenate (B, 120, T)
  Efficient Channel Attention (ECA-Net: GAP_t -> Conv1d k=3 -> Sigmoid)
        │
        ▼
  Band-Energy Pooling: [Mean_t(Z'), log(Var_t(Z') + 1e-6)] -> (B, 240)
        │
        ▼
  MLP Head: LayerNorm -> Drop(0.5) -> Linear(240->256) -> GELU -> Drop(0.5) -> Linear(256->K)
        │
        ▼ E9 Inference
  5-Seed Unweighted Logit Soft-Voting
```

---

## ⚙️ Installation

```bash
git clone https://github.com/Nada-Naveesh/NeuroSwift.git
cd NeuroSwift

python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 🧪 Reproducing the Complete Audited Pipeline

All experiment manifests, trained `E8`/`E9` checkpoints (`checkpoints/final/`), metrics JSONs (`reports/experiments/`), tables, and figures can be verified or regenerated end-to-end:

### 1. Run All Automated Unit Tests (Leakage Prevention, EA, Preprocessing, Model, Evaluation)
```bash
python -m pytest -v
```

### 2. Evaluate Saved Final Checkpoints on Untouched Test Partitions (< 1 min)
```bash
# PhysioNet (3 stratified deduplicated seeds × 5-seed ensemble)
python scripts/evaluate_physionet.py --n-ensemble 5

# BCI Competition IV 2a (9-fold LOSO + Chronological Run 6 within-subject)
python scripts/evaluate_bci_clean.py --mode all --n-ensemble 5
```

### 3. Re-Run Full Pipeline From Scratch (Audit → Splits → E1–E9 → Evaluation → Paper Tables/Figures)
```bash
# Resumable orchestrator (add --force to recompute cached runs)
python scripts/run_all_experiments.py --n-ensemble 5
```

Individual stage scripts under `scripts/`:
- `scripts/audit_dataset.py` — SHA-256 duplicate & trial distribution audit (`reports/experiments/dataset_audit.json`).
- `scripts/prepare_physionet.py` & `scripts/prepare_bci_iv_2a.py` — build zero-overlap manifests (`reports/experiments/manifests/`).
- `scripts/train_baseline.py` & `scripts/run_ablation.py` — run controlled `E1`–`E7` ablations.
- `scripts/train_neuroswift.py` — train final `E8` and 5-seed `E9` checkpoints (`checkpoints/final/`).
- `scripts/generate_results.py` — export tables (`reports/tables/`, `docs/conference_paper/tables/`), 300 DPI figures (`reports/figures/`, `docs/conference_paper/figures/`), and [ABLATION_STUDY.md](docs/research/ABLATION_STUDY.md).
- `scripts/recover_bci_iv_2a_te.py` & `scripts/recover_physionet_109.py` — Phase 3 full recovery of `A01E`–`A09E` and `872` PhysioNet EDFs (`S001`–`S109`).
- `scripts/run_phase3_bci.py`, `scripts/run_phase3_physionet.py`, & `scripts/generate_phase3_results.py` — reproduce Phase 3 BCI `T -> E`, 109-subject PhysioNet, and Phase 3 figures/tables (`reports/phase3/`).
- `scripts/compile_ieee_pdf.py` — compile [NEURALIS_IEEE_Paper.pdf](docs/conference_paper/NEURALIS_IEEE_Paper.pdf) from [NEURALIS_IEEE_Paper.tex](docs/conference_paper/NEURALIS_IEEE_Paper.tex).

### 4. Interactive Streamlit Dashboard
```bash
streamlit run demo/app.py
```

---

## 📄 IEEE Conference Paper & Research Audit Documentation

- **IEEE Paper (PDF):** [docs/conference_paper/NEURALIS_IEEE_Paper.pdf](docs/conference_paper/NEURALIS_IEEE_Paper.pdf)
- **IEEE LaTeX Source & BibTeX:** [NEURALIS_IEEE_Paper.tex](docs/conference_paper/NEURALIS_IEEE_Paper.tex) · [references.bib](docs/conference_paper/references.bib)
- **Research Audits & Plan:** [INITIAL_AUDIT.md](docs/research/INITIAL_AUDIT.md) · [DATASET_AUDIT.md](docs/research/DATASET_AUDIT.md) · [EXPERIMENT_PLAN.md](docs/research/EXPERIMENT_PLAN.md) · [ABLATION_STUDY.md](docs/research/ABLATION_STUDY.md) · [FULL_DATASET_RECOVERY.md](docs/research/FULL_DATASET_RECOVERY.md) · [PHASE3_RESEARCH_AUDIT.md](docs/research/PHASE3_RESEARCH_AUDIT.md)
- **Historical Archive:** Legacy `checkpoints/*.pt`, `reports/evaluation.json`, and `scripts/evaluate_bci_iv_2a.py` remain preserved separately for audit traceability.

---

## 👥 Authors & Guidance

- **Authors:** N. Naveesh (Corresponding Author), R. Sudha Sree, V. Tejeswi, V. HariPriya
- **Guide:** Mrs. Veena Talasila
- **Affiliation:** Department of Computer Science and Engineering (Artificial Intelligence and Machine Learning), Seshadri Rao Gudlavalleru Engineering College, Gudlavalleru, Andhra Pradesh, India

---

## 📄 License
This project is released under the [MIT License](LICENSE).
