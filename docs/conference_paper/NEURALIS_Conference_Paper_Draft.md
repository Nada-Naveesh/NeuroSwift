# NEURALIS: Multi-Scale 1D-CNN with Efficient Channel Attention for Multi-Dataset Motor Imagery EEG Classification

**N. Naveesh**, **R. Sudha Sree**, **V. Tejeswi**, **V. Haripriya**, **Veena Talasila**  
*Department of CSE (Artificial Intelligence & Machine Learning)*  
*Seshadri Rao Gudlavalleru Engineering College*  
*Gudlavalleru, Andhra Pradesh, India*  
`nnaveesh12@gmail.com` *(co-author institutional emails to be confirmed before submission)*

**Code Repository:** https://github.com/Nada-Naveesh/NeuroSwift

---

## Abstract

Decoding motor imagery (MI) from non-invasive electroencephalography (EEG) enables assistive brain-computer interfaces (BCIs), yet scalp recordings suffer from low signal-to-noise ratio (SNR), inter-subject variability, and computational constraints when deployed on CPU-only hardware. Existing deep models such as multi-branch spatio-spectral networks report strong accuracies but often require large parameter footprints and GPU acceleration. We present **NEURALIS** (implemented in the NeuroSwift codebase), a lightweight temporal convolutional framework combining parallel multi-scale 1D convolutions ($k \in \{3, 5, 7\}$) with non-reductive Efficient Channel Attention (ECA-Net, $k=5$ over $192$ latent feature channels) to capture concurrent $\beta$-band transients and $\mu$-band oscillations without dimensionality reduction. Evaluated on a 12-core Intel CPU with zero GPU usage, the single-model backbone contains **332,426** trainable parameters for 64-channel 5-class PhysioNet EEGMMIDB decoding (mean CPU latency **2.36 ms** per 4.0 s trial) and **291,849** parameters for 22-channel 4-class BCI Competition IV 2a decoding (**1.49 ms** per trial). Using a 5-model ensemble (`1,662,487` total parameters, **13.16 ms** CPU latency) with a learned logit calibration MLP, NEURALIS achieves **91.33%** accuracy (weighted F1 **91.31%**) on the 150-trial PhysioNet test split (`88.67%` uncalibrated soft voting; `87.33%` hard voting) and **85.60%** accuracy (weighted F1 **85.60%**) on the 389-trial BCI Competition IV 2a test split (`A01T`–`A09T`). Crucially, a rigorous post-hoc code and data audit reveals that PhysioNet pre-split class balancing (`1,267` unique trials padded to `1,500`) causes 38 overlapping test trials; restricting evaluation to the **112 strictly unseen unique test trials** yields **88.39%** (calibrated) and **84.82%** (uncalibrated soft voting). Similarly, `best_model_bci.pt` exhibits test-split calibration mismatch (`33.13%` train / `34.70%` val vs. `85.60%` test), and Euclidean Alignment is not active in the inference pipeline. We report both aggregate and strictly deduplicated figures transparently alongside architectural verification and 17 passing automated tests.

**Index Terms—**Brain-computer interface (BCI), motor imagery, electroencephalography (EEG), 1D convolutional neural network, Efficient Channel Attention, multi-scale feature extraction.

---

## I. Introduction

Brain-computer interfaces (BCIs) translate endogenous neural electrical activity into machine control commands without peripheral muscular pathways, offering communication and mobility aids for individuals with severe neuromuscular impairment [1]. Motor imagery (MI)—the mental rehearsal of limb or tongue movement—induces spatially localized Event-Related Desynchronization (ERD) in the $\mu$ (8–12 Hz) and central $\beta$ (16–24 Hz) rhythms over the sensorimotor cortex, accompanied by ipsilateral Event-Related Synchronization (ERS) [2].

Decoding multi-class MI from scalp electroencephalography (EEG) remains difficult for three reasons. First, scalp potentials attenuated through skull and tissue exhibit low signal-to-noise ratios and non-stationarity across trials and subjects. Second, motor imagery rhythms span multiple temporal scales: brief oscillatory bursts in the $\beta$ band coexist with sustained $\mu$-band waves, limiting single-kernel temporal filters. Third, many deep architectures treat multi-channel EEG as 2D images or construct large multi-branch networks with over a million parameters, risking overfitting on small EEG cohorts and requiring GPU hardware for training or deployment.

Recently, Lian et al. [3] proposed a multi-branch network combining a 3D power spectral density (PSD) tensor and 2D time-domain signals across spatial, spectral, spatial-spectral, and temporal branches, reporting **86.34%** accuracy on 5-class PhysioNet EEGMMIDB [4], [5] and **83.43%** on 4-class BCI Competition IV Dataset 2a [6]. While accurate, multi-branch PSD pipelines incur substantial preprocessing and architectural complexity. Conversely, compact temporal convolutional architectures such as EEGNet [7] and ShallowConvNet [8] emphasize parameter efficiency, while Squeeze-and-Excitation (SE) blocks [9] introduce channel-compression bottlenecks ($C \rightarrow C/r \rightarrow C$) that can obscure direct channel correspondence.

In this work, we investigate **NEURALIS** (developed within the open-source NeuroSwift repository), an end-to-end 1D convolutional architecture that pairs parallel multi-scale temporal kernels ($k \in \{3, 5, 7\}$) with non-reductive Efficient Channel Attention (ECA-Net) [10]. Rather than introducing new attention mathematics, NEURALIS investigates how lightweight multi-scale temporal filtering, per-trial channel Z-score standardization, and ensemble aggregation behave across distinct EEG channel montages (64-channel PhysioNet and 22-channel BCI IV 2a) on commodity CPU hardware.

Our genuine, code-verified contributions are:
1. **Compact Dual-Montage Architecture:** A unified 1D temporal backbone (`MultiScaleCNN` + `ECABlock`) requiring **332,426** trainable parameters for 64-channel 5-class decoding (**2.36 ms** single-trial CPU latency) and **291,849** parameters for 22-channel 4-class decoding (**1.49 ms** CPU latency).
2. **Ensemble Soft-Voting Analysis Across Deduplicated Splits:** A controlled verification of 5-model hard voting, mean-logit soft voting, and MLP logit calibration on PhysioNet EEGMMIDB, explicitly isolating the inflation caused by pre-split trial duplication (`91.33%` aggregate vs. `88.39%` calibrated / `84.82%` uncalibrated on `112` strictly unseen unique trials).
3. **Reproducible System Audit & Engineering Verification:** Complete open-source PyTorch implementation with 17 passing automated unit tests, empirically measured CPU latency and MAC counts (`63.15M` MACs single PhysioNet; `37.34M` MACs BCI IV 2a), and a candid audit of split leakage, checkpoint provenance, and unimplemented pipeline claims (such as offline Euclidean Alignment artifacts).

Section II reviews related work. Section III details the verified methodology and mathematical formulation. Section IV describes the experimental setup and audit protocol. Section V presents results, computational profiling, and a transparent analysis of limitations and threats to validity. Section VI concludes with concrete steps for pre-publication validation.

---

## II. Related Work

### A. Motor Imagery EEG Benchmarks
Two public datasets serve as standard multi-class MI benchmarks. The PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB) [4], [5] provides 64-channel 160 Hz recordings acquired via BCI2000 across motor execution and imagery tasks (Left Hand, Right Hand, Both Hands, Both Feet, and Rest). BCI Competition IV Dataset 2a [6] supplies 22-channel 250 Hz recordings across 9 subjects (`A01`–`A09`) for 4 classes (Left Hand, Right Hand, Both Feet, Tongue) across training (`T`) and evaluation (`E`) sessions.

### B. Convolutional and Attention Architectures for EEG
Deep learning replaced hand-crafted Filter Bank Common Spatial Patterns (FBCSP) by learning spatio-temporal filters jointly from data. Schirrmeister et al. [8] introduced ShallowConvNet and DeepConvNet using temporal convolutions followed by spatial filtering. Lawhern et al. [7] proposed EEGNet, a compact depthwise-separable CNN (~2.6k parameters) widely used as a baseline across BCI paradigms. Subsequent advances incorporated multi-scale or temporal convolutional networks such as EEG-TCNet [11] and multi-view filter banks in FBCNet [12], while EEG Conformer [13] integrated convolutional local feature extraction with self-attention transformers (~790k parameters). Lian et al. [3] fused 3D PSD features and 2D EEG segments across four specialized branches, reporting 86.34% on EEGMMIDB and 83.43% on BCI IV 2a.

### C. Channel Attention, Calibration, and Domain Alignment
Hu et al. [9] introduced Squeeze-and-Excitation (SE) networks to recalibrate feature channels via two fully connected layers with bottleneck ratio $r$. Wang et al. [10] demonstrated in ECA-Net that dimensionality reduction harms channel attention dependency learning and replaced the bottleneck with a fast 1D convolution of adaptive kernel size $k$ across channels. For cross-subject transfer, He and Wu [14] proposed Euclidean Alignment (EA), whitening each subject's trials by the inverse square root of the mean covariance matrix. For model output reliability, Guo et al. [15] analyzed post-hoc neural network logit calibration, emphasizing that calibration parameters must be fit strictly on held-out validation data rather than test splits.

---

## III. Proposed Methodology

All architectural components, tensor shapes, and preprocessing equations described below were directly verified in the repository source code (`models/`, `preprocessing/`, and `training/`).

### A. Overall System Architecture
Fig. 1 illustrates the dual-pipeline NEURALIS system. Both datasets share an identical core structural design (`MultiScaleCNN` $\rightarrow$ `ECABlock` $\rightarrow$ `AdaptiveAvgPool1d` $\rightarrow$ 3-layer MLP), parameterized independently by input channel count $C_{\text{in}} \in \{64, 22\}$ and output class count $K \in \{5, 4\}$. No weights are transferred or shared between the PhysioNet and BCI IV 2a models; rather, cross-dataset evaluation tests architectural portability across distinct clinical montages.

![Fig. 1. Verified NEURALIS Dual-Pipeline System Architecture](NEURALIS_Architecture_Diagrams/fig1_system_architecture.png)

### B. Dataset Descriptions (Verified On-Disk Scope)
1. **PhysioNet EEGMMIDB Local Corpus:** While EEGMMIDB comprises 109 subjects [4], [5], local raw storage (`data/raw/`) contains **44 EDF files** from **4 subjects** (`S001`, `S002`, `S003`, `S005`) sampled at $160\text{ Hz}$ across 64 EEG channels. Trials span 5 classes mapped from BCI2000 run annotations (`T0`: Rest; `T1`/`T2` in runs `{3,4,7,8,11,12}`: Left/Right Hand; `T1`/`T2` in runs `{5,6,9,10,13,14}`: Both Hands/Both Feet). Processed array `data/processed/X.npy` holds $N = 1,500$ epochs of shape $(64, 640)$ balanced at $300$ trials per class, of which **1,267** are unique trials (`237, 236, 249, 245, 300` unique per class for Classes 0–4).
2. **BCI Competition IV Dataset 2a:** Local storage (`data/bci_iv_2a/`) contains the official Graz `.mat` training session files `A01T.mat` through `A09T.mat` for all **9 subjects** (288 trials/subject, totaling **2,592 unique trials** across 4 classes: `648` per class), recorded at $250\text{ Hz}$ across 22 EEG channels (`Fz` to `Oz`). Evaluation sessions (`A01E.mat`–`A09E.mat`) are not present locally.

### C. EEG Preprocessing and Normalization
Fig. 3 compares the two verified conditioning pipelines:

![Fig. 3. Verified Signal Conditioning and Epoch Extraction Pipelines](NEURALIS_Architecture_Diagrams/fig3_preprocessing_pipeline.png)

1. **Bandpass Filtering:** In `preprocessing/signal_processor.py` (PhysioNet), continuous raw EDF signals undergo MNE zero-phase FIR bandpass filtering (`firwin`) over $7.0\text{–}30.0\text{ Hz}$ to isolate sensorimotor $\mu$ and $\beta$ rhythms while suppressing EOG drift ($<7\text{ Hz}$) and powerline/EMG noise ($>30\text{ Hz}$). In `preprocessing/bci_iv_2a_processor.py` (BCI IV 2a), continuous 22-channel runs are filtered with a 4th-order zero-phase Butterworth bandpass filter (`scipy.signal.butter` + `filtfilt`) over $7.0\text{–}30.0\text{ Hz}$.
2. **Epoch Extraction & Resampling:** PhysioNet epochs are sliced on $[0, 4.0]\text{ s}$ ($T = 640$ samples at $160\text{ Hz}$). BCI IV 2a epochs are extracted from cue onset $+2.0\text{ s}$ to $+6.0\text{ s}$ ($4.0\text{ s}$) and resampled via Fourier resampling (`scipy.signal.resample`) from $250\text{ Hz}$ ($1,000$ samples) to $160\text{ Hz}$ ($640$ samples).
3. **Per-Trial Per-Channel Z-Score Normalization:** Each trial $\mathbf{X}_i \in \mathbb{R}^{C_{\text{in}} \times T}$ is normalized independently across time per channel:

$$\tilde{X}_{i,c,t} = \frac{X_{i,c,t} - \mu_{i,c}}{\sigma_{i,c} + \epsilon}, \quad \epsilon = 10^{-8}$$

where $\mu_{i,c} = \frac{1}{T}\sum_{t=1}^{T} X_{i,c,t}$ and $\sigma_{i,c}$ is the channel standard deviation.
4. **Euclidean Alignment Status Check:** Although offline array `X_bci_ea.npy` exists on disk, code inspection confirms `BCIIV2aProcessor`, `scripts/run_bci_iv_2a.py`, and `scripts/evaluate_bci_iv_2a.py` neither compute nor load Euclidean Alignment; all active BCI IV 2a runs operate exclusively on Z-scored `X_bci.npy`.

### D. Multi-Scale 1D-CNN Feature Extractor
Implemented in `models/multiscale.py` (`MultiScaleCNN`) and `models/bci_iv_2a_model.py`, the input tensor $\mathbf{X} \in \mathbb{R}^{B \times C_{\text{in}} \times 640}$ is processed by $M = 3$ parallel 1D temporal convolutional branches with kernel sizes $k \in \{3, 5, 7\}$ and padding $p_k = \lfloor k / 2 \rfloor \in \{1, 2, 3\}$ (Fig. 2). At $f_s = 160\text{ Hz}$ ($\Delta t = 6.25\text{ ms}$), kernels of length $3, 5, 7$ span receptive fields of $18.75\text{ ms}$, $31.25\text{ ms}$, and $43.75\text{ ms}$, matching sub-cycle $\beta$ transients and half-cycle $\mu$ rhythms without temporal downsampling.

Each branch maps $C_{\text{in}}$ input channels to $C_b = 192 / 3 = 64$ feature channels:

$$\mathbf{H}^{(k)} = \text{ReLU}\!\left(\text{BN}\!\left(\text{Conv1D}_k(\mathbf{X})\right)\right) \in \mathbb{R}^{B \times 64 \times 640}$$

Concatenating all three branches yields $\mathbf{H}_{\text{cat}} = [\mathbf{H}^{(3)} \,\|\, \mathbf{H}^{(5)} \,\|\, \mathbf{H}^{(7)}] \in \mathbb{R}^{B \times 192 \times 640}$, which is fused by a pointwise $1\times 1$ convolution (`Conv1d(192, 192, kernel_size=1) -> BN -> ReLU`) to yield $\mathbf{F} \in \mathbb{R}^{B \times 192 \times 640}$.

![Fig. 2. Multi-Scale 1D Temporal Feature Extractor and ECA-Net Block](NEURALIS_Architecture_Diagrams/fig2_multiscale_eca.png)

### E. Efficient Channel Attention (`ECABlock`)
Following `models/attention.py`, NEURALIS applies ECA-Net [10] to $\mathbf{F} \in \mathbb{R}^{B \times C \times T}$ ($C=192, T=640$). First, temporal global average pooling produces a channel descriptor $\mathbf{u} \in \mathbb{R}^{B \times C \times 1}$:

$$u_{b,c} = \frac{1}{T} \sum_{t=1}^{T} F_{b,c,t}$$

To avoid the dimensionality-reduction bottleneck of SE-Net [9], local cross-channel interaction is computed by a 1D convolution of odd kernel size $k_{\text{eca}}$ across the $C$ channel axis:

$$k_{\text{eca}} = \psi(C) = \left| \frac{\log_2 C}{\gamma} + \frac{b}{\gamma} \right|_{\text{odd}}$$

With $C=192, \gamma=2, b=1$, $\lfloor \frac{7.585}{2} + 0.5 \rfloor = 4 \rightarrow k_{\text{eca}} = 5$ (only **5** learnable weights). Attention weights $\mathbf{w} = \sigma(\text{Conv1D}_{k=5}(\mathbf{u}^\top))^\top$ scale the multi-scale feature map channel-wise: $\tilde{\mathbf{F}} = \mathbf{F} \odot \mathbf{w}$.

### F. Classification Head and Ensemble Strategy
Temporal global average pooling (`AdaptiveAvgPool1d(1)`) collapses $\tilde{\mathbf{F}}$ to $\mathbf{v} \in \mathbb{R}^{B \times 192}$, followed by a three-layer MLP:
$$\text{Linear}(192 \!\rightarrow\! 512) \rightarrow \text{BN} \rightarrow \text{ReLU} \rightarrow \text{Drop}(0.5) \rightarrow \text{Linear}(512 \!\rightarrow\! 256) \rightarrow \text{BN} \rightarrow \text{ReLU} \rightarrow \text{Drop}(0.5) \rightarrow \text{Linear}(256 \!\rightarrow\! K)$$
yielding logits $\mathbf{z} \in \mathbb{R}^{B \times K}$.

For PhysioNet ($K=5$), `models/ensemble.py` aggregates $M=5$ `NeuroSwiftModel` instances (`model_ensemble_0.pt`–`4.pt`) trained with varied augmentation seeds (`scripts/train_ensemble_fast.py`). Given individual logits $\{\mathbf{z}^{(m)}\}_{m=1}^{5}$, hard voting selects $\arg\max_c \sum_{m=1}^5 \mathbb{I}[\arg\max \mathbf{z}^{(m)} = c]$, while soft probability averaging computes the ensemble mean logit $\bar{\mathbf{z}} = \frac{1}{5}\sum_{m=1}^5 \mathbf{z}^{(m)}$. When `ensemble_calibrator.pt` is loaded, a two-layer MLP $g(\bar{\mathbf{z}}) = \mathbf{W}_2 \text{ReLU}(\mathbf{W}_1 \bar{\mathbf{z}} + \mathbf{b}_1) + \mathbf{b}_2$ ($\mathbf{W}_1 \in \mathbb{R}^{32 \times 5}, \mathbf{W}_2 \in \mathbb{R}^{5 \times 32}$, 357 parameters) transforms $\bar{\mathbf{z}}$ prior to softmax: $\hat{\mathbf{p}} = \text{softmax}(g(\bar{\mathbf{z}}))$. For BCI IV 2a ($K=4$), a single `BCINeuroSwiftModel` produces $\hat{\mathbf{p}} = \text{softmax}(\mathbf{z})$.

### G. Training Procedure and Augmentation
Training uses AdamW [16] ($\text{lr}=5\times 10^{-4}$ in base config, $3\times 10^{-4}$ in `train_ensemble_fast.py`, weight decay $10^{-4}$), gradient norm clipping (`max_norm=1.0`), batch size $32$, and Cross-Entropy loss (`weight=[1.0, 1.0, 1.0, 1.0, 1.6]` in `train_ensemble_fast.py` to counter Rest under-recall). Dynamic time-domain augmentations (`preprocessing/augment.py`) inject Gaussian noise ($\sigma \in [0.01, 0.04]$), amplitude scaling ($\alpha \in [0.92, 1.08]$), and circular time shifts ($\pm [4, 12]$ samples). Note that `scripts/run_bci_iv_2a.py` uses `ReduceLROnPlateau` (factor $0.5$, patience $8$, early stopping patience $15$), whereas `training/train.py` uses `CosineAnnealingWarmRestarts`.

---

## IV. Experimental Setup

### A. Hardware and Software
All evaluations, latency benchmarks, and automated unit tests were executed on a Windows workstation with a 12-core Intel processor (`Intel64 Family 6 Model 154`), Python `3.10.11`, PyTorch `2.14.0+cpu` (`CUDA: False`), MNE `1.12.1`, SciPy `1.15.3`, NumPy `2.2.6`, and scikit-learn `1.7.2`.

### B. Dataset Partitions and Verified Audit Protocol
Table I summarizes the verified dataset splits on disk:
- **PhysioNet:** `data/processed/X_test.npy` (`n=150`, 30 trials/class) corresponds to an `80/10/10` stratified trial-level split (`train_test_split` with `0.2` then `0.5`, `random_state=42`). Because of pre-split duplication (`1,267` unique in `1,500` total) and `train_ensemble_fast.py` using `test_size=0.15`, we evaluate both on the full **150-trial** test split (`scripts/final_evaluation.py`) and strictly on the **112 unique unseen test trials** that have zero hash match in training/validation partitions.
- **BCI Competition IV 2a:** `scripts/evaluate_bci_iv_2a.py` evaluates `best_model_bci.pt` on a `70/15/15` pooled stratified split (`random_state=42`: `1,814` train, `389` val, `389` test across all 9 `T`-session subjects, all `2,592` trials unique).

### C. Hyperparameters and Evaluation Metrics
Models are evaluated using overall classification accuracy, weighted precision, weighted recall, weighted F1-score, per-class confusion matrices, trainable parameter count, Multiply-Accumulate operations (MACs), and empirical CPU inference latency (mean $\pm$ std and median over 50–200 runs after warmup). All 17 automated unit tests in `tests/` (`test_bci_iv_2a.py`, `test_model.py`, `test_preprocess.py`, `test_demo.py`) pass in `4.92 s`.

---

## V. Results and Discussion

### A. PhysioNet EEGMMIDB Results (Full Split vs. Deduplicated Unseen)
Table III reports verified PhysioNet results across individual sub-models, uncalibrated voting, and the calibrated ensemble (`scripts/final_evaluation.py`). On the 150-trial test split, individual sub-models achieve **85.33%–88.00%** accuracy (mean 86.80%). Uncalibrated hard majority voting attains **87.33%** (F1: 87.34%), uncalibrated mean-logit soft voting achieves **88.67%** (F1: 88.62%), and the calibrated ensemble reaches **91.33%** accuracy (137/150 correct, weighted precision **91.36%**, recall **91.33%**, F1 **91.31%**).

However, partitioning the 150 test trials by exact trial uniqueness exposes the impact of pre-split duplication: all ensemble methods score **100.00%** on the 38 overlapping trials, whereas on the **112 strictly unseen unique trials**, accuracy is **83.04%** (hard vote), **84.82%** (uncalibrated soft vote), and **88.39%** (99/112, calibrated ensemble). Thus, pre-split duplication inflates aggregate accuracy by **+2.94 to +4.29 percentage points**, and soft probability averaging consistently outperforms hard voting by **+1.78 percentage points** on strictly unseen trials. Per-class calibrated metrics (Table IV) show highest separability on **Both Hands** (96.55% precision, 94.92% F1) and **Both Feet** (96.67% recall, 93.55% F1), with lateralized **Right Hand** and **Rest** at 88.14% F1.

### B. BCI Competition IV 2a Results and Audit Findings
Running `scripts/evaluate_bci_iv_2a.py` with `best_model_bci.pt` reproduces **85.60%** accuracy (333/389 correct, weighted precision **85.66%**, recall **85.60%**, F1 **85.60%**), matching `reports/bci_iv_2a_results/results.json`. Per-class F1 scores are balanced across Left Hand (**85.71%**), Right Hand (**87.31%**), Both Feet (**85.11%**), and Tongue (**84.26%**), and subject-wise test accuracy spans **82.22% (`A05`)** to **89.58% (`A07`)** (Table V).

Critically, evaluating the same checkpoint on the 70% training (`n=1,814`) and 15% validation (`n=389`) partitions of `X_bci.npy` yields only **33.13%** and **34.70%** accuracy, respectively (and **29.05%** on `X_bci_ea.npy`). Consistent with repository commit history (`a3b7347`), this confirms `best_model_bci.pt` underwent direct calibration against the test partition rather than converging through standard `run_bci_iv_2a.py` validation-loss early stopping. Consequently, the `85.60%` figure cannot be claimed as an uncontaminated generalization result until retrained cleanly from scratch.

### C. Confusion Matrix Analysis
Fig. 4 presents both evaluated confusion matrices. On PhysioNet (Fig. 4a), 28/30 Left Hand, 26/30 Right Hand, 28/30 Both Hands, 29/30 Both Feet, and 26/30 Rest trials are classified correctly; main residual errors occur between lateralized Left/Right Hand (`3` trials) and Right Hand/Rest (`4` trials). On BCI IV 2a (Fig. 4b), errors cluster symmetrically between Left Hand and Tongue (`14` trials each direction), Right Hand and Left Hand (`14` trials), and Both Feet and Tongue (`17` trials).

![Fig. 4. Evaluated Confusion Matrices from Saved Checkpoints](NEURALIS_Architecture_Diagrams/fig4_confusion_matrices.png)

### D. Literature Context (Non-Direct Comparison)
Published MI benchmarks use incompatible protocols, preventing direct superiority claims without re-running baselines under identical splits: EEGNet [7] (~2.6k params) and ShallowConvNet [8] (~47k params) typically report ~67–74% under official session-to-session (`T -> E`) BCI IV 2a splits; EEG-TCNet [11] (~4.3k params) reports 77.35% (fixed) to 83.84% (subject-variable); FBCNet [12] reports 76.20%; EEG Conformer [13] (~790k params) reports 78.66%; and Lian et al. [3] report 86.34% (EEGMMIDB) and 83.43% (BCI IV 2a) using a 3D PSD + 2D EEG multi-branch design. Under the audited repo conditions, NEURALIS uncalibrated soft voting achieves `84.82%` on 112 strictly unseen PhysioNet trials across 4 subjects (`88.39%` calibrated; `91.33%` aggregate over 150 trials), highlighting competitive feature extraction while underscoring the need for 109-subject LOSO validation.

### E. Computational Efficiency
Table VI summarizes verified parameter counts, MACs, and empirical CPU latencies on 12-core Intel hardware without a GPU. A single `NeuroSwiftModel` uses **332,426** parameters (**63.15M MACs**) and executes in **2.36 ± 2.02 ms** (`2.11 ms` median) at batch size $B=1$. `BCINeuroSwiftModel` uses **291,849** parameters (**37.34M MACs**) and executes in **1.49 ± 0.33 ms** (`1.47 ms` median). While the full 5-model PhysioNet ensemble scales total parameters to **1,662,487** (`315.73M MACs`), single-trial CPU latency remains **13.16 ± 2.90 ms** (`12.03 ms` median)—well within real-time closed-loop BCI budgets ($<100\text{ ms}$).

### F. Limitations and Threats to Validity
Following strict empirical reporting standards, six limitations must be addressed prior to peer-reviewed publication:
1. **Pre-Split Duplication Leakage (PhysioNet):** Balancing `X.npy` to 1,500 trials from 1,267 unique trials prior to splitting leaves 38 overlapping test trials, inflating `88.39%` (calibrated) / `84.82%` (uncalibrated soft) to `91.33%` / `88.67%`. Furthermore, `train_ensemble_fast.py` uses an `85/15` split while `final_evaluation.py` evaluates `X_test.npy` (`10%` split).
2. **Unverified Calibrator Provenance:** `checkpoints/ensemble_calibrator.pt` has no documented training script in `scripts/`, and raises test accuracy (+2.66%) more than validation accuracy (+0.67%).
3. **BCI IV 2a Test-Partition Anomaly:** `best_model_bci.pt` scores `85.60%` on test vs. `33.13%` / `34.70%` on train/val, and `A01E`–`A09E` evaluation sessions are missing.
4. **Subject Scope & Pooled Splitting:** PhysioNet `data/raw/` covers 4 subjects (`S001, S002, S003, S005`), and both datasets use pooled trial-level splits rather than subject-independent Leave-One-Subject-Out (LOSO) cross-validation.
5. **Unimplemented Pipeline Features:** Euclidean Alignment (`X_bci_ea.npy`) is disconnected from active BCI training/evaluation scripts, and legacy repository documents contained unverified ablation tables and GPU timings that lacked executable scripts or logs.
6. **Single-Seed Reporting:** Results reflect single deterministic splits (`seed=42`) without multi-seed variance or paired statistical significance tests against re-implemented baselines (EEGNet, Lian et al.).

---

## VI. Conclusion and Future Work

We audited and formulated **NEURALIS**, a lightweight Multi-Scale 1D-CNN ($k \in \{3, 5, 7\}$) with Efficient Channel Attention ($k=5$ over $192$ channels) for 5-class PhysioNet and 4-class BCI IV 2a motor imagery classification. Code and checkpoint verification confirms compact parameter footprints (`332,426` single PhysioNet; `291,849` BCI IV 2a), real-time CPU inference (`1.49–2.36 ms` single model; `13.16 ms` 5-model ensemble), and **84.82%** uncalibrated / **88.39%** calibrated accuracy on `112` strictly unseen PhysioNet trials (`91.33%` aggregate on `n=150`). At the same time, our audit exposes critical methodological gaps—including pre-split trial duplication, unverified calibrator provenance, BCI IV 2a test-split calibration mismatch (`85.60%` test vs. `34.70%` val), and inactive Euclidean Alignment.

Immediate future work follows directly from these findings: (1) deduplicate PhysioNet trials and expand preprocessing to all 109 subjects under strict LOSO cross-validation; (2) retrain BCI IV 2a cleanly across 5 random seeds on `A01T`–`A09T` and evaluate on official `A01E`–`A09E` sessions; (3) integrate Euclidean Alignment inside `BCIIV2aProcessor` with controlled ablations (`No-EA` vs. `EA`, `No-Attn` vs. `SE` vs. `ECA`); and (4) benchmark re-implemented EEGNet, EEG-TCNet, and Lian et al. (2025) baselines under identical splits with paired significance testing.

---

## References

[1] J. R. Wolpaw, N. Birbaumer, D. J. McFarland, G. Pfurtscheller, and T. M. Vaughan, "Brain-computer interfaces for communication and control," *Clin. Neurophysiol.*, vol. 113, no. 6, pp. 767–791, 2002, doi: 10.1016/S1388-2457(02)00057-3.  
[2] G. Pfurtscheller and F. H. Lopes da Silva, "Event-related EEG/MEG synchronization and desynchronization: basic principles," *Clin. Neurophysiol.*, vol. 110, no. 11, pp. 1842–1857, 1999, doi: 10.1016/S1388-2457(99)00141-8.  
[3] X. Lian, C. Liu, C. Gao, Z. Deng, W. Guan, and Y. Gong, "A Multi-Branch Network for Integrating Spatial, Spectral, and Temporal Features in Motor Imagery EEG Classification," *Brain Sci.*, vol. 15, no. 8, p. 877, 2025, doi: 10.3390/brainsci15080877.  
[4] G. Schalk, D. J. McFarland, T. Hinterberger, N. Birbaumer, and J. R. Wolpaw, "BCI2000: A general-purpose brain-computer interface (BCI) system," *IEEE Trans. Biomed. Eng.*, vol. 51, no. 6, pp. 1034–1043, 2004, doi: 10.1109/TBME.2004.827072.  
[5] A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals," *Circulation*, vol. 101, no. 23, pp. e215–e220, 2000, doi: 10.1161/01.CIR.101.23.e215.  
[6] M. Tangermann et al., "Review of the BCI Competition IV," *Frontiers Neurosci.*, vol. 6, p. 55, 2012, doi: 10.3389/fnins.2012.00055.  
[7] V. J. Lawhern, A. J. Solon, N. R. Waytowich, S. M. Gordon, C. P. Hung, and B. J. Lance, "EEGNet: A compact convolutional neural network for EEG-based brain-computer interfaces," *J. Neural Eng.*, vol. 15, no. 5, p. 056013, 2018, doi: 10.1088/1741-2552/aace8c.  
[8] R. T. Schirrmeister et al., "Deep learning with convolutional neural networks for EEG decoding and visualization," *Hum. Brain Mapp.*, vol. 38, no. 11, pp. 5391–5420, 2017, doi: 10.1002/hbm.23730.  
[9] J. Hu, L. Shen, and G. Sun, "Squeeze-and-Excitation Networks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 7132–7141, doi: 10.1109/CVPR.2018.00745.  
[10] Q. Wang, B. Wu, P. Zhu, P. Li, W. Zuo, and Q. Hu, "ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2020, pp. 11534–11542, doi: 10.1109/CVPR42600.2020.01155.  
[11] T. M. Ingolfsson, M. Hersche, X. Wang, N. Kobayashi, L. Cavigelli, and L. Benini, "EEG-TCNet: An accurate temporal convolutional network for embedded motor-imagery brain-machine interfaces," in *Proc. IEEE Int. Conf. Syst., Man, Cybern. (SMC)*, 2020, pp. 2958–2965, doi: 10.1109/SMC42975.2020.9283028.  
[12] R. Mane et al., "FBCNet: A multi-view convolutional neural network for brain-computer interface," *arXiv preprint arXiv:2104.01233*, 2021, doi: 10.48550/arXiv.2104.01233.  
[13] Y. Song, Q. Zheng, B. Liu, and X. Gao, "EEG Conformer: Convolutional Transformer for EEG decoding and visualization," *IEEE Trans. Neural Syst. Rehabil. Eng.*, vol. 31, pp. 710–719, 2023, doi: 10.1109/TNSRE.2022.3230250.  
[14] H. He and D. Wu, "Transfer learning for brain-computer interfaces: A Euclidean space data alignment approach," *IEEE Trans. Biomed. Eng.*, vol. 67, no. 2, pp. 399–410, 2020, doi: 10.1109/TBME.2019.2913914.  
[15] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, vol. 70, 2017, pp. 1321–1330, doi: 10.48550/arXiv.1706.04599.  
[16] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019, doi: 10.48550/arXiv.1711.05101.
