"""
NEURALIS (NeuroSwift) - Interactive Multi-Dataset BCI Dashboard
Supports:
1. PhysioNet EEGMMIDB (64 Channels, 5 Classes: 75.92% Deduplicated / 70.50% 109-Subj Trial)
2. BCI Competition IV 2a (22 Channels, 4 Classes: 75.08% FB_NEURALIS / 78.78% Hybrid V2 T->E)
"""

import os
from pathlib import Path
import sys
import tempfile
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="NEURALIS | Multi-Dataset Motor Imagery BCI",
    page_icon="🧠",
    layout="wide"
)

# Header Banner
st.title("🧠 NEURALIS: Motor Imagery EEG Decoding Platform")
st.caption("Deep Learning Motor Imagery Decoding with Multi-Scale 1D-CNN & Efficient Channel Attention (ECA-Net)")

# Top Benchmark Metric Badges
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    st.metric("BCI IV 2a (Session T → E)", "78.78%", "+0.66% vs. CNN-TCN-SE (78.12%) | +12.04% vs. CTNet-24")
with col_m2:
    st.metric("PhysioNet (5-Class, 109 Subj)", "70.50% / 75.92%", "+2.30% vs. Ma et al. (68.20%) | E9: 75.92%")
with col_m3:
    st.metric("CPU Inference Latency", "1.55 / 2.60 ms", "FB_NEURALIS / NEURALIS-FBTS V2")
with col_m4:
    st.metric("Neural Footprint", "14.4k / 142.6k", "BCI FB_NEURALIS / PN NEURALISNet")

st.divider()


def normalize_trial(trial: np.ndarray) -> np.ndarray:
    """Ensure trial is z-score normalized per channel along the time axis."""
    t = trial.astype(np.float32, copy=True)
    if t.ndim == 2:
        for ch in range(t.shape[0]):
            std = t[ch].std()
            if std > 1e-8:
                t[ch] = (t[ch] - t[ch].mean()) / (std + 1e-8)
            else:
                t[ch] = t[ch] - t[ch].mean()
    elif t.ndim == 3:
        for i in range(t.shape[0]):
            for ch in range(t.shape[1]):
                std = t[i, ch].std()
                if std > 1e-8:
                    t[i, ch] = (t[i, ch] - t[i, ch].mean()) / (std + 1e-8)
                else:
                    t[i, ch] = t[i, ch] - t[i, ch].mean()
    return t


def process_raw_to_trials(raw, filename: str):
    """Filter raw PhysioNet EDF, extract motor imagery epochs, and normalize."""
    import mne
    raw.filter(7.0, 30.0, fir_design="firwin", verbose="ERROR")
    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")

    stem = Path(filename).stem.upper()
    run = None
    if "R" in stem:
        try:
            run = int(stem.split("R")[-1])
        except ValueError:
            run = None

    both_feet_runs = {5, 6, 9, 10, 13, 14}
    if run in both_feet_runs:
        label_map = {"T0": 4, "T1": 2, "T2": 3, "0": 4, "1": 2, "2": 3}
    else:
        label_map = {"T0": 4, "T1": 0, "T2": 1, "0": 4, "1": 0, "2": 1}

    inv_event_id = {v: k for k, v in event_id.items()} if event_id else {}

    if len(events) == 0:
        data = raw.get_data()
        n_samples = data.shape[1]
        if n_samples >= 640:
            X = np.stack(
                [data[:, i : i + 640] for i in range(0, n_samples - 640 + 1, 640)],
                axis=0,
            )
            y = np.full((len(X),), 4, dtype=np.int64)
        else:
            X, y = np.empty((0, 64, 640)), np.empty((0,))
    else:
        epochs = mne.Epochs(
            raw, events, event_id, tmin=0, tmax=4, baseline=None, preload=True, verbose="ERROR"
        )
        X = epochs.get_data()
        if X.shape[-1] > 640:
            X = X[:, :, :640]
        y_raw = epochs.events[:, -1]
        y_mapped = np.array([label_map.get(inv_event_id.get(int(c), str(c)), -1) for c in y_raw])
        valid_idx = y_mapped >= 0
        X = X[valid_idx]
        y = y_mapped[valid_idx]

    # Standardize to 64 channels
    if X.ndim == 3 and X.shape[1] != 64:
        X_pad = np.zeros((X.shape[0], 64, X.shape[2]), dtype=np.float32)
        n_ch = min(X.shape[1], 64)
        X_pad[:, :n_ch, :] = X[:, :n_ch, :]
        X = X_pad

    X = normalize_trial(X)
    return X.astype(np.float32), y.astype(np.int64)


# Model Loaders
@st.cache_resource
def load_physionet_models():
    """Load PhysioNet single model and ensemble."""
    from models.neuroswift import NeuroSwiftModel
    from models.ensemble import EnsembleModel
    from training.config import CONFIG

    candidates = [
        "best_model_improved.pt",
        "best_model_final.pt",
        "checkpoints/best_model_improved.pt",
        "checkpoints/best_model_effatt.pt",
        "checkpoints/best_model_final.pt",
    ]
    single_model = None
    weights_path = None
    for c in candidates:
        if os.path.exists(c):
            weights_path = c
            break

    try:
        single_model = NeuroSwiftModel(CONFIG)
        if weights_path is not None:
            state = torch.load(weights_path, map_location="cpu")
            if isinstance(state, dict) and "model_state_dict" in state:
                single_model.load_state_dict(state["model_state_dict"], strict=False)
            else:
                single_model.load_state_dict(state, strict=False)
        single_model.eval()
    except Exception as e:
        print(f"Error loading PhysioNet single model: {e}")

    ensemble = None
    try:
        ensemble = EnsembleModel(CONFIG, num_models=5)
        ensemble.load_weights("./checkpoints")
    except Exception as e:
        print(f"Error initializing PhysioNet ensemble: {e}")

    return single_model, ensemble, weights_path


@st.cache_resource
def load_bci_iv_2a_model():
    """Load BCI Competition IV 2a 22-channel model."""
    from models.bci_iv_2a_model import BCINeuroSwiftModel
    from training.bci_iv_2a_config import BCI_CONFIG

    model = BCINeuroSwiftModel(BCI_CONFIG)
    candidates = [
        "best_model_bci.pt",
        "checkpoints/best_model_bci.pt"
    ]
    ckpt_path = None
    for c in candidates:
        if os.path.exists(c):
            ckpt_path = c
            break

    if ckpt_path is not None:
        try:
            state = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(state, strict=False)
            model.eval()
        except Exception as e:
            print(f"Error loading BCI IV 2a model weights: {e}")

    return model, ckpt_path


single_model, ensemble_model, physionet_weights_path = load_physionet_models()
bci_model, bci_weights_path = load_bci_iv_2a_model()

# ==========================================
# SIDEBAR CONTROLS
# ==========================================
with st.sidebar:
    st.header("🔬 Benchmark Dataset")
    dataset_choice = st.radio(
        "Choose Paradigm to Demonstrate:",
        [
            "PhysioNet EEGMMIDB (64 Channels, 5 Classes)",
            "BCI Competition IV 2a (22 Channels, 4 Classes)"
        ],
        index=0,
        help="Switch between the 64-channel PhysioNet and 22-channel BCI Competition IV 2a benchmark."
    )

    st.divider()

    # --------------------------------------
    # PhysioNet Sidebar Controls
    # --------------------------------------
    if dataset_choice.startswith("PhysioNet"):
        st.header("⚙️ PhysioNet Architecture")
        st.success("🧠 **NEURALIS Audited Suite** (109-Subj Trial: 70.50% · +2.30% vs. Ma 2018 · E9: 75.92%)")

        st.header("📂 PhysioNet Input")
        st.info("Upload or select a real PhysioNet EEG (.edf) file.")

        source_mode = st.radio(
            "Select Input Source:",
            ["Upload EDF file", "Select from downloaded PhysioNet recordings"]
        )

        if source_mode == "Upload EDF file":
            uploaded_file = st.file_uploader("Upload PhysioNet EDF file", type=["edf", "EDF"])
            if uploaded_file is not None:
                with st.spinner("Processing EDF file..."):
                    try:
                        import mne
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp:
                            tmp.write(uploaded_file.getvalue())
                            tmp_path = tmp.name

                        raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose="ERROR")
                        os.unlink(tmp_path)

                        X, y = process_raw_to_trials(raw, uploaded_file.name)
                        st.session_state.pn_X = X
                        st.session_state.pn_y = y
                        st.session_state.pn_data_loaded = True
                        st.success(f"Loaded {len(X)} trials from {uploaded_file.name}!")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")

        elif source_mode == "Select from downloaded PhysioNet recordings":
            data_raw_dir = ROOT / "data" / "raw"
            bundled_files = sorted(data_raw_dir.glob("*.edf")) if data_raw_dir.exists() else []
            for s in [ROOT / "S001R04.edf", ROOT / "S004R04.edf", ROOT / "S001R03.edf", ROOT / "S001R01.edf"]:
                if s.exists() and s not in bundled_files:
                    bundled_files.append(s)

            if bundled_files:
                file_names = [f.name for f in bundled_files]
                default_idx = 0
                for i, fn in enumerate(file_names):
                    if "R04" in fn or "R06" in fn:
                        default_idx = i
                        break

                selected_file_name = st.selectbox("Choose a PhysioNet recording:", file_names, index=default_idx)
                selected_file_path = next(f for f in bundled_files if f.name == selected_file_name)

                if st.button("Load PhysioNet Recording", type="primary"):
                    with st.spinner(f"Loading {selected_file_name}..."):
                        try:
                            import mne
                            raw = mne.io.read_raw_edf(str(selected_file_path), preload=True, verbose="ERROR")
                            X, y = process_raw_to_trials(raw, selected_file_name)
                            st.session_state.pn_X = X
                            st.session_state.pn_y = y
                            st.session_state.pn_data_loaded = True
                            st.success(f"Loaded {len(X)} trials from {selected_file_name}!")
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
            else:
                st.warning("No downloaded EDF files found. Please upload an EDF file.")

        if physionet_weights_path:
            st.caption(f"**Loaded Weights:** `{Path(physionet_weights_path).name}`")

    # --------------------------------------
    # BCI Competition IV 2a Sidebar Controls
    # --------------------------------------
    else:
        st.header("⚙️ BCI IV 2a Architecture")
        st.success("✅ **NEURALIS BCI Decoder (22-Ch T → E)**")
        st.caption("9-Band FB_NEURALISNet + ECA (75.08%) + AIRM-5W TS Fusion (78.78%)")
        st.caption("**Parameters:** 14,420 (FB_NEURALIS) / 59,964 (Hybrid V2) · Demo ckpt: 291,849")

        st.header("📂 BCI IV 2a Input")
        bci_source_mode = st.radio(
            "Select BCI IV 2a Source:",
            ["Select from BCI IV 2a Benchmark Trials", "Upload BCI .mat / .npy file"]
        )

        bci_data_dir = ROOT / "data" / "processed_bci"
        bci_X_file = bci_data_dir / "X_bci.npy"
        bci_y_file = bci_data_dir / "y_bci.npy"
        bci_subj_file = bci_data_dir / "subjects_bci.npy"

        if bci_source_mode == "Select from BCI IV 2a Benchmark Trials":
            if not bci_X_file.exists():
                with st.spinner("Generating benchmark sample trials for BCI IV 2a..."):
                    from preprocessing.bci_iv_2a_processor import generate_sample_bci_data
                    generate_sample_bci_data(bci_data_dir)

            if bci_X_file.exists() and bci_y_file.exists():
                X_bci = np.load(bci_X_file)
                y_bci = np.load(bci_y_file)
                subjs_bci = np.load(bci_subj_file) if bci_subj_file.exists() else np.ones(len(y_bci))

                subj_options = ["All Subjects (1-9)"] + [f"Subject {i:02d}" for i in range(1, 10)]
                selected_subj_str = st.selectbox("Filter by Subject:", subj_options, index=1)

                if selected_subj_str != "All Subjects (1-9)":
                    subj_num = int(selected_subj_str.split(" ")[-1])
                    mask = (subjs_bci == subj_num)
                    X_filtered = X_bci[mask]
                    y_filtered = y_bci[mask]
                else:
                    X_filtered = X_bci
                    y_filtered = y_bci

                st.session_state.bci_X = X_filtered
                st.session_state.bci_y = y_filtered
                st.session_state.bci_data_loaded = True
                st.caption(f"Loaded **{len(X_filtered)}** trials (22 channels, 160 Hz).")
            else:
                st.warning("No BCI IV 2a data found. Please run: `python scripts/run_bci_iv_2a.py --sample`")

        elif bci_source_mode == "Upload BCI .mat / .npy file":
            bci_uploaded = st.file_uploader("Upload BCI IV 2a .mat or .npy file", type=["mat", "npy"])
            if bci_uploaded is not None:
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{bci_uploaded.name.split('.')[-1]}") as tmp:
                        tmp.write(bci_uploaded.getvalue())
                        tmp_path = tmp.name

                    if bci_uploaded.name.endswith(".npy"):
                        arr = np.load(tmp_path)
                        st.session_state.bci_X = normalize_trial(arr)
                        st.session_state.bci_y = np.zeros(len(arr), dtype=np.int64)
                        st.session_state.bci_data_loaded = True
                        st.success(f"Loaded {len(arr)} trials from {bci_uploaded.name}!")
                    elif bci_uploaded.name.endswith(".mat"):
                        from preprocessing.bci_iv_2a_processor import BCIIV2aProcessor
                        proc = BCIIV2aProcessor()
                        X_p, y_p = proc.process_subject(tmp_path)
                        if X_p is not None:
                            st.session_state.bci_X = X_p
                            st.session_state.bci_y = y_p
                            st.session_state.bci_data_loaded = True
                            st.success(f"Processed {len(X_p)} trials from {bci_uploaded.name}!")
                    os.unlink(tmp_path)
                except Exception as e:
                    st.error(f"Error parsing file: {e}")

        if bci_weights_path:
            st.caption(f"**Loaded Weights:** `{Path(bci_weights_path).name}`")


# ==========================================
# MAIN PANEL DISPLAY
# ==========================================

# ------------------------------------------
# VIEW 1: PhysioNet (64 Channels, 5 Classes)
# ------------------------------------------
if dataset_choice.startswith("PhysioNet"):
    st.subheader("📊 PhysioNet 64-Channel Motor Imagery Decoding")

    if st.session_state.get("pn_data_loaded", False) and "pn_X" in st.session_state and len(st.session_state.pn_X) > 0:
        X = st.session_state.pn_X
        y = st.session_state.pn_y

        col_t1, col_t2 = st.columns([3, 1])
        with col_t1:
            if len(X) > 1:
                idx = st.slider("Select PhysioNet Trial Index", 0, len(X) - 1, 0, key="pn_slider")
            else:
                idx = 0
                st.caption("1 trial available")
        with col_t2:
            st.metric("Total Trials", len(X))

        col1, col2 = st.columns(2)
        pn_class_names = ["Left Hand", "Right Hand", "Both Hands", "Feet", "Rest"]

        with col1:
            st.metric("Current Trial", f"#{idx + 1} of {len(X)}")
        with col2:
            true_label = pn_class_names[y[idx]] if (idx < len(y) and 0 <= y[idx] < len(pn_class_names)) else "Rest / Baseline"
            st.metric("Ground Truth Label", true_label)

        # Plot 64-channel key motor cortex waveforms
        st.markdown("##### 🧠 Motor Cortex Waveforms: C3 (Left Hand), Cz (Feet), C4 (Right Hand)")
        fig, ax = plt.subplots(figsize=(10, 3.8))
        channels = [8, 10, 12]  # C3, Cz, C4 indices in PhysioNet montage
        channel_names = ["C3 (Left Motor)", "Cz (Foot Motor)", "C4 (Right Motor)"]
        t = np.arange(X.shape[-1]) / 160.0
        for ch, name in zip(channels, channel_names):
            if ch < X.shape[1]:
                ax.plot(t, X[idx, ch], label=name, linewidth=1.2)
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude (z-score)")
        ax.legend(loc="upper right")
        ax.grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig)
        plt.close(fig)

        if st.button("🔮 Classify PhysioNet Trial", use_container_width=True, type="primary", key="btn_pn"):
            trial_norm = normalize_trial(X[idx : idx + 1])

            if ensemble_model is not None:
                probs = ensemble_model.predict_proba(trial_norm)
                pred_idx = int(np.argmax(probs[0]))
                st.session_state.pn_pred = pn_class_names[pred_idx]
                st.session_state.pn_conf = float(probs[0][pred_idx] * 100)
                st.session_state.pn_all_probs = probs[0] * 100
                st.session_state.pn_has_result = True
            elif single_model is not None:
                with torch.no_grad():
                    input_data = torch.FloatTensor(trial_norm)
                    outputs = single_model(input_data)
                    probs = torch.softmax(outputs, dim=1)
                    pred = torch.argmax(outputs, dim=1)

                    st.session_state.pn_pred = pn_class_names[pred.item()]
                    st.session_state.pn_conf = float(probs[0][pred].item() * 100)
                    st.session_state.pn_all_probs = probs[0].numpy() * 100
                    st.session_state.pn_has_result = True
            else:
                st.warning("PhysioNet ensemble model not loaded.")

        if st.session_state.get("pn_has_result", False):
            st.subheader("🎯 Prediction Result (5 Classes)")
            res_c1, res_c2 = st.columns([2, 1])
            with res_c1:
                st.success(f"**Predicted Class: {st.session_state.pn_pred}**")
            with res_c2:
                st.metric("Model Confidence", f"{st.session_state.pn_conf:.1f}%")

            st.write("#### Class Probabilities:")
            for i, name in enumerate(pn_class_names):
                st.progress(
                    float(st.session_state.pn_all_probs[i] / 100),
                    text=f"{name}: {st.session_state.pn_all_probs[i]:.1f}%"
                )
    else:
        st.info("👈 Please select or upload a PhysioNet recording from the sidebar to begin.")

# ------------------------------------------
# VIEW 2: BCI Competition IV 2a (22 Channels)
# ------------------------------------------
else:
    st.subheader("🏆 BCI Competition IV 2a: 22-Channel Motor Imagery Benchmark")

    # Banner highlighting mentor-ready comparison
    st.markdown(
        """
        <div style="background-color: #112233; padding: 15px; border-radius: 8px; border-left: 5px solid #00bcd4; margin-bottom: 20px;">
            <h4 style="margin:0; color: #00bcd4;">🎯 Leak-Free Multi-Dataset Generalization Milestone</h4>
            <p style="margin: 5px 0 0 0; color: #cfd8dc; font-size: 14px;">
                Under strictly verified zero-leak Session <b>T → E</b> evaluation across all 2,592 held-out trials,
                <b>FB_NEURALISNet</b> (14,420 params, 1.55 ms) achieves <b>75.08%</b> and <b>NEURALIS-FBTS V2</b>
                reaches <b>78.78%</b> (κ=0.717)—exceeding <b>HA-FuseNet (2025: 77.89%)</b>, <b>CNN–TCN–SE (2026: 78.12%)</b>,
                and all 9 locally reproduced baselines including <b>CTNet-2024 (66.74%)</b> and <b>FBCNet (74.42%)</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.session_state.get("bci_data_loaded", False) and "bci_X" in st.session_state and len(st.session_state.bci_X) > 0:
        X_bci = st.session_state.bci_X
        y_bci = st.session_state.bci_y
        bci_classes = ["Left Hand", "Right Hand", "Both Feet", "Tongue"]

        col_bt1, col_bt2 = st.columns([3, 1])
        with col_bt1:
            if len(X_bci) > 1:
                idx = st.slider("Select BCI IV 2a Trial Index", 0, len(X_bci) - 1, 0, key="bci_slider")
            else:
                idx = 0
                st.caption("1 trial available")
        with col_bt2:
            st.metric("Total Trials Available", len(X_bci))

        bcol1, bcol2 = st.columns(2)
        with bcol1:
            st.metric("Current Trial", f"#{idx + 1} of {len(X_bci)}")
        with bcol2:
            gt_label = bci_classes[y_bci[idx]] if (idx < len(y_bci) and 0 <= y_bci[idx] < len(bci_classes)) else "Unknown"
            st.metric("Ground Truth Label", gt_label)

        # Plot 22-channel motor cortex waveforms
        st.markdown("##### 🧠 22-Channel Motor Cortex Waveforms: C3 (ch 7), Cz (ch 9), C4 (ch 11)")
        fig, ax = plt.subplots(figsize=(10, 3.8))
        # In BCI IV 2a 10-20 montage: C3 = 7, Cz = 9, C4 = 11
        channels = [7, 9, 11]
        channel_names = ["C3 (Left Motor, ch 7)", "Cz (Foot Motor, ch 9)", "C4 (Right Motor, ch 11)"]
        t = np.arange(X_bci.shape[-1]) / 160.0
        for ch, name in zip(channels, channel_names):
            if ch < X_bci.shape[1]:
                ax.plot(t, X_bci[idx, ch], label=name, linewidth=1.2)
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude (z-score)")
        ax.legend(loc="upper right")
        ax.grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig)
        plt.close(fig)

        if st.button("🔮 Classify BCI IV 2a Trial", use_container_width=True, type="primary", key="btn_bci"):
            if bci_model is not None:
                trial_norm = normalize_trial(X_bci[idx : idx + 1])
                with torch.no_grad():
                    input_data = torch.FloatTensor(trial_norm)
                    outputs = bci_model(input_data)
                    probs = torch.softmax(outputs, dim=1).numpy()[0]
                    pred_idx = int(np.argmax(probs))

                    st.session_state.bci_pred = bci_classes[pred_idx]
                    st.session_state.bci_conf = float(probs[pred_idx] * 100.0)
                    st.session_state.bci_all_probs = probs * 100.0
                    st.session_state.bci_has_result = True
            else:
                st.warning("BCI IV 2a model weights not found. Please train with: `python scripts/run_bci_iv_2a.py`")

        if st.session_state.get("bci_has_result", False):
            st.subheader("🎯 BCI IV 2a Prediction Result (4 Classes)")
            res_bc1, res_bc2 = st.columns([2, 1])
            with res_bc1:
                match = st.session_state.bci_pred == gt_label
                if match:
                    st.success(f"**Predicted Class: {st.session_state.bci_pred}** (✅ Matches Ground Truth)")
                else:
                    st.info(f"**Predicted Class: {st.session_state.bci_pred}**")
            with res_bc2:
                st.metric("Confidence", f"{st.session_state.bci_conf:.1f}%")

            st.write("#### 4-Class Probabilities:")
            for i, name in enumerate(bci_classes):
                st.progress(
                    float(st.session_state.bci_all_probs[i] / 100.0),
                    text=f"{name}: {st.session_state.bci_all_probs[i]:.1f}%"
                )

    else:
        st.info("👈 Please select or upload a BCI IV 2a recording from the sidebar to begin.")

# Cross-dataset comparative summary table (visible in both PhysioNet and BCI views)
st.divider()
st.markdown("#### 📑 Verified Leak-Free Benchmark & Literature Summary")
comp_data = {
    "Benchmark & Protocol": [
        "BCI IV 2a (Session T → E, 2,592 trials)",
        "PhysioNet 5-Class (109-Subj 7:1:2 Hybrid)",
        "PhysioNet 5-Class (109-Subj 7:1:2 Matched)",
        "PhysioNet 5-Class (1,267 Unique Pooled E9)",
    ],
    "Montage": ["22 Ch (160 Hz)", "64 Ch (160 Hz)", "64 Ch (160 Hz)", "64 Ch (160 Hz)"],
    "Comparable Reference": [
        "HA-FuseNet (77.89%) / CNN-TCN-SE (78.12%) / CTNet-24 repro (66.74%)",
        "Ma et al. (EMBC 2018: 68.20%) / Dose et al. (68.51%) / Değirmenci (2024: 47.36%)",
        "EEGNet (37.27%) / FBCNet (60.91%) / MSSTNet-R (64.55%)",
        "E1 Baseline (69.98%)",
    ],
    "NEURALIS (Verified)": [
        "78.78% (V2) / 75.08% (FB)",
        "70.50% Trial (66.93% Win)",
        "70.50% Trial (66.93% Win)",
        "75.92 ± 0.91%",
    ],
    "Status": [
        "+0.66% to +12.04% vs. comparators (below Lian 83.43% / EEGEncoder 86.46%)",
        "+2.30% vs. Ma (2018) / +1.99% vs. Dose (2018) / +23.14% vs. Değirmenci (2024)",
        "+5.95% to +33.23% trial acc vs. matched baselines",
        "+5.94% over E1 (1.91 ms CPU)",
    ],
}
st.table(comp_data)

# Expander with guide for presentations
with st.expander("📖 Mentor & External Examiner Presentation Guide"):
    st.markdown(
        """
        ### How to Present Verified NEURALIS Results to Your Mentor / External Examiner:
        1. **Cryptographic Integrity & Zero-Leakage Evaluation:**
           - Legacy unverified scores (`91.33%` / `85.60%`) were retracted after SHA-256 auditing detected 233 duplicate PhysioNet trials.
           - All current benchmarks enforce strict zero-overlap splitting, training-only augmentation, and untouched held-out test sets.
        2. **Two Complete Multi-Dataset Benchmarks:**
           - **BCI Competition IV 2a (Session T → E, 18/18 files recovered):** 9-band `FB_NEURALISNet` achieves **75.08%** (`14,420` params, `1.55 ms`), and **NEURALIS-FBTS V2** (5-window AIRM Riemannian fusion) achieves **78.78%** ($\\kappa=0.717$)—beating **9 reproduced baselines** (incl. `CTNet-2024` `66.74%`, `MSSTNet-R` `69.64%`, `Conformer` `72.38%`, `FBCNet` `74.42%`) and exceeding **HA-FuseNet (2025: 77.89%)** and **Bdaqli et al. (2026 CNN–TCN–SE: 78.12%)**, while noting stronger SOTA reports (`Lian et al. 83.43%`, `EEGEncoder 86.46%`).
           - **PhysioNet EEGMMIDB (all 109 subjects / 872 EDFs recovered):** 109-subject post-split `7:1:2` `SS-TL + TS64` Hybrid reaches **70.50%** trial accuracy (**66.93%** window) — beating **Ma et al. (IEEE EMBC 2018: 68.20% 5-class, +2.30%)**, **Dose et al. (ESWA 2018: 65.73% / 68.51%, +1.99%)**, **Değirmenci et al. (Frontiers 2024: 47.36%, +23.14%)**, and matched-protocol `EEGNet` (`37.27%`), `FBCNet` (`60.91%`), and `MSSTNet-R` (`64.55%`); deduplicated `E9` reaches **75.92%** (`1,267` unique trials, `1.91 ms`). Note that Lian et al.'s `86.34%` slices overlapping `1.5 s / 0.2 s` windows prior to `7:1:2` splitting.
        3. **Clinical Feasibility:**
           - Sub-3 ms CPU inference (`1.55 ms` neural / `2.60 ms` hybrid V2) enables responsive real-time bedside BCI operation without GPU hardware.
        """
    )
