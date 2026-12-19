"""Phase 3 Filter-Bank EEG decomposition and Euclidean Alignment utilities."""

from __future__ import annotations

import numpy as np
from scipy import signal

STANDARD_9_BANDS: list[tuple[float, float]] = [
    (4.0, 8.0),
    (8.0, 12.0),
    (12.0, 16.0),
    (16.0, 20.0),
    (20.0, 24.0),
    (24.0, 28.0),
    (28.0, 32.0),
    (32.0, 36.0),
    (36.0, 40.0),
]

BAND_PRESETS: dict[str, list[tuple[float, float]]] = {
    "full_8_30": [(8.0, 30.0)],
    "mu_8_12": [(8.0, 12.0)],
    "beta_12_30": [(12.0, 30.0)],
    "mu_beta_2": [(8.0, 12.0), (12.0, 30.0)],
    "opt_4_bands": [(4.0, 8.0), (8.0, 14.0), (14.0, 24.0), (24.0, 34.0)],
    "bands_9": STANDARD_9_BANDS,
}


def compute_euclid_alignment_matrix(X_trials: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    """
    Compute R_bar^{-1/2} where R_bar = (1/N) sum_i (X_i X_i^T / T) + reg * I
    following He & Wu (IEEE TBME 2020), using zero labels.
    X_trials: (N, C, T) or (N, B, C, T) -> aligns along channel axis C.
    """
    X_arr = np.asarray(X_trials, dtype=np.float64)
    if X_arr.ndim == 4:
        # Collapse band axis only if single-ref per band isn't requested; usually EA runs on broad X (N,C,T)
        n_tr, n_b, n_ch, n_t = X_arr.shape
        X_flat = X_arr.reshape(n_tr * n_b, n_ch, n_t)
    else:
        X_flat = X_arr
    if len(X_flat) == 0:
        return np.eye(X_flat.shape[1], dtype=np.float32)
    covs = np.einsum("nct,ndt->ncd", X_flat, X_flat) / float(max(X_flat.shape[-1], 1))
    r_bar = np.mean(covs, axis=0)
    r_bar = 0.5 * (r_bar + r_bar.T) + reg * np.eye(X_flat.shape[1], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(r_bar)
    eigvals = np.maximum(eigvals, reg)
    inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
    return inv_sqrt.astype(np.float32)


def apply_ea_transform(X_trials: np.ndarray, R_inv_sqrt: np.ndarray) -> np.ndarray:
    """Apply precomputed spatial whitening R_bar^{-1/2} along channel axis."""
    X_arr = np.asarray(X_trials, dtype=np.float32)
    if X_arr.ndim == 3:
        return np.einsum("cd,ndt->nct", R_inv_sqrt, X_arr).astype(np.float32)
    if X_arr.ndim == 4:
        return np.einsum("cd,nbdt->nbct", R_inv_sqrt, X_arr).astype(np.float32)
    raise ValueError(f"Unsupported X shape for EA: {X_arr.shape}")


def filter_bank_decompose(
    X: np.ndarray,
    fs: float = 250.0,
    bands: list[tuple[float, float]] | str = "bands_9",
    order: int = 4,
    crop_slice: tuple[int, int] | None = None,
) -> np.ndarray:
    """
    Apply zero-phase 4th-order Butterworth SOS bandpass filter bank to (N, C, T).
    If crop_slice=(s0, s1) is provided, filtering runs on the padded trial FIRST and
    then slices [s0:s1] to eliminate filter edge transients!
    Returns (N, n_bands, C, T_out) float32.
    """
    band_list = BAND_PRESETS[bands] if isinstance(bands, str) else bands
    X_arr = np.asarray(X, dtype=np.float32)
    n_trials, n_ch, n_t = X_arr.shape
    t_out = (crop_slice[1] - crop_slice[0]) if crop_slice is not None else n_t
    out = np.empty((n_trials, len(band_list), n_ch, t_out), dtype=np.float32)
    nyq = fs / 2.0

    for b_idx, (low, high) in enumerate(band_list):
        hi_clamped = min(high, nyq - 1.0)
        sos = signal.butter(order, [low / nyq, hi_clamped / nyq], btype="bandpass", output="sos")
        filtered = signal.sosfiltfilt(sos, X_arr, axis=-1).astype(np.float32)
        if crop_slice is not None:
            filtered = filtered[:, :, crop_slice[0] : crop_slice[1]]
        out[:, b_idx] = filtered
    return out


def zscore_filter_bank(X_fb: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-trial, per-band, per-channel temporal Z-score normalization (N, B, C, T)."""
    mean = X_fb.mean(axis=-1, keepdims=True)
    std = X_fb.std(axis=-1, keepdims=True) + eps
    return ((X_fb - mean) / std).astype(np.float32)


def resample_trials(X: np.ndarray, orig_fs: float, target_fs: float) -> np.ndarray:
    """Resample (N, C, T) or (N, B, C, T) cleanly using polyphase resampling."""
    if abs(orig_fs - target_fs) < 1e-6:
        return np.asarray(X, dtype=np.float32)
    from math import gcd

    up = int(round(target_fs))
    down = int(round(orig_fs))
    g = gcd(up, down)
    return signal.resample_poly(np.asarray(X, dtype=np.float32), up // g, down // g, axis=-1).astype(np.float32)
