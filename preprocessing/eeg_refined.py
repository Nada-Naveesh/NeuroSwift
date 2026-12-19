"""Refined EEG preprocessing, sliding-window cropping, and training-only augmentations."""

from __future__ import annotations

import numpy as np
from scipy import signal


def refine_bandpass(X: np.ndarray, lowcut: float = 8.0, highcut: float = 30.0, fs: float = 160.0) -> np.ndarray:
    """Apply zero-phase 4th-order Butterworth bandpass filter along the temporal axis."""
    nyq = fs / 2.0
    b, a = signal.butter(4, [lowcut / nyq, highcut / nyq], btype="band")
    return signal.filtfilt(b, a, np.asarray(X, dtype=np.float32), axis=-1).astype(np.float32)


def zscore_per_trial(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-trial, per-channel temporal Z-score normalization."""
    X_arr = np.asarray(X, dtype=np.float32)
    mean = X_arr.mean(axis=-1, keepdims=True)
    std = X_arr.std(axis=-1, keepdims=True) + eps
    return ((X_arr - mean) / std).astype(np.float32)


def sliding_window_crops(
    X: np.ndarray,
    y: np.ndarray,
    window_samples: int = 480,
    stride_samples: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate overlapping temporal sub-windows strictly on training trials.
    Default: 480 samples (3.0 s) with stride 80 samples (0.5 s) -> 3 crops per 640-sample trial.
    """
    n_t = X.shape[-1]
    if n_t <= window_samples:
        return X.astype(np.float32), y.astype(np.int64)

    out_x, out_y = [], []
    for trial, label in zip(X, y):
        for start in range(0, n_t - window_samples + 1, stride_samples):
            out_x.append(trial[:, start : start + window_samples])
            out_y.append(label)
    return np.asarray(out_x, dtype=np.float32), np.asarray(out_y, dtype=np.int64)


def augment_training_trials(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    copies: int = 1,
    noise_std: float = 0.03,
    scale_range: tuple[float, float] = (0.9, 1.1),
    max_shift: int = 12,
    channel_drop_prob: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply physiologically motivated time-domain augmentations exclusively to training data."""
    rng = np.random.default_rng(seed)
    xs = [np.asarray(X_train, dtype=np.float32)]
    ys = [np.asarray(y_train, dtype=np.int64)]

    for _ in range(copies):
        aug = np.empty_like(X_train, dtype=np.float32)
        for i, trial in enumerate(X_train):
            t = trial.astype(np.float32, copy=True)
            if rng.random() < 0.7:
                t = t + rng.normal(0.0, noise_std, size=t.shape).astype(np.float32)
            if rng.random() < 0.7:
                t = t * np.float32(rng.uniform(*scale_range))
            if rng.random() < 0.5 and max_shift > 0:
                shift = int(rng.integers(-max_shift, max_shift + 1))
                t = np.roll(t, shift, axis=-1)
            if rng.random() < 0.3 and channel_drop_prob > 0:
                mask = (rng.random((t.shape[0], 1)) > channel_drop_prob).astype(np.float32)
                t = t * mask
            aug[i] = t
        xs.append(aug)
        ys.append(np.asarray(y_train, dtype=np.int64))

    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)
