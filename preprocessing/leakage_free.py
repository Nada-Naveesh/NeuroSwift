"""Leakage-free EEG splitting, deduplication, normalization, and alignment utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit


def trial_hashes(X: np.ndarray, decimals: int = 5) -> list[str]:
    """Compute deterministic SHA-256 hashes for each EEG trial."""
    hashes: list[str] = []
    for i in range(len(X)):
        rounded = np.round(np.asarray(X[i], dtype=np.float32), decimals=decimals)
        hashes.append(hashlib.sha256(rounded.tobytes()).hexdigest())
    return hashes


def deduplicate_indices(X: np.ndarray, decimals: int = 5) -> tuple[np.ndarray, dict[str, Any]]:
    """Return first-occurrence indices of strictly unique trials without copying X."""
    seen: set[str] = set()
    unique_idx: list[int] = []
    for i, h in enumerate(trial_hashes(X, decimals=decimals)):
        if h not in seen:
            seen.add(h)
            unique_idx.append(i)
    idx_arr = np.asarray(unique_idx, dtype=np.int64)
    summary = {
        "total_trials": int(len(X)),
        "unique_trials": int(len(idx_arr)),
        "duplicates_removed": int(len(X) - len(idx_arr)),
    }
    return idx_arr, summary


def stratified_dedup_split(
    unique_indices: np.ndarray,
    y_all: np.ndarray,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Stratified train/val/test index split strictly over deduplicated trial indices."""
    y_unique = np.asarray(y_all)[unique_indices]
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed)
    tr_pos, tv_pos = next(sss1.split(unique_indices, y_unique))

    tv_indices = unique_indices[tv_pos]
    y_tv = y_unique[tv_pos]
    rel_test = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
    va_pos, te_pos = next(sss2.split(tv_indices, y_tv))

    return {
        "train_idx": unique_indices[tr_pos].tolist(),
        "val_idx": tv_indices[va_pos].tolist(),
        "test_idx": tv_indices[te_pos].tolist(),
    }


def verify_zero_hash_overlap(X: np.ndarray, split_dict: dict[str, list[int]], decimals: int = 5) -> bool:
    """Assert that train, val, and test partitions share zero identical trial hashes."""
    h_tr = set(trial_hashes(X[split_dict["train_idx"]], decimals=decimals))
    h_va = set(trial_hashes(X[split_dict["val_idx"]], decimals=decimals))
    h_te = set(trial_hashes(X[split_dict["test_idx"]], decimals=decimals))
    return len(h_tr & h_va) == 0 and len(h_tr & h_te) == 0 and len(h_va & h_te) == 0


def fit_train_channel_scaler(X_train: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Fit global per-channel mean and std exclusively on training trials."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    mean = X_tr.mean(axis=(0, 2), keepdims=True)
    std = X_tr.std(axis=(0, 2), keepdims=True) + eps
    return mean.astype(np.float32), std.astype(np.float32)


def apply_channel_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply pre-fitted training-only channel statistics without refitting."""
    return ((np.asarray(X, dtype=np.float32) - mean) / std).astype(np.float32)


def build_bci_loso_manifests(subjects: np.ndarray, artifacts: np.ndarray | None = None) -> list[dict[str, Any]]:
    """
    Create 9-fold Leave-One-Subject-Out (LOSO) index manifests.
    Fold s holds out subject s (test), uses deterministic subject (s % N) + 1 for val,
    and uses the remaining N-2 subjects strictly for training.
    """
    subj_ids = sorted(int(s) for s in np.unique(subjects))
    n_subj = len(subj_ids)
    folds: list[dict[str, Any]] = []
    for idx_pos, test_subj in enumerate(subj_ids):
        val_subj = subj_ids[(idx_pos + 1) % n_subj]
        train_subjs = [s for s in subj_ids if s not in (test_subj, val_subj)]
        tr_idx = np.where(np.isin(subjects, train_subjs))[0]
        va_idx = np.where(subjects == val_subj)[0]
        te_idx = np.where(subjects == test_subj)[0]
        fold_entry: dict[str, Any] = {
            "fold": idx_pos + 1,
            "test_subject": test_subj,
            "val_subject": val_subj,
            "train_subjects": train_subjs,
            "train_idx": tr_idx.tolist(),
            "val_idx": va_idx.tolist(),
            "test_idx": te_idx.tolist(),
        }
        if artifacts is not None:
            fold_entry["train_clean_idx"] = tr_idx[artifacts[tr_idx] == 0].tolist()
            fold_entry["val_clean_idx"] = va_idx[artifacts[va_idx] == 0].tolist()
            fold_entry["test_clean_idx"] = te_idx[artifacts[te_idx] == 0].tolist()
        folds.append(fold_entry)
    return folds


def build_bci_within_subject_manifests(subjects: np.ndarray, trials_per_run: int = 48) -> list[dict[str, Any]]:
    """
    Create chronological within-subject manifests per subject (Runs 1-4 train, Run 5 val, Run 6 test).
    BCI IV 2a session T contains 6 runs x 48 trials = 288 trials per subject in contiguous order.
    """
    subj_ids = sorted(int(s) for s in np.unique(subjects))
    entries: list[dict[str, Any]] = []
    for subj in subj_ids:
        s_idx = np.where(subjects == subj)[0]
        if len(s_idx) != 6 * trials_per_run:
            raise ValueError(f"Expected {6 * trials_per_run} trials for subject {subj}, got {len(s_idx)}")
        entries.append(
            {
                "subject": subj,
                "train_runs": [1, 2, 3, 4],
                "val_runs": [5],
                "test_runs": [6],
                "train_idx": s_idx[: 4 * trials_per_run].tolist(),
                "val_idx": s_idx[4 * trials_per_run : 5 * trials_per_run].tolist(),
                "test_idx": s_idx[5 * trials_per_run :].tolist(),
            }
        )
    return entries


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
