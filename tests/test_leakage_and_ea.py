"""Tests for Stage 2 leakage prevention, deduplication, split manifests, and Euclidean Alignment."""

from __future__ import annotations

import numpy as np

from preprocessing.bci_iv_2a_processor import BCIIV2aProcessor
from preprocessing.leakage_free import (
    apply_channel_scaler,
    build_bci_loso_manifests,
    build_bci_within_subject_manifests,
    deduplicate_indices,
    fit_train_channel_scaler,
    stratified_dedup_split,
    verify_zero_hash_overlap,
)


def test_dedup_and_zero_overlap() -> None:
    rng = np.random.default_rng(7)
    unique_X = rng.normal(0, 1, size=(60, 8, 64)).astype(np.float32)
    unique_y = np.repeat(np.arange(5), 12)
    # Introduce 20 intentional duplicates
    X = np.concatenate([unique_X, unique_X[:20]], axis=0)
    y = np.concatenate([unique_y, unique_y[:20]], axis=0)

    uniq_idx, summary = deduplicate_indices(X)
    assert summary["unique_trials"] == 60
    assert summary["duplicates_removed"] == 20

    sp = stratified_dedup_split(uniq_idx, y, val_ratio=0.15, test_ratio=0.15, seed=42)
    assert verify_zero_hash_overlap(X, sp)


def test_train_only_channel_scaler() -> None:
    rng = np.random.default_rng(1)
    X_tr = rng.normal(5.0, 2.0, size=(30, 6, 100)).astype(np.float32)
    X_te = rng.normal(50.0, 10.0, size=(10, 6, 100)).astype(np.float32)
    mean, std = fit_train_channel_scaler(X_tr)
    X_tr_n = apply_channel_scaler(X_tr, mean, std)
    X_te_n = apply_channel_scaler(X_te, mean, std)
    # Training data centered near 0; test data NOT centered near 0 because scaler used train stats only
    assert abs(float(X_tr_n.mean())) < 0.05
    assert float(X_te_n.mean()) > 10.0


def test_euclidean_alignment_whitening() -> None:
    rng = np.random.default_rng(12)
    # Anisotropic correlated subject trials
    mix = rng.normal(0, 1, size=(22, 22))
    X_raw = np.einsum("cd,ndt->nct", mix, rng.normal(0, 1, size=(40, 22, 160))).astype(np.float32)
    subjects = np.array([1] * 20 + [2] * 20)

    X_ea = BCIIV2aProcessor.apply_euclidean_alignment(X_raw, subjects=subjects)
    assert X_ea.shape == X_raw.shape
    assert np.isfinite(X_ea).all()

    # Verify Subject 1 aligned mean covariance approaches I_22
    s1 = X_ea[:20].astype(np.float64)
    cov1 = np.mean(np.einsum("nct,ndt->ncd", s1, s1) / 160.0, axis=0)
    assert np.allclose(cov1, np.eye(22), atol=1e-2)


def test_loso_and_within_subject_manifests() -> None:
    subjects = np.repeat(np.arange(1, 10), 288)
    folds = build_bci_loso_manifests(subjects)
    assert len(folds) == 9
    for f in folds:
        tr, va, te = set(f["train_idx"]), set(f["val_idx"]), set(f["test_idx"])
        assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0
        assert len(te) == 288 and len(va) == 288 and len(tr) == 2016

    ws = build_bci_within_subject_manifests(subjects, trials_per_run=48)
    assert len(ws) == 9
    for entry in ws:
        assert len(entry["train_idx"]) == 192
        assert len(entry["val_idx"]) == 48
        assert len(entry["test_idx"]) == 48
        assert max(entry["train_idx"]) < min(entry["val_idx"])
        assert max(entry["val_idx"]) < min(entry["test_idx"])
