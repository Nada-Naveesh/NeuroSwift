"""Unit tests for Phase 3 BCI T->E alignment and within-class S&R augmentation."""

from __future__ import annotations

import numpy as np

from training.phase3_bci_runner import apply_subject_te_alignment, augment_sr_batch


def test_te_alignment_modes_preserve_shapes_and_no_nan():
    rng = np.random.default_rng(1)
    x_tr = rng.normal(size=(16, 9, 22, 100)).astype(np.float32)
    x_va = rng.normal(size=(4, 9, 22, 100)).astype(np.float32)
    x_te = rng.normal(size=(12, 9, 22, 100)).astype(np.float32)

    for ea in ("none", "train_only_ref", "unsupervised_te"):
        for norm in ("per_trial", "train_channel"):
            xt, xv, xe = apply_subject_te_alignment(x_tr, x_va, x_te, ea_mode=ea, norm_mode=norm)
            assert xt.shape == x_tr.shape
            assert xv.shape == x_va.shape
            assert xe.shape == x_te.shape
            assert np.isfinite(xt).all() and np.isfinite(xv).all() and np.isfinite(xe).all()


def test_sr_augmentation_strictly_within_class():
    rng = np.random.default_rng(2)
    x = np.zeros((8, 9, 22, 160), dtype=np.float32)
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    # Stamp class identifier onto segment baselines
    for i, c in enumerate(y):
        x[i] = float(c * 100)
    aug = augment_sr_batch(x, y, rng, n_segs=8, noise_std=0.0)
    # Since all samples of class c equal c*100 and only same-class donors mix, class distance must stay ~0*100..3*100
    for i, c in enumerate(y):
        mean_val = float(aug[i].mean())
        assert abs(mean_val - c * 100) <= 0.15 * max(c * 100, 1.0)
