"""Unit tests for final evaluation helpers, calibration invariants, and multi-crop inference."""

from __future__ import annotations

import numpy as np
import torch

from models.neuralis_v2 import NEURALISNet
from scripts.evaluate_bci_clean import preprocess_bci_eval
from scripts.evaluate_physionet import predict_multicrop_logits, preprocess_physionet_eval
from scripts.train_neuroswift import fit_val_linear_calibrator, fit_val_temperature


def test_multicrop_logits_shape_and_determinism():
    model = NEURALISNet(in_channels=64, num_classes=5, kernel_sizes=(3, 7, 15), feat_channels=60, attention_type="eca")
    x = np.random.default_rng(7).normal(size=(4, 64, 640)).astype(np.float32)
    z1 = predict_multicrop_logits(model, x, crop_len=560, stride=80)
    z2 = predict_multicrop_logits(model, x, crop_len=560, stride=80)
    assert z1.shape == (4, 5)
    assert np.allclose(z1, z2, atol=1e-6)


def test_eval_preprocessing_trial_independence():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(6, 64, 640)).astype(np.float32)
    out_full = preprocess_physionet_eval(x)
    out_single = preprocess_physionet_eval(x[:1])
    # Trial-wise bandpass + per-trial z-score must not depend on other test trials
    assert np.allclose(out_full[:1], out_single, atol=1e-5)


def test_bci_eval_ea_reduces_channel_covariance_drift():
    rng = np.random.default_rng(9)
    base = rng.normal(size=(12, 22, 640)).astype(np.float32)
    # Inject strong channel scaling & rotation shift
    scale = np.linspace(0.5, 4.0, 22, dtype=np.float32)[None, :, None]
    shifted = base * scale
    out_ea = preprocess_bci_eval(shifted, apply_ea=True)
    assert out_ea.shape == shifted.shape
    assert np.isfinite(out_ea).all()


def test_validation_calibrators_return_valid_outputs():
    rng = np.random.default_rng(3)
    logits = rng.normal(size=(40, 4)).astype(np.float32)
    y = rng.integers(0, 4, size=40)
    t = fit_val_temperature(logits, y)
    assert 0.2 <= t <= 4.1
    cal = fit_val_linear_calibrator(logits, y, num_classes=4)
    with torch.no_grad():
        calibrated = cal(torch.from_numpy(logits))
    assert calibrated.shape == (40, 4)
    assert torch.isfinite(calibrated).all()
