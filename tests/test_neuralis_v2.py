"""Unit tests for Stage 3/4 refined preprocessing and NEURALISNet variants."""

from __future__ import annotations

import numpy as np
import torch

from models.attention import TemporalAttentionBlock
from models.neuralis_v2 import NEURALISNet
from preprocessing.eeg_refined import (
    augment_training_trials,
    refine_bandpass,
    sliding_window_crops,
    zscore_per_trial,
)


def test_temporal_attention_shape() -> None:
    ta = TemporalAttentionBlock(kernel_size=7)
    x = torch.randn(4, 192, 40)
    out = ta(x)
    assert out.shape == (4, 192, 40)


def test_neuralis_v2_forward_and_variable_length() -> None:
    for in_ch, n_cls in [(64, 5), (22, 4)]:
        for attn in ["none", "se", "eca"]:
            m = NEURALISNet(in_channels=in_ch, num_classes=n_cls, attention_type=attn)
            m.eval()
            with torch.no_grad():
                out_full = m(torch.randn(2, in_ch, 640))
                out_crop = m(torch.randn(2, in_ch, 480))
            assert out_full.shape == (2, n_cls)
            assert out_crop.shape == (2, n_cls)


def test_refined_preprocessing_and_crops() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, size=(6, 22, 640)).astype(np.float32)
    y = np.array([0, 1, 2, 3, 0, 1], dtype=np.int64)
    Xf = zscore_per_trial(refine_bandpass(X, 8.0, 30.0, 160.0))
    assert Xf.shape == X.shape and np.isfinite(Xf).all()

    Xc, yc = sliding_window_crops(Xf, y, window_samples=480, stride_samples=80)
    assert Xc.shape == (18, 22, 480)
    assert yc.shape == (18,)

    Xa, ya = augment_training_trials(Xf, y, seed=42, copies=1)
    assert Xa.shape == (12, 22, 640)
    assert ya.shape == (12,)
