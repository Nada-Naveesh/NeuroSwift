"""Unit tests for Phase 3 filter-bank preprocessing, literature baselines, and FB_NEURALISNet ablations."""

from __future__ import annotations

import numpy as np
import torch

from models.neuralis_fb import FB_NEURALISNet
from models.phase3_baselines import (
    ATCNetBaseline,
    CTNetBaseline,
    DeepConvNetBaseline,
    EEGConformerBaseline,
    EEGNetBaseline,
    EEGTCNetBaseline,
    FBCNetBaseline,
    MSSTNetReconstructed,
    ShallowConvNetBaseline,
)
from preprocessing.filter_bank import apply_ea_transform, compute_euclid_alignment_matrix, filter_bank_decompose, zscore_filter_bank


def test_filter_bank_and_ea_shapes():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(6, 22, 1125)).astype(np.float32)
    fb = filter_bank_decompose(x, fs=250.0, bands="bands_9", crop_slice=(125, 1125))
    assert fb.shape == (6, 9, 22, 1000)
    fb_z = zscore_filter_bank(fb)
    assert np.allclose(fb_z.mean(axis=-1), 0.0, atol=1e-4)

    R_inv = compute_euclid_alignment_matrix(x)
    assert R_inv.shape == (22, 22)
    x_ea = apply_ea_transform(x, R_inv)
    assert x_ea.shape == x.shape
    cov = np.mean(np.einsum("nct,ndt->ncd", x_ea, x_ea) / x_ea.shape[-1], axis=0)
    assert np.allclose(cov, np.eye(22), atol=1e-2)


def test_phase3_literature_baselines_forward():
    x3 = torch.randn(3, 22, 1000)
    x4 = torch.randn(3, 9, 22, 1000)
    models_3d = [
        EEGNetBaseline(22, 4, 1000),
        ShallowConvNetBaseline(22, 4, 1000),
        DeepConvNetBaseline(22, 4, 1000),
        EEGTCNetBaseline(22, 4),
        ATCNetBaseline(22, 4),
        EEGConformerBaseline(22, 4),
        CTNetBaseline(22, 4, 1000),
    ]
    for m in models_3d:
        out = m(x3)
        assert out.shape == (3, 4)
        assert torch.isfinite(out).all()

    for m in (FBCNetBaseline(22, 4, n_bands=9), MSSTNetReconstructed(22, 4, n_bands=9)):
        out = m(x4)
        assert out.shape == (3, 4)
        assert torch.isfinite(out).all()


def test_fb_neuralis_ablation_variants():
    x4 = torch.randn(3, 9, 22, 1000)
    configs = [
        dict(use_depthwise_spatial=False, use_multiscale_temporal=False, attn_type="none", use_adaptive_freq_fusion=False),
        dict(use_depthwise_spatial=True, use_multiscale_temporal=True, attn_type="eca", use_adaptive_freq_fusion=True),
        dict(use_depthwise_spatial=True, use_multiscale_temporal=True, attn_type="se", use_temporal_mhsa=True, use_tcn=True),
    ]
    for cfg in configs:
        m = FB_NEURALISNet(in_channels=22, num_classes=4, n_bands=9, **cfg)
        out = m(x4)
        assert out.shape == (3, 4)
        assert torch.isfinite(out).all()
