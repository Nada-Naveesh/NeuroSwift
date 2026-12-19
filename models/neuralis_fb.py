"""Filter-Bank Spatial-Temporal NEURALIS Architecture (Phase 3 — Lightweight Regularized Design)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.attention import ECABlock, SEBlock
from models.phase3_baselines import TCNResidualBlock, _MaxNormLinear


class FB_NEURALISNet(nn.Module):
    """
    Lightweight Filter-Bank Spatial-Temporal NEURALIS Architecture supporting controlled ablations:
      - Filter-bank multi-band inputs (B, n_bands, C, T)
      - Per-band depthwise spatial convolution across electrodes (vectorized 1x1 grouped Conv1d)
      - Lightweight residual Multi-Scale Temporal refinement (k=[3, 7, 15] or skip residual)
      - Efficient Channel Attention (ECA-Net) or SE across spatial-frequency features
      - Optional Temporal Multi-Head Self-Attention (MHSA) & Dilated TCN
      - Adaptive Frequency Fusion over Windowed Log-Variance band-energy descriptors
      - Regularized MaxNorm Linear classification head (or compact bottleneck) preventing 230-trial overfitting
    """

    def __init__(
        self,
        in_channels: int = 22,
        num_classes: int = 4,
        n_bands: int = 9,
        spatial_mult: int = 24,
        kernel_sizes: tuple[int, ...] | list[int] = (3, 7, 15),
        branch_channels: int = 8,
        use_depthwise_spatial: bool = True,
        use_multiscale_temporal: bool = True,
        attn_type: str = "eca",
        use_temporal_mhsa: bool = False,
        mhsa_heads: int = 4,
        use_tcn: bool = False,
        tcn_dilations: tuple[int, ...] = (1, 2),
        use_adaptive_freq_fusion: bool = True,
        n_energy_windows: int = 4,
        temporal_pool: int = 1,
        hidden_dim: int = 0,
        dropout_rate: float = 0.5,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.n_bands = n_bands
        self.spatial_mult = spatial_mult
        self.use_depthwise_spatial = use_depthwise_spatial
        self.use_multiscale_temporal = use_multiscale_temporal
        self.use_temporal_mhsa = use_temporal_mhsa
        self.use_tcn = use_tcn
        self.use_adaptive_freq_fusion = use_adaptive_freq_fusion
        self.n_energy_windows = n_energy_windows
        self.temporal_pool = temporal_pool

        # Stage 1: Depthwise spatial projection across electrodes per frequency band (vectorized grouped Conv1d)
        if use_depthwise_spatial:
            self.spatial_conv = nn.Sequential(
                nn.Conv1d(n_bands * in_channels, n_bands * spatial_mult, kernel_size=1, groups=n_bands, bias=False),
                nn.BatchNorm1d(n_bands * spatial_mult),
                nn.SiLU(),
            )
        else:
            self.spatial_conv = nn.Sequential(
                nn.Conv1d(n_bands, n_bands * spatial_mult, kernel_size=1, groups=n_bands, bias=False),
                nn.BatchNorm1d(n_bands * spatial_mult),
                nn.SiLU(),
            )
        self.pre_ms_pool = nn.AvgPool1d(temporal_pool) if temporal_pool > 1 else nn.Identity()

        # Stage 2: Residual Multi-Scale depthwise temporal refinement (zero BN amplitude erasure)
        in_tot = n_bands * spatial_mult
        if use_multiscale_temporal:
            ks = list(kernel_sizes)
            self.temp_branches = nn.ModuleList([
                nn.Conv1d(in_tot, in_tot, kernel_size=k, padding=k // 2, groups=in_tot, bias=False)
                for k in ks
            ])
            self.ms_alpha = nn.Parameter(torch.full((len(ks),), 0.05))
        else:
            self.temp_branches = nn.ModuleList()

        # Stage 3: Channel Attention
        if attn_type == "eca":
            self.channel_attn: nn.Module = ECABlock(in_tot)
        elif attn_type == "se":
            self.channel_attn = SEBlock(in_tot, reduction=8)
        else:
            self.channel_attn = nn.Identity()

        # Optional Stage 4: Temporal Pooling + MHSA + Dilated TCN
        if use_temporal_mhsa or use_tcn:
            self.seq_pool = nn.AvgPool1d(kernel_size=8, stride=8)
        if use_temporal_mhsa:
            heads = mhsa_heads if in_tot % mhsa_heads == 0 else 2
            self.mhsa = nn.MultiheadAttention(embed_dim=in_tot, num_heads=heads, dropout=dropout_rate * 0.4, batch_first=True)
            self.mhsa_norm = nn.LayerNorm(in_tot)
        if use_tcn:
            self.tcn_blocks = nn.Sequential(*[
                TCNResidualBlock(in_tot, in_tot, kernel_size=4, dilation=d, dropout=dropout_rate * 0.4)
                for d in tcn_dilations
            ])

        # Stage 5: Lightweight Adaptive Frequency Fusion (9-param band weights, avoids overfitting 230 trials)
        if use_adaptive_freq_fusion:
            self.band_logits = nn.Parameter(torch.zeros(n_bands))

        pooled_dim = in_tot * n_energy_windows
        if hidden_dim and hidden_dim > 0:
            self.classifier = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(pooled_dim, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout_rate * 0.5),
                _MaxNormLinear(hidden_dim, num_classes, max_norm=0.5),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Dropout(dropout_rate),
                _MaxNormLinear(pooled_dim, num_classes, max_norm=0.5),
            )

    def _band_energy_pool(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute windowed log-variance band-energy features per band: (B, n_bands * spatial_mult * W).
        """
        bsz, c_tot, t_len = z.shape
        w = self.n_energy_windows
        usable = (t_len // w) * w
        if usable >= w:
            z_seg = z[:, :, :usable].reshape(bsz, c_tot, w, usable // w)
            log_vars = torch.log(torch.clamp(z_seg.var(dim=-1, unbiased=False), min=1e-6))  # (B, C, w)
        else:
            log_vars = torch.log(torch.clamp(z.var(dim=-1, unbiased=False), min=1e-6)).unsqueeze(-1).repeat(1, 1, w)

        feats = log_vars.reshape(bsz, self.n_bands, self.spatial_mult, w)
        if self.use_adaptive_freq_fusion:
            stat_w = F.softmax(self.band_logits, dim=0) * float(self.n_bands)
            feats = feats * stat_w.view(1, self.n_bands, 1, 1)
        # Apply channel attention AFTER log-variance energy extraction so temporal variance is never corrupted
        feats_ch = self.channel_attn(feats.reshape(bsz, c_tot, w))
        return feats_ch.reshape(bsz, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1).repeat(1, self.n_bands, 1, 1)

        if self.use_depthwise_spatial:
            bsz, nb, ch, t_len = x.shape
            h = self.pre_ms_pool(self.spatial_conv(x.reshape(bsz, nb * ch, t_len)))
        else:
            h = self.pre_ms_pool(self.spatial_conv(x.mean(dim=2)))

        if self.use_multiscale_temporal and len(self.temp_branches) > 0:
            ms_res = sum(a * br(h) for a, br in zip(self.ms_alpha, self.temp_branches))
            z = h + ms_res
        else:
            z = h

        if self.use_temporal_mhsa or self.use_tcn:
            z_seq = self.seq_pool(z)
            if self.use_temporal_mhsa:
                zt = z_seq.transpose(1, 2)
                att, _ = self.mhsa(zt, zt, zt)
                z_seq = self.mhsa_norm(zt + att).transpose(1, 2)
            if self.use_tcn:
                z_seq = self.tcn_blocks(z_seq)
            z = z_seq

        pooled = self._band_energy_pool(z)
        return self.classifier(pooled)
