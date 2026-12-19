"""Configurable NEURALIS architecture for controlled ablations (E1-E9)."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.attention import ECABlock, SEBlock, TemporalAttentionBlock
from models.multiscale import MultiScaleCNN


class NEURALISNet(nn.Module):
    """
    NEURALIS Multi-Scale 1D-CNN with configurable temporal kernels,
    channel attention (none/SE/ECA), temporal attention, and band-energy (mean + log-var) pooling.
    """

    def __init__(
        self,
        in_channels: int = 64,
        num_classes: int = 5,
        kernel_sizes: list[int] | None = None,
        feat_channels: int = 120,
        attention_type: str = "eca",
        use_spatial_refine: bool = False,
        use_temporal_attention: bool = True,
        pool_mode: str = "mean_logvar",
        hidden_dim: int = 128,
        dropout_rate: float = 0.5,
    ) -> None:
        super().__init__()
        kernel_sizes = kernel_sizes or [3, 7, 15]
        self.pool_mode = pool_mode
        self.use_spatial_refine = use_spatial_refine
        self.use_temporal_attention = use_temporal_attention

        self.multiscale = MultiScaleCNN(
            in_channels=in_channels,
            out_channels=feat_channels,
            kernel_sizes=kernel_sizes,
        )

        if use_spatial_refine:
            self.refine: nn.Module = nn.Sequential(
                nn.AvgPool1d(kernel_size=4, stride=4),
                nn.Conv1d(feat_channels, feat_channels, kernel_size=7, padding=3, groups=feat_channels, bias=False),
                nn.Conv1d(feat_channels, feat_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(feat_channels),
                nn.ELU(),
            )
        else:
            self.refine = nn.Identity()

        attn_key = attention_type.lower()
        if attn_key == "eca":
            self.channel_attn: nn.Module = ECABlock(channels=feat_channels, gamma=2, b=1)
        elif attn_key == "se":
            self.channel_attn = SEBlock(channels=feat_channels, reduction=16)
        elif attn_key == "none":
            self.channel_attn = nn.Identity()
        else:
            raise ValueError(f"Unknown attention_type: {attention_type}")

        self.temp_attn: nn.Module = TemporalAttentionBlock(kernel_size=7) if use_temporal_attention else nn.Identity()

        in_fc = feat_channels * 2 if pool_mode == "mean_logvar" else feat_channels
        self.classifier = nn.Sequential(
            nn.Linear(in_fc, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.multiscale(x)
        x = self.refine(x)
        x = self.channel_attn(x)
        x = self.temp_attn(x)

        if self.pool_mode == "mean_logvar":
            mu = x.mean(dim=-1)
            logvar = torch.log(torch.clamp(x.var(dim=-1, unbiased=False), min=1e-6))
            feat = torch.cat([mu, logvar], dim=-1)
        else:
            feat = x.mean(dim=-1)

        return self.classifier(feat)

    @torch.inference_mode()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.softmax(self.forward(x), dim=-1)
