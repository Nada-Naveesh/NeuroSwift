"""Phase 3 Baseline & Literature Reference Architectures for Motor Imagery EEG Comparison."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.attention import ECABlock


class _Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, : -self.chomp_size] if self.chomp_size > 0 else x


class TCNResidualBlock(nn.Module):
    """Causal dilated residual 1D block used in EEG-TCNet, ATCNet, and NEURALIS TCN ablations."""

    def __init__(self, n_inputs: int, n_outputs: int, kernel_size: int = 4, dilation: int = 1, dropout: float = 0.3):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(n_inputs, n_outputs, kernel_size, padding=pad, dilation=dilation, bias=False),
            _Chomp1d(pad),
            nn.BatchNorm1d(n_outputs),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Conv1d(n_outputs, n_outputs, kernel_size, padding=pad, dilation=dilation, bias=False),
            _Chomp1d(pad),
            nn.BatchNorm1d(n_outputs),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(self.net(x) + res)


class _MaxNormLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, max_norm: float = 0.25):
        super().__init__(in_features, out_features)
        self.max_norm = max_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.max_norm is not None:
            with torch.no_grad():
                norms = self.weight.norm(2, dim=1, keepdim=True).clamp(min=1e-8)
                scale = (norms.clamp(max=self.max_norm) / norms)
                self.weight.mul_(scale)
        return super().forward(x)


class EEGNetBaseline(nn.Module):
    """EEGNet-8,2 (Lawhern et al., J. Neural Eng. 2018)."""

    def __init__(self, in_channels: int = 22, num_classes: int = 4, n_times: int = 1000, F1: int = 8, D: int = 2, F2: int = 16, kern_len: int = 64, dropout: float = 0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern_len), padding=(0, kern_len // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (in_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, in_channels, n_times)
            feat_dim = self.block2(self.block1(dummy)).numel()
        self.head = _MaxNormLinear(feat_dim, num_classes, max_norm=0.25)

    def _to_4d(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :1] if x.ndim == 4 else x.unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block2(self.block1(self._to_4d(x)))
        return self.head(h.flatten(1))


class ShallowConvNetBaseline(nn.Module):
    """ShallowConvNet (Schirrmeister et al., Hum. Brain Mapp. 2017)."""

    def __init__(self, in_channels: int = 22, num_classes: int = 4, n_times: int = 1000, n_filters: int = 40, dropout: float = 0.5):
        super().__init__()
        self.temp = nn.Conv2d(1, n_filters, (1, 25), bias=True)
        self.spat = nn.Conv2d(n_filters, n_filters, (in_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters, momentum=0.1)
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.drop = nn.Dropout(dropout)
        with torch.no_grad():
            d = self.pool(self.bn(self.spat(self.temp(torch.zeros(1, 1, in_channels, n_times)))))
            feat_dim = d.numel()
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x[:, :1] if x.ndim == 4 else x.unsqueeze(1)
        h = self.bn(self.spat(self.temp(h)))
        h = torch.square(h)
        h = self.pool(h)
        h = torch.log(torch.clamp(h, min=1e-6))
        return self.head(self.drop(h.flatten(1)))


class DeepConvNetBaseline(nn.Module):
    """DeepConvNet (Schirrmeister et al., Hum. Brain Mapp. 2017)."""

    def __init__(self, in_channels: int = 22, num_classes: int = 4, n_times: int = 1000, dropout: float = 0.5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 25, (1, 10), bias=True),
            nn.Conv2d(25, 25, (in_channels, 1), bias=False),
            nn.BatchNorm2d(25),
            nn.ELU(),
            nn.MaxPool2d((1, 3), stride=(1, 3)),
        )
        blocks = []
        in_c = 25
        for out_c in (50, 100, 200):
            blocks.extend([
                nn.Dropout(dropout),
                nn.Conv2d(in_c, out_c, (1, 10), bias=False),
                nn.BatchNorm2d(out_c),
                nn.ELU(),
                nn.MaxPool2d((1, 3), stride=(1, 3)),
            ])
            in_c = out_c
        self.blocks = nn.Sequential(*blocks)
        with torch.no_grad():
            feat_dim = self.blocks(self.stem(torch.zeros(1, 1, in_channels, n_times))).numel()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x[:, :1] if x.ndim == 4 else x.unsqueeze(1)
        return self.head(self.blocks(self.stem(h)).flatten(1))


class FBCNetBaseline(nn.Module):
    """FBCNet: Multi-View Filter-Bank + Variance Pooling CNN (Mane et al., 2021)."""

    def __init__(self, in_channels: int = 22, num_classes: int = 4, n_bands: int = 9, m: int = 32, n_windows: int = 4, dropout: float = 0.5):
        super().__init__()
        self.n_bands = n_bands
        self.in_channels = in_channels
        self.n_windows = n_windows
        self.scb = nn.Sequential(
            nn.Conv1d(n_bands * in_channels, n_bands * m, kernel_size=1, groups=n_bands, bias=False),
            nn.BatchNorm1d(n_bands * m),
            nn.SiLU(),
        )
        self.drop = nn.Dropout(dropout)
        self.head = _MaxNormLinear(n_bands * m * n_windows, num_classes, max_norm=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1).repeat(1, self.n_bands, 1, 1)
        bsz, nb, ch, t_len = x.shape
        h = self.scb(x.reshape(bsz, nb * ch, t_len))  # (B, n_bands*m, T)
        B, C, T = h.shape
        seg = T // self.n_windows
        h = h[:, :, : seg * self.n_windows].reshape(B, C, self.n_windows, seg)
        var = torch.log(torch.clamp(h.var(dim=-1, unbiased=False), min=1e-6))  # (B, C, n_windows)
        return self.head(self.drop(var.flatten(1)))


class EEGTCNetBaseline(nn.Module):
    """EEG-TCNet (Ingolfsson et al., IEEE SMC 2020)."""

    def __init__(self, in_channels: int = 22, num_classes: int = 4, F1: int = 8, D: int = 2, F2: int = 16, dropout: float = 0.3):
        super().__init__()
        self.eegnet_stem = nn.Sequential(
            nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (in_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        self.tcn = nn.Sequential(
            TCNResidualBlock(F2, 16, kernel_size=4, dilation=1, dropout=dropout),
            TCNResidualBlock(16, 16, kernel_size=4, dilation=2, dropout=dropout),
        )
        self.head = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x[:, :1] if x.ndim == 4 else x.unsqueeze(1)
        h = self.eegnet_stem(h).squeeze(2)  # (B, F2, T')
        h = self.tcn(h)
        return self.head(h[:, :, -1])


class ATCNetBaseline(nn.Module):
    """ATCNet: Attention + Temporal Convolutional Network (Altaheri et al., IEEE TII 2022)."""

    def __init__(self, in_channels: int = 22, num_classes: int = 4, F1: int = 16, D: int = 2, n_windows: int = 5, dropout: float = 0.3):
        super().__init__()
        F2 = F1 * D
        self.n_windows = n_windows
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F2, (in_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
            nn.Conv2d(F2, F2, (1, 16), padding=(0, 8), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 7)),
            nn.Dropout(dropout),
        )
        self.attn = nn.MultiheadAttention(embed_dim=F2, num_heads=2, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(F2)
        self.tcn = nn.Sequential(
            TCNResidualBlock(F2, 32, kernel_size=4, dilation=1, dropout=dropout),
            TCNResidualBlock(32, 32, kernel_size=4, dilation=2, dropout=dropout),
        )
        self.heads = nn.ModuleList([_MaxNormLinear(32, num_classes, max_norm=0.25) for _ in range(n_windows)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x[:, :1] if x.ndim == 4 else x.unsqueeze(1)
        feat = self.conv_block(h).squeeze(2).transpose(1, 2)  # (B, T', F2)
        T = feat.shape[1]
        win_len = max(T - self.n_windows + 1, 1)
        logits_sum = 0.0
        for w in range(self.n_windows):
            st = min(w, max(T - win_len, 0))
            sub = feat[:, st : st + win_len, :]
            attn_out, _ = self.attn(sub, sub, sub)
            sub_norm = self.norm(sub + attn_out).transpose(1, 2)  # (B, F2, L)
            tcn_out = self.tcn(sub_norm)[:, :, -1]
            logits_sum = logits_sum + self.heads[w](tcn_out)
        return logits_sum / float(self.n_windows)


class EEGConformerBaseline(nn.Module):
    """EEG Conformer: Patch Embedding + Transformer Self-Attention (Song et al., IEEE TNSRE 2023)."""

    def __init__(self, in_channels: int = 22, num_classes: int = 4, emb_dim: int = 40, n_layers: int = 3, n_heads: int = 4, dropout: float = 0.5):
        super().__init__()
        self.patch = nn.Sequential(
            nn.Conv2d(1, emb_dim, (1, 25), bias=False),
            nn.Conv2d(emb_dim, emb_dim, (in_channels, 1), bias=False),
            nn.BatchNorm2d(emb_dim),
            nn.ELU(),
            nn.AvgPool2d((1, 75), stride=(1, 15)),
            nn.Dropout(dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=n_heads, dim_feedforward=emb_dim * 4,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(emb_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(emb_dim * 2, 128),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x[:, :1] if x.ndim == 4 else x.unsqueeze(1)
        tokens = self.patch(h).squeeze(2).transpose(1, 2)  # (B, S, emb_dim)
        z = self.transformer(tokens)
        pooled = torch.cat([z.mean(dim=1), torch.log(torch.clamp(z.var(dim=1, unbiased=False), min=1e-6))], dim=-1)
        return self.head(pooled)


class MSSTNetReconstructed(nn.Module):
    """
    Faithful architectural reconstruction of MSSTNet (Lian et al., Brain Sci. 2025, 15(8), 877).
    Implements 4 complementary depthwise-separable branches over 2D temporal EEG and
    spectral filter-bank power representations: (1) Spatial, (2) Spectral,
    (3) Spatial-Spectral Joint, and (4) Temporal Dynamic branch.
    """

    def __init__(self, in_channels: int = 22, num_classes: int = 4, n_bands: int = 9, feat_dim: int = 32, dropout: float = 0.5):
        super().__init__()
        self.n_bands = n_bands
        # Branch 1: Spatial depthwise branch across C electrodes
        self.spatial_branch = nn.Sequential(
            nn.Conv2d(1, feat_dim, (in_channels, 1), bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.ELU(),
            nn.Conv2d(feat_dim, feat_dim, (1, 15), padding=(0, 7), groups=feat_dim, bias=False),
            nn.Conv2d(feat_dim, feat_dim, 1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.ELU(),
        )
        # Branch 2: Spectral branch over filter-bank log-power per channel -> (B, n_bands, C)
        self.spectral_branch = nn.Sequential(
            nn.Conv1d(n_bands, feat_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.ELU(),
            nn.Conv1d(feat_dim, feat_dim, kernel_size=3, padding=1, groups=feat_dim, bias=False),
            nn.Conv1d(feat_dim, feat_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.ELU(),
        )
        # Branch 3: Spatial-Spectral Joint depthwise branch over (n_bands, C, T)
        self.joint_branch = nn.Sequential(
            nn.Conv1d(n_bands * in_channels, n_bands * 4, kernel_size=1, groups=n_bands, bias=False),
            nn.BatchNorm1d(n_bands * 4),
            nn.ELU(),
            nn.Conv1d(n_bands * 4, feat_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.ELU(),
        )
        # Branch 4: Temporal Dynamic multi-scale separable branch
        self.temp_k5 = nn.Conv1d(in_channels, feat_dim // 2, kernel_size=5, padding=2, bias=False)
        self.temp_k15 = nn.Conv1d(in_channels, feat_dim // 2, kernel_size=15, padding=7, bias=False)
        self.temp_bn = nn.Sequential(nn.BatchNorm1d(feat_dim), nn.ELU(), ECABlock(feat_dim))

        total_dim = feat_dim * 4
        self.classifier = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Dropout(dropout),
            nn.Linear(total_dim, 128),
            nn.ELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            # x: (B, n_bands, C, T); broad signal approximated by mean across bands
            x_fb = x
            x_broad = x.mean(dim=1)
        else:
            x_broad = x
            x_fb = x.unsqueeze(1).repeat(1, self.n_bands, 1, 1)

        # 1. Spatial branch
        s_feat = self.spatial_branch(x_broad.unsqueeze(1)).squeeze(2)
        f_spat = torch.log(torch.clamp(s_feat.var(dim=-1, unbiased=False), min=1e-6))

        # 2. Spectral PSD-tensor branch
        psd = torch.log(torch.clamp(x_fb.var(dim=-1, unbiased=False), min=1e-6))  # (B, n_bands, C)
        f_spec = self.spectral_branch(psd).mean(dim=-1)

        # 3. Spatial-spectral joint branch
        j_feat = self.joint_branch(x_fb.reshape(x_fb.shape[0], -1, x_fb.shape[-1]))
        f_joint = torch.log(torch.clamp(j_feat.var(dim=-1, unbiased=False), min=1e-6))

        # 4. Temporal dynamic branch
        t_feat = self.temp_bn(torch.cat([self.temp_k5(x_broad), self.temp_k15(x_broad)], dim=1))
        f_temp = torch.log(torch.clamp(t_feat.var(dim=-1, unbiased=False), min=1e-6))

        fused = torch.cat([f_spat, f_spec, f_joint, f_temp], dim=-1)
        return self.classifier(fused)


class CTNetBaseline(nn.Module):
    """
    CTNet: Convolutional Transformer Network for EEG Motor Imagery (Zhao et al., Sci. Rep. 2024).
    Global defaults: F1=8, D=2, F2=16, Kc1=64, Kc2=16, P1=8, P2=8, heads=2, depth=6.
    """

    def __init__(
        self,
        in_channels: int = 22,
        num_classes: int = 4,
        n_times: int = 1000,
        F1: int = 8,
        D: int = 2,
        Kc1: int = 64,
        Kc2: int = 16,
        P1: int = 8,
        P2: int = 8,
        heads: int = 2,
        depth: int = 6,
        dropout: float = 0.5,
    ):
        super().__init__()
        F2 = F1 * D
        self.patch_conv = nn.Sequential(
            nn.Conv2d(1, F1, (1, Kc1), padding=(0, Kc1 // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F2, (in_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, P1)),
            nn.Dropout(dropout),
            nn.Conv2d(F2, F2, (1, Kc2), padding=(0, Kc2 // 2), groups=F2, bias=False),
            nn.Conv2d(F2, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, P2)),
            nn.Dropout(dropout * 0.5),
        )
        n_tokens = max(n_times // (P1 * P2), 1)
        self.pos_emb = nn.Parameter(torch.zeros(1, n_tokens, F2))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=F2,
            nhead=heads,
            dim_feedforward=F2 * 4,
            dropout=dropout * 0.5,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm = nn.LayerNorm(F2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            _MaxNormLinear(F2 * n_tokens, num_classes, max_norm=0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x[:, :1] if x.ndim == 4 else x.unsqueeze(1)
        tokens = self.patch_conv(h).squeeze(2).transpose(1, 2)  # (B, S, F2)
        s_len = tokens.shape[1]
        if s_len == self.pos_emb.shape[1]:
            tok_pos = tokens + self.pos_emb
        else:
            pos = nn.functional.interpolate(self.pos_emb.transpose(1, 2), size=s_len, mode="linear", align_corners=False).transpose(1, 2)
            tok_pos = tokens + pos
        z = self.norm(tokens + self.transformer(tok_pos))
        return self.classifier(z)
