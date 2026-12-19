"""Leakage-free experimental training and evaluation engine for NEURALIS (E1-E9)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset

from models.bci_iv_2a_model import BCINeuroSwiftModel
from models.neuralis_v2 import NEURALISNet
from models.neuroswift import NeuroSwiftModel
from preprocessing.bci_iv_2a_processor import BCIIV2aProcessor
from preprocessing.eeg_refined import (
    augment_training_trials,
    refine_bandpass,
    sliding_window_crops,
    zscore_per_trial,
)
from preprocessing.leakage_free import apply_channel_scaler, fit_train_channel_scaler
from training.bci_iv_2a_config import BCI_CONFIG
from training.config import CONFIG


def set_reproducible_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    return {
        "accuracy": float(accuracy_score(y_t, y_p) * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_p) * 100.0),
        "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0) * 100.0),
        "weighted_f1": float(f1_score(y_t, y_p, average="weighted", zero_division=0) * 100.0),
        "precision_macro": float(precision_score(y_t, y_p, average="macro", zero_division=0) * 100.0),
        "recall_macro": float(recall_score(y_t, y_p, average="macro", zero_division=0) * 100.0),
        "cohen_kappa": float(cohen_kappa_score(y_t, y_p)),
        "confusion_matrix": confusion_matrix(y_t, y_p, labels=list(range(num_classes))).tolist(),
        "support": int(len(y_t)),
    }


def summarize_runs(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    se = std / np.sqrt(max(len(arr), 1))
    ci95 = float(1.96 * se)
    return {
        "mean": mean,
        "std": std,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95_half_width": ci95,
    }


def measure_cpu_latency(model: nn.Module, in_channels: int, n_times: int = 640, warmup: int = 20, runs: int = 80) -> dict[str, float]:
    model.eval()
    x1 = torch.randn(1, in_channels, n_times)
    x32 = torch.randn(32, in_channels, n_times)
    with torch.no_grad():
        for _ in range(warmup):
            model(x1)
        t1 = []
        for _ in range(runs):
            s = time.perf_counter()
            model(x1)
            t1.append((time.perf_counter() - s) * 1000.0)
        for _ in range(5):
            model(x32)
        t32 = []
        for _ in range(25):
            s = time.perf_counter()
            model(x32)
            t32.append((time.perf_counter() - s) * 1000.0)
    return {
        "b1_mean_ms": float(np.mean(t1)),
        "b1_std_ms": float(np.std(t1)),
        "b32_mean_ms": float(np.mean(t32)),
    }


def build_model_from_spec(spec: dict[str, Any], in_channels: int, num_classes: int) -> nn.Module:
    arch = spec.get("arch", "neuralis_v2")
    if arch == "baseline_pn":
        cfg = dict(CONFIG)
        cfg["dropout_rate"] = spec.get("dropout_rate", 0.5)
        return NeuroSwiftModel(cfg)
    if arch == "baseline_bci":
        cfg = dict(BCI_CONFIG)
        cfg["dropout_rate"] = spec.get("dropout_rate", 0.5)
        return BCINeuroSwiftModel(cfg)
    if arch == "neuralis_v2":
        return NEURALISNet(
            in_channels=in_channels,
            num_classes=num_classes,
            kernel_sizes=spec.get("kernel_sizes", [3, 5, 7]),
            feat_channels=spec.get("feat_channels", 192),
            attention_type=spec.get("attention_type", "eca"),
            use_spatial_refine=spec.get("use_spatial_refine", True),
            use_temporal_attention=spec.get("use_temporal_attention", True),
            pool_mode=spec.get("pool_mode", "mean_logvar"),
            hidden_dim=spec.get("hidden_dim", 128),
            dropout_rate=spec.get("dropout_rate", 0.5),
        )
    raise ValueError(f"Unknown arch: {arch}")


def apply_leak_free_preprocessing(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    spec: dict[str, Any],
    subj_tr: np.ndarray | None = None,
    subj_va: np.ndarray | None = None,
    subj_te: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply preprocessing strictly without test-label or train/test cross-leakage:
    - Optional refined bandpass (trial-wise, zero cross-sample stats)
    - Optional Euclidean Alignment (none | train_ref | unsupervised_target)
    - Optional training-only channel-wise standardization
    """
    X_tr_p = np.asarray(X_tr, dtype=np.float32, copy=True)
    X_va_p = np.asarray(X_va, dtype=np.float32, copy=True)
    X_te_p = np.asarray(X_te, dtype=np.float32, copy=True)

    if spec.get("bandpass_8_30", False):
        X_tr_p = zscore_per_trial(refine_bandpass(X_tr_p, 8.0, 30.0, 160.0))
        X_va_p = zscore_per_trial(refine_bandpass(X_va_p, 8.0, 30.0, 160.0))
        X_te_p = zscore_per_trial(refine_bandpass(X_te_p, 8.0, 30.0, 160.0))

    ea_mode = spec.get("ea_mode", "none")
    if ea_mode == "train_ref":
        # Align each training subject separately; apply average training whitening to val & test (zero target contact)
        if subj_tr is not None:
            align_mats = {
                s: BCIIV2aProcessor.compute_alignment_matrix(X_tr_p[subj_tr == s])
                for s in np.unique(subj_tr)
            }
            W_mean = BCIIV2aProcessor.compute_alignment_matrix(X_tr_p)
            X_tr_p = BCIIV2aProcessor.apply_euclidean_alignment(X_tr_p, subjects=subj_tr, alignment_matrices=align_mats)
        else:
            W_mean = BCIIV2aProcessor.compute_alignment_matrix(X_tr_p)
            X_tr_p = BCIIV2aProcessor.apply_euclidean_alignment(X_tr_p, alignment_matrices=W_mean)
        X_va_p = BCIIV2aProcessor.apply_euclidean_alignment(X_va_p, alignment_matrices=W_mean)
        X_te_p = BCIIV2aProcessor.apply_euclidean_alignment(X_te_p, alignment_matrices=W_mean)
        if spec.get("rezscore_after_ea", True):
            X_tr_p = zscore_per_trial(X_tr_p)
            X_va_p = zscore_per_trial(X_va_p)
            X_te_p = zscore_per_trial(X_te_p)
    elif ea_mode == "unsupervised_target":
        # Standard He & Wu (2020) unsupervised target-subject covariance whitening (zero labels used)
        X_tr_p = BCIIV2aProcessor.apply_euclidean_alignment(X_tr_p, subjects=subj_tr)
        X_va_p = BCIIV2aProcessor.apply_euclidean_alignment(X_va_p, subjects=subj_va)
        X_te_p = BCIIV2aProcessor.apply_euclidean_alignment(X_te_p, subjects=subj_te)
        if spec.get("rezscore_after_ea", True):
            X_tr_p = zscore_per_trial(X_tr_p)
            X_va_p = zscore_per_trial(X_va_p)
            X_te_p = zscore_per_trial(X_te_p)

    if spec.get("train_channel_scaler", False):
        mean, std = fit_train_channel_scaler(X_tr_p)
        X_tr_p = apply_channel_scaler(X_tr_p, mean, std)
        X_va_p = apply_channel_scaler(X_va_p, mean, std)
        X_te_p = apply_channel_scaler(X_te_p, mean, std)

    return X_tr_p, X_va_p, X_te_p


def train_and_evaluate_split(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    in_channels: int,
    num_classes: int,
    spec: dict[str, Any],
    seed: int = 42,
    subj_tr: np.ndarray | None = None,
    subj_va: np.ndarray | None = None,
    subj_te: np.ndarray | None = None,
    save_ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Train one model strictly on training data, select best checkpoint on validation, evaluate on untouched test."""
    set_reproducible_seed(seed)
    t_start = time.perf_counter()

    X_tr_p, X_va_p, X_te_p = apply_leak_free_preprocessing(
        X_tr, X_va, X_te, spec, subj_tr=subj_tr, subj_va=subj_va, subj_te=subj_te
    )
    y_tr_p = np.asarray(y_tr, dtype=np.int64)

    # Training-only augmentations
    if spec.get("use_sliding_window", False) and spec.get("use_aug", False):
        # 2 crops per trial (e.g., 560-sample windows, stride 80) with physiological augmentation on 2nd crop (2x total)
        X_crops, y_crops = sliding_window_crops(
            X_tr_p, y_tr_p,
            window_samples=spec.get("crop_samples", 560),
            stride_samples=spec.get("crop_stride", 80),
        )
        # Keep crop 0 clean-cropped and augment every odd-indexed crop (2x total instead of 6x)
        X_aug_only, _ = augment_training_trials(
            X_crops[1::2], y_crops[1::2],
            seed=seed, copies=1,
            noise_std=spec.get("noise_std", 0.03),
            max_shift=spec.get("max_shift", 12),
            channel_drop_prob=spec.get("channel_drop_prob", 0.05),
        )
        n_half = len(X_crops[1::2])
        X_crops[1::2] = X_aug_only[n_half:]  # take the augmented half
        X_tr_p, y_tr_p = X_crops, y_crops
    elif spec.get("use_sliding_window", False):
        X_tr_p, y_tr_p = sliding_window_crops(
            X_tr_p, y_tr_p,
            window_samples=spec.get("crop_samples", 560),
            stride_samples=spec.get("crop_stride", 80),
        )
    elif spec.get("use_aug", False):
        X_tr_p, y_tr_p = augment_training_trials(
            X_tr_p, y_tr_p,
            seed=seed,
            copies=spec.get("aug_copies", 1),
            noise_std=spec.get("noise_std", 0.03),
            max_shift=spec.get("max_shift", 12),
            channel_drop_prob=spec.get("channel_drop_prob", 0.05),
        )

    model = build_model_from_spec(spec, in_channels=in_channels, num_classes=num_classes)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    batch_size = int(spec.get("batch_size", 32))
    stochastic_aug = bool(spec.get("use_stochastic_aug", False))
    aug_rng = np.random.default_rng(seed)

    if stochastic_aug:
        # On-the-fly sliding-window random crop + physiological EEG augmentation per epoch (zero dataset inflation)
        crop_len = int(spec.get("crop_samples", 560))
        stride = int(spec.get("crop_stride", 80))
        max_start = max(0, X_tr_p.shape[-1] - crop_len)
        crop_starts = list(range(0, max_start + 1, stride)) or [0]
    else:
        crop_len = X_tr_p.shape[-1]
        crop_starts = [0]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_p), torch.from_numpy(y_tr_p)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(y_tr_p) > batch_size),
    )
    val_x_t = torch.from_numpy(X_va_p)
    test_x_t = torch.from_numpy(X_te_p)

    lr = float(spec.get("lr", 5e-4))
    wd = float(spec.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    max_epochs = int(spec.get("epochs", 45))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)

    label_smoothing = float(spec.get("label_smoothing", 0.05))
    if spec.get("class_weighted_loss", True):
        counts = np.bincount(y_tr_p, minlength=num_classes).astype(np.float32)
        weights = counts.sum() / (num_classes * np.maximum(counts, 1.0))
        criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights), label_smoothing=label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    best_val_loss = float("inf")
    best_val_bal_acc = -1.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    patience = int(spec.get("patience", 12))
    patience_ctr = 0
    history = {"train_loss": [], "val_loss": [], "val_bal_acc": []}

    for epoch in range(max_epochs):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for bx, by in train_loader:
            if stochastic_aug:
                bx_np = bx.numpy()
                st = int(aug_rng.choice(crop_starts))
                bx_np = bx_np[:, :, st : st + crop_len].copy()
                if aug_rng.random() < 0.7:
                    bx_np += aug_rng.normal(0.0, float(spec.get("noise_std", 0.025)), size=bx_np.shape).astype(np.float32)
                if aug_rng.random() < 0.7:
                    scales = aug_rng.uniform(0.92, 1.08, size=(len(bx_np), 1, 1)).astype(np.float32)
                    bx_np *= scales
                if aug_rng.random() < 0.5:
                    sh = int(aug_rng.integers(-8, 9))
                    bx_np = np.roll(bx_np, sh, axis=-1)
                bx = torch.from_numpy(bx_np)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(by)
            n_seen += len(by)

        scheduler.step()
        train_loss = running_loss / max(n_seen, 1)

        model.eval()
        with torch.no_grad():
            v_logits = model(val_x_t)
            v_loss = float(criterion(v_logits, torch.from_numpy(y_va)).item())
            v_preds = v_logits.argmax(dim=1).numpy()
            v_bal = float(balanced_accuracy_score(y_va, v_preds) * 100.0)

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(v_loss, 5))
        history["val_bal_acc"].append(round(v_bal, 3))

        # Select strictly on validation metric (balanced accuracy tie-broken by validation loss)
        improved = (v_bal > best_val_bal_acc + 1e-4) or (abs(v_bal - best_val_bal_acc) <= 1e-4 and v_loss < best_val_loss)
        if improved:
            best_val_bal_acc = v_bal
            best_val_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                break

    train_time_s = float(time.perf_counter() - t_start)
    model.load_state_dict(best_state)
    model.eval()

    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_ckpt_path)

    # Final evaluation on validation and untouched test
    with torch.no_grad():
        val_logits = model(val_x_t).numpy()
        if (spec.get("use_sliding_window", False) or spec.get("use_stochastic_aug", False)) and spec.get("eval_multi_crop", True):
            # Average probabilities across 3 crops (matching training window) + full trial
            crop_len = int(spec.get("crop_samples", 480))
            stride = int(spec.get("crop_stride", 80))
            test_probs_list = [torch.softmax(model(test_x_t), dim=1).numpy()]
            val_probs_list = [torch.softmax(torch.from_numpy(val_logits), dim=1).numpy()]
            n_t = test_x_t.shape[-1]
            for st in range(0, n_t - crop_len + 1, stride):
                test_probs_list.append(torch.softmax(model(test_x_t[:, :, st : st + crop_len]), dim=1).numpy())
                val_probs_list.append(torch.softmax(model(val_x_t[:, :, st : st + crop_len]), dim=1).numpy())
            val_probs = np.mean(val_probs_list, axis=0)
            test_probs = np.mean(test_probs_list, axis=0)
            val_logits = np.log(np.clip(val_probs, 1e-8, 1.0))
            test_logits = np.log(np.clip(test_probs, 1e-8, 1.0))
        else:
            test_logits = model(test_x_t).numpy()

    val_metrics = compute_metrics(y_va, val_logits.argmax(axis=1), num_classes)
    test_metrics = compute_metrics(y_te, test_logits.argmax(axis=1), num_classes)

    return {
        "seed": seed,
        "params": n_params,
        "epochs_run": len(history["train_loss"]),
        "train_time_s": round(train_time_s, 3),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_logits": val_logits,
        "test_logits": test_logits,
        "history": history,
    }
