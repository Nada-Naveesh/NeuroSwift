"""Run controlled ablation experiments E1 through E7 with per-fold resumable caching."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_baseline import (
    run_bci_loso_experiment,
    run_bci_within_subject_experiment,
    run_physionet_experiment,
)

# Shared optimized training parameters for E3..E7
_V2_BASE = {
    "arch": "neuralis_v2",
    "feat_channels": 120,
    "use_spatial_refine": False,
    "pool_mode": "mean_logvar",
    "hidden_dim": 256,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "epochs": 28,
    "patience": 8,
    "label_smoothing": 0.05,
}

EXPERIMENTS = {
    "E1": {
        "description": "Original baseline architecture (NeuroSwiftModel / BCINeuroSwiftModel) on clean splits",
        "pn_spec": {"arch": "baseline_pn", "epochs": 35, "patience": 10, "lr": 5e-4, "label_smoothing": 0.0},
        "bci_spec": {"arch": "baseline_bci", "epochs": 35, "patience": 10, "lr": 5e-4, "label_smoothing": 0.0, "class_weighted_loss": False},
    },
    "E2": {
        "description": "Improved preprocessing (8-30 Hz Butterworth + train-only channel scaler + clean BCI train artifacts)",
        "pn_spec": {"arch": "baseline_pn", "bandpass_8_30": True, "train_channel_scaler": True, "batch_size": 64, "epochs": 28, "patience": 8, "lr": 1e-3, "label_smoothing": 0.0},
        "bci_spec": {"arch": "baseline_bci", "bandpass_8_30": True, "train_channel_scaler": True, "clean_train_artifacts": True, "batch_size": 64, "epochs": 28, "patience": 8, "lr": 1e-3, "label_smoothing": 0.0},
    },
    "E3_single_scale": {
        "description": "Single-scale temporal CNN k=[5] + mean/logvar pooling (no attention)",
        "pn_spec": {**_V2_BASE, "kernel_sizes": [5], "attention_type": "none", "use_temporal_attention": False},
        "bci_spec": {**_V2_BASE, "kernel_sizes": [5], "attention_type": "none", "use_temporal_attention": False},
    },
    "E3": {
        "description": "Multi-scale temporal CNN k=[3,7,15] + mean/logvar pooling (no attention)",
        "pn_spec": {**_V2_BASE, "kernel_sizes": [3, 7, 15], "attention_type": "none", "use_temporal_attention": False},
        "bci_spec": {**_V2_BASE, "kernel_sizes": [3, 7, 15], "attention_type": "none", "use_temporal_attention": False},
    },
    "E4_se": {
        "description": "Channel attention ablation: SEBlock (r=16) on E3 backbone",
        "pn_spec": {**_V2_BASE, "kernel_sizes": [3, 7, 15], "attention_type": "se", "use_temporal_attention": False},
        "bci_spec": {**_V2_BASE, "kernel_sizes": [3, 7, 15], "attention_type": "se", "use_temporal_attention": False},
    },
    "E4": {
        "description": "Channel attention ablation: ECABlock (gamma=2, b=1) on E3 backbone",
        "pn_spec": {**_V2_BASE, "kernel_sizes": [3, 7, 15], "attention_type": "eca", "use_temporal_attention": False},
        "bci_spec": {**_V2_BASE, "kernel_sizes": [3, 7, 15], "attention_type": "eca", "use_temporal_attention": False},
    },
    "E5": {
        "description": "Temporal attention added on top of E4 (MultiScale + ECA + TemporalAttentionBlock)",
        "pn_spec": {**_V2_BASE, "kernel_sizes": [3, 7, 15], "attention_type": "eca", "use_temporal_attention": True},
        "bci_spec": {**_V2_BASE, "kernel_sizes": [3, 7, 15], "attention_type": "eca", "use_temporal_attention": True},
    },
    "E6": {
        "description": "EEG training-only augmentation (stochastic sliding-window 560-sample crops + jitter/scale/shift) on E4",
        "pn_spec": {**_V2_BASE, "kernel_sizes": [3, 7, 15], "attention_type": "eca", "use_temporal_attention": False, "use_stochastic_aug": True, "crop_samples": 560, "crop_stride": 80, "eval_multi_crop": True},
        "bci_spec": {**_V2_BASE, "kernel_sizes": [3, 7, 15], "attention_type": "eca", "use_temporal_attention": False, "use_stochastic_aug": True, "crop_samples": 560, "crop_stride": 80, "eval_multi_crop": True},
    },
    "E7_trainref": {
        "description": "Euclidean Alignment (training-only mean whitening reference, zero test covariance access) on E4 BCI",
        "pn_spec": None,
        "bci_spec": {**_V2_BASE, "kernel_sizes": [3, 7, 15], "attention_type": "eca", "use_temporal_attention": False, "ea_mode": "train_ref"},
    },
    "E7": {
        "description": "Euclidean Alignment (unsupervised per-subject covariance whitening, label-free, He & Wu 2020) on E4 BCI",
        "pn_spec": None,
        "bci_spec": {**_V2_BASE, "kernel_sizes": [3, 7, 15], "attention_type": "eca", "use_temporal_attention": False, "ea_mode": "unsupervised_target"},
    },
}


def run_one(exp_id: str, force: bool = False, skip_bci_loso: bool = False) -> dict:
    folder_name = "E1_baseline" if exp_id == "E1" else exp_id
    exp_dir = ROOT / "reports" / "experiments" / folder_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_path = exp_dir / "summary.json"
    if summary_path.exists() and not force:
        print(f"[{exp_id}] Loaded cached {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    cfg = EXPERIMENTS[exp_id]
    print(f"\n{'='*70}\nRunning {exp_id}: {cfg['description']}\n{'='*70}", flush=True)
    out = {"experiment": exp_id, "description": cfg["description"], "config": cfg}
    if cfg["pn_spec"] is not None:
        out["physionet"] = run_physionet_experiment(cfg["pn_spec"], exp_dir, save_ckpts=False)
        print(f"  => PhysioNet Test Acc: {out['physionet']['test_accuracy']['mean']:.2f}±{out['physionet']['test_accuracy']['std']:.2f}% (Val Bal: {out['physionet']['val_balanced_accuracy']['mean']:.2f}%)", flush=True)
    if cfg["bci_spec"] is not None:
        if not skip_bci_loso:
            out["bci_loso"] = run_bci_loso_experiment(cfg["bci_spec"], exp_dir, save_ckpts=False)
            print(f"  => BCI LOSO Test Acc:  {out['bci_loso']['test_accuracy']['mean']:.2f}±{out['bci_loso']['test_accuracy']['std']:.2f}% (Val Bal: {out['bci_loso']['val_balanced_accuracy']['mean']:.2f}%)", flush=True)
        if not exp_id.startswith("E7"):
            out["bci_within_subject"] = run_bci_within_subject_experiment(cfg["bci_spec"], exp_dir, save_ckpts=False)
            print(f"  => BCI Within Test Acc:{out['bci_within_subject']['test_accuracy']['mean']:.2f}±{out['bci_within_subject']['test_accuracy']['std']:.2f}% (Val Bal: {out['bci_within_subject']['val_balanced_accuracy']['mean']:.2f}%)", flush=True)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def main() -> None:
    torch.set_num_threads(8)
    parser = argparse.ArgumentParser(description="Run NEURALIS controlled ablations.")
    parser.add_argument("--exps", nargs="+", default=list(EXPERIMENTS.keys()))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-bci-loso", action="store_true")
    args = parser.parse_args()

    for exp_id in args.exps:
        if exp_id not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment: {exp_id}")
        run_one(exp_id, force=args.force, skip_bci_loso=args.skip_bci_loso)


if __name__ == "__main__":
    main()
