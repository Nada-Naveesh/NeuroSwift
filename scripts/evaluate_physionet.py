"""Clean, leakage-free evaluation of final PhysioNet E8/E9 checkpoints on untouched test splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.eeg_refined import refine_bandpass, zscore_per_trial
from training.experiment_runner import build_model_from_spec, compute_metrics, measure_cpu_latency, summarize_runs

E8_PN_SPEC = {
    "arch": "neuralis_v2",
    "kernel_sizes": [3, 7, 15],
    "feat_channels": 120,
    "attention_type": "eca",
    "use_spatial_refine": False,
    "use_temporal_attention": False,
    "pool_mode": "mean_logvar",
    "hidden_dim": 256,
    "dropout_rate": 0.5,
    "crop_samples": 560,
    "crop_stride": 80,
}


def predict_multicrop_logits(
    model: nn.Module,
    x_np: np.ndarray,
    crop_len: int = 560,
    stride: int = 80,
) -> np.ndarray:
    """Reproduce exact training-time multi-crop probability averaging and log-logit mapping."""
    model.eval()
    x_t = torch.from_numpy(x_np.astype(np.float32))
    probs_list = []
    with torch.no_grad():
        probs_list.append(torch.softmax(model(x_t), dim=1).numpy())
        n_t = x_t.shape[-1]
        for st in range(0, n_t - crop_len + 1, stride):
            probs_list.append(torch.softmax(model(x_t[:, :, st : st + crop_len]), dim=1).numpy())
    mean_probs = np.mean(probs_list, axis=0)
    return np.log(np.clip(mean_probs, 1e-8, 1.0)).astype(np.float32)


def preprocess_physionet_eval(x_raw: np.ndarray) -> np.ndarray:
    """Apply strictly trial-wise 8-30 Hz bandpass + per-channel trial z-score (no cross-trial stats)."""
    x = refine_bandpass(x_raw, lowcut=8.0, highcut=30.0, fs=160.0)
    x = zscore_per_trial(x)
    return x.astype(np.float32)


def evaluate_split(
    X_mmap: np.ndarray,
    y: np.ndarray,
    split_seed: int,
    split_entry: dict,
    ckpt_dir: Path,
    n_ensemble: int = 5,
) -> dict:
    """Evaluate saved final models on a single deduplicated outer split's untouched test set."""
    te_idx = split_entry["test_idx"]
    y_te = y[te_idx]
    x_te = preprocess_physionet_eval(np.asarray(X_mmap[te_idx], dtype=np.float32))

    split_ckpt = ckpt_dir / f"split_{split_seed}"
    member_logits = []
    member_single_metrics = []
    for m_idx in range(n_ensemble):
        m_path = split_ckpt / f"model_{m_idx}.pt"
        if not m_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {m_path}")
        model = build_model_from_spec(E8_PN_SPEC, in_channels=64, num_classes=5)
        model.load_state_dict(torch.load(m_path, map_location="cpu", weights_only=True))
        logits = predict_multicrop_logits(
            model,
            x_te,
            crop_len=int(E8_PN_SPEC["crop_samples"]),
            stride=int(E8_PN_SPEC["crop_stride"]),
        )
        member_logits.append(logits)
        member_single_metrics.append(compute_metrics(y_te, logits.argmax(axis=1), num_classes=5))

    # Hard majority vote
    votes = np.stack([z.argmax(axis=1) for z in member_logits], axis=0)
    hard_preds = np.array([np.bincount(votes[:, i], minlength=5).argmax() for i in range(votes.shape[1])])
    hard_metrics = compute_metrics(y_te, hard_preds, num_classes=5)

    # Mean-logit soft vote
    mean_logits = np.mean(member_logits, axis=0)
    soft_preds = mean_logits.argmax(axis=1)
    soft_metrics = compute_metrics(y_te, soft_preds, num_classes=5)

    # Validation-fitted calibrator
    cal_path = split_ckpt / "val_calibrator.pt"
    valcal_metrics = None
    if cal_path.exists():
        cal_blob = torch.load(cal_path, map_location="cpu", weights_only=True)
        cal = nn.Linear(5, 5)
        cal.load_state_dict(cal_blob["linear_state"])
        cal.eval()
        with torch.no_grad():
            cal_logits = cal(torch.from_numpy(mean_logits.astype(np.float32))).numpy()
        valcal_metrics = compute_metrics(y_te, cal_logits.argmax(axis=1), num_classes=5)

    return {
        "split_seed": split_seed,
        "n_test_trials": int(len(te_idx)),
        "single_member_0": member_single_metrics[0],
        "hard_vote": hard_metrics,
        "soft_vote": soft_metrics,
        "val_calibrated": valcal_metrics,
    }


def main() -> None:
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description="Evaluate final PhysioNet E8/E9 checkpoints on untouched test splits.")
    parser.add_argument("--split-seed", type=int, choices=[42, 123, 456], default=None)
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "experiments" / "final_eval_physionet.json")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "reports" / "experiments" / "manifests" / "physionet_manifest.json").read_text(encoding="utf-8"))
    X = np.load(ROOT / "data" / "processed" / "X.npy", mmap_mode="r")
    y = np.load(ROOT / "data" / "processed" / "y.npy")
    ckpt_dir = ROOT / "checkpoints" / "final" / "physionet"

    seeds = [args.split_seed] if args.split_seed is not None else [42, 123, 456]
    per_split = []
    agg_cm_soft = np.zeros((5, 5), dtype=np.int64)
    agg_cm_single = np.zeros((5, 5), dtype=np.int64)

    for s in seeds:
        res = evaluate_split(X, y, s, manifest["splits_by_seed"][str(s)], ckpt_dir, n_ensemble=args.n_ensemble)
        per_split.append(res)
        agg_cm_single += np.asarray(res["single_member_0"]["confusion_matrix"], dtype=np.int64)
        agg_cm_soft += np.asarray(res["soft_vote"]["confusion_matrix"], dtype=np.int64)
        print(
            f"PhysioNet Split {s} ({res['n_test_trials']} untouched trials): "
            f"Single0={res['single_member_0']['accuracy']:.2f}% | "
            f"Hard={res['hard_vote']['accuracy']:.2f}% | "
            f"Soft={res['soft_vote']['accuracy']:.2f}% | "
            f"ValCal={res['val_calibrated']['accuracy']:.2f}%"
        )

    sample_model = build_model_from_spec(E8_PN_SPEC, in_channels=64, num_classes=5)
    n_params = sum(p.numel() for p in sample_model.parameters())
    lat = measure_cpu_latency(sample_model, in_channels=64, n_times=640)

    out = {
        "protocol": "PhysioNet_Deduplicated_Untouched_Test_Eval",
        "params_single": int(n_params),
        "params_ensemble": int(n_params * args.n_ensemble),
        "latency_single_cpu": lat,
        "e8_single_acc": summarize_runs([r["single_member_0"]["accuracy"] for r in per_split]),
        "e8_single_macro_f1": summarize_runs([r["single_member_0"]["macro_f1"] for r in per_split]),
        "e9_hard_acc": summarize_runs([r["hard_vote"]["accuracy"] for r in per_split]),
        "e9_soft_acc": summarize_runs([r["soft_vote"]["accuracy"] for r in per_split]),
        "e9_soft_bal_acc": summarize_runs([r["soft_vote"]["balanced_accuracy"] for r in per_split]),
        "e9_soft_macro_f1": summarize_runs([r["soft_vote"]["macro_f1"] for r in per_split]),
        "e9_soft_kappa": summarize_runs([r["soft_vote"]["cohen_kappa"] for r in per_split]),
        "e9_valcal_acc": summarize_runs([r["val_calibrated"]["accuracy"] for r in per_split if r["val_calibrated"]]),
        "aggregated_confusion_matrix_single": agg_cm_single.tolist(),
        "aggregated_confusion_matrix_soft_ensemble": agg_cm_soft.tolist(),
        "per_split": per_split,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved clean evaluation report -> {args.out}")


if __name__ == "__main__":
    main()
