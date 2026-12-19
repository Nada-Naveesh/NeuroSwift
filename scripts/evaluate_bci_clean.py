"""Clean, leakage-free evaluation of final BCI IV 2a checkpoints (9-fold LOSO + within-subject chronological Run 6)."""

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

from preprocessing.bci_iv_2a_processor import BCIIV2aProcessor
from preprocessing.eeg_refined import refine_bandpass, zscore_per_trial
from scripts.evaluate_physionet import predict_multicrop_logits
from training.experiment_runner import build_model_from_spec, compute_metrics, measure_cpu_latency, summarize_runs

E8_BCI_SPEC = {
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


def preprocess_bci_eval(x_raw: np.ndarray, apply_ea: bool) -> np.ndarray:
    """Apply 8-30 Hz bandpass (at 160 Hz resampled rate), optional unsupervised EA, and per-trial z-score."""
    x = refine_bandpass(x_raw, lowcut=8.0, highcut=30.0, fs=160.0)
    x = zscore_per_trial(x)
    if apply_ea:
        x = BCIIV2aProcessor.apply_euclidean_alignment(x)
        x = zscore_per_trial(x)
    return x.astype(np.float32)


def evaluate_loso(
    X_mmap: np.ndarray,
    y: np.ndarray,
    manifest: dict,
    ckpt_dir: Path,
    n_ensemble: int = 5,
) -> dict:
    """Evaluate 9-fold LOSO checkpoints on each held-out subject."""
    per_subj = []
    agg_cm_single = np.zeros((4, 4), dtype=np.int64)
    agg_cm_soft = np.zeros((4, 4), dtype=np.int64)

    for fold_entry in manifest["loso_folds"]:
        fold_id = int(fold_entry["fold"])
        subj = int(fold_entry["test_subject"])
        te_idx = fold_entry["test_idx"]
        y_te = y[te_idx]
        x_te = preprocess_bci_eval(np.asarray(X_mmap[te_idx], dtype=np.float32), apply_ea=True)

        fold_ckpt = ckpt_dir / f"fold_{fold_id}_subj{subj}"
        member_logits = []
        member_single_metrics = []
        for m_idx in range(n_ensemble):
            m_path = fold_ckpt / f"model_{m_idx}.pt"
            if not m_path.exists():
                raise FileNotFoundError(f"Missing checkpoint: {m_path}")
            model = build_model_from_spec(E8_BCI_SPEC, in_channels=22, num_classes=4)
            model.load_state_dict(torch.load(m_path, map_location="cpu", weights_only=True))
            logits = predict_multicrop_logits(
                model,
                x_te,
                crop_len=int(E8_BCI_SPEC["crop_samples"]),
                stride=int(E8_BCI_SPEC["crop_stride"]),
            )
            member_logits.append(logits)
            member_single_metrics.append(compute_metrics(y_te, logits.argmax(axis=1), num_classes=4))

        votes = np.stack([z.argmax(axis=1) for z in member_logits], axis=0)
        hard_preds = np.array([np.bincount(votes[:, i], minlength=4).argmax() for i in range(votes.shape[1])])
        hard_metrics = compute_metrics(y_te, hard_preds, num_classes=4)

        mean_logits = np.mean(member_logits, axis=0)
        soft_metrics = compute_metrics(y_te, mean_logits.argmax(axis=1), num_classes=4)

        cal_path = fold_ckpt / "val_calibrator.pt"
        valcal_metrics = None
        if cal_path.exists():
            cal_blob = torch.load(cal_path, map_location="cpu", weights_only=True)
            cal = nn.Linear(4, 4)
            cal.load_state_dict(cal_blob["linear_state"])
            cal.eval()
            with torch.no_grad():
                cal_logits = cal(torch.from_numpy(mean_logits.astype(np.float32))).numpy()
            valcal_metrics = compute_metrics(y_te, cal_logits.argmax(axis=1), num_classes=4)

        agg_cm_single += np.asarray(member_single_metrics[0]["confusion_matrix"], dtype=np.int64)
        agg_cm_soft += np.asarray(soft_metrics["confusion_matrix"], dtype=np.int64)
        per_subj.append({
            "fold": fold_id,
            "test_subject": subj,
            "n_test_trials": int(len(te_idx)),
            "single_member_0": member_single_metrics[0],
            "hard_vote": hard_metrics,
            "soft_vote": soft_metrics,
            "val_calibrated": valcal_metrics,
        })
        print(
            f"BCI LOSO Subj A0{subj} ({len(te_idx)} trials): "
            f"Single0={member_single_metrics[0]['accuracy']:.2f}% | "
            f"Hard={hard_metrics['accuracy']:.2f}% | "
            f"Soft={soft_metrics['accuracy']:.2f}% | "
            f"ValCal={valcal_metrics['accuracy']:.2f}%"
        )

    return {
        "protocol": "BCI_IV_2a_9Fold_LOSO_Untouched_Test_Eval",
        "e8_single_acc": summarize_runs([r["single_member_0"]["accuracy"] for r in per_subj]),
        "e8_single_macro_f1": summarize_runs([r["single_member_0"]["macro_f1"] for r in per_subj]),
        "e9_hard_acc": summarize_runs([r["hard_vote"]["accuracy"] for r in per_subj]),
        "e9_soft_acc": summarize_runs([r["soft_vote"]["accuracy"] for r in per_subj]),
        "e9_soft_bal_acc": summarize_runs([r["soft_vote"]["balanced_accuracy"] for r in per_subj]),
        "e9_soft_macro_f1": summarize_runs([r["soft_vote"]["macro_f1"] for r in per_subj]),
        "e9_soft_kappa": summarize_runs([r["soft_vote"]["cohen_kappa"] for r in per_subj]),
        "e9_valcal_acc": summarize_runs([r["val_calibrated"]["accuracy"] for r in per_subj if r["val_calibrated"]]),
        "aggregated_confusion_matrix_single": agg_cm_single.tolist(),
        "aggregated_confusion_matrix_soft_ensemble": agg_cm_soft.tolist(),
        "per_subject": per_subj,
    }


def evaluate_within_subject(X_mmap: np.ndarray, y: np.ndarray, manifest: dict, ckpt_dir: Path) -> dict:
    """Evaluate 9 within-subject chronological Run-6 checkpoints on held-out Run 6."""
    per_subj = []
    agg_cm = np.zeros((4, 4), dtype=np.int64)
    for entry in manifest["within_subject_runs"]:
        subj = int(entry["subject"])
        te_idx = entry["test_idx"]
        y_te = y[te_idx]
        x_te = preprocess_bci_eval(np.asarray(X_mmap[te_idx], dtype=np.float32), apply_ea=False)
        m_path = ckpt_dir / f"subj_{subj}.pt"
        if not m_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {m_path}")
        model = build_model_from_spec(E8_BCI_SPEC, in_channels=22, num_classes=4)
        model.load_state_dict(torch.load(m_path, map_location="cpu", weights_only=True))
        logits = predict_multicrop_logits(
            model,
            x_te,
            crop_len=int(E8_BCI_SPEC["crop_samples"]),
            stride=int(E8_BCI_SPEC["crop_stride"]),
        )
        metrics = compute_metrics(y_te, logits.argmax(axis=1), num_classes=4)
        agg_cm += np.asarray(metrics["confusion_matrix"], dtype=np.int64)
        per_subj.append({"subject": subj, "n_test_trials": int(len(te_idx)), "test_metrics": metrics})
        print(f"BCI Within-Subj A0{subj} Run 6 ({len(te_idx)} trials): Test Acc={metrics['accuracy']:.2f}% | MacroF1={metrics['macro_f1']:.2f}%")

    return {
        "protocol": "BCI_IV_2a_Within_Subject_Chronological_Run6_Untouched_Test_Eval",
        "test_accuracy": summarize_runs([r["test_metrics"]["accuracy"] for r in per_subj]),
        "test_balanced_accuracy": summarize_runs([r["test_metrics"]["balanced_accuracy"] for r in per_subj]),
        "test_macro_f1": summarize_runs([r["test_metrics"]["macro_f1"] for r in per_subj]),
        "test_kappa": summarize_runs([r["test_metrics"]["cohen_kappa"] for r in per_subj]),
        "aggregated_confusion_matrix": agg_cm.tolist(),
        "per_subject": per_subj,
    }


def main() -> None:
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description="Evaluate final BCI IV 2a checkpoints cleanly.")
    parser.add_argument("--mode", choices=["all", "loso", "within_subject"], default="all")
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "experiments" / "final_eval_bci.json")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "reports" / "experiments" / "manifests" / "bci_iv_2a_manifest.json").read_text(encoding="utf-8"))
    X = np.load(ROOT / "data" / "processed_bci" / "X_bci.npy", mmap_mode="r")
    y = np.load(ROOT / "data" / "processed_bci" / "y_bci.npy")

    sample_model = build_model_from_spec(E8_BCI_SPEC, in_channels=22, num_classes=4)
    out = {
        "params_single": int(sum(p.numel() for p in sample_model.parameters())),
        "params_ensemble": int(sum(p.numel() for p in sample_model.parameters()) * args.n_ensemble),
        "latency_single_cpu": measure_cpu_latency(sample_model, in_channels=22, n_times=640),
    }
    if args.mode in ("all", "loso"):
        out["loso"] = evaluate_loso(X, y, manifest, ROOT / "checkpoints" / "final" / "bci_loso", n_ensemble=args.n_ensemble)
    if args.mode in ("all", "within_subject"):
        out["within_subject"] = evaluate_within_subject(X, y, manifest, ROOT / "checkpoints" / "final" / "bci_within_subject")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved clean BCI evaluation report -> {args.out}")


if __name__ == "__main__":
    main()
