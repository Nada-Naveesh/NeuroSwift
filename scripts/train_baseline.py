"""Shared protocol runners (PhysioNet 3-seed, BCI 9-fold LOSO, BCI within-subject) with per-fold resumable caching."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.experiment_runner import build_model_from_spec, measure_cpu_latency, summarize_runs, train_and_evaluate_split


def _load_or_run_item(cache_path: Path, fn) -> dict:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    res = fn()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def run_physionet_experiment(spec: dict, exp_dir: Path, seeds: list[int] | None = None, save_ckpts: bool = False) -> dict:
    seeds = seeds or [42, 123, 456]
    manifest = json.loads((ROOT / "reports" / "experiments" / "manifests" / "physionet_manifest.json").read_text(encoding="utf-8"))
    X = np.load(ROOT / "data" / "processed" / "X.npy", mmap_mode="r")
    y = np.load(ROOT / "data" / "processed" / "y.npy")

    seed_results = []
    for s in seeds:
        cache_p = exp_dir / "cache" / f"pn_seed_{s}.json"
        def _run_seed(seed_val=s):
            sp = manifest["splits_by_seed"][str(seed_val)]
            tr_idx, va_idx, te_idx = sp["train_idx"], sp["val_idx"], sp["test_idx"]
            ckpt = (exp_dir / f"pn_seed_{seed_val}.pt") if save_ckpts else None
            r = train_and_evaluate_split(
                X[tr_idx], y[tr_idx],
                X[va_idx], y[va_idx],
                X[te_idx], y[te_idx],
                in_channels=64, num_classes=5, spec=spec, seed=seed_val,
                save_ckpt_path=ckpt,
            )
            print(f"    [PN seed={seed_val}] val_bal={r['val_metrics']['balanced_accuracy']:.2f}% | test_acc={r['test_metrics']['accuracy']:.2f}% ({r['train_time_s']}s)", flush=True)
            return {k: v for k, v in r.items() if k not in ("val_logits", "test_logits")}
        seed_results.append(_load_or_run_item(cache_p, _run_seed))

    lat = measure_cpu_latency(build_model_from_spec(spec, 64, 5), in_channels=64, n_times=640)
    return {
        "protocol": "PhysioNet_Deduplicated_3Seed",
        "seeds": seeds,
        "params": seed_results[0]["params"],
        "latency": lat,
        "val_accuracy": summarize_runs([r["val_metrics"]["accuracy"] for r in seed_results]),
        "val_balanced_accuracy": summarize_runs([r["val_metrics"]["balanced_accuracy"] for r in seed_results]),
        "test_accuracy": summarize_runs([r["test_metrics"]["accuracy"] for r in seed_results]),
        "test_balanced_accuracy": summarize_runs([r["test_metrics"]["balanced_accuracy"] for r in seed_results]),
        "test_macro_f1": summarize_runs([r["test_metrics"]["macro_f1"] for r in seed_results]),
        "test_kappa": summarize_runs([r["test_metrics"]["cohen_kappa"] for r in seed_results]),
        "mean_train_time_s": float(np.mean([r["train_time_s"] for r in seed_results])),
        "per_seed": seed_results,
    }


def run_bci_loso_experiment(spec: dict, exp_dir: Path, seed: int = 42, save_ckpts: bool = False) -> dict:
    manifest = json.loads((ROOT / "reports" / "experiments" / "manifests" / "bci_iv_2a_manifest.json").read_text(encoding="utf-8"))
    X = np.load(ROOT / "data" / "processed_bci" / "X_bci.npy", mmap_mode="r")
    y = np.load(ROOT / "data" / "processed_bci" / "y_bci.npy")
    subjects = np.load(ROOT / "data" / "processed_bci" / "subjects_bci.npy")
    clean_only = bool(spec.get("clean_train_artifacts", False))

    fold_results = []
    for f in manifest["loso_folds"]:
        cache_p = exp_dir / "cache" / f"bci_loso_f{f['fold']}.json"
        def _run_fold(fold_info=f):
            tr_idx = fold_info["train_clean_idx"] if clean_only else fold_info["train_idx"]
            va_idx = fold_info["val_clean_idx"] if clean_only else fold_info["val_idx"]
            te_idx = fold_info["test_idx"]
            ckpt = (exp_dir / f"bci_loso_subj{fold_info['test_subject']}.pt") if save_ckpts else None
            r = train_and_evaluate_split(
                X[tr_idx], y[tr_idx],
                X[va_idx], y[va_idx],
                X[te_idx], y[te_idx],
                in_channels=22, num_classes=4, spec=spec, seed=seed,
                subj_tr=subjects[tr_idx], subj_va=subjects[va_idx], subj_te=subjects[te_idx],
                save_ckpt_path=ckpt,
            )
            print(f"    [BCI LOSO Subj {fold_info['test_subject']}] val_bal={r['val_metrics']['balanced_accuracy']:.2f}% | test_acc={r['test_metrics']['accuracy']:.2f}% ({r['train_time_s']}s)", flush=True)
            return {
                "fold": fold_info["fold"],
                "test_subject": fold_info["test_subject"],
                "val_subject": fold_info["val_subject"],
                **{k: v for k, v in r.items() if k not in ("val_logits", "test_logits")},
            }
        fold_results.append(_load_or_run_item(cache_p, _run_fold))

    lat = measure_cpu_latency(build_model_from_spec(spec, 22, 4), in_channels=22, n_times=640)
    return {
        "protocol": "BCI_IV_2a_9Fold_LOSO",
        "seed": seed,
        "params": fold_results[0]["params"],
        "latency": lat,
        "val_balanced_accuracy": summarize_runs([r["val_metrics"]["balanced_accuracy"] for r in fold_results]),
        "test_accuracy": summarize_runs([r["test_metrics"]["accuracy"] for r in fold_results]),
        "test_balanced_accuracy": summarize_runs([r["test_metrics"]["balanced_accuracy"] for r in fold_results]),
        "test_macro_f1": summarize_runs([r["test_metrics"]["macro_f1"] for r in fold_results]),
        "test_kappa": summarize_runs([r["test_metrics"]["cohen_kappa"] for r in fold_results]),
        "mean_train_time_s": float(np.mean([r["train_time_s"] for r in fold_results])),
        "per_subject": fold_results,
    }


def run_bci_within_subject_experiment(spec: dict, exp_dir: Path, seed: int = 42, save_ckpts: bool = False) -> dict:
    manifest = json.loads((ROOT / "reports" / "experiments" / "manifests" / "bci_iv_2a_manifest.json").read_text(encoding="utf-8"))
    X = np.load(ROOT / "data" / "processed_bci" / "X_bci.npy", mmap_mode="r")
    y = np.load(ROOT / "data" / "processed_bci" / "y_bci.npy")
    artifacts = np.asarray(manifest["artifacts_per_trial"], dtype=np.int64)
    clean_only = bool(spec.get("clean_train_artifacts", False))

    subj_results = []
    for entry in manifest["within_subject_runs"]:
        cache_p = exp_dir / "cache" / f"bci_ws_s{entry['subject']}.json"
        def _run_ws(ent=entry):
            tr_idx = np.asarray(ent["train_idx"], dtype=np.int64)
            va_idx = np.asarray(ent["val_idx"], dtype=np.int64)
            te_idx = np.asarray(ent["test_idx"], dtype=np.int64)
            if clean_only:
                tr_idx = tr_idx[artifacts[tr_idx] == 0]
                va_idx = va_idx[artifacts[va_idx] == 0]
            ckpt = (exp_dir / f"bci_ws_subj{ent['subject']}.pt") if save_ckpts else None
            r = train_and_evaluate_split(
                X[tr_idx], y[tr_idx],
                X[va_idx], y[va_idx],
                X[te_idx], y[te_idx],
                in_channels=22, num_classes=4, spec=spec, seed=seed,
                save_ckpt_path=ckpt,
            )
            print(f"    [BCI WS Subj {ent['subject']}] val_bal={r['val_metrics']['balanced_accuracy']:.2f}% | test_acc={r['test_metrics']['accuracy']:.2f}% ({r['train_time_s']}s)", flush=True)
            return {
                "subject": ent["subject"],
                **{k: v for k, v in r.items() if k not in ("val_logits", "test_logits")},
            }
        subj_results.append(_load_or_run_item(cache_p, _run_ws))

    return {
        "protocol": "BCI_IV_2a_Within_Subject_Chronological_Run6",
        "seed": seed,
        "params": subj_results[0]["params"],
        "val_balanced_accuracy": summarize_runs([r["val_metrics"]["balanced_accuracy"] for r in subj_results]),
        "test_accuracy": summarize_runs([r["test_metrics"]["accuracy"] for r in subj_results]),
        "test_balanced_accuracy": summarize_runs([r["test_metrics"]["balanced_accuracy"] for r in subj_results]),
        "test_macro_f1": summarize_runs([r["test_metrics"]["macro_f1"] for r in subj_results]),
        "test_kappa": summarize_runs([r["test_metrics"]["cohen_kappa"] for r in subj_results]),
        "mean_train_time_s": float(np.mean([r["train_time_s"] for r in subj_results])),
        "per_subject": subj_results,
    }


def main() -> None:
    exp_dir = ROOT / "reports" / "experiments" / "E1_baseline"
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_path = exp_dir / "summary.json"
    if summary_path.exists():
        print(f"E1 already exists at {summary_path}; preserving completed baseline.")
        return

    pn_spec = {"name": "E1_baseline_pn", "arch": "baseline_pn", "epochs": 35, "patience": 10, "lr": 5e-4, "label_smoothing": 0.0}
    bci_spec = {"name": "E1_baseline_bci", "arch": "baseline_bci", "epochs": 35, "patience": 10, "lr": 5e-4, "label_smoothing": 0.0, "class_weighted_loss": False}

    out = {
        "experiment": "E1",
        "description": "Original NeuroSwiftModel / BCINeuroSwiftModel on leak-free splits",
        "physionet": run_physionet_experiment(pn_spec, exp_dir, save_ckpts=True),
        "bci_loso": run_bci_loso_experiment(bci_spec, exp_dir, save_ckpts=True),
        "bci_within_subject": run_bci_within_subject_experiment(bci_spec, exp_dir, save_ckpts=True),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
