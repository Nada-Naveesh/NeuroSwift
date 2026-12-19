"""E8 (Best Validated NEURALIS Model) & E9 (Single vs. 5-Model Ensemble + Validation-Only Calibration)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.experiment_runner import (
    build_model_from_spec,
    compute_metrics,
    measure_cpu_latency,
    summarize_runs,
    train_and_evaluate_split,
)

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
    "bandpass_8_30": True,
    "train_channel_scaler": True,
    "use_stochastic_aug": True,
    "crop_samples": 560,
    "crop_stride": 80,
    "eval_multi_crop": True,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "epochs": 30,
    "patience": 9,
    "label_smoothing": 0.05,
}

E8_BCI_LOSO_SPEC = {
    "arch": "neuralis_v2",
    "kernel_sizes": [3, 7, 15],
    "feat_channels": 120,
    "attention_type": "eca",
    "use_spatial_refine": False,
    "use_temporal_attention": False,
    "pool_mode": "mean_logvar",
    "hidden_dim": 256,
    "dropout_rate": 0.5,
    "bandpass_8_30": True,
    "ea_mode": "unsupervised_target",
    "rezscore_after_ea": True,
    "train_channel_scaler": False,
    "use_stochastic_aug": True,
    "crop_samples": 560,
    "crop_stride": 80,
    "eval_multi_crop": True,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "epochs": 30,
    "patience": 9,
    "label_smoothing": 0.05,
}

E8_BCI_WS_SPEC = {
    "arch": "neuralis_v2",
    "kernel_sizes": [3, 7, 15],
    "feat_channels": 120,
    "attention_type": "eca",
    "use_spatial_refine": False,
    "use_temporal_attention": False,
    "pool_mode": "mean_logvar",
    "hidden_dim": 256,
    "dropout_rate": 0.5,
    "bandpass_8_30": True,
    "ea_mode": "none",
    "train_channel_scaler": False,
    "use_stochastic_aug": True,
    "crop_samples": 560,
    "crop_stride": 80,
    "eval_multi_crop": True,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "epochs": 32,
    "patience": 9,
    "label_smoothing": 0.05,
}


def fit_val_temperature(val_logits: np.ndarray, y_val: np.ndarray) -> float:
    """Fit scalar temperature T > 0 strictly on validation logits (Guo et al., ICML 2017)."""
    z = torch.from_numpy(np.asarray(val_logits, dtype=np.float32))
    y = torch.from_numpy(np.asarray(y_val, dtype=np.int64))
    nll = nn.CrossEntropyLoss()

    def obj(temp: float) -> float:
        with torch.no_grad():
            return float(nll(z / temp, y).item())

    res = minimize_scalar(obj, bounds=(0.25, 4.0), method="bounded")
    return float(res.x)


def fit_val_linear_calibrator(val_logits: np.ndarray, y_val: np.ndarray, num_classes: int, seed: int = 42) -> nn.Module:
    """Fit a regularized linear temperature/bias calibrator strictly on validation logits."""
    torch.manual_seed(seed)
    cal = nn.Linear(num_classes, num_classes)
    with torch.no_grad():
        cal.weight.copy_(torch.eye(num_classes))
        cal.bias.zero_()
    z = torch.from_numpy(np.asarray(val_logits, dtype=np.float32))
    y = torch.from_numpy(np.asarray(y_val, dtype=np.int64))
    opt = torch.optim.LBFGS(cal.parameters(), lr=0.2, max_iter=50)
    crit = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = crit(cal(z), y) + 1e-2 * torch.sum((cal.weight - torch.eye(num_classes)) ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    cal.eval()
    return cal


def evaluate_ensemble_group(
    member_results: list[dict],
    y_val: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    ckpt_cal_path: Path | None = None,
) -> dict:
    """Compute Single-Model, Hard-Vote, Soft-Vote, Temp-Scaled, and Val-Calibrated metrics."""
    val_logits_list = [r["val_logits"] for r in member_results]
    test_logits_list = [r["test_logits"] for r in member_results]

    # Single model = first seed (seed 11) and mean across 5 single seeds
    single_accs = [r["test_metrics"]["accuracy"] for r in member_results]

    # Hard majority vote
    test_votes = np.stack([z.argmax(axis=1) for z in test_logits_list], axis=0)
    hard_preds = np.array([np.bincount(test_votes[:, i], minlength=num_classes).argmax() for i in range(test_votes.shape[1])])
    hard_metrics = compute_metrics(y_test, hard_preds, num_classes)

    # Mean-logit soft vote (uncalibrated)
    mean_val_logits = np.mean(val_logits_list, axis=0)
    mean_test_logits = np.mean(test_logits_list, axis=0)
    soft_val_metrics = compute_metrics(y_val, mean_val_logits.argmax(axis=1), num_classes)
    soft_test_metrics = compute_metrics(y_test, mean_test_logits.argmax(axis=1), num_classes)

    # Validation-only temperature scaling
    temp = fit_val_temperature(mean_val_logits, y_val)
    cal_layer = fit_val_linear_calibrator(mean_val_logits, y_val, num_classes=num_classes)
    if ckpt_cal_path is not None:
        ckpt_cal_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"temperature": temp, "linear_state": cal_layer.state_dict()}, ckpt_cal_path)

    with torch.no_grad():
        val_cal_logits = cal_layer(torch.from_numpy(mean_val_logits.astype(np.float32))).numpy()
        test_cal_logits = cal_layer(torch.from_numpy(mean_test_logits.astype(np.float32))).numpy()

    valcal_val_metrics = compute_metrics(y_val, val_cal_logits.argmax(axis=1), num_classes)
    valcal_test_metrics = compute_metrics(y_test, test_cal_logits.argmax(axis=1), num_classes)

    return {
        "single_member_0": member_results[0]["test_metrics"],
        "single_members_mean_acc": float(np.mean(single_accs)),
        "single_members_std_acc": float(np.std(single_accs, ddof=1)) if len(single_accs) > 1 else 0.0,
        "hard_vote_test": hard_metrics,
        "soft_vote_val": soft_val_metrics,
        "soft_vote_test": soft_test_metrics,
        "val_temperature": temp,
        "val_calibrated_val": valcal_val_metrics,
        "val_calibrated_test": valcal_test_metrics,
    }


def run_e8_e9_physionet(ensemble_seeds: list[int], force: bool = False) -> dict:
    exp_dir = ROOT / "reports" / "experiments" / "E8_E9_final_pn"
    cache_dir = exp_dir / "cache"
    ckpt_dir = ROOT / "checkpoints" / "final" / "physionet"
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_p = exp_dir / "summary.json"
    if summary_p.exists() and not force:
        return json.loads(summary_p.read_text(encoding="utf-8"))

    manifest = json.loads((ROOT / "reports" / "experiments" / "manifests" / "physionet_manifest.json").read_text(encoding="utf-8"))
    X = np.load(ROOT / "data" / "processed" / "X.npy", mmap_mode="r")
    y = np.load(ROOT / "data" / "processed" / "y.npy")

    outer_summaries = []
    for outer_seed in [42, 123, 456]:
        sp = manifest["splits_by_seed"][str(outer_seed)]
        tr_idx, va_idx, te_idx = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        y_va = y[va_idx]
        y_te = y[te_idx]
        member_results = []
        for m_idx, m_seed in enumerate(ensemble_seeds):
            logits_p = cache_dir / f"pn_outer{outer_seed}_m{m_idx}.npz"
            meta_p = cache_dir / f"pn_outer{outer_seed}_m{m_idx}.json"
            ckpt_p = ckpt_dir / f"split_{outer_seed}" / f"model_{m_idx}.pt"
            if meta_p.exists() and logits_p.exists() and not force:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                npz = np.load(logits_p)
                meta["val_logits"] = npz["val_logits"]
                meta["test_logits"] = npz["test_logits"]
                member_results.append(meta)
            else:
                r = train_and_evaluate_split(
                    X[tr_idx], y[tr_idx],
                    X[va_idx], y_va,
                    X[te_idx], y_te,
                    in_channels=64, num_classes=5, spec=E8_PN_SPEC,
                    seed=outer_seed + m_seed,
                    save_ckpt_path=ckpt_p,
                )
                cache_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(logits_p, val_logits=r["val_logits"], test_logits=r["test_logits"])
                meta = {k: v for k, v in r.items() if k not in ("val_logits", "test_logits")}
                with open(meta_p, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)
                print(f"  [E8/E9 PN outer={outer_seed} m={m_idx}] val_bal={r['val_metrics']['balanced_accuracy']:.2f}% | test={r['test_metrics']['accuracy']:.2f}% ({r['train_time_s']}s)", flush=True)
                r["val_logits"] = r["val_logits"]
                r["test_logits"] = r["test_logits"]
                member_results.append(r)

        cal_ckpt = ckpt_dir / f"split_{outer_seed}" / "val_calibrator.pt"
        grp = evaluate_ensemble_group(member_results, y_va, y_te, num_classes=5, ckpt_cal_path=cal_ckpt)
        grp["outer_seed"] = outer_seed
        grp["params_single"] = member_results[0]["params"]
        grp["mean_train_time_s"] = float(np.mean([r["train_time_s"] for r in member_results]))
        outer_summaries.append(grp)
        print(f"  => PN Split {outer_seed}: Single0={grp['single_member_0']['accuracy']:.2f}% | Hard={grp['hard_vote_test']['accuracy']:.2f}% | Soft={grp['soft_vote_test']['accuracy']:.2f}% | ValCal={grp['val_calibrated_test']['accuracy']:.2f}%", flush=True)

    lat_single = measure_cpu_latency(build_model_from_spec(E8_PN_SPEC, 64, 5), 64, 640)
    out = {
        "protocol": "PhysioNet_Deduplicated_3Seed_E8_E9",
        "params_single": outer_summaries[0]["params_single"],
        "params_ensemble": outer_summaries[0]["params_single"] * len(ensemble_seeds),
        "latency_single": lat_single,
        "e8_single_acc": summarize_runs([g["single_member_0"]["accuracy"] for g in outer_summaries]),
        "e8_single_macro_f1": summarize_runs([g["single_member_0"]["macro_f1"] for g in outer_summaries]),
        "e8_single_kappa": summarize_runs([g["single_member_0"]["cohen_kappa"] for g in outer_summaries]),
        "e9_hard_acc": summarize_runs([g["hard_vote_test"]["accuracy"] for g in outer_summaries]),
        "e9_soft_acc": summarize_runs([g["soft_vote_test"]["accuracy"] for g in outer_summaries]),
        "e9_soft_bal_acc": summarize_runs([g["soft_vote_test"]["balanced_accuracy"] for g in outer_summaries]),
        "e9_soft_macro_f1": summarize_runs([g["soft_vote_test"]["macro_f1"] for g in outer_summaries]),
        "e9_soft_kappa": summarize_runs([g["soft_vote_test"]["cohen_kappa"] for g in outer_summaries]),
        "e9_valcal_acc": summarize_runs([g["val_calibrated_test"]["accuracy"] for g in outer_summaries]),
        "e9_valcal_macro_f1": summarize_runs([g["val_calibrated_test"]["macro_f1"] for g in outer_summaries]),
        "outer_splits": outer_summaries,
    }
    with open(summary_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def run_e8_e9_bci_loso(ensemble_seeds: list[int], force: bool = False) -> dict:
    exp_dir = ROOT / "reports" / "experiments" / "E8_E9_final_bci_loso"
    cache_dir = exp_dir / "cache"
    ckpt_dir = ROOT / "checkpoints" / "final" / "bci_loso"
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_p = exp_dir / "summary.json"
    if summary_p.exists() and not force:
        return json.loads(summary_p.read_text(encoding="utf-8"))

    manifest = json.loads((ROOT / "reports" / "experiments" / "manifests" / "bci_iv_2a_manifest.json").read_text(encoding="utf-8"))
    X = np.load(ROOT / "data" / "processed_bci" / "X_bci.npy", mmap_mode="r")
    y = np.load(ROOT / "data" / "processed_bci" / "y_bci.npy")
    subjects = np.load(ROOT / "data" / "processed_bci" / "subjects_bci.npy")

    fold_summaries = []
    for f in manifest["loso_folds"]:
        tr_idx, va_idx, te_idx = f["train_idx"], f["val_idx"], f["test_idx"]
        y_va, y_te = y[va_idx], y[te_idx]
        member_results = []
        for m_idx, m_seed in enumerate(ensemble_seeds):
            logits_p = cache_dir / f"bci_f{f['fold']}_m{m_idx}.npz"
            meta_p = cache_dir / f"bci_f{f['fold']}_m{m_idx}.json"
            ckpt_p = ckpt_dir / f"fold_{f['fold']}_subj{f['test_subject']}" / f"model_{m_idx}.pt"
            if meta_p.exists() and logits_p.exists() and not force:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                npz = np.load(logits_p)
                meta["val_logits"] = npz["val_logits"]
                meta["test_logits"] = npz["test_logits"]
                member_results.append(meta)
            else:
                r = train_and_evaluate_split(
                    X[tr_idx], y[tr_idx],
                    X[va_idx], y_va,
                    X[te_idx], y_te,
                    in_channels=22, num_classes=4, spec=E8_BCI_LOSO_SPEC,
                    seed=42 + m_seed,
                    subj_tr=subjects[tr_idx], subj_va=subjects[va_idx], subj_te=subjects[te_idx],
                    save_ckpt_path=ckpt_p,
                )
                cache_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(logits_p, val_logits=r["val_logits"], test_logits=r["test_logits"])
                meta = {k: v for k, v in r.items() if k not in ("val_logits", "test_logits")}
                with open(meta_p, "w", encoding="utf-8") as fp:
                    json.dump(meta, fp, indent=2)
                print(f"  [E8/E9 BCI LOSO Subj {f['test_subject']} m={m_idx}] val_bal={r['val_metrics']['balanced_accuracy']:.2f}% | test={r['test_metrics']['accuracy']:.2f}% ({r['train_time_s']}s)", flush=True)
                member_results.append(r)

        cal_ckpt = ckpt_dir / f"fold_{f['fold']}_subj{f['test_subject']}" / "val_calibrator.pt"
        grp = evaluate_ensemble_group(member_results, y_va, y_te, num_classes=4, ckpt_cal_path=cal_ckpt)
        grp["fold"] = f["fold"]
        grp["test_subject"] = f["test_subject"]
        grp["params_single"] = member_results[0]["params"]
        grp["mean_train_time_s"] = float(np.mean([r["train_time_s"] for r in member_results]))
        fold_summaries.append(grp)
        print(f"  => BCI Subj {f['test_subject']}: Single0={grp['single_member_0']['accuracy']:.2f}% | Hard={grp['hard_vote_test']['accuracy']:.2f}% | Soft={grp['soft_vote_test']['accuracy']:.2f}% | ValCal={grp['val_calibrated_test']['accuracy']:.2f}%", flush=True)

    lat_single = measure_cpu_latency(build_model_from_spec(E8_BCI_LOSO_SPEC, 22, 4), 22, 640)
    out = {
        "protocol": "BCI_IV_2a_9Fold_LOSO_E8_E9",
        "params_single": fold_summaries[0]["params_single"],
        "params_ensemble": fold_summaries[0]["params_single"] * len(ensemble_seeds),
        "latency_single": lat_single,
        "e8_single_acc": summarize_runs([g["single_member_0"]["accuracy"] for g in fold_summaries]),
        "e8_single_macro_f1": summarize_runs([g["single_member_0"]["macro_f1"] for g in fold_summaries]),
        "e8_single_kappa": summarize_runs([g["single_member_0"]["cohen_kappa"] for g in fold_summaries]),
        "e9_hard_acc": summarize_runs([g["hard_vote_test"]["accuracy"] for g in fold_summaries]),
        "e9_soft_acc": summarize_runs([g["soft_vote_test"]["accuracy"] for g in fold_summaries]),
        "e9_soft_bal_acc": summarize_runs([g["soft_vote_test"]["balanced_accuracy"] for g in fold_summaries]),
        "e9_soft_macro_f1": summarize_runs([g["soft_vote_test"]["macro_f1"] for g in fold_summaries]),
        "e9_soft_kappa": summarize_runs([g["soft_vote_test"]["cohen_kappa"] for g in fold_summaries]),
        "e9_valcal_acc": summarize_runs([g["val_calibrated_test"]["accuracy"] for g in fold_summaries]),
        "e9_valcal_macro_f1": summarize_runs([g["val_calibrated_test"]["macro_f1"] for g in fold_summaries]),
        "per_subject": fold_summaries,
    }
    with open(summary_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def run_e8_bci_within_subject(force: bool = False) -> dict:
    exp_dir = ROOT / "reports" / "experiments" / "E8_final_bci_ws"
    cache_dir = exp_dir / "cache"
    ckpt_dir = ROOT / "checkpoints" / "final" / "bci_within_subject"
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_p = exp_dir / "summary.json"
    if summary_p.exists() and not force:
        return json.loads(summary_p.read_text(encoding="utf-8"))

    manifest = json.loads((ROOT / "reports" / "experiments" / "manifests" / "bci_iv_2a_manifest.json").read_text(encoding="utf-8"))
    X = np.load(ROOT / "data" / "processed_bci" / "X_bci.npy", mmap_mode="r")
    y = np.load(ROOT / "data" / "processed_bci" / "y_bci.npy")

    subj_results = []
    for entry in manifest["within_subject_runs"]:
        s = entry["subject"]
        cache_p = cache_dir / f"ws_s{s}.json"
        if cache_p.exists() and not force:
            subj_results.append(json.loads(cache_p.read_text(encoding="utf-8")))
            continue
        r = train_and_evaluate_split(
            X[entry["train_idx"]], y[entry["train_idx"]],
            X[entry["val_idx"]], y[entry["val_idx"]],
            X[entry["test_idx"]], y[entry["test_idx"]],
            in_channels=22, num_classes=4, spec=E8_BCI_WS_SPEC, seed=42,
            save_ckpt_path=ckpt_dir / f"subj_{s}.pt",
        )
        res_clean = {"subject": s, **{k: v for k, v in r.items() if k not in ("val_logits", "test_logits")}}
        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(cache_p, "w", encoding="utf-8") as fp:
            json.dump(res_clean, fp, indent=2)
        subj_results.append(res_clean)
        print(f"  [E8 BCI WS Subj {s}] val_bal={r['val_metrics']['balanced_accuracy']:.2f}% | test={r['test_metrics']['accuracy']:.2f}% ({r['train_time_s']}s)", flush=True)

    out = {
        "protocol": "BCI_IV_2a_Within_Subject_Chronological_Run6_E8",
        "params": subj_results[0]["params"],
        "val_balanced_accuracy": summarize_runs([r["val_metrics"]["balanced_accuracy"] for r in subj_results]),
        "test_accuracy": summarize_runs([r["test_metrics"]["accuracy"] for r in subj_results]),
        "test_balanced_accuracy": summarize_runs([r["test_metrics"]["balanced_accuracy"] for r in subj_results]),
        "test_macro_f1": summarize_runs([r["test_metrics"]["macro_f1"] for r in subj_results]),
        "test_kappa": summarize_runs([r["test_metrics"]["cohen_kappa"] for r in subj_results]),
        "mean_train_time_s": float(np.mean([r["train_time_s"] for r in subj_results])),
        "per_subject": subj_results,
    }
    with open(summary_p, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    return out


def main() -> None:
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description="Train final E8 & E9 NEURALIS models.")
    parser.add_argument("--part", choices=["all", "pn_ws", "bci_loso"], default="all")
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensemble_seeds = [11, 22, 33, 44, 55][: args.n_ensemble]
    if args.part in ("all", "pn_ws"):
        pn = run_e8_e9_physionet(ensemble_seeds, force=args.force)
        print(f"\nE8/E9 PhysioNet -> Single: {pn['e8_single_acc']['mean']:.2f}±{pn['e8_single_acc']['std']:.2f}% | Soft Ens: {pn['e9_soft_acc']['mean']:.2f}±{pn['e9_soft_acc']['std']:.2f}% | ValCal: {pn['e9_valcal_acc']['mean']:.2f}±{pn['e9_valcal_acc']['std']:.2f}%")
        ws = run_e8_bci_within_subject(force=args.force)
        print(f"E8 BCI Within-Subj -> Test Acc: {ws['test_accuracy']['mean']:.2f}±{ws['test_accuracy']['std']:.2f}% (MacroF1: {ws['test_macro_f1']['mean']:.2f}%)")
    if args.part in ("all", "bci_loso"):
        bci = run_e8_e9_bci_loso(ensemble_seeds, force=args.force)
        print(f"\nE8/E9 BCI LOSO -> Single: {bci['e8_single_acc']['mean']:.2f}±{bci['e8_single_acc']['std']:.2f}% | Soft Ens: {bci['e9_soft_acc']['mean']:.2f}±{bci['e9_soft_acc']['std']:.2f}% | ValCal: {bci['e9_valcal_acc']['mean']:.2f}±{bci['e9_valcal_acc']['std']:.2f}%")


if __name__ == "__main__":
    main()
