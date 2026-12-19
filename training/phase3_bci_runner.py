"""Phase 3 Resumable BCI Competition IV 2a Subject-Dependent T -> E Experiment Runner."""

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
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from models.neuralis_fb import FB_NEURALISNet
from models.neuroswift import NeuroSwiftModel
from models.bci_iv_2a_model import BCINeuroSwiftModel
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
from preprocessing.filter_bank import (
    apply_ea_transform,
    compute_euclid_alignment_matrix,
    zscore_filter_bank,
)
from training.bci_iv_2a_config import BCI_CONFIG

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path("D:/Neuroswift_Phase3_Data/processed_bci_te")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    return {
        "accuracy": float(accuracy_score(y_t, y_p) * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_p) * 100.0),
        "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0) * 100.0),
        "precision_macro": float(precision_score(y_t, y_p, average="macro", zero_division=0) * 100.0),
        "recall_macro": float(recall_score(y_t, y_p, average="macro", zero_division=0) * 100.0),
        "cohen_kappa": float(cohen_kappa_score(y_t, y_p)),
        "confusion_matrix": confusion_matrix(y_t, y_p, labels=list(range(num_classes))).tolist(),
        "support": int(len(y_t)),
    }


def summarize_subjects(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    se = std / np.sqrt(max(len(arr), 1))
    return {"mean": mean, "std": std, "min": float(np.min(arr)), "max": float(np.max(arr)), "ci95_half_width": float(1.96 * se)}


def count_params_and_flops(model: nn.Module, sample_shape: tuple[int, ...]) -> tuple[int, int]:
    """Exact forward FLOPs (2 * MACs for Conv1d/Conv2d/Linear) + trainable parameter count."""
    model.eval()
    macs = 0
    handles = []

    def _conv_hook(mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        nonlocal macs
        if isinstance(mod, nn.Conv2d):
            _, c_out, h_out, w_out = out.shape
            k_h, k_w = mod.kernel_size
            macs += int((mod.in_channels // mod.groups) * k_h * k_w * c_out * h_out * w_out)
        elif isinstance(mod, nn.Conv1d):
            _, c_out, t_out = out.shape
            k = mod.kernel_size[0]
            macs += int((mod.in_channels // mod.groups) * k * c_out * t_out)

    def _lin_hook(mod: nn.Linear, _inp: tuple, _out: torch.Tensor) -> None:
        nonlocal macs
        macs += int(mod.in_features * mod.out_features)

    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            handles.append(m.register_forward_hook(_conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(_lin_hook))

    with torch.no_grad():
        _ = model(torch.zeros(1, *sample_shape))
    for h in handles:
        h.remove()
    params = sum(p.numel() for p in model.parameters())
    return int(params), int(macs * 2)


def measure_latency_ms(model: nn.Module, sample_shape: tuple[int, ...], runs: int = 40) -> float:
    model.eval()
    x = torch.randn(1, *sample_shape)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(ts))


def build_phase3_model(spec: dict[str, Any], in_channels: int = 22, num_classes: int = 4, n_bands: int = 9, n_times: int = 1000) -> nn.Module:
    arch = spec["arch"]
    if arch == "bci_original":
        cfg = dict(BCI_CONFIG)
        cfg["dropout_rate"] = spec.get("dropout", 0.5)
        return BCINeuroSwiftModel(cfg)
    if arch == "eegnet":
        return EEGNetBaseline(in_channels, num_classes, n_times=n_times, dropout=spec.get("dropout", 0.5))
    if arch == "shallowconvnet":
        return ShallowConvNetBaseline(in_channels, num_classes, n_times=n_times, dropout=spec.get("dropout", 0.5))
    if arch == "deepconvnet":
        return DeepConvNetBaseline(in_channels, num_classes, n_times=n_times, dropout=spec.get("dropout", 0.5))
    if arch == "fbcnet":
        return FBCNetBaseline(in_channels, num_classes, n_bands=n_bands, m=spec.get("m", 32), n_windows=spec.get("n_windows", 4), dropout=spec.get("dropout", 0.5))
    if arch == "eegtcnet":
        return EEGTCNetBaseline(in_channels, num_classes, dropout=spec.get("dropout", 0.3))
    if arch == "atcnet":
        return ATCNetBaseline(in_channels, num_classes, dropout=spec.get("dropout", 0.3))
    if arch == "conformer":
        return EEGConformerBaseline(in_channels, num_classes, dropout=spec.get("dropout", 0.5))
    if arch == "ctnet":
        return CTNetBaseline(in_channels, num_classes, n_times=n_times, dropout=spec.get("dropout", 0.5))
    if arch == "msstnet":
        return MSSTNetReconstructed(in_channels, num_classes, n_bands=n_bands, dropout=spec.get("dropout", 0.5))
    if arch == "fb_neuralis":
        return FB_NEURALISNet(
            in_channels=in_channels,
            num_classes=num_classes,
            n_bands=n_bands,
            spatial_mult=spec.get("spatial_mult", 16),
            kernel_sizes=spec.get("kernel_sizes", (3, 7, 15)),
            branch_channels=spec.get("branch_channels", 8),
            use_depthwise_spatial=spec.get("use_depthwise_spatial", True),
            use_multiscale_temporal=spec.get("use_multiscale_temporal", True),
            attn_type=spec.get("attn_type", "eca"),
            use_temporal_mhsa=spec.get("use_temporal_mhsa", False),
            mhsa_heads=spec.get("mhsa_heads", 4),
            use_tcn=spec.get("use_tcn", False),
            tcn_dilations=spec.get("tcn_dilations", (1, 2)),
            use_adaptive_freq_fusion=spec.get("use_adaptive_freq_fusion", True),
            n_energy_windows=spec.get("n_energy_windows", 4),
            temporal_pool=spec.get("temporal_pool", 1),
            hidden_dim=spec.get("hidden_dim", 128),
            dropout_rate=spec.get("dropout", 0.5),
        )
    raise ValueError(f"Unknown Phase 3 arch: {arch}")


def apply_subject_te_alignment(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    ea_mode: str = "unsupervised_te",
    norm_mode: str = "per_trial",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply strict leakage-free alignment & standardization for one subject's T -> E splits.
    X shapes can be (N, C, T) or (N, B, C, T).
    """
    Xt = np.asarray(X_tr, dtype=np.float32, copy=True)
    Xv = np.asarray(X_va, dtype=np.float32, copy=True)
    Xe = np.asarray(X_te, dtype=np.float32, copy=True)

    if ea_mode == "train_only_ref":
        if Xt.ndim == 4:
            for b in range(Xt.shape[1]):
                R_tr = compute_euclid_alignment_matrix(Xt[:, b])
                Xt[:, b] = apply_ea_transform(Xt[:, b], R_tr)
                Xv[:, b] = apply_ea_transform(Xv[:, b], R_tr)
                Xe[:, b] = apply_ea_transform(Xe[:, b], R_tr)
        else:
            R_tr = compute_euclid_alignment_matrix(Xt)
            Xt = apply_ea_transform(Xt, R_tr)
            Xv = apply_ea_transform(Xv, R_tr)
            Xe = apply_ea_transform(Xe, R_tr)
    elif ea_mode == "unsupervised_te":
        # Transductive session EA (zero E labels used): align T train+val separately from E continuous unlabeled session
        T_all = np.concatenate([Xt, Xv], axis=0)
        if Xt.ndim == 4:
            for b in range(Xt.shape[1]):
                R_T = compute_euclid_alignment_matrix(T_all[:, b])
                R_E = compute_euclid_alignment_matrix(Xe[:, b])
                Xt[:, b] = apply_ea_transform(Xt[:, b], R_T)
                Xv[:, b] = apply_ea_transform(Xv[:, b], R_T)
                Xe[:, b] = apply_ea_transform(Xe[:, b], R_E)
        else:
            R_T = compute_euclid_alignment_matrix(T_all)
            R_E = compute_euclid_alignment_matrix(Xe)
            Xt = apply_ea_transform(Xt, R_T)
            Xv = apply_ea_transform(Xv, R_T)
            Xe = apply_ea_transform(Xe, R_E)

    if norm_mode == "per_trial":
        Xt = zscore_filter_bank(Xt)
        Xv = zscore_filter_bank(Xv)
        Xe = zscore_filter_bank(Xe)
    elif norm_mode == "train_channel":
        # Fit mean/std strictly across training trials + time
        axes = (0, 2) if Xt.ndim == 3 else (0, 3)
        mu = Xt.mean(axis=axes, keepdims=True)
        sd = Xt.std(axis=axes, keepdims=True) + 1e-8
        Xt = (Xt - mu) / sd
        Xv = (Xv - mu) / sd
        Xe = (Xe - mu) / sd
    return Xt, Xv, Xe


def augment_sr_batch(
    bx_np: np.ndarray,
    by_np: np.ndarray,
    rng: np.random.Generator,
    n_segs: int = 8,
    noise_std: float = 0.03,
) -> np.ndarray:
    """
    Training-only EEG Segmentation & Reconstruction (S&R, Lotte 2015 / ATCNet) within-class
    + mild Gaussian noise and amplitude scaling. Never sees val or test trials.
    """
    out = bx_np.copy()
    bsz = out.shape[0]
    t_len = out.shape[-1]
    seg_len = t_len // n_segs

    if seg_len >= 10:
        for c in np.unique(by_np):
            idx = np.where(by_np == c)[0]
            if len(idx) < 2:
                continue
            for i in idx:
                if rng.random() < 0.5:
                    donors = rng.choice(idx, size=n_segs, replace=True)
                    for s_i in range(n_segs):
                        a, b = s_i * seg_len, (s_i + 1) * seg_len
                        out[i, ..., a:b] = bx_np[donors[s_i], ..., a:b]

    if rng.random() < 0.7:
        out += rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    if rng.random() < 0.6:
        scale_shape = (bsz,) + (1,) * (out.ndim - 1)
        out *= rng.uniform(0.90, 1.10, size=scale_shape).astype(np.float32)
    return out.astype(np.float32)


def load_bci_te_arrays(band_mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load precomputed filter-bank/bandpass T & E arrays from D:/Neuroswift_Phase3_Data."""
    y_T = np.load(DATA_DIR / "y_T.npy")
    s_T = np.load(DATA_DIR / "subjects_T.npy")
    y_E = np.load(DATA_DIR / "y_E.npy")
    s_E = np.load(DATA_DIR / "subjects_E.npy")

    if band_mode in ("fb9", "fb9_160", "bp8_30", "mu", "beta"):
        suffix = "160hz" if band_mode == "fb9_160" else "250hz"
        key = "fb9" if band_mode in ("fb9", "fb9_160") else band_mode
        X_T = np.load(DATA_DIR / f"X_T_{key}_{suffix}.npy", mmap_mode="r")
        X_E = np.load(DATA_DIR / f"X_E_{key}_{suffix}.npy", mmap_mode="r")
    elif band_mode == "fb_mu_beta":
        # 6 bands from fb9 covering 8-32 Hz ([1:7] -> indices 1..6: 8-12, 12-16, 16-20, 20-24, 24-28, 28-32)
        X_T = np.load(DATA_DIR / "X_T_fb9_250hz.npy", mmap_mode="r")[:, 1:7]
        X_E = np.load(DATA_DIR / "X_E_fb9_250hz.npy", mmap_mode="r")[:, 1:7]
    elif band_mode == "fb_4_32":
        # 7 bands [0:7] covering 4-32 Hz (excludes 32-40 Hz high-beta/gamma EMG noise)
        X_T = np.load(DATA_DIR / "X_T_fb9_250hz.npy", mmap_mode="r")[:, 0:7]
        X_E = np.load(DATA_DIR / "X_E_fb9_250hz.npy", mmap_mode="r")[:, 0:7]
    else:
        raise ValueError(f"Unknown band_mode: {band_mode}")
    return X_T, y_T, s_T, X_E, y_E, s_E


def train_one_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    spec: dict[str, Any],
    n_bands: int,
    n_times: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Train one subject T-fold strictly using validation accuracy+loss for selection; infer on untouched E."""
    set_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    t0 = time.perf_counter()

    model = build_phase3_model(spec, in_channels=22, num_classes=4, n_bands=n_bands, n_times=n_times)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(spec.get("lr", 1e-3)),
        weight_decay=float(spec.get("weight_decay", 1e-3)),
    )
    epochs = int(spec.get("epochs", 120))
    patience = int(spec.get("patience", 30))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=float(spec.get("label_smoothing", 0.05)))

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    loader = DataLoader(ds, batch_size=int(spec.get("batch_size", 32)), shuffle=True, drop_last=False)
    va_t = torch.from_numpy(X_va)
    te_t = torch.from_numpy(X_te)

    aug_mode = spec.get("aug_mode", "sr_and_noise")
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    pat_ctr = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for ep in range(epochs):
        model.train()
        tr_loss_sum = 0.0
        n_seen = 0
        for bx, by in loader:
            if aug_mode == "sr_and_noise":
                bx = torch.from_numpy(augment_sr_batch(bx.numpy(), by.numpy(), rng, n_segs=8, noise_std=float(spec.get("noise_std", 0.03))))
            elif aug_mode == "gaussian_only":
                if rng.random() < 0.7:
                    bx = bx + float(spec.get("noise_std", 0.025)) * torch.randn_like(bx)
                if rng.random() < 0.5:
                    bx = bx * float(rng.uniform(0.92, 1.08))
            opt.zero_grad()
            logits = model(bx)
            loss = crit(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item()) * len(by)
            n_seen += len(by)
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = model(va_t)
            v_loss = float(crit(vl, torch.from_numpy(y_va)).item())
            v_acc = float((vl.argmax(dim=1).numpy() == y_va).mean() * 100.0)

        history["train_loss"].append(round(tr_loss_sum / max(n_seen, 1), 5))
        history["val_loss"].append(round(v_loss, 5))
        history["val_acc"].append(round(v_acc, 2))

        improved = (v_acc > best_val_acc + 1e-4) or (abs(v_acc - best_val_acc) <= 1e-4 and v_loss < best_val_loss)
        if improved:
            best_val_acc = v_acc
            best_val_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            pat_ctr = 0
        else:
            pat_ctr += 1
            if pat_ctr >= patience:
                break

    train_time_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_logits = model(va_t).numpy()
        te_logits = model(te_t).numpy()

    return {
        "best_val_acc": best_val_acc,
        "val_logits": va_logits,
        "test_logits": te_logits,
        "epochs_run": len(history["train_loss"]),
        "train_time_s": round(train_time_s, 3),
        "history": history,
        "best_state": best_state,
    }


def run_bci_te_experiment(
    exp_id: str,
    spec: dict[str, Any],
    n_cv_folds: int = 5,
    run_all_folds_ensemble: bool = True,
    save_ckpt_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """
    Execute complete 9-subject Session T -> E experiment with per-subject caching.
    Reports both Single-Model (Fold 0) and 5-Fold T-CV Ensemble on untouched Session E.
    """
    out_dir = ROOT / "reports" / "phase3" / "benchmarks" / exp_id
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / "summary.json"
    if summary_p.exists() and not force:
        return json.loads(summary_p.read_text(encoding="utf-8"))

    band_mode = spec.get("band_mode", "fb9")
    X_T_all, y_T_all, s_T_all, X_E_all, y_E_all, s_E_all = load_bci_te_arrays(band_mode)
    n_bands = int(X_T_all.shape[1]) if X_T_all.ndim == 4 else 1
    n_times = int(X_T_all.shape[-1])
    sample_shape = (n_bands, 22, n_times) if X_T_all.ndim == 4 else (22, n_times)

    sample_model = build_phase3_model(spec, 22, 4, n_bands=n_bands, n_times=n_times)
    n_params, n_flops = count_params_and_flops(sample_model, sample_shape)
    lat_ms = measure_latency_ms(sample_model, sample_shape)

    per_subj = []
    agg_cm_single = np.zeros((4, 4), dtype=np.int64)
    agg_cm_ens = np.zeros((4, 4), dtype=np.int64)

    for subj in range(1, 10):
        subj_json = cache_dir / f"subj_A0{subj}.json"
        subj_npz = cache_dir / f"subj_A0{subj}.npz"
        if subj_json.exists() and subj_npz.exists() and not force:
            res_s = json.loads(subj_json.read_text(encoding="utf-8"))
            per_subj.append(res_s)
            agg_cm_single += np.asarray(res_s["single_metrics"]["confusion_matrix"], dtype=np.int64)
            agg_cm_ens += np.asarray(res_s["ensemble_metrics"]["confusion_matrix"], dtype=np.int64)
            continue

        xt_s = np.asarray(X_T_all[s_T_all == subj], dtype=np.float32)
        yt_s = y_T_all[s_T_all == subj]
        xe_s = np.asarray(X_E_all[s_E_all == subj], dtype=np.float32)
        ye_s = y_E_all[s_E_all == subj]

        skf = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=42)
        folds_iter = list(skf.split(xt_s, yt_s))
        if not run_all_folds_ensemble:
            folds_iter = folds_iter[:1]

        fold_te_logits = []
        fold_val_accs = []
        fold_times = []
        fold_hist = None

        for f_idx, (tr_idx, va_idx) in enumerate(folds_iter):
            Xt_p, Xv_p, Xe_p = apply_subject_te_alignment(
                xt_s[tr_idx], xt_s[va_idx], xe_s,
                ea_mode=spec.get("ea_mode", "unsupervised_te"),
                norm_mode=spec.get("norm_mode", "per_trial"),
            )
            r = train_one_fold(
                Xt_p, yt_s[tr_idx], Xv_p, yt_s[va_idx], Xe_p,
                spec=spec, n_bands=n_bands, n_times=n_times, seed=42 + f_idx * 17 + subj,
            )
            fold_te_logits.append(r["test_logits"])
            fold_val_accs.append(r["best_val_acc"])
            fold_times.append(r["train_time_s"])
            if f_idx == 0:
                fold_hist = r["history"]
            if save_ckpt_dir is not None:
                ckpt_p = save_ckpt_dir / f"subj_A0{subj}" / f"fold_{f_idx}.pt"
                ckpt_p.parent.mkdir(parents=True, exist_ok=True)
                torch.save(r["best_state"], ckpt_p)

        single_logits = fold_te_logits[0]
        ens_logits = np.mean(fold_te_logits, axis=0)
        single_metrics = compute_metrics(ye_s, single_logits.argmax(axis=1), 4)
        ens_metrics = compute_metrics(ye_s, ens_logits.argmax(axis=1), 4)

        np.savez_compressed(subj_npz, single_logits=single_logits, ensemble_logits=ens_logits, y_E=ye_s)
        res_s = {
            "subject": f"A0{subj}",
            "mean_t_val_acc": float(np.mean(fold_val_accs)),
            "train_time_s": float(np.sum(fold_times)),
            "single_metrics": single_metrics,
            "ensemble_metrics": ens_metrics,
            "fold0_history": fold_hist,
        }
        subj_json.write_text(json.dumps(res_s, indent=2), encoding="utf-8")
        per_subj.append(res_s)
        agg_cm_single += np.asarray(single_metrics["confusion_matrix"], dtype=np.int64)
        agg_cm_ens += np.asarray(ens_metrics["confusion_matrix"], dtype=np.int64)
        print(
            f"  [{exp_id} A0{subj}] T-Val={res_s['mean_t_val_acc']:.2f}% | "
            f"E-Single={single_metrics['accuracy']:.2f}% | "
            f"E-Ens({len(folds_iter)}x)={ens_metrics['accuracy']:.2f}% ({res_s['train_time_s']:.1f}s)",
            flush=True,
        )

    out = {
        "experiment_id": exp_id,
        "protocol": "BCI_IV_2a_Subject_Dependent_T_to_E",
        "spec": spec,
        "n_params": n_params,
        "flops": n_flops,
        "latency_b1_ms": round(lat_ms, 3),
        "single_accuracy": summarize_subjects([r["single_metrics"]["accuracy"] for r in per_subj]),
        "single_macro_f1": summarize_subjects([r["single_metrics"]["macro_f1"] for r in per_subj]),
        "single_kappa": summarize_subjects([r["single_metrics"]["cohen_kappa"] for r in per_subj]),
        "ensemble_accuracy": summarize_subjects([r["ensemble_metrics"]["accuracy"] for r in per_subj]),
        "ensemble_balanced_accuracy": summarize_subjects([r["ensemble_metrics"]["balanced_accuracy"] for r in per_subj]),
        "ensemble_macro_f1": summarize_subjects([r["ensemble_metrics"]["macro_f1"] for r in per_subj]),
        "ensemble_kappa": summarize_subjects([r["ensemble_metrics"]["cohen_kappa"] for r in per_subj]),
        "agg_cm_single": agg_cm_single.tolist(),
        "agg_cm_ensemble": agg_cm_ens.tolist(),
        "per_subject": per_subj,
    }
    summary_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
