"""Phase 3 PhysioNet 109-Subject Runner: Subject-Dependent 7:1:2 (Post-Split Windowing) & Subject-Disjoint Cross-Subject."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from models.neuralis_fb import FB_NEURALISNet
from models.neuralis_v2 import NEURALISNet
from models.phase3_baselines import EEGNetBaseline, FBCNetBaseline, MSSTNetReconstructed
from preprocessing.filter_bank import (
    BAND_PRESETS,
    apply_ea_transform,
    compute_euclid_alignment_matrix,
    filter_bank_decompose,
)
from scipy.signal import firwin
from training.phase3_bci_runner import count_params_and_flops, set_seed, summarize_subjects

ROOT = Path(__file__).resolve().parents[1]
PN_DIR = Path("D:/Neuroswift_Phase3_Data/processed_pn_109/subjects")


def slice_windows(X_trials: np.ndarray, y_trials: np.ndarray, win_len: int = 320, stride: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate non-leaking sliding windows strictly WITHIN an already-split partition.
    Returns (windows (M, C, win_len), labels (M,), parent_trial_idx (M,)).
    """
    ws, ys, tids = [], [], []
    n_t = X_trials.shape[-1]
    starts = list(range(0, max(n_t - win_len + 1, 1), stride))
    if not starts:
        starts = [0]
    for idx, (tr, lbl) in enumerate(zip(X_trials, y_trials)):
        for st in starts:
            en = st + win_len
            if en <= n_t:
                ws.append(tr[:, st:en])
                ys.append(int(lbl))
                tids.append(idx)
    return np.stack(ws, axis=0).astype(np.float32), np.asarray(ys, dtype=np.int64), np.asarray(tids, dtype=np.int64)


def slice_r02_windows(r02: np.ndarray, tr_frac: float = 0.70, va_frac: float = 0.10, win_len: int = 320, stride: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split continuous 60s R02 resting recording chronologically into 70% / 10% / 20% with
    a safety buffer gap of win_len samples at boundaries -> ZERO overlap across splits.
    """
    total = r02.shape[1]
    b1 = int(total * tr_frac)
    b2 = int(total * (tr_frac + va_frac))

    def _seg_wins(seg: np.ndarray) -> np.ndarray:
        if seg.shape[1] < win_len:
            return np.empty((0, r02.shape[0], win_len), dtype=np.float32)
        return np.stack([seg[:, st : st + win_len] for st in range(0, seg.shape[1] - win_len + 1, stride)], axis=0).astype(np.float32)

    w_tr = _seg_wins(r02[:, : max(b1 - stride, win_len)])
    w_va = _seg_wins(r02[:, b1 : max(b2 - stride, b1 + win_len)])
    w_te = _seg_wins(r02[:, b2:])
    return w_tr, w_va, w_te


def build_pn_model(spec: dict[str, Any], in_channels: int = 64, num_classes: int = 5, n_bands: int = 1, n_times: int = 320) -> nn.Module:
    arch = spec["arch"]
    if arch == "neuralis_v2":
        return NEURALISNet(in_channels=in_channels, num_classes=num_classes, kernel_sizes=(3, 7, 15), feat_channels=96, attention_type="eca", use_spatial_refine=False, use_temporal_attention=False, pool_mode="mean_logvar", hidden_dim=128, dropout_rate=0.45)
    if arch == "eegnet":
        return EEGNetBaseline(in_channels=in_channels, num_classes=num_classes, n_times=n_times, dropout=0.45)
    if arch == "fbcnet":
        return FBCNetBaseline(in_channels=in_channels, num_classes=num_classes, n_bands=n_bands, m=16, n_windows=4, dropout=0.45)
    if arch == "msstnet":
        return MSSTNetReconstructed(in_channels=in_channels, num_classes=num_classes, n_bands=n_bands, feat_dim=24, dropout=0.45)
    if arch == "fb_neuralis":
        return FB_NEURALISNet(
            in_channels=in_channels,
            num_classes=num_classes,
            n_bands=n_bands,
            spatial_mult=spec.get("spatial_mult", 12),
            kernel_sizes=spec.get("kernel_sizes", (3, 7, 15)),
            branch_channels=spec.get("branch_channels", 6),
            use_depthwise_spatial=spec.get("use_depthwise_spatial", True),
            use_multiscale_temporal=spec.get("use_multiscale_temporal", True),
            attn_type=spec.get("attn_type", "eca"),
            use_temporal_mhsa=spec.get("use_temporal_mhsa", False),
            use_tcn=spec.get("use_tcn", False),
            use_adaptive_freq_fusion=spec.get("use_adaptive_freq_fusion", True),
            n_energy_windows=spec.get("n_energy_windows", 4),
            hidden_dim=spec.get("hidden_dim", 128),
            dropout_rate=spec.get("dropout", 0.45),
        )
    raise ValueError(f"Unknown PN arch: {arch}")


def load_subject_5class_splits(
    subj_id: int,
    rest_source: str = "t0",
    win_len: int = 320,
    stride: int = 40,
    bands: str = "opt_4_bands",
    seed: int = 42,
) -> dict[str, Any] | None:
    """
    Construct strictly leak-free 7:1:2 (70% train / 10% val / 20% test) splits BEFORE windowing
    for one PhysioNet subject across 5 classes (0=Rest, 1=LFist, 2=RFist, 3=BFists, 4=Feet).
    """
    npz_p = PN_DIR / f"S{subj_id:03d}.npz"
    if not npz_p.exists():
        return None
    d = np.load(npz_p)
    X_mi, y_mi = d["X_mi"], d["y_mi"]
    if len(y_mi) < 40 or len(np.unique(y_mi)) < 4:
        return None

    rng = np.random.default_rng(seed + subj_id)
    if rest_source == "t0":
        X_t0 = d["X_t0"]
        target_rest = max(int(round(len(y_mi) / 4.0)), 10)
        if len(X_t0) >= target_rest:
            pick = rng.choice(len(X_t0), size=target_rest, replace=False)
            X_r = X_t0[pick]
        else:
            X_r = X_t0
        X_all = np.concatenate([X_r, X_mi], axis=0)
        y_all = np.concatenate([np.zeros(len(X_r), dtype=np.int64), y_mi], axis=0)

        # Stratified 70% train / 30% temp -> 1/3 val (10%) / 2/3 test (20%) on ORIGINAL trials
        s1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed + subj_id)
        tr_idx, rem_idx = next(s1.split(X_all, y_all))
        s2 = StratifiedShuffleSplit(n_splits=1, test_size=2.0 / 3.0, random_state=seed + subj_id + 1)
        va_rel, te_rel = next(s2.split(X_all[rem_idx], y_all[rem_idx]))
        va_idx, te_idx = rem_idx[va_rel], rem_idx[te_rel]

        # Decompose into frequency bands at trial level BEFORE windowing (zero window boundary leak)
        if bands != "raw":
            X_all_fb = filter_bank_decompose(X_all, fs=160.0, bands=bands)
            n_b = X_all_fb.shape[1]
            # Flatten bands into temporary (N, B*C, T) for uniform window slicing
            X_tr_w, y_tr_w, _ = slice_windows(X_all_fb[tr_idx].reshape(len(tr_idx), -1, 640), y_all[tr_idx], win_len, stride)
            X_va_w, y_va_w, _ = slice_windows(X_all_fb[va_idx].reshape(len(va_idx), -1, 640), y_all[va_idx], win_len, stride)
            X_te_w, y_te_w, tid_te = slice_windows(X_all_fb[te_idx].reshape(len(te_idx), -1, 640), y_all[te_idx], win_len, stride)
            X_tr_w = X_tr_w.reshape(len(X_tr_w), n_b, 64, win_len)
            X_va_w = X_va_w.reshape(len(X_va_w), n_b, 64, win_len)
            X_te_w = X_te_w.reshape(len(X_te_w), n_b, 64, win_len)
        else:
            X_tr_w, y_tr_w, _ = slice_windows(X_all[tr_idx], y_all[tr_idx], win_len, stride)
            X_va_w, y_va_w, _ = slice_windows(X_all[va_idx], y_all[va_idx], win_len, stride)
            X_te_w, y_te_w, tid_te = slice_windows(X_all[te_idx], y_all[te_idx], win_len, stride)

    elif rest_source == "r02":
        r02 = d["r02_rest"]
        if r02.shape[1] < 3200:
            return None
        s1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed + subj_id)
        tr_idx, rem_idx = next(s1.split(X_mi, y_mi))
        s2 = StratifiedShuffleSplit(n_splits=1, test_size=2.0 / 3.0, random_state=seed + subj_id + 1)
        va_rel, te_rel = next(s2.split(X_mi[rem_idx], y_mi[rem_idx]))
        va_idx, te_idx = rem_idx[va_rel], rem_idx[te_rel]

        if bands != "raw":
            X_mi_fb = filter_bank_decompose(X_mi, fs=160.0, bands=bands)
            r02_fb = filter_bank_decompose(r02[None], fs=160.0, bands=bands)[0]
            n_b = X_mi_fb.shape[1]
            X_tr_mi, y_tr_mi, _ = slice_windows(X_mi_fb[tr_idx].reshape(len(tr_idx), -1, 640), y_mi[tr_idx], win_len, stride)
            X_va_mi, y_va_mi, _ = slice_windows(X_mi_fb[va_idx].reshape(len(va_idx), -1, 640), y_mi[va_idx], win_len, stride)
            X_te_mi, y_te_mi, tid_te_mi = slice_windows(X_mi_fb[te_idx].reshape(len(te_idx), -1, 640), y_mi[te_idx], win_len, stride)
            w_tr_r, w_va_r, w_te_r = slice_r02_windows(r02_fb.reshape(-1, r02_fb.shape[-1]), win_len=win_len, stride=stride)
            X_tr_w = np.concatenate([w_tr_r, X_tr_mi], axis=0).reshape(-1, n_b, 64, win_len)
            X_va_w = np.concatenate([w_va_r, X_va_mi], axis=0).reshape(-1, n_b, 64, win_len)
            X_te_w = np.concatenate([w_te_r, X_te_mi], axis=0).reshape(-1, n_b, 64, win_len)
        else:
            X_tr_mi, y_tr_mi, _ = slice_windows(X_mi[tr_idx], y_mi[tr_idx], win_len, stride)
            X_va_mi, y_va_mi, _ = slice_windows(X_mi[va_idx], y_mi[va_idx], win_len, stride)
            X_te_mi, y_te_mi, tid_te_mi = slice_windows(X_mi[te_idx], y_mi[te_idx], win_len, stride)
            w_tr_r, w_va_r, w_te_r = slice_r02_windows(r02, win_len=win_len, stride=stride)
            X_tr_w = np.concatenate([w_tr_r, X_tr_mi], axis=0)
            X_va_w = np.concatenate([w_va_r, X_va_mi], axis=0)
            X_te_w = np.concatenate([w_te_r, X_te_mi], axis=0)

        y_tr_w = np.concatenate([np.zeros(len(w_tr_r), dtype=np.int64), y_tr_mi])
        y_va_w = np.concatenate([np.zeros(len(w_va_r), dtype=np.int64), y_va_mi])
        y_te_w = np.concatenate([np.zeros(len(w_te_r), dtype=np.int64), y_te_mi])
        # Balanced R02 segments grouped per ~4s (640 samples) block for fair trial-level aggregation
        n_te_mi_trials = len(te_idx)
        n_r02_blocks = max(len(w_te_r) // max((640 - win_len) // stride + 1, 1), 1)
        r02_tids = n_te_mi_trials + (np.arange(len(w_te_r)) * n_r02_blocks // max(len(w_te_r), 1))
        tid_te = np.concatenate([r02_tids, tid_te_mi])
    else:
        raise ValueError(f"Unknown rest_source: {rest_source}")

    # Training-only channel scaling (preserves relative inter-band energy cleanly)
    axes = (0, 2) if X_tr_w.ndim == 3 else (0, 3)
    mu = X_tr_w.mean(axis=axes, keepdims=True)
    sd = X_tr_w.std(axis=axes, keepdims=True) + 1e-8
    return {
        "X_tr": ((X_tr_w - mu) / sd).astype(np.float32),
        "y_tr": y_tr_w,
        "X_va": ((X_va_w - mu) / sd).astype(np.float32),
        "y_va": y_va_w,
        "X_te": ((X_te_w - mu) / sd).astype(np.float32),
        "y_te": y_te_w,
        "tid_te": tid_te,
        "n_orig_te": int(tid_te.max() + 1) if len(tid_te) else 0,
    }


def run_pn_109_subject_dependent(
    exp_id: str,
    spec: dict[str, Any],
    max_subjects: int = 109,
    force: bool = False,
) -> dict[str, Any]:
    """Run subject-dependent 7:1:2 protocol (post-split windowing) across PhysioNet 109 subjects."""
    out_dir = ROOT / "reports" / "phase3" / "benchmarks" / exp_id
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / "summary.json"
    if summary_p.exists() and not force:
        return json.loads(summary_p.read_text(encoding="utf-8"))

    bands = spec.get("bands", "opt_4_bands")
    win_len = int(spec.get("win_len", 320))
    stride = int(spec.get("stride", 40))
    rest_source = spec.get("rest_source", "t0")
    n_bands = 1 if bands == "raw" else (9 if bands == "bands_9" else (4 if bands == "opt_4_bands" else 2))

    sample_shape = (n_bands, 64, win_len) if bands != "raw" else (64, win_len)
    sample_m = build_pn_model(spec, 64, 5, n_bands=n_bands, n_times=win_len)
    n_params, n_flops = count_params_and_flops(sample_m, sample_shape)

    win_accs, trial_accs, f1s, kappas = [], [], [], []
    agg_cm_win = np.zeros((5, 5), dtype=np.int64)
    per_subj = []

    for sid in range(1, max_subjects + 1):
        c_p = cache_dir / f"S{sid:03d}.json"
        if c_p.exists() and not force:
            r = json.loads(c_p.read_text(encoding="utf-8"))
            per_subj.append(r)
            win_accs.append(r["window_acc"])
            trial_accs.append(r["trial_acc"])
            f1s.append(r["macro_f1"])
            kappas.append(r["kappa"])
            agg_cm_win += np.asarray(r["cm"], dtype=np.int64)
            continue

        spl = load_subject_5class_splits(sid, rest_source=rest_source, win_len=win_len, stride=stride, bands=bands, seed=42)
        if spl is None:
            continue

        set_seed(42 + sid)
        model = build_pn_model(spec, 64, 5, n_bands=n_bands, n_times=win_len)
        opt = torch.optim.AdamW(model.parameters(), lr=float(spec.get("lr", 1.5e-3)), weight_decay=float(spec.get("weight_decay", 1e-3)))
        epochs = int(spec.get("epochs", 45))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        counts = np.bincount(spl["y_tr"], minlength=5).astype(np.float32)
        wts = counts.sum() / (5.0 * np.maximum(counts, 1.0))
        crit = nn.CrossEntropyLoss(weight=torch.from_numpy(wts), label_smoothing=0.05)

        loader = DataLoader(TensorDataset(torch.from_numpy(spl["X_tr"]), torch.from_numpy(spl["y_tr"])), batch_size=int(spec.get("batch_size", 32)), shuffle=True)
        va_x, va_y = torch.from_numpy(spl["X_va"]), spl["y_va"]
        te_x, te_y = torch.from_numpy(spl["X_te"]), spl["y_te"]

        best_val = -1.0
        best_loss = float("inf")
        best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        pat = 0
        for _ in range(epochs):
            model.train()
            for bx, by in loader:
                opt.zero_grad()
                loss = crit(model(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vl = model(va_x)
                v_l = float(crit(vl, torch.from_numpy(va_y)).item())
                v_a = float(balanced_accuracy_score(va_y, vl.argmax(1).numpy()) * 100.0)
            if (v_a > best_val + 1e-4) or (abs(v_a - best_val) <= 1e-4 and v_l < best_loss):
                best_val, best_loss = v_a, v_l
                best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                pat = 0
            else:
                pat += 1
                if pat >= int(spec.get("patience", 12)):
                    break

        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            te_logits = model(te_x).numpy()
        te_pred = te_logits.argmax(1)
        win_acc = float(accuracy_score(te_y, te_pred) * 100.0)
        mf1 = float(f1_score(te_y, te_pred, average="macro", zero_division=0) * 100.0)
        kap = float(cohen_kappa_score(te_y, te_pred))
        cm = confusion_matrix(te_y, te_pred, labels=list(range(5))).tolist()

        # Trial-level aggregated vote across windows belonging to same held-out trial
        tid = spl["tid_te"]
        n_orig = spl["n_orig_te"]
        tr_ok = 0
        for t_i in range(n_orig):
            m = tid == t_i
            if np.any(m):
                p_lbl = int(te_logits[m].mean(axis=0).argmax())
                t_lbl = int(te_y[m][0])
                tr_ok += int(p_lbl == t_lbl)
        trial_acc = float(tr_ok / max(n_orig, 1) * 100.0)

        r = {"subject_id": sid, "val_bal": round(best_val, 2), "window_acc": round(win_acc, 2), "trial_acc": round(trial_acc, 2), "macro_f1": round(mf1, 2), "kappa": round(kap, 4), "n_te_win": int(len(te_y)), "cm": cm}
        c_p.write_text(json.dumps(r), encoding="utf-8")
        per_subj.append(r)
        win_accs.append(win_acc); trial_accs.append(trial_acc); f1s.append(mf1); kappas.append(kap)
        agg_cm_win += np.asarray(cm, dtype=np.int64)
        if sid % 10 == 0 or sid == max_subjects:
            print(f"  [{exp_id} up to S{sid:03d}] Running Mean -> WinAcc={np.mean(win_accs):.2f}% | TrialAcc={np.mean(trial_accs):.2f}% | Kappa={np.mean(kappas):.3f}", flush=True)

    out = {
        "experiment_id": exp_id,
        "protocol": f"PhysioNet_109_Subject_Dependent_7_1_2_rest_{rest_source}",
        "spec": spec,
        "n_subjects": len(per_subj),
        "n_params": n_params,
        "flops": n_flops,
        "window_accuracy": summarize_subjects(win_accs),
        "trial_accuracy": summarize_subjects(trial_accs),
        "macro_f1": summarize_subjects(f1s),
        "cohen_kappa": summarize_subjects(kappas),
        "agg_cm_window": agg_cm_win.tolist(),
        "per_subject": per_subj,
    }
    summary_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


class FixedFIRBankWrapper(nn.Module):
    """Non-trainable FIR Hamming filter bank (Conv1d groups=C) wrapping multi-band models cleanly in RAM."""

    def __init__(self, core: nn.Module, in_channels: int = 64, bands_key: str = "opt_4_bands", fs: float = 160.0, numtaps: int = 33):
        super().__init__()
        self.core = core
        self.in_channels = in_channels
        bands = BAND_PRESETS[bands_key]
        self.n_bands = len(bands)
        kernels = []
        for lo, hi in bands:
            hi_c = min(float(hi), 0.49 * fs)
            lo_c = max(float(lo), 0.5)
            h = firwin(numtaps, [lo_c, hi_c], pass_zero=False, fs=fs).astype(np.float32)
            kernels.append(h)
        # Weight shape for Conv1d(C, n_bands*C, K, groups=C): (n_bands*C, 1, K)
        # In PyTorch groups=C, group c (channel c) uses output channels [c*n_bands : (c+1)*n_bands]
        w = torch.zeros(in_channels * self.n_bands, 1, numtaps, dtype=torch.float32)
        for c in range(in_channels):
            for b, h in enumerate(kernels):
                w[c * self.n_bands + b, 0, :] = torch.from_numpy(h)
        self.register_buffer("fir_w", w)
        self.pad = numtaps // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) -> fir conv -> (B, C, n_bands, T) -> (B, n_bands, C, T)
        bsz, ch, t_len = x.shape
        y = torch.nn.functional.conv1d(x, self.fir_w, bias=None, padding=self.pad, groups=ch)
        y = y.view(bsz, ch, self.n_bands, t_len).permute(0, 2, 1, 3).contiguous()
        return self.core(y)


def run_pn_109_pooled_subject_dependent(
    exp_id: str,
    spec: dict[str, Any],
    max_subjects: int = 109,
    force: bool = False,
) -> dict[str, Any]:
    """
    Matched Lian et al. (2025) 109-Subject Pooled Subject-Dependent 7:1:2 Protocol:
      - Each subject's MI trials split 70/10/20 stratified BEFORE sliding-window slicing.
      - Each subject's R02 rest split chronologically 70/10/20 with stride gap BEFORE slicing.
      - Strict training-only per-subject EA & scaling before pooling across all 109 subjects.
      - Evaluates both overall pooled test window metrics AND per-subject 109-subject trial/window stats.
    """
    out_dir = ROOT / "reports" / "phase3" / "benchmarks" / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "summary.json"
    if sum_p.exists() and not force:
        return json.loads(sum_p.read_text(encoding="utf-8"))

    bands = spec.get("bands", "opt_4_bands")
    win_len = int(spec.get("win_len", 320))
    stride = int(spec.get("stride", 64))
    rest_source = spec.get("rest_source", "r02")
    use_ea = bool(spec.get("use_ea", True))

    tr_xs, tr_ys, va_xs, va_ys, te_xs, te_ys, te_sids, te_tids = [], [], [], [], [], [], [], []
    tid_offset = 0
    for sid in range(1, max_subjects + 1):
        spl = load_subject_5class_splits(sid, rest_source=rest_source, win_len=win_len, stride=stride, bands="raw", seed=42)
        if spl is None:
            continue
        xtr, xva, xte = spl["X_tr"], spl["X_va"], spl["X_te"]
        if use_ea:
            # Strict training-only subject Euclidean Alignment (zero val/test data touched)
            R_tr = compute_euclid_alignment_matrix(xtr)
            xtr = apply_ea_transform(xtr, R_tr)
            xva = apply_ea_transform(xva, R_tr)
            xte = apply_ea_transform(xte, R_tr)
        tr_xs.append(xtr.astype(np.float16)); tr_ys.append(spl["y_tr"])
        va_xs.append(xva.astype(np.float16)); va_ys.append(spl["y_va"])
        te_xs.append(xte.astype(np.float16)); te_ys.append(spl["y_te"])
        te_sids.append(np.full(len(spl["y_te"]), sid, dtype=np.int32))
        te_tids.append(spl["tid_te"].astype(np.int64) + tid_offset)
        tid_offset += int(spl["n_orig_te"])

    X_tr = np.concatenate(tr_xs, axis=0); y_tr = np.concatenate(tr_ys, axis=0)
    X_va = np.concatenate(va_xs, axis=0); y_va = np.concatenate(va_ys, axis=0)
    X_te = np.concatenate(te_xs, axis=0); y_te = np.concatenate(te_ys, axis=0)
    sids_te = np.concatenate(te_sids, axis=0); tids_te = np.concatenate(te_tids, axis=0)
    print(f"  [{exp_id}] Pooled 109-subj windows: Train={len(y_tr):,} | Val={len(y_va):,} | Test={len(y_te):,}", flush=True)

    set_seed(int(spec.get("seed", 42)))
    n_bands = 1 if bands == "raw" else len(BAND_PRESETS[bands])
    core = build_pn_model(spec, 64, 5, n_bands=n_bands, n_times=win_len)
    model: nn.Module = core if bands == "raw" else FixedFIRBankWrapper(core, 64, bands_key=bands, fs=160.0)

    n_params, n_flops = count_params_and_flops(model, (64, win_len))
    opt = torch.optim.AdamW(model.parameters(), lr=float(spec.get("lr", 1.5e-3)), weight_decay=float(spec.get("weight_decay", 1e-3)))
    epochs = int(spec.get("epochs", 35))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    counts = np.bincount(y_tr, minlength=5).astype(np.float32)
    wts = counts.sum() / (5.0 * np.maximum(counts, 1.0))
    crit = nn.CrossEntropyLoss(weight=torch.from_numpy(wts), label_smoothing=0.05)

    bs = int(spec.get("batch_size", 256))
    best_val = -1.0
    best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    pat = 0
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()

    def _eval_batches(X_arr: np.ndarray) -> np.ndarray:
        model.eval()
        logits_l = []
        with torch.no_grad():
            for i in range(0, len(X_arr), bs * 2):
                bx = torch.from_numpy(X_arr[i : i + bs * 2].astype(np.float32))
                logits_l.append(model(bx).numpy())
        return np.concatenate(logits_l, axis=0)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(y_tr))
        tr_l = 0.0
        for i in range(0, len(y_tr), bs):
            idx = perm[i : i + bs]
            bx = torch.from_numpy(X_tr[idx].astype(np.float32))
            by = torch.from_numpy(y_tr[idx])
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_l += float(loss.item()) * len(by)
        sched.step()
        va_logits = _eval_batches(X_va)
        v_acc = float(accuracy_score(y_va, va_logits.argmax(1)) * 100.0)
        if v_acc > best_val + 1e-4:
            best_val = v_acc
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            pat = 0
        else:
            pat += 1
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"    Epoch {ep+1:02d}/{epochs} | TrainLoss={tr_l/len(y_tr):.4f} | ValAcc={v_acc:.2f}% (Best={best_val:.2f}%)", flush=True)
        if pat >= int(spec.get("patience", 10)):
            break

    train_time_s = time.perf_counter() - t0
    model.load_state_dict(best_st)
    if spec.get("save_ckpt_path"):
        ckpt_p = ROOT / spec["save_ckpt_path"]
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_st, ckpt_p)
    te_logits = _eval_batches(X_te)
    te_pred = te_logits.argmax(1)
    win_acc = float(accuracy_score(y_te, te_pred) * 100.0)
    bal_acc = float(balanced_accuracy_score(y_te, te_pred) * 100.0)
    mf1 = float(f1_score(y_te, te_pred, average="macro", zero_division=0) * 100.0)
    kap = float(cohen_kappa_score(y_te, te_pred))
    cm = confusion_matrix(y_te, te_pred, labels=list(range(5))).tolist()

    # Aggregate trial accuracy & per-subject breakdown
    per_subj = []
    subj_win_accs, subj_trial_accs = [], []
    for sid in np.unique(sids_te):
        sm = sids_te == sid
        sw = float(accuracy_score(y_te[sm], te_pred[sm]) * 100.0)
        tids_s = np.unique(tids_te[sm])
        ok = 0
        for tid in tids_s:
            tm = tids_te == tid
            ok += int(int(te_logits[tm].mean(0).argmax()) == int(y_te[tm][0]))
        st = float(ok / max(len(tids_s), 1) * 100.0)
        per_subj.append({"subject_id": int(sid), "window_acc": round(sw, 2), "trial_acc": round(st, 2), "n_test_win": int(sm.sum())})
        subj_win_accs.append(sw); subj_trial_accs.append(st)

    overall_trial_acc = float(np.mean(subj_trial_accs))
    out = {
        "experiment_id": exp_id,
        "protocol": f"PhysioNet_109_Pooled_Subject_Dependent_7_1_2_rest_{rest_source}",
        "spec": spec,
        "n_subjects": len(per_subj),
        "n_params": n_params,
        "flops": n_flops,
        "train_time_s": round(train_time_s, 1),
        "n_train_win": int(len(y_tr)),
        "n_val_win": int(len(y_va)),
        "n_test_win": int(len(y_te)),
        "val_best_acc": round(best_val, 2),
        "pooled_window_acc": round(win_acc, 2),
        "pooled_balanced_acc": round(bal_acc, 2),
        "pooled_macro_f1": round(mf1, 2),
        "pooled_kappa": round(kap, 4),
        "subject_window_acc": summarize_subjects(subj_win_accs),
        "subject_trial_acc": summarize_subjects(subj_trial_accs),
        "agg_cm_window": cm,
        "per_subject": per_subj,
    }
    sum_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_pn_109_sstl_and_riemann(
    pretrained_ckpt: Path = ROOT / "checkpoints" / "phase3" / "pn_pool_fb_neuralis.pt",
    max_subjects: int = 109,
    force: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """
    Evaluate all 109 PhysioNet subjects under strict zero-leak 7:1:2 post-split windowing:
      1. PN_SSTL_fb_neuralis_109: Subject-Specific Transfer Learning fine-tuned from 109-subj pool ckpt
      2. PN_SD_riemann_ts_109: 64-ch 4-band Log-Euclidean Riemannian Tangent LR (fit on 70% train only)
      3. PN_SD_hybrid_109: Parameter-free 0.5/0.5 soft-vote fusion of (1) + (2)
    """
    from sklearn.linear_model import LogisticRegression

    base_dir = ROOT / "reports" / "phase3" / "benchmarks"
    cache_dir = base_dir / "PN_SSTL_hybrid_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ids = ("PN_SSTL_fb_neuralis_109", "PN_SD_riemann_ts_109", "PN_SD_hybrid_109")
    for eid in ids:
        (base_dir / eid).mkdir(parents=True, exist_ok=True)
    if all((base_dir / eid / "summary.json").exists() for eid in ids) and not force:
        return tuple(json.loads((base_dir / eid / "summary.json").read_text(encoding="utf-8")) for eid in ids)  # type: ignore

    pool_spec = {"arch": "fb_neuralis", "bands": "opt_4_bands", "spatial_mult": 24, "kernel_sizes": (3, 7), "hidden_dim": 192, "dropout": 0.35}
    base_state = torch.load(pretrained_ckpt, map_location="cpu", weights_only=True)
    core_ref = build_pn_model(pool_spec, 64, 5, n_bands=4, n_times=320)
    wrap_ref = FixedFIRBankWrapper(core_ref, 64, bands_key="opt_4_bands", fs=160.0)
    nn_params, nn_flops = count_params_and_flops(wrap_ref, (64, 320))

    iu = np.triu_indices(64)
    tw = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0)).astype(np.float32)
    ts_dim = 4 * len(tw)
    ts_params = 5 * ts_dim + 5

    def _ts_features(x_4d: np.ndarray) -> np.ndarray:
        parts = []
        eye = 0.05 * np.eye(64, dtype=np.float64)
        for b in range(4):
            xb = x_4d[:, b].astype(np.float64)
            cov = np.einsum("nct,ndt->ncd", xb, xb) / float(xb.shape[-1]) + eye
            ev, evec = np.linalg.eigh(cov)
            lc = np.einsum("ncd,nd,ned->nce", evec, np.log(np.clip(ev, 1e-5, None)), evec)
            parts.append((lc[:, iu[0], iu[1]] * tw).astype(np.float32))
        return np.concatenate(parts, axis=1)

    rows_sstl, rows_ts, rows_hyb = [], [], []
    cms = {k: np.zeros((5, 5), dtype=np.int64) for k in ids}

    for sid in range(1, max_subjects + 1):
        c_p = cache_dir / f"S{sid:03d}.json"
        if c_p.exists() and not force:
            rec = json.loads(c_p.read_text(encoding="utf-8"))
        else:
            spl_raw = load_subject_5class_splits(sid, rest_source="r02", win_len=320, stride=64, bands="raw", seed=42)
            if spl_raw is None:
                continue
            set_seed(42 + sid)
            xtr, xva, xte = spl_raw["X_tr"], spl_raw["X_va"], spl_raw["X_te"]
            R_tr = compute_euclid_alignment_matrix(xtr)
            xtr_ea = apply_ea_transform(xtr, R_tr)
            xva_ea = apply_ea_transform(xva, R_tr)
            xte_ea = apply_ea_transform(xte, R_tr)

            # 1) SS-TL Fine-tuning strictly on xtr_ea, model selection on xva_ea
            core = build_pn_model(pool_spec, 64, 5, n_bands=4, n_times=320)
            model = FixedFIRBankWrapper(core, 64, bands_key="opt_4_bands", fs=160.0)
            model.load_state_dict(base_state)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-3)
            counts = np.bincount(spl_raw["y_tr"], minlength=5).astype(np.float32)
            wts = counts.sum() / (5.0 * np.maximum(counts, 1.0))
            crit = nn.CrossEntropyLoss(weight=torch.from_numpy(wts), label_smoothing=0.05)
            loader = DataLoader(TensorDataset(torch.from_numpy(xtr_ea), torch.from_numpy(spl_raw["y_tr"])), batch_size=32, shuffle=True)
            va_t, te_t = torch.from_numpy(xva_ea), torch.from_numpy(xte_ea)

            best_v, best_st = -1.0, {k: v.cpu().clone() for k, v in model.state_dict().items()}
            for _ in range(15):
                model.train()
                for bx, by in loader:
                    opt.zero_grad()
                    loss = crit(model(bx), by)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                model.eval()
                with torch.no_grad():
                    v_a = float(balanced_accuracy_score(spl_raw["y_va"], model(va_t).argmax(1).numpy()) * 100.0)
                if v_a > best_v + 1e-4:
                    best_v = v_a
                    best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best_st)
            model.eval()
            with torch.no_grad():
                p_sstl = torch.softmax(model(te_t), dim=1).numpy()

            # 2) 4-band 64ch Log-Euclidean Riemannian TS on training-aligned bands (fit strictly on train!)
            with torch.no_grad():
                def _to_4b(x_arr: np.ndarray) -> np.ndarray:
                    xt = torch.from_numpy(x_arr)
                    y = torch.nn.functional.conv1d(xt, wrap_ref.fir_w, bias=None, padding=wrap_ref.pad, groups=64)
                    return y.view(len(xt), 64, 4, 320).permute(0, 2, 1, 3).numpy()
                ftr = _ts_features(_to_4b(xtr_ea))
                fva = _ts_features(_to_4b(xva_ea))
                fte = _ts_features(_to_4b(xte_ea))

            best_c, best_cv = 0.02, -1.0
            for c_val in [0.005, 0.02, 0.1, 0.5]:
                clf = LogisticRegression(C=c_val, max_iter=300, class_weight="balanced").fit(ftr, spl_raw["y_tr"])
                sc = float(balanced_accuracy_score(spl_raw["y_va"], clf.predict(fva)))
                if sc > best_cv:
                    best_cv, best_c = sc, c_val
            clf_final = LogisticRegression(C=best_c, max_iter=300, class_weight="balanced").fit(ftr, spl_raw["y_tr"])
            p_ts = clf_final.predict_proba(fte)
            p_hyb = 0.5 * p_sstl + 0.5 * p_ts

            def _score_probs(pr: np.ndarray) -> dict[str, Any]:
                pred = pr.argmax(1)
                tid = spl_raw["tid_te"]
                n_orig = spl_raw["n_orig_te"]
                ok = 0
                for t_i in range(n_orig):
                    m = tid == t_i
                    if np.any(m):
                        ok += int(int(pr[m].mean(0).argmax()) == int(spl_raw["y_te"][m][0]))
                return {
                    "subject_id": sid,
                    "window_acc": round(float(accuracy_score(spl_raw["y_te"], pred) * 100.0), 2),
                    "trial_acc": round(float(ok / max(n_orig, 1) * 100.0), 2),
                    "macro_f1": round(float(f1_score(spl_raw["y_te"], pred, average="macro", zero_division=0) * 100.0), 2),
                    "kappa": round(float(cohen_kappa_score(spl_raw["y_te"], pred)), 4),
                    "cm": confusion_matrix(spl_raw["y_te"], pred, labels=list(range(5))).tolist(),
                }

            rec = {
                "subject_id": sid,
                "best_C": best_c,
                "sstl": _score_probs(p_sstl),
                "ts": _score_probs(p_ts),
                "hyb": _score_probs(p_hyb),
            }
            c_p.write_text(json.dumps(rec), encoding="utf-8")

        rows_sstl.append(rec["sstl"]); rows_ts.append(rec["ts"]); rows_hyb.append(rec["hyb"])
        cms[ids[0]] += np.asarray(rec["sstl"]["cm"], dtype=np.int64)
        cms[ids[1]] += np.asarray(rec["ts"]["cm"], dtype=np.int64)
        cms[ids[2]] += np.asarray(rec["hyb"]["cm"], dtype=np.int64)
        if sid % 10 == 0 or sid == max_subjects:
            print(
                f"  [SSTL+TS up to S{sid:03d}] SS-TL Trial={np.mean([r['trial_acc'] for r in rows_sstl]):.2f}% | "
                f"TS64 Trial={np.mean([r['trial_acc'] for r in rows_ts]):.2f}% | "
                f"Hybrid Trial={np.mean([r['trial_acc'] for r in rows_hyb]):.2f}%",
                flush=True,
            )

    outs = []
    for eid, rows, np_cnt, fl in [
        (ids[0], rows_sstl, nn_params, nn_flops),
        (ids[1], rows_ts, ts_params, 0),
        (ids[2], rows_hyb, nn_params + ts_params, nn_flops),
    ]:
        out = {
            "experiment_id": eid,
            "protocol": "PhysioNet_109_Subject_Dependent_7_1_2_rest_r02",
            "n_subjects": len(rows),
            "n_params": np_cnt,
            "flops": fl,
            "window_accuracy": summarize_subjects([r["window_acc"] for r in rows]),
            "trial_accuracy": summarize_subjects([r["trial_acc"] for r in rows]),
            "macro_f1": summarize_subjects([r["macro_f1"] for r in rows]),
            "cohen_kappa": summarize_subjects([r["kappa"] for r in rows]),
            "agg_cm_window": cms[eid].tolist(),
            "per_subject": rows,
        }
        (base_dir / eid / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        outs.append(out)
    return tuple(outs)  # type: ignore
