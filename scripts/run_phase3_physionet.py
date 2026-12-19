"""Phase E/F/H Runner for Full 109-Subject PhysioNet EEGMMIDB (Subject-Dependent 7:1:2 + Cross-Subject GroupKFold)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.phase3_pn_runner import (
    PN_DIR,
    build_pn_model,
    run_pn_109_pooled_subject_dependent,
    run_pn_109_sstl_and_riemann,
    run_pn_109_subject_dependent,
    set_seed,
    summarize_subjects,
)
from preprocessing.filter_bank import filter_bank_decompose

PN_EXPERIMENTS: dict[str, dict] = {
    # Per-subject independent 7:1:2 (109 separate models, 2.0s / 320-pt windows, stride=40)
    "PN_SD_neuralis_v2_r02": {"arch": "neuralis_v2", "bands": "raw", "rest_source": "r02", "win_len": 320, "stride": 40, "epochs": 45, "patience": 12, "lr": 1.5e-3, "batch_size": 32},
    "PN_SD_eegnet_r02": {"arch": "eegnet", "bands": "raw", "rest_source": "r02", "win_len": 320, "stride": 40, "epochs": 45, "patience": 12, "lr": 1.5e-3, "batch_size": 32},
    "PN_SD_fbcnet_r02": {"arch": "fbcnet", "bands": "opt_4_bands", "rest_source": "r02", "win_len": 320, "stride": 40, "epochs": 45, "patience": 12, "lr": 1.5e-3, "batch_size": 32},
    "PN_SD_msstnet_r02": {"arch": "msstnet", "bands": "opt_4_bands", "rest_source": "r02", "win_len": 320, "stride": 40, "epochs": 45, "patience": 12, "lr": 1.5e-3, "batch_size": 32},
    "PN_SD_fb_neuralis_compact_r02": {"arch": "fb_neuralis", "bands": "opt_4_bands", "rest_source": "r02", "win_len": 320, "stride": 40, "spatial_mult": 12, "kernel_sizes": (3, 7), "hidden_dim": 0, "epochs": 45, "patience": 12, "lr": 1.5e-3, "batch_size": 32},
    "PN_SD_fb_neuralis_r02": {"arch": "fb_neuralis", "bands": "opt_4_bands", "rest_source": "r02", "win_len": 320, "stride": 40, "spatial_mult": 12, "branch_channels": 6, "hidden_dim": 128, "epochs": 45, "patience": 12, "lr": 1.5e-3, "batch_size": 32},
    # Sensitivity check with T0 inter-trial rest instead of R02 eyes-closed rest
    "PN_SD_fb_neuralis_t0": {"arch": "fb_neuralis", "bands": "opt_4_bands", "rest_source": "t0", "win_len": 320, "stride": 40, "spatial_mult": 12, "kernel_sizes": (3, 7), "hidden_dim": 0, "epochs": 45, "patience": 12, "lr": 1.5e-3, "batch_size": 32},
    "PN_SD_msstnet_t0": {"arch": "msstnet", "bands": "opt_4_bands", "rest_source": "t0", "win_len": 320, "stride": 40, "epochs": 45, "patience": 12, "lr": 1.5e-3, "batch_size": 32},
}

PN_POOLED_EXPERIMENTS: dict[str, dict] = {
    "PN_POOL_eegnet_r02": {"arch": "eegnet", "bands": "raw", "rest_source": "r02", "win_len": 320, "stride": 80, "use_ea": True, "epochs": 25, "patience": 8, "lr": 2.5e-3, "batch_size": 256},
    "PN_POOL_fbcnet_r02": {"arch": "fbcnet", "bands": "opt_4_bands", "rest_source": "r02", "win_len": 320, "stride": 80, "use_ea": True, "epochs": 25, "patience": 8, "lr": 2.5e-3, "batch_size": 256},
    "PN_POOL_msstnet_r02": {"arch": "msstnet", "bands": "opt_4_bands", "rest_source": "r02", "win_len": 320, "stride": 80, "use_ea": True, "epochs": 25, "patience": 8, "lr": 2.5e-3, "batch_size": 256},
    "PN_POOL_fb_neuralis_noea_r02": {"arch": "fb_neuralis", "bands": "opt_4_bands", "rest_source": "r02", "win_len": 320, "stride": 80, "use_ea": False, "spatial_mult": 24, "kernel_sizes": (3, 7), "hidden_dim": 192, "dropout": 0.35, "epochs": 25, "patience": 8, "lr": 2.5e-3, "batch_size": 256},
    "PN_POOL_fb_neuralis_r02": {"arch": "fb_neuralis", "bands": "opt_4_bands", "rest_source": "r02", "win_len": 320, "stride": 80, "use_ea": True, "spatial_mult": 24, "kernel_sizes": (3, 7), "hidden_dim": 192, "dropout": 0.35, "epochs": 25, "patience": 8, "lr": 2.5e-3, "batch_size": 256, "save_ckpt_path": "checkpoints/phase3/pn_pool_fb_neuralis.pt"},
}


def run_pn_109_cross_subject_5fold(force: bool = False) -> dict:
    """Subject-disjoint 5-fold GroupKFold across all 109 subjects (original 4.0s MI + T0 balanced trials)."""
    out_dir = ROOT / "reports" / "phase3" / "benchmarks" / "PN_CS_5fold_109"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "summary.json"
    if sum_p.exists() and not force:
        return json.loads(sum_p.read_text(encoding="utf-8"))

    Xs, ys, groups = [], [], []
    rng = np.random.default_rng(42)
    for sid in range(1, 110):
        npz_p = PN_DIR / f"S{sid:03d}.npz"
        if not npz_p.exists():
            continue
        d = np.load(npz_p)
        X_mi, y_mi, X_t0 = d["X_mi"], d["y_mi"], d["X_t0"]
        if len(y_mi) < 20 or len(X_t0) < 10:
            continue
        k_t0 = min(len(X_t0), max(int(round(len(y_mi) / 4.0)), 10))
        pick = rng.choice(len(X_t0), size=k_t0, replace=False)
        x_sub = np.concatenate([X_t0[pick], X_mi], axis=0)
        y_sub = np.concatenate([np.zeros(k_t0, dtype=np.int64), y_mi], axis=0)
        # 8-30 Hz zero-phase filter + per-trial z-score (consistent subject-independent setup)
        x_f = filter_bank_decompose(x_sub, fs=160.0, bands="full_8_30")[:, 0]
        mu = x_f.mean(axis=-1, keepdims=True)
        sd = x_f.std(axis=-1, keepdims=True) + 1e-8
        x_f = ((x_f - mu) / sd).astype(np.float32)
        Xs.append(x_f)
        ys.append(y_sub)
        groups.append(np.full(len(y_sub), sid, dtype=np.int64))

    X_all = np.concatenate(Xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    g_all = np.concatenate(groups, axis=0)
    print(f"Loaded 109-subject cross-subject pool: X={X_all.shape}, subjects={len(np.unique(g_all))}", flush=True)

    gkf = GroupKFold(n_splits=5)
    fold_accs, fold_f1s, fold_kappas = [], [], []
    agg_cm = np.zeros((5, 5), dtype=np.int64)
    per_fold = []

    for f_idx, (tr_idx, te_idx) in enumerate(gkf.split(X_all, y_all, g_all)):
        f_cache = out_dir / f"fold_{f_idx}.json"
        if f_cache.exists() and not force:
            r = json.loads(f_cache.read_text(encoding="utf-8"))
            per_fold.append(r)
            fold_accs.append(r["accuracy"]); fold_f1s.append(r["macro_f1"]); fold_kappas.append(r["kappa"])
            agg_cm += np.asarray(r["cm"], dtype=np.int64)
            continue

        # Split train subjects into 85% train subjects / 15% val subjects
        tr_subjs = np.unique(g_all[tr_idx])
        rng_f = np.random.default_rng(42 + f_idx)
        val_subjs = set(rng_f.choice(tr_subjs, size=max(int(round(0.15 * len(tr_subjs))), 1), replace=False).tolist())
        is_va = np.array([g in val_subjs for g in g_all[tr_idx]])
        real_tr = tr_idx[~is_va]
        real_va = tr_idx[is_va]

        set_seed(42 + f_idx)
        model = build_pn_model({"arch": "neuralis_v2"}, 64, 5, 1, 640)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        epochs = 25
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)

        loader = DataLoader(TensorDataset(torch.from_numpy(X_all[real_tr]), torch.from_numpy(y_all[real_tr])), batch_size=128, shuffle=True)
        va_x, va_y = torch.from_numpy(X_all[real_va]), y_all[real_va]
        te_x, te_y = torch.from_numpy(X_all[te_idx]), y_all[te_idx]

        best_val = -1.0
        best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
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
                v_acc = float((model(va_x).argmax(1).numpy() == va_y).mean() * 100.0)
            if v_acc > best_val:
                best_val = v_acc
                best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            te_pred = model(te_x).argmax(1).numpy()
        acc = float(accuracy_score(te_y, te_pred) * 100.0)
        mf1 = float(f1_score(te_y, te_pred, average="macro", zero_division=0) * 100.0)
        kap = float(cohen_kappa_score(te_y, te_pred))
        cm = confusion_matrix(te_y, te_pred, labels=list(range(5))).tolist()
        r = {"fold": f_idx, "n_test_subjs": int(len(np.unique(g_all[te_idx]))), "n_test_trials": int(len(te_y)), "val_acc": round(best_val, 2), "accuracy": round(acc, 2), "macro_f1": round(mf1, 2), "kappa": round(kap, 4), "cm": cm}
        f_cache.write_text(json.dumps(r), encoding="utf-8")
        per_fold.append(r)
        fold_accs.append(acc); fold_f1s.append(mf1); fold_kappas.append(kap)
        agg_cm += np.asarray(cm, dtype=np.int64)
        print(f"  [PN Cross-Subj Fold {f_idx}] Val={best_val:.2f}% | Test={acc:.2f}% | F1={mf1:.2f}% | Kappa={kap:.3f}", flush=True)

    out = {
        "experiment_id": "PN_CS_5fold_109",
        "protocol": "PhysioNet_109_Cross_Subject_5Fold_GroupKFold",
        "n_subjects": int(len(np.unique(g_all))),
        "total_trials": int(len(y_all)),
        "accuracy": summarize_subjects(fold_accs),
        "macro_f1": summarize_subjects(fold_f1s),
        "cohen_kappa": summarize_subjects(fold_kappas),
        "agg_cm": agg_cm.tolist(),
        "per_fold": per_fold,
    }
    sum_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description="Run full 109-subject PhysioNet Phase 3 experiments.")
    parser.add_argument("--exp", type=str, default=None)
    parser.add_argument("--max-subjects", type=int, default=109)
    parser.add_argument("--cross-subject", action="store_true")
    parser.add_argument("--pooled-sd", action="store_true")
    parser.add_argument("--sstl-riemann", action="store_true")
    parser.add_argument("--all-sd", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.exp:
        if args.exp in PN_POOLED_EXPERIMENTS:
            res = run_pn_109_pooled_subject_dependent(args.exp, PN_POOLED_EXPERIMENTS[args.exp], max_subjects=args.max_subjects, force=args.force)
            print(f"\n=> {args.exp}: PoolWin={res['pooled_window_acc']:.2f}% | SubjTrial={res['subject_trial_acc']['mean']:.2f}±{res['subject_trial_acc']['std']:.2f}% | Kappa={res['pooled_kappa']:.3f}")
        else:
            res = run_pn_109_subject_dependent(args.exp, PN_EXPERIMENTS[args.exp], max_subjects=args.max_subjects, force=args.force)
            print(f"\n=> {args.exp}: WinAcc={res['window_accuracy']['mean']:.2f}±{res['window_accuracy']['std']:.2f}% | TrialAcc={res['trial_accuracy']['mean']:.2f}±{res['trial_accuracy']['std']:.2f}% | Kappa={res['cohen_kappa']['mean']:.3f}")
    elif args.pooled_sd:
        for eid, sp in PN_POOLED_EXPERIMENTS.items():
            res = run_pn_109_pooled_subject_dependent(eid, sp, max_subjects=args.max_subjects, force=args.force)
            print(f"=> {eid}: PoolWin={res['pooled_window_acc']:.2f}% | SubjTrial={res['subject_trial_acc']['mean']:.2f}±{res['subject_trial_acc']['std']:.2f}% | Kappa={res['pooled_kappa']:.3f}")
    elif args.all_sd:
        for eid, sp in PN_EXPERIMENTS.items():
            res = run_pn_109_subject_dependent(eid, sp, max_subjects=args.max_subjects, force=args.force)
            print(f"=> {eid}: WinAcc={res['window_accuracy']['mean']:.2f}±{res['window_accuracy']['std']:.2f}% | TrialAcc={res['trial_accuracy']['mean']:.2f}±{res['trial_accuracy']['std']:.2f}% | Kappa={res['cohen_kappa']['mean']:.3f}")
    if args.sstl_riemann:
        sstl, ts, hyb = run_pn_109_sstl_and_riemann(max_subjects=args.max_subjects, force=args.force)
        print(f"\n=> PN 109 SS-TL: Win={sstl['window_accuracy']['mean']:.2f}% | Trial={sstl['trial_accuracy']['mean']:.2f}% | Kappa={sstl['cohen_kappa']['mean']:.3f}")
        print(f"=> PN 109 TS64:  Win={ts['window_accuracy']['mean']:.2f}% | Trial={ts['trial_accuracy']['mean']:.2f}% | Kappa={ts['cohen_kappa']['mean']:.3f}")
        print(f"=> PN 109 Hybrid:Win={hyb['window_accuracy']['mean']:.2f}% | Trial={hyb['trial_accuracy']['mean']:.2f}% | Kappa={hyb['cohen_kappa']['mean']:.3f}")
    if args.cross_subject:
        cs = run_pn_109_cross_subject_5fold(force=args.force)
        print(f"\n=> PN 109 Cross-Subject 5-Fold: Acc={cs['accuracy']['mean']:.2f}±{cs['accuracy']['std']:.2f}% | Kappa={cs['cohen_kappa']['mean']:.3f}")


if __name__ == "__main__":
    main()
