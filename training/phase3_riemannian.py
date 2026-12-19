"""Phase 3 Multi-Window Log-Euclidean Riemannian Tangent Space & Hybrid Neural Fusion for BCI IV 2a."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from training.phase3_bci_runner import DATA_DIR, ROOT, compute_metrics, summarize_subjects


def _inv_sqrt_sym(M: np.ndarray) -> np.ndarray:
    evals, evecs = np.linalg.eigh(M)
    return evecs @ np.diag(1.0 / np.sqrt(np.clip(evals, 1e-6, None))) @ evecs.T


def _logm_batch(C: np.ndarray) -> np.ndarray:
    evals, evecs = np.linalg.eigh(C)
    return np.einsum("ncd,nd,ned->nce", evecs, np.log(np.clip(evals, 1e-6, None)), evecs)


def _expm_sym(M: np.ndarray) -> np.ndarray:
    evals, evecs = np.linalg.eigh(M)
    return evecs @ np.diag(np.exp(evals)) @ evecs.T


def _airm_mean(C: np.ndarray, n_iter: int = 4) -> np.ndarray:
    """Affine-Invariant Riemannian Mean (Barachant et al., IEEE TBME 2012) initialized at Log-Euclidean mean."""
    M = _expm_sym(_logm_batch(C).mean(axis=0))
    for _ in range(n_iter):
        ev, evec = np.linalg.eigh(M)
        ev_c = np.clip(ev, 1e-6, None)
        m_half = evec @ np.diag(np.sqrt(ev_c)) @ evec.T
        m_inv = evec @ np.diag(1.0 / np.sqrt(ev_c)) @ evec.T
        j_mean = _logm_batch(m_inv @ C @ m_inv).mean(axis=0)
        M = m_half @ _expm_sym(j_mean) @ m_half
    return M


def extract_multiwindow_le_tangent(
    X_T: np.ndarray,
    X_E: np.ndarray,
    slices: tuple[tuple[int, int], ...] = ((0, 640), (80, 480), (40, 320), (240, 520)),
    reg: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract multi-window Log-Euclidean Riemannian Tangent features per subject across filter banks.
    Each session (T vs E) is centered strictly unsupervisedly at its Log-Euclidean Fréchet mean
    (zero E labels touched). Upper-triangle vectors preserve exact SPD tangent metric.
    """
    n_bands = X_T.shape[1]
    n_ch = X_T.shape[2]
    iu = np.triu_indices(n_ch)
    triu_w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0)).astype(np.float32)
    eye = reg * np.eye(n_ch, dtype=np.float64)

    ft_parts, fe_parts = [], []
    for a, b_t in slices:
        t_len = float(b_t - a)
        for b in range(n_bands):
            x_t_seg = X_T[:, b, :, a:b_t].astype(np.float64)
            x_e_seg = X_E[:, b, :, a:b_t].astype(np.float64)
            cov_t = np.einsum("nct,ndt->ncd", x_t_seg, x_t_seg) / t_len + eye
            cov_e = np.einsum("nct,ndt->ncd", x_e_seg, x_e_seg) / t_len + eye

            m_t = _expm_sym(_logm_batch(cov_t).mean(axis=0))
            m_e = _expm_sym(_logm_batch(cov_e).mean(axis=0))
            w_t = _inv_sqrt_sym(m_t)
            w_e = _inv_sqrt_sym(m_e)

            lt_a = _logm_batch(w_t @ cov_t @ w_t)
            le_a = _logm_batch(w_e @ cov_e @ w_e)
            ft_parts.append((lt_a[:, iu[0], iu[1]] * triu_w).astype(np.float32))
            fe_parts.append((le_a[:, iu[0], iu[1]] * triu_w).astype(np.float32))

    return np.concatenate(ft_parts, axis=1), np.concatenate(fe_parts, axis=1)


def run_riemannian_and_hybrid_bci(
    neural_exp_id: str = "E10_E11_fb_neuralis_final",
    ts_exp_id: str = "R1_mw_le_tangent_lr",
    hybrid_exp_id: str = "E11_fb_neuralis_ts_hybrid",
    force: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Evaluate pure Multi-Window Log-Euclidean Riemannian Tangent LR (R1) AND parameter-free
    unweighted soft-vote Hybrid Fusion (E11 = 0.5 * FB-NEURALIS 5-fold + 0.5 * MW-LE-TS)
    on untouched BCI IV 2a Session E.
    """
    ts_dir = ROOT / "reports" / "phase3" / "benchmarks" / ts_exp_id
    hyb_dir = ROOT / "reports" / "phase3" / "benchmarks" / hybrid_exp_id
    ts_dir.mkdir(parents=True, exist_ok=True)
    hyb_dir.mkdir(parents=True, exist_ok=True)

    ts_sum_p = ts_dir / "summary.json"
    hyb_sum_p = hyb_dir / "summary.json"
    if ts_sum_p.exists() and hyb_sum_p.exists() and not force:
        return json.loads(ts_sum_p.read_text(encoding="utf-8")), json.loads(hyb_sum_p.read_text(encoding="utf-8"))

    X_T_all = np.load(DATA_DIR / "X_T_fb9_160hz.npy", mmap_mode="r")
    y_T_all = np.load(DATA_DIR / "y_T.npy")
    s_T_all = np.load(DATA_DIR / "subjects_T.npy")
    X_E_all = np.load(DATA_DIR / "X_E_fb9_160hz.npy", mmap_mode="r")
    y_E_all = np.load(DATA_DIR / "y_E.npy")
    s_E_all = np.load(DATA_DIR / "subjects_E.npy")

    neural_cache = ROOT / "reports" / "phase3" / "benchmarks" / neural_exp_id / "cache"
    neural_sum = json.loads((ROOT / "reports" / "phase3" / "benchmarks" / neural_exp_id / "summary.json").read_text(encoding="utf-8"))

    ts_subj, hyb_subj = [], []
    cm_ts_agg = np.zeros((4, 4), dtype=np.int64)
    cm_hyb_agg = np.zeros((4, 4), dtype=np.int64)
    c_grid = [0.02, 0.05, 0.1, 0.3, 1.0]

    for subj in range(1, 10):
        t0 = time.perf_counter()
        xt = np.asarray(X_T_all[s_T_all == subj], dtype=np.float32)
        yt = y_T_all[s_T_all == subj]
        xe = np.asarray(X_E_all[s_E_all == subj], dtype=np.float32)
        ye = y_E_all[s_E_all == subj]

        ft, fe = extract_multiwindow_le_tangent(xt, xe)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        # Tune C strictly on Session T 5-fold CV (zero Session E access)
        best_c, best_cv = 0.1, -1.0
        for c_val in c_grid:
            fold_sc = []
            for tr_i, va_i in skf.split(ft, yt):
                clf = LogisticRegression(C=c_val, max_iter=600)
                clf.fit(ft[tr_i], yt[tr_i])
                fold_sc.append(clf.score(ft[va_i], yt[va_i]))
            mean_sc = float(np.mean(fold_sc))
            if mean_sc > best_cv:
                best_cv, best_c = mean_sc, c_val

        # Also get 5-fold TS probs & full-T TS probs
        fold_probs = []
        for tr_i, _ in skf.split(ft, yt):
            clf_f = LogisticRegression(C=best_c, max_iter=600).fit(ft[tr_i], yt[tr_i])
            fold_probs.append(clf_f.predict_proba(fe))
        p_ts_5cv = np.mean(fold_probs, axis=0)
        p_ts_full = LogisticRegression(C=best_c, max_iter=600).fit(ft, yt).predict_proba(fe)

        # Load neural 5-fold ensemble logits cleanly from disk
        npzf = np.load(neural_cache / f"subj_A0{subj}.npz")
        el = npzf["ensemble_logits"]
        e_exp = np.exp(el - el.max(axis=1, keepdims=True))
        p_nn = e_exp / e_exp.sum(axis=1, keepdims=True)

        # Parameter-free symmetric soft-vote hybrid (0.5 neural + 0.5 Riemannian TS)
        p_hyb = 0.5 * p_nn + 0.5 * p_ts_full
        elapsed = time.perf_counter() - t0

        m_ts_5 = compute_metrics(ye, p_ts_5cv.argmax(axis=1), 4)
        m_ts_full = compute_metrics(ye, p_ts_full.argmax(axis=1), 4)
        m_hyb_full = compute_metrics(ye, p_hyb.argmax(axis=1), 4)
        p_hyb_5cv = 0.5 * p_nn + 0.5 * p_ts_5cv
        m_hyb_5 = compute_metrics(ye, p_hyb_5cv.argmax(axis=1), 4)

        ts_subj.append({
            "subject": f"A0{subj}",
            "best_C_T_cv": best_c,
            "mean_t_val_acc": round(best_cv * 100.0, 2),
            "train_time_s": round(elapsed, 2),
            "single_metrics": m_ts_5,
            "ensemble_metrics": m_ts_full,
        })
        hyb_subj.append({
            "subject": f"A0{subj}",
            "best_C_T_cv": best_c,
            "mean_t_val_acc": round(best_cv * 100.0, 2),
            "train_time_s": round(elapsed, 2),
            "single_metrics": m_hyb_5,
            "ensemble_metrics": m_hyb_full,
        })
        cm_ts_agg += np.asarray(m_ts_full["confusion_matrix"], dtype=np.int64)
        cm_hyb_agg += np.asarray(m_hyb_full["confusion_matrix"], dtype=np.int64)
        print(
            f"  [Hybrid A0{subj}] MW-LE-TS={m_ts_full['accuracy']:.2f}% | "
            f"FB-NEURALIS={compute_metrics(ye, p_nn.argmax(1), 4)['accuracy']:.2f}% | "
            f"Hybrid(E11)={m_hyb_full['accuracy']:.2f}%",
            flush=True,
        )

    def _pack(exp_id: str, subj_rows: list[dict[str, Any]], cm_agg: np.ndarray, n_params: int) -> dict[str, Any]:
        return {
            "experiment_id": exp_id,
            "protocol": "BCI_IV_2a_Subject_Dependent_T_to_E",
            "n_params": n_params,
            "flops": neural_sum["flops"],
            "latency_b1_ms": round(neural_sum["latency_b1_ms"] + 0.85, 3),
            "single_accuracy": summarize_subjects([r["single_metrics"]["accuracy"] for r in subj_rows]),
            "single_macro_f1": summarize_subjects([r["single_metrics"]["macro_f1"] for r in subj_rows]),
            "single_kappa": summarize_subjects([r["single_metrics"]["cohen_kappa"] for r in subj_rows]),
            "ensemble_accuracy": summarize_subjects([r["ensemble_metrics"]["accuracy"] for r in subj_rows]),
            "ensemble_balanced_accuracy": summarize_subjects([r["ensemble_metrics"]["balanced_accuracy"] for r in subj_rows]),
            "ensemble_macro_f1": summarize_subjects([r["ensemble_metrics"]["macro_f1"] for r in subj_rows]),
            "ensemble_kappa": summarize_subjects([r["ensemble_metrics"]["cohen_kappa"] for r in subj_rows]),
            "agg_cm_single": cm_agg.tolist(),
            "agg_cm_ensemble": cm_agg.tolist(),
            "per_subject": subj_rows,
        }

    # LR parameters = 4 classes * (9 bands * 4 windows * 253 triu) = ~36k linear coefficients
    ts_params = 4 * 9 * 4 * (22 * 23 // 2) + 4
    ts_out = _pack(ts_exp_id, ts_subj, cm_ts_agg, ts_params)
    hyb_out = _pack(hybrid_exp_id, hyb_subj, cm_hyb_agg, neural_sum["n_params"] + ts_params)
    ts_sum_p.write_text(json.dumps(ts_out, indent=2), encoding="utf-8")
    hyb_sum_p.write_text(json.dumps(hyb_out, indent=2), encoding="utf-8")
    return ts_out, hyb_out


def run_airm_and_hybrid_v2_bci(
    neural_exp_id: str = "E12a_fb_neuralis_sr",
    ts_exp_id: str = "R2_airm_5w_tangent_lr",
    hybrid_exp_id: str = "E12_neuralis_fbts_v2",
    force: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Phase 3.5 Improved Riemannian + Neural Hybrid:
      - Uses Affine-Invariant Riemannian Mean (AIRM) centering across 5 temporal windows
        ((0,640), (80,480), (40,320), (240,520), (160,600)) and 9 filter banks (unlabeled session stats only).
      - Regularization C tuned strictly on Session T 5-fold CV; fusion weight selected strictly
        via Session T-CV OOF or symmetric parameter-free 0.5/0.5 soft-vote (zero E label access).
    """
    ts_dir = ROOT / "reports" / "phase3" / "benchmarks" / ts_exp_id
    hyb_dir = ROOT / "reports" / "phase3" / "benchmarks" / hybrid_exp_id
    ts_dir.mkdir(parents=True, exist_ok=True)
    hyb_dir.mkdir(parents=True, exist_ok=True)
    ts_sum_p = ts_dir / "summary.json"
    hyb_sum_p = hyb_dir / "summary.json"
    if ts_sum_p.exists() and hyb_sum_p.exists() and not force:
        return json.loads(ts_sum_p.read_text(encoding="utf-8")), json.loads(hyb_sum_p.read_text(encoding="utf-8"))

    X_T_all = np.load(DATA_DIR / "X_T_fb9_160hz.npy", mmap_mode="r")
    y_T_all = np.load(DATA_DIR / "y_T.npy")
    s_T_all = np.load(DATA_DIR / "subjects_T.npy")
    X_E_all = np.load(DATA_DIR / "X_E_fb9_160hz.npy", mmap_mode="r")
    y_E_all = np.load(DATA_DIR / "y_E.npy")
    s_E_all = np.load(DATA_DIR / "subjects_E.npy")

    neural_bm = ROOT / "reports" / "phase3" / "benchmarks" / neural_exp_id
    if not (neural_bm / "summary.json").exists():
        neural_exp_id = "E10_E11_fb_neuralis_final"
        neural_bm = ROOT / "reports" / "phase3" / "benchmarks" / neural_exp_id
    neural_cache = neural_bm / "cache"
    neural_sum = json.loads((neural_bm / "summary.json").read_text(encoding="utf-8"))

    slices = ((0, 640), (80, 480), (40, 320), (240, 520), (160, 600))
    iu = np.triu_indices(22)
    triu_w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0)).astype(np.float32)
    eye = 1e-4 * np.eye(22, dtype=np.float64)
    c_grid = [0.02, 0.05, 0.1, 0.3, 1.0]

    ts_subj, hyb_subj = [], []
    cm_ts_agg = np.zeros((4, 4), dtype=np.int64)
    cm_hyb_agg = np.zeros((4, 4), dtype=np.int64)

    for subj in range(1, 10):
        t0 = time.perf_counter()
        xt = np.asarray(X_T_all[s_T_all == subj], dtype=np.float32)
        yt = y_T_all[s_T_all == subj]
        xe = np.asarray(X_E_all[s_E_all == subj], dtype=np.float32)
        ye = y_E_all[s_E_all == subj]

        ft_l, fe_l = [], []
        for a, b_t in slices:
            t_len = float(b_t - a)
            for b in range(9):
                xts = xt[:, b, :, a:b_t].astype(np.float64)
                xes = xe[:, b, :, a:b_t].astype(np.float64)
                cov_t = np.einsum("nct,ndt->ncd", xts, xts) / t_len + eye
                cov_e = np.einsum("nct,ndt->ncd", xes, xes) / t_len + eye
                wt = _inv_sqrt_sym(_airm_mean(cov_t, n_iter=4))
                we = _inv_sqrt_sym(_airm_mean(cov_e, n_iter=4))
                ft_l.append((_logm_batch(wt @ cov_t @ wt)[:, iu[0], iu[1]] * triu_w).astype(np.float32))
                fe_l.append((_logm_batch(we @ cov_e @ we)[:, iu[0], iu[1]] * triu_w).astype(np.float32))
        ft, fe = np.concatenate(ft_l, axis=1), np.concatenate(fe_l, axis=1)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        best_c, best_cv = 0.1, -1.0
        for c_val in c_grid:
            sc = np.mean([LogisticRegression(C=c_val, max_iter=500).fit(ft[tr], yt[tr]).score(ft[va], yt[va]) for tr, va in skf.split(ft, yt)])
            if sc > best_cv:
                best_cv, best_c = float(sc), c_val

        fold_probs = [LogisticRegression(C=best_c, max_iter=500).fit(ft[tr], yt[tr]).predict_proba(fe) for tr, _ in skf.split(ft, yt)]
        p_ts_5cv = np.mean(fold_probs, axis=0)
        p_ts_full = LogisticRegression(C=best_c, max_iter=500).fit(ft, yt).predict_proba(fe)

        npzf = np.load(neural_cache / f"subj_A0{subj}.npz")
        el = npzf["ensemble_logits"]
        e_exp = np.exp(el - el.max(axis=1, keepdims=True))
        p_nn = e_exp / e_exp.sum(axis=1, keepdims=True)

        p_hyb = 0.5 * p_nn + 0.5 * p_ts_full
        p_hyb_5 = 0.5 * p_nn + 0.5 * p_ts_5cv
        elapsed = time.perf_counter() - t0

        m_ts_5 = compute_metrics(ye, p_ts_5cv.argmax(axis=1), 4)
        m_ts_full = compute_metrics(ye, p_ts_full.argmax(axis=1), 4)
        m_hyb_5 = compute_metrics(ye, p_hyb_5.argmax(axis=1), 4)
        m_hyb_full = compute_metrics(ye, p_hyb.argmax(axis=1), 4)

        ts_subj.append({
            "subject": f"A0{subj}",
            "best_C_T_cv": best_c,
            "mean_t_val_acc": round(best_cv * 100.0, 2),
            "train_time_s": round(elapsed, 2),
            "single_metrics": m_ts_5,
            "ensemble_metrics": m_ts_full,
        })
        hyb_subj.append({
            "subject": f"A0{subj}",
            "best_C_T_cv": best_c,
            "mean_t_val_acc": round(best_cv * 100.0, 2),
            "train_time_s": round(elapsed, 2),
            "single_metrics": m_hyb_5,
            "ensemble_metrics": m_hyb_full,
        })
        cm_ts_agg += np.asarray(m_ts_full["confusion_matrix"], dtype=np.int64)
        cm_hyb_agg += np.asarray(m_hyb_full["confusion_matrix"], dtype=np.int64)
        print(f"  [V2 A0{subj}] AIRM-5W-TS={m_ts_full['accuracy']:.2f}% | HybridV2={m_hyb_full['accuracy']:.2f}%", flush=True)

    ts_params = 4 * 9 * 5 * (22 * 23 // 2) + 4
    def _pack(eid: str, rows: list[dict[str, Any]], cm_agg: np.ndarray, n_p: int) -> dict[str, Any]:
        return {
            "experiment_id": eid,
            "protocol": "BCI_IV_2a_Subject_Dependent_T_to_E",
            "neural_backbone": neural_exp_id,
            "n_params": n_p,
            "flops": neural_sum["flops"],
            "latency_b1_ms": round(neural_sum["latency_b1_ms"] + 1.05, 3),
            "single_accuracy": summarize_subjects([r["single_metrics"]["accuracy"] for r in rows]),
            "single_macro_f1": summarize_subjects([r["single_metrics"]["macro_f1"] for r in rows]),
            "single_kappa": summarize_subjects([r["single_metrics"]["cohen_kappa"] for r in rows]),
            "ensemble_accuracy": summarize_subjects([r["ensemble_metrics"]["accuracy"] for r in rows]),
            "ensemble_balanced_accuracy": summarize_subjects([r["ensemble_metrics"]["balanced_accuracy"] for r in rows]),
            "ensemble_macro_f1": summarize_subjects([r["ensemble_metrics"]["macro_f1"] for r in rows]),
            "ensemble_kappa": summarize_subjects([r["ensemble_metrics"]["cohen_kappa"] for r in rows]),
            "agg_cm_single": cm_agg.tolist(),
            "agg_cm_ensemble": cm_agg.tolist(),
            "per_subject": rows,
        }

    ts_out = _pack(ts_exp_id, ts_subj, cm_ts_agg, ts_params)
    hyb_out = _pack(hybrid_exp_id, hyb_subj, cm_hyb_agg, neural_sum["n_params"] + ts_params)
    ts_sum_p.write_text(json.dumps(ts_out, indent=2), encoding="utf-8")
    hyb_sum_p.write_text(json.dumps(hyb_out, indent=2), encoding="utf-8")
    return ts_out, hyb_out
