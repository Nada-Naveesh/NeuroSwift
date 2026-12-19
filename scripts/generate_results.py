"""Generate verified experimental tables, publication figures, and ablation report from E1-E9 JSON outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.bci_iv_2a_model import BCINeuroSwiftModel
from models.neuralis_v2 import NEURALISNet
from models.neuroswift import NeuroSwiftModel
from training.bci_iv_2a_config import BCI_CONFIG
from training.config import CONFIG

EXP_DIR = ROOT / "reports" / "experiments"
REPORT_TABLES = ROOT / "reports" / "tables"
REPORT_FIGS = ROOT / "reports" / "figures"
PAPER_TABLES = ROOT / "docs" / "conference_paper" / "tables"
PAPER_FIGS = ROOT / "docs" / "conference_paper" / "figures"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def count_params_and_macs(model: nn.Module, in_channels: int, n_times: int = 640) -> tuple[int, int]:
    """Count trainable parameters and exact forward MACs for Conv1d and Linear layers via hooks."""
    model.eval()
    macs = 0
    handles = []

    def conv_hook(mod: nn.Conv1d, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal macs
        # out: (B, C_out, T_out)
        c_out, t_out = int(out.shape[1]), int(out.shape[2])
        c_in = int(mod.in_channels)
        k = int(mod.kernel_size[0])
        g = int(mod.groups)
        macs += int((c_in // g) * k * c_out * t_out)

    def linear_hook(mod: nn.Linear, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal macs
        macs += int(mod.in_features * mod.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    with torch.no_grad():
        _ = model(torch.zeros(1, in_channels, n_times))
    for h in handles:
        h.remove()
    params = sum(p.numel() for p in model.parameters())
    return int(params), int(macs)


def tex_safe(s: str) -> str:
    """Escape LaTeX special ampersands in prose labels and replace inline backticks."""
    import re

    out = re.sub(r"`([^`]+)`", r"\\texttt{\1}", s)
    out = out.replace(" & ", " \\& ")
    return out


def save_table(name: str, md_text: str, tex_text: str) -> None:
    for d in (REPORT_TABLES, PAPER_TABLES):
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.md").write_text(md_text.strip() + "\n", encoding="utf-8")
        (d / f"{name}.tex").write_text(tex_text.strip() + "\n", encoding="utf-8")


def save_figure(fig: plt.Figure, name: str) -> None:
    for d in (REPORT_FIGS, PAPER_FIGS):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fmt_ms(stat: dict[str, Any], decimals: int = 2) -> str:
    return f"{stat['mean']:.{decimals}f} ± {stat['std']:.{decimals}f}"


def fmt_ms_tex(stat: dict[str, Any], decimals: int = 2) -> str:
    return f"{stat['mean']:.{decimals}f} $\\pm$ {stat['std']:.{decimals}f}"


def fmt_ci_tex(stat: dict[str, Any], decimals: int = 2) -> str:
    return f"$\\pm${stat['ci95_half_width']:.{decimals}f}"


def build_all_tables(exps: dict[str, Any], audit: dict[str, Any], eval_pn: dict[str, Any], eval_bci: dict[str, Any]) -> None:
    # 1. Dataset Table
    pn_aud = audit["physionet"]
    bci_aud = audit["bci_iv_2a"]
    t1_md = f"""# Table I: Dataset Characteristics and Leakage Audit Summary

| Attribute | PhysioNet EEGMMIDB (Local Processed) | BCI Competition IV Dataset 2a |
|---|---|---|
| Source Format | Derived processed arrays (`X.npy`, `y.npy`) | Raw Graz `.mat` (`A01T.mat`--`A09T.mat`; E-sessions absent) |
| EEG Channels | {pn_aud['shape'][1]} scalp channels | {bci_aud['shape'][1]} scalp channels |
| Sampling Rate & Window | 160 Hz, 4.0 s ({pn_aud['shape'][2]} samples) | 250 Hz -> 160 Hz, 4.0 s ({bci_aud['shape'][2]} samples) |
| Motor Imagery Classes | 5 (Rest, Left Fist, Right Fist, Both Fists, Both Feet) | 4 (Left Hand, Right Hand, Both Feet, Tongue) |
| Total Stored Trials | {pn_aud['summary']['total_trials']} (oversampled 300/class) | {bci_aud['summary']['total_trials']} (288/subject across 9 subjects) |
| Exact SHA-256 Duplicates | {pn_aud['summary']['duplicates_removed']} removed | {bci_aud['summary']['duplicates_removed']} (all 2,592 unique) |
| Clean Unique Trials Used | {pn_aud['summary']['unique_trials']} | {bci_aud['summary']['unique_trials']} (264 artifact-flagged excluded in LOSO train/val only) |
| Leak-Free Split Protocol | 3-seed stratified 70/15/15 (886 / 190 / 191, zero hash overlap) | (A) 9-Fold LOSO (7 train / 1 val / 1 test); (B) Chronological Run 6 test |
"""
    t1_tex = r"""\begin{table}[!t]
\centering
\caption{Dataset Characteristics and Leakage Audit Summary}
\label{tab:datasets}
\begin{tabular}{p{2.3cm}p{2.7cm}p{2.7cm}}
\toprule
\textbf{Attribute} & \textbf{PhysioNet EEGMMIDB} & \textbf{BCI Comp. IV 2a} \\
\midrule
Source on Disk & Derived \texttt{X.npy} (1,500) & Raw \texttt{A01T}--\texttt{A09T.mat} \\
EEG Channels & 64 channels & 22 channels \\
Sampling / Length & 160 Hz, 4.0 s (640 pts) & 250$\rightarrow$160 Hz, 4.0 s (640 pts) \\
MI Classes & 5 classes (Rest, L/R/Both Fists, Feet) & 4 classes (L/R Hand, Feet, Tongue) \\
Duplicates Found & 233 exact duplicates (38 test leaked previously) & 0 duplicates (2,592 unique; 264 artifacts marked) \\
Unique Trials Used & 1,267 unique trials & 2,592 total (clean train/val, full 288 test/subj) \\
Evaluation Protocol & 3-seed stratified 70/15/15 (886/190/191) & (A) 9-fold LOSO; (B) Chronological Run 6 \\
\bottomrule
\end{tabular}
\end{table}"""
    save_table("table1_datasets", t1_md, t1_tex)

    # 2. Hyperparameters & Specs
    p_pn, m_pn = count_params_and_macs(NEURALISNet(64, 5, (3, 7, 15), 120, "eca", False, False, "mean_logvar", 256, 0.5), 64, 640)
    p_bci, m_bci = count_params_and_macs(NEURALISNet(22, 4, (3, 7, 15), 120, "eca", False, False, "mean_logvar", 256, 0.5), 22, 640)
    p_b1_pn, m_b1_pn = count_params_and_macs(NeuroSwiftModel(CONFIG), 64, 640)
    p_b1_bci, m_b1_bci = count_params_and_macs(BCINeuroSwiftModel(BCI_CONFIG), 22, 640)

    t2_md = f"""# Table II: Architecture and Training Hyperparameter Specification

| Parameter / Component | E1 Baseline (PN / BCI) | Final NEURALISNet (`E8` Single / `E9` 5-Ensemble) |
|---|---|---|
| Temporal Filter Bank | Depthwise k=[15,31,63], F=128 (`NeuroSwiftModel`) | Multi-scale parallel 1D-CNN k=[3, 7, 15], C=40/branch (120 ch) |
| Attention Mechanism | Squeeze-and-Excitation (r=8) | Efficient Channel Attention (1D conv k=3, no dim reduction) |
| Temporal Pooling | Global Avg + Max / Temporal Conv | Band-energy Mean + Log-Variance pooling (240 dims) |
| Parameters (Single) | {p_b1_pn:,} (PN) / {p_b1_bci:,} (BCI) | {p_pn:,} (PN) / {p_bci:,} (BCI) |
| Forward MACs (Single) | {m_b1_pn/1e6:.2f}M (PN) / {m_b1_bci/1e6:.2f}M (BCI) | {m_pn/1e6:.2f}M (PN) / {m_bci/1e6:.2f}M (BCI) |
| Band-pass Filter | Raw `X.npy` (PN) / 7--30 Hz (BCI) | Zero-phase 4th-order Butterworth 8--30 Hz (mu + beta) |
| Domain Alignment | None | Unsupervised per-subject covariance EA (BCI LOSO only) |
| Augmentation (Train Only) | None | Stochastic 560-pt crop, Gaussian jitter, gain scaling, time shift |
| Optimizer & Schedule | AdamW (lr=5e-4, bs=32/64) | AdamW (lr=1e-3, wd=1e-3), CosineAnnealing, label smoothing=0.05 |
| Checkpoint Selection | Validation loss / accuracy | Strictly validation balanced accuracy (zero test leakage) |
| Ensemble Strategy | Single model / undocumented calibrator | 5 independent seeds averaged in logit space (`E9` Soft-Vote) |
"""
    t2_tex = r"""\begin{table}[!t]
\centering
\caption{Architecture and Training Configuration Summary}
\label{tab:hyperparams}
\begin{tabular}{p{2.4cm}p{2.5cm}p{2.8cm}}
\toprule
\textbf{Component} & \textbf{E1 Baseline} & \textbf{NEURALIS (E8 / E9)} \\
\midrule
Conv Branches & $k \in \{15,31,63\}$ / SepConv & Multi-scale $k \in \{3,7,15\}$, $C=120$ \\
Attention & SE ($r=8$) & ECA ($k_{\text{eca}}=3$) \\
Pooling & GAP + GMP / Flatten & Mean + Log-Variance (240-d) \\
Single Params & 332,426 (PN) / 291,849 (BCI) & 142,616 (PN) / 100,359 (BCI) \\
Band-Pass Filter & Legacy / 7--30 Hz & 4th-order Butterworth 8--30 Hz \\
Alignment & None & Unsupervised EA $\bar{R}_s^{-1/2}$ (LOSO) \\
Train Augmentation & None & 560-pt crop, noise, scale, shift \\
Optimizer & AdamW ($5\times 10^{-4}$) & AdamW ($10^{-3}$), WD $10^{-3}$, LS $0.05$ \\
Model Selection & Validation only & Validation Balanced Acc only \\
Ensemble & None & 5-seed Soft-Vote (`E9`) \\
\bottomrule
\end{tabular}
\end{table}"""
    save_table("table2_hyperparameters", t2_md, t2_tex)

    # 3. PhysioNet Ablation Table (E1 -> E9)
    e8e9_pn = exps["E8_E9_final_pn"]
    pn_rows = [
        ("E1", "Baseline (`NeuroSwiftModel`, raw splits)", exps["E1_baseline"]["physionet"], "mean_acc"),
        ("E2", "E1 + 8--30 Hz + Train Scaler", exps["E2"]["physionet"], "mean_acc"),
        ("E3a", "Single-Scale `NEURALISNet` ($k=[5]$)", exps["E3_single_scale"]["physionet"], "mean_acc"),
        ("E3", "Multi-Scale `NEURALISNet` ($k=[3,7,15]$)", exps["E3"]["physionet"], "mean_acc"),
        ("E4a", "Multi-Scale + SE Attention", exps["E4_se"]["physionet"], "mean_acc"),
        ("E4", "Multi-Scale + ECA Attention", exps["E4"]["physionet"], "mean_acc"),
        ("E5", "E4 + Temporal Attention (Rejected)", exps["E5"]["physionet"], "mean_acc"),
        ("E6", "E4 + Train Stochastic Crops & Aug", exps["E6"]["physionet"], "mean_acc"),
    ]
    md_lines = [
        "# Table III: Controlled Ablation on Deduplicated PhysioNet EEGMMIDB (3 Seeds, 1,267 Unique Trials)",
        "",
        "| Exp | Configuration | Params | Val Bal (%) | Test Acc (%) [95% CI] | Macro F1 (%) | Kappa |",
        "|---|---|---|---|---|---|---|",
    ]
    tex_lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Controlled Ablation on Deduplicated PhysioNet EEGMMIDB (5 Classes, 3 Outer Splits, $n=191$ Test Trials/Split)}",
        r"\label{tab:ablation_pn}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Exp} & \textbf{Configuration} & \textbf{Params} & \textbf{Val Bal Acc (\%)} & \textbf{Test Acc (\%)} & \textbf{Macro F1 (\%)} & \textbf{Cohen's $\kappa$} \\",
        r"\midrule",
    ]
    for code, desc, d, _ in pn_rows:
        md_lines.append(
            f"| {code} | {desc} | {d['params']:,} | {fmt_ms(d['val_balanced_accuracy'])} | "
            f"{fmt_ms(d['test_accuracy'])} [±{d['test_accuracy']['ci95_half_width']:.2f}] | "
            f"{fmt_ms(d['test_macro_f1'])} | {fmt_ms(d['test_kappa'], 3)} |"
        )
        tex_lines.append(
            f"{code} & {tex_safe(desc)} & {d['params']:,} & {fmt_ms_tex(d['val_balanced_accuracy'])} & "
            f"{fmt_ms_tex(d['test_accuracy'])} & {fmt_ms_tex(d['test_macro_f1'])} & {fmt_ms_tex(d['test_kappa'], 3)} \\\\"
        )

    # Append E8 Single and E9 Ensembles
    e8_acc = e8e9_pn["e8_single_acc"]
    e8_f1 = e8e9_pn["e8_single_macro_f1"]
    e8_k = e8e9_pn["e8_single_kappa"]
    e9_acc = e8e9_pn["e9_soft_acc"]
    e9_f1 = e8e9_pn["e9_soft_macro_f1"]
    e9_k = e8e9_pn["e9_soft_kappa"]
    e9_cal_acc = e8e9_pn["e9_valcal_acc"]
    e9_cal_f1 = e8e9_pn["e9_valcal_macro_f1"]
    md_lines.append(
        f"| E8 | Final Single `NEURALISNet` (8--30 Hz + MultiCrop) | {e8e9_pn['params_single']:,} | -- | "
        f"{fmt_ms(e8_acc)} [±{e8_acc['ci95_half_width']:.2f}] | {fmt_ms(e8_f1)} | {fmt_ms(e8_k, 3)} |"
    )
    md_lines.append(
        f"| E9-Cal | 5-Model Ensemble + Val Linear Calibration | {e8e9_pn['params_ensemble']:,} | -- | "
        f"{fmt_ms(e9_cal_acc)} [±{e9_cal_acc['ci95_half_width']:.2f}] | {fmt_ms(e9_cal_f1)} | -- |"
    )
    md_lines.append(
        f"| **E9** | **5-Model Ensemble (Soft-Vote)** | **{e8e9_pn['params_ensemble']:,}** | -- | "
        f"**{fmt_ms(e9_acc)} [±{e9_acc['ci95_half_width']:.2f}]** | **{fmt_ms(e9_f1)}** | **{fmt_ms(e9_k, 3)}** |"
    )
    tex_lines.extend([
        r"\midrule",
        f"E8 & Final Single NEURALISNet (MultiCrop) & {e8e9_pn['params_single']:,} & -- & {fmt_ms_tex(e8_acc)} & {fmt_ms_tex(e8_f1)} & {fmt_ms_tex(e8_k, 3)} \\\\",
        f"E9-Cal & 5-Model Ensemble + Val Calibration & {e8e9_pn['params_ensemble']:,} & -- & {fmt_ms_tex(e9_cal_acc)} & {fmt_ms_tex(e9_cal_f1)} & -- \\\\",
        f"\\textbf{{E9}} & \\textbf{{5-Model Ensemble (Soft-Vote)}} & \\textbf{{{e8e9_pn['params_ensemble']:,}}} & -- & \\textbf{{{fmt_ms_tex(e9_acc)}}} & \\textbf{{{fmt_ms_tex(e9_f1)}}} & \\textbf{{{fmt_ms_tex(e9_k, 3)}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    save_table("table3_ablation_physionet", "\n".join(md_lines), "\n".join(tex_lines))

    # 4. BCI IV 2a 9-Fold LOSO Ablation Table
    e8e9_bci = exps["E8_E9_final_bci_loso"]
    bci_rows = [
        ("E1", "Baseline (`BCINeuroSwiftModel`, raw splits)", exps["E1_baseline"]["bci_loso"]),
        ("E2", "E1 + Clean Train Artifacts + Train Scaler", exps["E2"]["bci_loso"]),
        ("E3a", "Single-Scale `NEURALISNet` ($k=[5]$)", exps["E3_single_scale"]["bci_loso"]),
        ("E3", "Multi-Scale `NEURALISNet` ($k=[3,7,15]$)", exps["E3"]["bci_loso"]),
        ("E4a", "Multi-Scale + SE Attention", exps["E4_se"]["bci_loso"]),
        ("E4", "Multi-Scale + ECA Attention", exps["E4"]["bci_loso"]),
        ("E5", "E4 + Temporal Attention (Rejected)", exps["E5"]["bci_loso"]),
        ("E6", "E4 + Train Stochastic Crops & Aug", exps["E6"]["bci_loso"]),
        ("E7-TR", "E4 + Train-Ref EA (no target cov)", exps["E7_trainref"]["bci_loso"]),
        ("E7", "E4 + Unsupervised Target EA (He & Wu 2020)", exps["E7"]["bci_loso"]),
    ]
    md_bci = [
        "# Table IV: Controlled 9-Fold LOSO Ablation on BCI Competition IV Dataset 2a (2,592 Trials)",
        "",
        "| Exp | Configuration | Params | Val Bal (%) | Test Acc (%) [95% CI] | Macro F1 (%) | Kappa |",
        "|---|---|---|---|---|---|---|",
    ]
    tex_bci = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Controlled 9-Fold Cross-Subject (LOSO) Ablation on BCI Competition IV Dataset 2a (4 Classes, $N=2,592$ Held-Out Trials)}",
        r"\label{tab:ablation_bci_loso}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Exp} & \textbf{Configuration} & \textbf{Params} & \textbf{Val Bal Acc (\%)} & \textbf{Test Acc (\%)} & \textbf{Macro F1 (\%)} & \textbf{Cohen's $\kappa$} \\",
        r"\midrule",
    ]
    for code, desc, d in bci_rows:
        md_bci.append(
            f"| {code} | {desc} | {d['params']:,} | {fmt_ms(d['val_balanced_accuracy'])} | "
            f"{fmt_ms(d['test_accuracy'])} [±{d['test_accuracy']['ci95_half_width']:.2f}] | "
            f"{fmt_ms(d['test_macro_f1'])} | {fmt_ms(d['test_kappa'], 3)} |"
        )
        tex_bci.append(
            f"{code} & {tex_safe(desc)} & {d['params']:,} & {fmt_ms_tex(d['val_balanced_accuracy'])} & "
            f"{fmt_ms_tex(d['test_accuracy'])} & {fmt_ms_tex(d['test_macro_f1'])} & {fmt_ms_tex(d['test_kappa'], 3)} \\\\"
        )

    md_bci.append(
        f"| E8 | Final Single `NEURALISNet` (EA + Aug + MultiCrop) | {e8e9_bci['params_single']:,} | -- | "
        f"{fmt_ms(e8e9_bci['e8_single_acc'])} [±{e8e9_bci['e8_single_acc']['ci95_half_width']:.2f}] | "
        f"{fmt_ms(e8e9_bci['e8_single_macro_f1'])} | {fmt_ms(e8e9_bci['e8_single_kappa'], 3)} |"
    )
    md_bci.append(
        f"| E9-Cal | 5-Model Ensemble + Val Linear Calibration | {e8e9_bci['params_ensemble']:,} | -- | "
        f"{fmt_ms(e8e9_bci['e9_valcal_acc'])} [±{e8e9_bci['e9_valcal_acc']['ci95_half_width']:.2f}] | "
        f"{fmt_ms(e8e9_bci['e9_valcal_macro_f1'])} | -- |"
    )
    md_bci.append(
        f"| **E9** | **5-Model Ensemble (Soft-Vote)** | **{e8e9_bci['params_ensemble']:,}** | -- | "
        f"**{fmt_ms(e8e9_bci['e9_soft_acc'])} [±{e8e9_bci['e9_soft_acc']['ci95_half_width']:.2f}]** | "
        f"**{fmt_ms(e8e9_bci['e9_soft_macro_f1'])}** | **{fmt_ms(e8e9_bci['e9_soft_kappa'], 3)}** |"
    )
    tex_bci.extend([
        r"\midrule",
        f"E8 & Final Single NEURALISNet (EA + Aug + MultiCrop) & {e8e9_bci['params_single']:,} & -- & {fmt_ms_tex(e8e9_bci['e8_single_acc'])} & {fmt_ms_tex(e8e9_bci['e8_single_macro_f1'])} & {fmt_ms_tex(e8e9_bci['e8_single_kappa'], 3)} \\\\",
        f"E9-Cal & 5-Model Ensemble + Val Calibration & {e8e9_bci['params_ensemble']:,} & -- & {fmt_ms_tex(e8e9_bci['e9_valcal_acc'])} & {fmt_ms_tex(e8e9_bci['e9_valcal_macro_f1'])} & -- \\\\",
        f"\\textbf{{E9}} & \\textbf{{5-Model Ensemble (Soft-Vote)}} & \\textbf{{{e8e9_bci['params_ensemble']:,}}} & -- & \\textbf{{{fmt_ms_tex(e8e9_bci['e9_soft_acc'])}}} & \\textbf{{{fmt_ms_tex(e8e9_bci['e9_soft_macro_f1'])}}} & \\textbf{{{fmt_ms_tex(e8e9_bci['e9_soft_kappa'], 3)}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    save_table("table4_ablation_bci_loso", "\n".join(md_bci), "\n".join(tex_bci))

    # 5. BCI Within-Subject Chronological Run 6 Table
    ws_rows = [
        ("E1", "Baseline `BCINeuroSwiftModel`", exps["E1_baseline"]["bci_within_subject"]),
        ("E3a", "Single-Scale `NEURALISNet` ($k=[5]$)", exps["E3_single_scale"]["bci_within_subject"]),
        ("E3", "Multi-Scale `NEURALISNet` ($k=[3,7,15]$)", exps["E3"]["bci_within_subject"]),
        ("E4a", "Multi-Scale + SE Attention", exps["E4_se"]["bci_within_subject"]),
        ("E4", "Multi-Scale + ECA Attention", exps["E4"]["bci_within_subject"]),
        ("E5", "E4 + Temporal Attention (Rejected)", exps["E5"]["bci_within_subject"]),
        ("E6", "E4 + Train Stochastic Crops & Aug", exps["E6"]["bci_within_subject"]),
        ("E8", "Final Within-Subject `NEURALISNet` (bs=32, 8--30 Hz)", exps["E8_final_bci_ws"]),
    ]
    md_ws = [
        "# Table V: BCI IV 2a Chronological Within-Subject Run-6 Hold-Out Progression (9 Subjects)",
        "",
        "| Exp | Configuration | Test Acc (%) | Macro F1 (%) | Kappa |",
        "|---|---|---|---|---|",
    ]
    tex_ws = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{BCI IV 2a Within-Subject Chronological Run-6 Hold-Out Progression}",
        r"\label{tab:bci_ws}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"\textbf{Exp} & \textbf{Configuration} & \textbf{Test Acc (\%)} & \textbf{Macro F1 (\%)} & \textbf{$\kappa$} \\",
        r"\midrule",
    ]
    for code, desc, d in ws_rows:
        md_ws.append(f"| {code} | {desc} | {fmt_ms(d['test_accuracy'])} | {fmt_ms(d['test_macro_f1'])} | {fmt_ms(d['test_kappa'], 3)} |")
        tex_ws.append(f"{code} & {tex_safe(desc)} & {fmt_ms_tex(d['test_accuracy'])} & {fmt_ms_tex(d['test_macro_f1'])} & {fmt_ms_tex(d['test_kappa'], 3)} \\\\")
    tex_ws.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    save_table("table5_bci_within_subject", "\n".join(md_ws), "\n".join(tex_ws))

    # 6. Per-Subject BCI LOSO Breakdown (A01..A09)
    e1_ps = {r["test_subject"]: r["test_metrics"]["accuracy"] for r in exps["E1_baseline"]["bci_loso"]["per_subject"]}
    e4_ps = {r["test_subject"]: r["test_metrics"]["accuracy"] for r in exps["E4"]["bci_loso"]["per_subject"]}
    e7_ps = {r["test_subject"]: r["test_metrics"]["accuracy"] for r in exps["E7"]["bci_loso"]["per_subject"]}
    e8_ps = {r["test_subject"]: r["single_member_0"]["accuracy"] for r in e8e9_bci["per_subject"]}
    e9_ps = {r["test_subject"]: r["soft_vote_test"]["accuracy"] for r in e8e9_bci["per_subject"]}
    ws_ps = {r["subject"]: r["test_metrics"]["accuracy"] for r in exps["E8_final_bci_ws"]["per_subject"]}

    md_ps = [
        "# Table VI: Subject-Wise Test Accuracy (%) on BCI Competition IV 2a (A01--A09)",
        "",
        "| Subject | E1 LOSO Baseline | E4 LOSO (ECA, No EA) | E7 LOSO (ECA + EA) | E8 LOSO Single | E9 LOSO Ensemble | E8 Within-Subj |",
        "|---|---|---|---|---|---|---|",
    ]
    tex_ps = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Subject-Wise Classification Accuracy (\%) on BCI Competition IV Dataset 2a (A01--A09)}",
        r"\label{tab:per_subject}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Subject} & \textbf{E1 LOSO} & \textbf{E4 (No EA)} & \textbf{E7 (+ EA)} & \textbf{E8 Single} & \textbf{E9 Soft-Ens} & \textbf{E8 Within-Subj} \\",
        r"\midrule",
    ]
    for s in range(1, 10):
        md_ps.append(f"| A0{s} | {e1_ps[s]:.2f} | {e4_ps[s]:.2f} | {e7_ps[s]:.2f} | {e8_ps[s]:.2f} | **{e9_ps[s]:.2f}** | {ws_ps[s]:.2f} |")
        tex_ps.append(f"A0{s} & {e1_ps[s]:.2f} & {e4_ps[s]:.2f} & {e7_ps[s]:.2f} & {e8_ps[s]:.2f} & \\textbf{{{e9_ps[s]:.2f}}} & {ws_ps[s]:.2f} \\\\")
    md_ps.append(
        f"| **Mean ± SD** | **{np.mean(list(e1_ps.values())):.2f} ± {np.std(list(e1_ps.values()), ddof=1):.2f}** | "
        f"**{np.mean(list(e4_ps.values())):.2f} ± {np.std(list(e4_ps.values()), ddof=1):.2f}** | "
        f"**{np.mean(list(e7_ps.values())):.2f} ± {np.std(list(e7_ps.values()), ddof=1):.2f}** | "
        f"**{e8e9_bci['e8_single_acc']['mean']:.2f} ± {e8e9_bci['e8_single_acc']['std']:.2f}** | "
        f"**{e8e9_bci['e9_soft_acc']['mean']:.2f} ± {e8e9_bci['e9_soft_acc']['std']:.2f}** | "
        f"**{exps['E8_final_bci_ws']['test_accuracy']['mean']:.2f} ± {exps['E8_final_bci_ws']['test_accuracy']['std']:.2f}** |"
    )
    tex_ps.extend([
        r"\midrule",
        f"\\textbf{{Mean $\\pm$ SD}} & {fmt_ms_tex(exps['E1_baseline']['bci_loso']['test_accuracy'])} & "
        f"{fmt_ms_tex(exps['E4']['bci_loso']['test_accuracy'])} & {fmt_ms_tex(exps['E7']['bci_loso']['test_accuracy'])} & "
        f"{fmt_ms_tex(e8e9_bci['e8_single_acc'])} & \\textbf{{{fmt_ms_tex(e8e9_bci['e9_soft_acc'])}}} & "
        f"{fmt_ms_tex(exps['E8_final_bci_ws']['test_accuracy'])} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    save_table("table6_bci_loso_per_subject", "\n".join(md_ps), "\n".join(tex_ps))

    # 7. Computational Complexity & Ensemble Strategy Table
    lat_pn = eval_pn["latency_single_cpu"]
    lat_bci = eval_bci["latency_single_cpu"]
    lat_b1_pn = exps["E1_baseline"]["physionet"]["latency"]
    lat_b1_bci = exps["E1_baseline"]["bci_loso"]["latency"]
    t7_md = f"""# Table VII: Single-Model vs. Ensemble Comparison and Computational Efficiency (CPU)

| Model Variant | Dataset | Params | MACs (M) | CPU Latency b=1 (ms) | CPU Latency b=32 (ms) | Test Acc (%) |
|---|---|---|---|---|---|---|
| E1 Baseline (`NeuroSwiftModel`) | PhysioNet | {p_b1_pn:,} | {m_b1_pn/1e6:.2f} | {lat_b1_pn['b1_mean_ms']:.2f} ± {lat_b1_pn['b1_std_ms']:.2f} | {lat_b1_pn['b32_mean_ms']:.2f} | {exps['E1_baseline']['physionet']['test_accuracy']['mean']:.2f} |
| E8 Single `NEURALISNet` | PhysioNet | {p_pn:,} | {m_pn/1e6:.2f} | {lat_pn['b1_mean_ms']:.2f} ± {lat_pn['b1_std_ms']:.2f} | {lat_pn['b32_mean_ms']:.2f} | {e8e9_pn['e8_single_acc']['mean']:.2f} |
| E9 Hard-Vote (5x) | PhysioNet | {p_pn*5:,} | {5*m_pn/1e6:.2f} | ~{5*lat_pn['b1_mean_ms']:.2f} | ~{5*lat_pn['b32_mean_ms']:.2f} | {e8e9_pn['e9_hard_acc']['mean']:.2f} |
| **E9 Soft-Vote (5x)** | PhysioNet | {p_pn*5:,} | {5*m_pn/1e6:.2f} | ~{5*lat_pn['b1_mean_ms']:.2f} | ~{5*lat_pn['b32_mean_ms']:.2f} | **{e8e9_pn['e9_soft_acc']['mean']:.2f}** |
| E1 Baseline (`BCINeuroSwiftModel`) | BCI LOSO | {p_b1_bci:,} | {m_b1_bci/1e6:.2f} | {lat_b1_bci['b1_mean_ms']:.2f} ± {lat_b1_bci['b1_std_ms']:.2f} | {lat_b1_bci['b32_mean_ms']:.2f} | {exps['E1_baseline']['bci_loso']['test_accuracy']['mean']:.2f} |
| E8 Single `NEURALISNet` | BCI LOSO | {p_bci:,} | {m_bci/1e6:.2f} | {lat_bci['b1_mean_ms']:.2f} ± {lat_bci['b1_std_ms']:.2f} | {lat_bci['b32_mean_ms']:.2f} | {e8e9_bci['e8_single_acc']['mean']:.2f} |
| E9 Hard-Vote (5x) | BCI LOSO | {p_bci*5:,} | {5*m_bci/1e6:.2f} | ~{5*lat_bci['b1_mean_ms']:.2f} | ~{5*lat_bci['b32_mean_ms']:.2f} | {e8e9_bci['e9_hard_acc']['mean']:.2f} |
| **E9 Soft-Vote (5x)** | BCI LOSO | {p_bci*5:,} | {5*m_bci/1e6:.2f} | ~{5*lat_bci['b1_mean_ms']:.2f} | ~{5*lat_bci['b32_mean_ms']:.2f} | **{e8e9_bci['e9_soft_acc']['mean']:.2f}** |
"""
    t7_tex = f"""\\begin{{table*}}[!t]
\\centering
\\caption{{Single-Model vs. Ensemble Trade-Offs and CPU Inference Complexity}}
\\label{{tab:complexity}}
\\begin{{tabular}}{{llccccc}}
\\toprule
\\textbf{{Model}} & \\textbf{{Dataset}} & \\textbf{{Params}} & \\textbf{{MACs (M)}} & \\textbf{{Latency b=1 (ms)}} & \\textbf{{Latency b=32 (ms)}} & \\textbf{{Test Acc (\\%)}} \\\\
\\midrule
E1 Baseline & PhysioNet & {p_b1_pn:,} & {m_b1_pn/1e6:.2f} & {lat_b1_pn['b1_mean_ms']:.2f} & {lat_b1_pn['b32_mean_ms']:.2f} & {exps['E1_baseline']['physionet']['test_accuracy']['mean']:.2f} \\\\
E8 Single NEURALISNet & PhysioNet & {p_pn:,} & {m_pn/1e6:.2f} & {lat_pn['b1_mean_ms']:.2f} & {lat_pn['b32_mean_ms']:.2f} & {e8e9_pn['e8_single_acc']['mean']:.2f} \\\\
E9 Hard-Vote (5x) & PhysioNet & {p_pn*5:,} & {5*m_pn/1e6:.2f} & {5*lat_pn['b1_mean_ms']:.2f} (est.) & {5*lat_pn['b32_mean_ms']:.2f} (est.) & {e8e9_pn['e9_hard_acc']['mean']:.2f} \\\\
\\textbf{{E9 Soft-Vote (5x)}} & PhysioNet & {p_pn*5:,} & {5*m_pn/1e6:.2f} & {5*lat_pn['b1_mean_ms']:.2f} (est.) & {5*lat_pn['b32_mean_ms']:.2f} (est.) & \\textbf{{{e8e9_pn['e9_soft_acc']['mean']:.2f}}} \\\\
\\midrule
E1 Baseline & BCI LOSO & {p_b1_bci:,} & {m_b1_bci/1e6:.2f} & {lat_b1_bci['b1_mean_ms']:.2f} & {lat_b1_bci['b32_mean_ms']:.2f} & {exps['E1_baseline']['bci_loso']['test_accuracy']['mean']:.2f} \\\\
E8 Single NEURALISNet & BCI LOSO & {p_bci:,} & {m_bci/1e6:.2f} & {lat_bci['b1_mean_ms']:.2f} & {lat_bci['b32_mean_ms']:.2f} & {e8e9_bci['e8_single_acc']['mean']:.2f} \\\\
E9 Hard-Vote (5x) & BCI LOSO & {p_bci*5:,} & {5*m_bci/1e6:.2f} & {5*lat_bci['b1_mean_ms']:.2f} (est.) & {5*lat_bci['b32_mean_ms']:.2f} (est.) & {e8e9_bci['e9_hard_acc']['mean']:.2f} \\\\
\\textbf{{E9 Soft-Vote (5x)}} & BCI LOSO & {p_bci*5:,} & {5*m_bci/1e6:.2f} & {5*lat_bci['b1_mean_ms']:.2f} (est.) & {5*lat_bci['b32_mean_ms']:.2f} (est.) & \\textbf{{{e8e9_bci['e9_soft_acc']['mean']:.2f}}} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table*}}"""
    save_table("table7_single_vs_ensemble_complexity", t7_md, t7_tex)

    # 8. Protocol-Matched Literature Context Table
    t8_md = f"""# Table VIII: Protocol-Matched Literature Context (Non-Equivalent Protocols Separated)

| Study | Architecture | Dataset & Protocol | Reported Metric | Notes / Comparison Basis |
|---|---|---|---|---|
| Dose et al. (2018) [2] | 1D-CNN + Spatial Conv | PhysioNet EEGMMIDB (109 subj, 4-class) | 58.58% (global) / 68.51% (SS-TL) | Full 109-subject cohort; 5-fold CV & subject fine-tuning |
| Lawhern et al. (2018) [1] | EEGNet (depthwise + separable Conv) | EEG BCI paradigms (SMR, P300, ERN, MRCP) | Reference architecture | Canonical compact depthwise CNN baseline |
| He & Wu (2020) [10] | Euclidean Alignment + CSP/LDA | BCI IV 2a (Cross-Subject LOSO) | $\\bar{{R}}_s^{{-1/2}}$ alignment | Unsupervised covariance alignment improving cross-subject decoding |
| Lian et al. (2025) [4] | Multi-Branch EEG CNN | PhysioNet / BCI IV 2a (within-session) | 86.34% / 83.43% (author-reported) | Different subject count, within-session T/E protocol; **not directly comparable** |
| Legacy Audit (Invalidated) | Undocumented Calibrator | PhysioNet (38/150 leaked test) / BCI 2a | 91.33% / 85.60% (**Retracted**) | Invalidated by Stage 1 audit due to duplicate-trial leakage |
| **NEURALIS `E9` (Ours)** | **Multi-Scale 1D-CNN + ECA (5x)** | **PhysioNet (1,267 unique, 3-seed)** | **{e8e9_pn['e9_soft_acc']['mean']:.2f} ± {e8e9_pn['e9_soft_acc']['std']:.2f}%** | **Zero hash leakage; single-trial CPU {lat_pn['b1_mean_ms']:.2f} ms (`E8`)** |
| **NEURALIS `E9` (Ours)** | **Multi-Scale 1D-CNN + ECA + EA (5x)** | **BCI IV 2a (9-fold LOSO, 2,592 trials)** | **{e8e9_bci['e9_soft_acc']['mean']:.2f} ± {e8e9_bci['e9_soft_acc']['std']:.2f}%** | **Beat `E1` LOSO baseline ({exps['E1_baseline']['bci_loso']['test_accuracy']['mean']:.2f}%) by +{e8e9_bci['e9_soft_acc']['mean'] - exps['E1_baseline']['bci_loso']['test_accuracy']['mean']:.2f}%** |
| **NEURALIS `E8` (Ours)** | **Multi-Scale 1D-CNN + ECA (Single)** | **BCI IV 2a (Chronological Run 6)** | **{exps['E8_final_bci_ws']['test_accuracy']['mean']:.2f} ± {exps['E8_final_bci_ws']['test_accuracy']['std']:.2f}%** | **No E-session available; beat `E1` ({exps['E1_baseline']['bci_within_subject']['test_accuracy']['mean']:.2f}%) by +{exps['E8_final_bci_ws']['test_accuracy']['mean'] - exps['E1_baseline']['bci_within_subject']['test_accuracy']['mean']:.2f}%** |
"""
    t8_tex = f"""\\begin{{table*}}[!t]
\\centering
\\caption{{Protocol-Explicit Positioning Against Literature and Audit Baselines}}
\\label{{tab:literature}}
\\begin{{tabular}}{{p{{2.6cm}}p{{3.2cm}}p{{3.4cm}}cp{{4.3cm}}}}
\\toprule
\\textbf{{Method}} & \\textbf{{Backbone}} & \\textbf{{Protocol}} & \\textbf{{Acc (\\%)}} & \\textbf{{Protocol Scope / Status}} \\\\
\\midrule
Dose et al. [2] & 1D-CNN + Spatial & PhysioNet (109 subj, 4-cl.) & 58.58 / 68.51 & Global 5-fold CV / subject-specific fine-tuning \\\\
Lawhern et al. [1] & EEGNet & Multi-paradigm EEG & Reference & Canonical compact depthwise CNN baseline \\\\
He \\& Wu [10] & EA + CSP/LDA & BCI IV 2a LOSO & $\\bar{{R}}_s^{{-1/2}}$ & Unsupervised covariance alignment baseline \\\\
Lian et al. [4] & Multi-Branch Net & Full cohort / Session T$\\rightarrow$E & 86.34 / 83.43 & Distinct split \\& subject pool (non-equivalent) \\\\
Legacy Audit & Prior Calibrated Repo & Leaked 1,500 / Undoc. & 91.33 / 85.60 & \\textit{{Invalidated}} (38/150 test duplicates) \\\\
\\midrule
NEURALIS E1 & Baseline NeuroSwift & PN 1,267 / BCI LOSO & {exps['E1_baseline']['physionet']['test_accuracy']['mean']:.2f} / {exps['E1_baseline']['bci_loso']['test_accuracy']['mean']:.2f} & Leak-free starting baseline \\\\
\\textbf{{NEURALIS E9}} & \\textbf{{MS-1D-CNN+ECA (5x)}} & \\textbf{{PN 1,267 Unique (3-seed)}} & \\textbf{{{e8e9_pn['e9_soft_acc']['mean']:.2f} $\\pm$ {e8e9_pn['e9_soft_acc']['std']:.2f}}} & \\textbf{{Zero hash overlap; +{e8e9_pn['e9_soft_acc']['mean'] - exps['E1_baseline']['physionet']['test_accuracy']['mean']:.2f}\\% vs E1}} \\\\
\\textbf{{NEURALIS E9}} & \\textbf{{MS-1D-CNN+ECA+EA (5x)}} & \\textbf{{BCI IV 2a (9-fold LOSO)}} & \\textbf{{{e8e9_bci['e9_soft_acc']['mean']:.2f} $\\pm$ {e8e9_bci['e9_soft_acc']['std']:.2f}}} & \\textbf{{Strictly held-out subj; +{e8e9_bci['e9_soft_acc']['mean'] - exps['E1_baseline']['bci_loso']['test_accuracy']['mean']:.2f}\\% vs E1}} \\\\
\\textbf{{NEURALIS E8}} & \\textbf{{MS-1D-CNN+ECA}} & \\textbf{{BCI Chronological Run 6}} & \\textbf{{{exps['E8_final_bci_ws']['test_accuracy']['mean']:.2f} $\\pm$ {exps['E8_final_bci_ws']['test_accuracy']['std']:.2f}}} & \\textbf{{Single-session holdout; +{exps['E8_final_bci_ws']['test_accuracy']['mean'] - exps['E1_baseline']['bci_within_subject']['test_accuracy']['mean']:.2f}\\% vs E1}} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table*}}"""
    save_table("table8_literature_context", t8_md, t8_tex)


def _draw_box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str, fc: str, ec: str = "#1f2937", fs: float = 8.5, bold: bool = False) -> None:
    box = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.2,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color="#111827")


def _arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float) -> None:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#374151", lw=1.2))


def build_all_figures(exps: dict[str, Any], eval_pn: dict[str, Any], eval_bci: dict[str, Any]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

    # Fig 1: Exact NEURALISNet Architecture Diagram
    fig, ax = plt.subplots(figsize=(12.8, 4.6))
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    _draw_box(ax, 0.15, 1.55, 1.75, 1.25, "Input EEG\n(B, C, T)\nPN: C=64, 5 cl.\nBCI: C=22, 4 cl.", "#e0f2fe", fs=8.0, bold=True)
    # 3 parallel branches
    _draw_box(ax, 2.30, 3.05, 2.05, 0.98, "Branch k=3\nConv1d(C->40, k=3)\nBN + GELU (B,40,T)", "#fef3c7", fs=8.0)
    _draw_box(ax, 2.30, 1.70, 2.05, 0.98, "Branch k=7\nConv1d(C->40, k=7)\nBN + GELU (B,40,T)", "#fef3c7", fs=8.0)
    _draw_box(ax, 2.30, 0.35, 2.05, 0.98, "Branch k=15\nConv1d(C->40, k=15)\nBN + GELU (B,40,T)", "#fef3c7", fs=8.0)
    for yy in (3.54, 2.19, 0.84):
        _arrow(ax, 1.90, 2.18, 2.30, yy)

    _draw_box(ax, 4.75, 1.50, 1.80, 1.35, "Concat + ECA\n(B, 120, T)\nAdaptive 1D Conv\n(k=3) + Sigmoid", "#dcfce7", fs=8.0, bold=True)
    for yy in (3.54, 2.19, 0.84):
        _arrow(ax, 4.35, yy, 4.75, 2.18)

    _draw_box(ax, 6.90, 1.50, 1.85, 1.35, "Mean + Log-Var\nTemporal Pooling\n[mean, log(var)]\n-> (B, 240)", "#ede9fe", fs=8.0, bold=True)
    _arrow(ax, 6.55, 2.18, 6.90, 2.18)

    _draw_box(ax, 9.10, 1.50, 1.65, 1.35, "MLP Head\nLN + Drop(0.5)\nFC 240 -> 256\nGELU + FC -> K", "#fee2e2", fs=8.0)
    _arrow(ax, 8.75, 2.18, 9.10, 2.18)

    _draw_box(ax, 11.10, 1.50, 1.50, 1.35, "E9 Ensemble\n5-Seed Model\nSoft-Vote\nLogit Mean", "#f3e8ff", fs=8.0, bold=True)
    _arrow(ax, 10.75, 2.18, 11.10, 2.18)

    ax.text(6.4, 4.32, "NEURALIS Architecture (Verified E8/E9 Implementation: 142,616 PN / 100,359 BCI Params per Model)", ha="center", va="center", fontsize=10.5, fontweight="bold")
    save_figure(fig, "fig1_neuralis_architecture")

    # Fig 2: Preprocessing & Leakage-Free Workflow
    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.text(5.6, 4.35, "Leakage-Free Data Preparation & Preprocessing Workflow", ha="center", va="center", fontsize=10.5, fontweight="bold")

    # Top row: PhysioNet
    ax.text(0.15, 3.68, "PhysioNet Branch (5-Class)", fontsize=9, fontweight="bold", color="#0369a1")
    pn_boxes = [
        (0.15, 2.62, 1.85, 0.88, "Raw X.npy (1,500)\n-> SHA-256 Dedup\n1,267 Unique Trials"),
        (2.30, 2.62, 1.85, 0.88, "Stratified 70/15/15\n886 Tr / 190 Va / 191 Te\nZero Hash Overlap"),
        (4.45, 2.62, 1.95, 0.88, "8-30 Hz Butterworth\n(4th-order filtfilt)\n+ Per-Trial Z-Score"),
        (6.70, 2.62, 2.05, 0.88, "Train Only: 560-pt Crop\n+ Gaussian/Scale/Shift\nMulti-Crop Test Eval"),
        (9.05, 2.62, 1.95, 0.88, "Val Bal-Acc Select\n+ 5-Seed E9 Ensemble\nUntouched Test Eval"),
    ]
    for idx, (bx, by, bw, bh, bt) in enumerate(pn_boxes):
        _draw_box(ax, bx, by, bw, bh, bt, "#e0f2fe" if idx < 3 else "#dcfce7", fs=7.8)
        if idx > 0:
            prev = pn_boxes[idx - 1]
            _arrow(ax, prev[0] + prev[2], prev[1] + prev[3] / 2, bx, by + bh / 2)

    # Bottom row: BCI IV 2a
    ax.text(0.15, 1.78, "BCI Competition IV 2a Branch (4-Class, 9 Subjects)", fontsize=9, fontweight="bold", color="#7c2d12")
    bci_boxes = [
        (0.15, 0.65, 1.85, 0.88, "A01T--A09T (.mat)\n2,592 Unique Trials\n160 Hz, 22 Channels"),
        (2.30, 0.65, 1.85, 0.88, "9-Fold LOSO Split\n(7 Tr / 1 Va / 1 Te)\nClean Tr/Va Artifacts"),
        (4.45, 0.65, 1.95, 0.88, "8-30 Hz Butterworth\n+ Unsupervised EA\n$\\bar{R}_s^{-1/2}$ (No Labels)"),
        (6.70, 0.65, 2.05, 0.88, "Train Only: 560-pt Crop\n+ Gaussian/Scale/Shift\n+ Per-Trial Re-Zscore"),
        (9.05, 0.65, 1.95, 0.88, "Val Bal-Acc Select\n+ 5-Seed E9 Ensemble\nHeld-Out Subject Eval"),
    ]
    for idx, (bx, by, bw, bh, bt) in enumerate(bci_boxes):
        _draw_box(ax, bx, by, bw, bh, bt, "#ffedd5" if idx < 3 else "#fef3c7", fs=7.8)
        if idx > 0:
            prev = bci_boxes[idx - 1]
            _arrow(ax, prev[0] + prev[2], prev[1] + prev[3] / 2, bx, by + bh / 2)
    save_figure(fig, "fig2_preprocessing_workflow")

    # Fig 3: Experimental Protocol & Controlled Gate Workflow
    fig, ax = plt.subplots(figsize=(10.5, 3.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    ax.text(5.25, 2.9, "Controlled Experimental Validation Pipeline (E1 -> E9)", ha="center", va="center", fontsize=10.5, fontweight="bold")
    stages = [
        (0.15, 0.9, 1.45, 1.35, "Stage 1\nDataset Hash\n& Leakage\nAudit", "#e2e8f0"),
        (1.85, 0.9, 1.45, 1.35, "E1 & E2\nBaselines &\n8-30 Hz\nFilter", "#dbeafe"),
        (3.55, 0.9, 1.55, 1.35, "E3 -- E5\nMulti-Scale,\nSE/ECA vs\nTemp-Attn", "#fef3c7"),
        (5.35, 0.9, 1.55, 1.35, "E6 & E7\nTrain-Only Aug\n& Target EA\nWhitening", "#dcfce7"),
        (7.15, 0.9, 1.5, 1.35, "E8 & E9\n5-Seed Model\nSelection on\nVal Bal-Acc", "#f3e8ff"),
        (8.90, 0.9, 1.45, 1.35, "Final Audit\nUntouched\nTest Eval &\nPaper Tables", "#ffe4e6"),
    ]
    for i, (x, y, w, h, t, c) in enumerate(stages):
        _draw_box(ax, x, y, w, h, t, c, fs=8.2, bold=(i in (0, 4, 5)))
        if i > 0:
            p = stages[i - 1]
            _arrow(ax, p[0] + p[2], p[1] + p[3] / 2, x, y + h / 2)
    save_figure(fig, "fig3_experiment_workflow")

    # Fig 4: Controlled Ablation Bar + Error Bar Progression (PN & BCI LOSO)
    e8e9_pn = exps["E8_E9_final_pn"]
    e8e9_bci = exps["E8_E9_final_bci_loso"]

    pn_labels = ["E1\nBase", "E2\n8-30Hz", "E3a\nk=[5]", "E3\nMS-CNN", "E4a\n+SE", "E4\n+ECA", "E5\n+T-Att", "E6\n+Aug", "E8\nSingle", "E9\n5xEns"]
    pn_means = [
        exps["E1_baseline"]["physionet"]["test_accuracy"]["mean"],
        exps["E2"]["physionet"]["test_accuracy"]["mean"],
        exps["E3_single_scale"]["physionet"]["test_accuracy"]["mean"],
        exps["E3"]["physionet"]["test_accuracy"]["mean"],
        exps["E4_se"]["physionet"]["test_accuracy"]["mean"],
        exps["E4"]["physionet"]["test_accuracy"]["mean"],
        exps["E5"]["physionet"]["test_accuracy"]["mean"],
        exps["E6"]["physionet"]["test_accuracy"]["mean"],
        e8e9_pn["e8_single_acc"]["mean"],
        e8e9_pn["e9_soft_acc"]["mean"],
    ]
    pn_stds = [
        exps["E1_baseline"]["physionet"]["test_accuracy"]["std"],
        exps["E2"]["physionet"]["test_accuracy"]["std"],
        exps["E3_single_scale"]["physionet"]["test_accuracy"]["std"],
        exps["E3"]["physionet"]["test_accuracy"]["std"],
        exps["E4_se"]["physionet"]["test_accuracy"]["std"],
        exps["E4"]["physionet"]["test_accuracy"]["std"],
        exps["E5"]["physionet"]["test_accuracy"]["std"],
        exps["E6"]["physionet"]["test_accuracy"]["std"],
        e8e9_pn["e8_single_acc"]["std"],
        e8e9_pn["e9_soft_acc"]["std"],
    ]

    bci_labels = ["E1\nBase", "E2\nFilt", "E3\nMS-CNN", "E4\n+ECA", "E5\n+T-Att", "E6\n+Aug", "E7-TR\nTr-EA", "E7\n+EA", "E8\nSingle", "E9\n5xEns"]
    bci_means = [
        exps["E1_baseline"]["bci_loso"]["test_accuracy"]["mean"],
        exps["E2"]["bci_loso"]["test_accuracy"]["mean"],
        exps["E3"]["bci_loso"]["test_accuracy"]["mean"],
        exps["E4"]["bci_loso"]["test_accuracy"]["mean"],
        exps["E5"]["bci_loso"]["test_accuracy"]["mean"],
        exps["E6"]["bci_loso"]["test_accuracy"]["mean"],
        exps["E7_trainref"]["bci_loso"]["test_accuracy"]["mean"],
        exps["E7"]["bci_loso"]["test_accuracy"]["mean"],
        e8e9_bci["e8_single_acc"]["mean"],
        e8e9_bci["e9_soft_acc"]["mean"],
    ]
    bci_stds = [
        exps["E1_baseline"]["bci_loso"]["test_accuracy"]["std"],
        exps["E2"]["bci_loso"]["test_accuracy"]["std"],
        exps["E3"]["bci_loso"]["test_accuracy"]["std"],
        exps["E4"]["bci_loso"]["test_accuracy"]["std"],
        exps["E5"]["bci_loso"]["test_accuracy"]["std"],
        exps["E6"]["bci_loso"]["test_accuracy"]["std"],
        exps["E7_trainref"]["bci_loso"]["test_accuracy"]["std"],
        exps["E7"]["bci_loso"]["test_accuracy"]["std"],
        e8e9_bci["e8_single_acc"]["std"],
        e8e9_bci["e9_soft_acc"]["std"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
    x1 = np.arange(len(pn_labels))
    c1 = ["#94a3b8" if l.startswith("E1") else ("#f87171" if "T-Att" in l else ("#0284c7" if l.startswith("E9") else "#38bdf8")) for l in pn_labels]
    bars1 = ax1.bar(x1, pn_means, yerr=pn_stds, capsize=3, color=c1, edgecolor="#1e293b", linewidth=0.7)
    ax1.axhline(20.0, color="#64748b", linestyle="--", linewidth=0.9, label="Chance (20%)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(pn_labels, fontsize=7.5)
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_ylim(0, 95)
    ax1.set_title("(a) PhysioNet EEGMMIDB (5-Class, 3 Splits)", fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    for b, m, s in zip(bars1, pn_means, pn_stds):
        ax1.text(b.get_x() + b.get_width() / 2, m + s + 1.4, f"{m:.1f}", ha="center", va="bottom", fontsize=7.2)

    x2 = np.arange(len(bci_labels))
    c2 = ["#94a3b8" if l.startswith("E1") else ("#f87171" if "T-Att" in l else ("#0f766e" if l.startswith("E9") else "#2dd4bf")) for l in bci_labels]
    bars2 = ax2.bar(x2, bci_means, yerr=bci_stds, capsize=3, color=c2, edgecolor="#1e293b", linewidth=0.7)
    ax2.axhline(25.0, color="#64748b", linestyle="--", linewidth=0.9, label="Chance (25%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(bci_labels, fontsize=7.5)
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_ylim(0, 66)
    ax2.set_title("(b) BCI IV 2a 9-Fold LOSO (4-Class)", fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    for b, m, s in zip(bars2, bci_means, bci_stds):
        ax2.text(b.get_x() + b.get_width() / 2, m + s + 1.4, f"{m:.1f}", ha="center", va="bottom", fontsize=7.2)

    plt.tight_layout()
    save_figure(fig, "fig4_ablation_progression")

    # Fig 5: Subject-wise BCI IV 2a LOSO Chart (A01..A09)
    subjs = [f"A0{s}" for s in range(1, 10)] + ["Mean"]
    e1_s = [r["test_metrics"]["accuracy"] for r in exps["E1_baseline"]["bci_loso"]["per_subject"]]
    e4_s = [r["test_metrics"]["accuracy"] for r in exps["E4"]["bci_loso"]["per_subject"]]
    e7_s = [r["test_metrics"]["accuracy"] for r in exps["E7"]["bci_loso"]["per_subject"]]
    e9_s = [r["soft_vote_test"]["accuracy"] for r in e8e9_bci["per_subject"]]
    for arr in (e1_s, e4_s, e7_s, e9_s):
        arr.append(float(np.mean(arr)))

    x = np.arange(len(subjs))
    w = 0.20
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.bar(x - 1.5 * w, e1_s, w, label="E1 Baseline", color="#94a3b8", edgecolor="#1e293b", linewidth=0.6)
    ax.bar(x - 0.5 * w, e4_s, w, label="E4 (ECA, No EA)", color="#60a5fa", edgecolor="#1e293b", linewidth=0.6)
    ax.bar(x + 0.5 * w, e7_s, w, label="E7 (ECA + EA)", color="#34d399", edgecolor="#1e293b", linewidth=0.6)
    ax.bar(x + 1.5 * w, e9_s, w, label="E9 (EA + Aug + 5xEns)", color="#0f766e", edgecolor="#1e293b", linewidth=0.6)
    ax.axhline(25.0, color="#dc2626", linestyle="--", linewidth=0.9, label="Chance (25%)")
    ax.set_xticks(x)
    ax.set_xticklabels(subjs, fontsize=8.5)
    ax.set_ylabel("Held-Out Subject Accuracy (%)")
    ax.set_ylim(0, 72)
    ax.set_title("Per-Subject Cross-Subject (LOSO) Accuracy on BCI Competition IV 2a", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    save_figure(fig, "fig5_per_subject_bci_loso")

    # Fig 6: Dual Aggregated Confusion Matrices on Untouched Test Data
    cm_pn = np.asarray(eval_pn["aggregated_confusion_matrix_soft_ensemble"], dtype=np.float64)
    cm_bci = np.asarray(eval_bci["loso"]["aggregated_confusion_matrix_soft_ensemble"], dtype=np.float64)
    pn_classes = ["Rest", "L.Fist", "R.Fist", "B.Fists", "Feet"]
    bci_classes = ["L.Hand", "R.Hand", "Feet", "Tongue"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, cm, classes, title in [
        (ax1, cm_pn, pn_classes, f"(a) PhysioNet E9 Soft-Vote (n={int(cm_pn.sum())} trials)"),
        (ax2, cm_bci, bci_classes, f"(b) BCI IV 2a LOSO E9 Soft-Vote (n={int(cm_bci.sum())} trials)"),
    ]:
        row_sums = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, np.maximum(row_sums, 1.0)) * 100.0
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(np.arange(len(classes)))
        ax.set_yticks(np.arange(len(classes)))
        ax.set_xticklabels(classes, fontsize=8.5)
        ax.set_yticklabels(classes, fontsize=8.5)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        ax.set_title(title, fontweight="bold")
        for i in range(len(classes)):
            for j in range(len(classes)):
                val = norm[i, j]
                cnt = int(cm[i, j])
                ax.text(j, i, f"{val:.1f}%\n({cnt})", ha="center", va="center", fontsize=7.5, color="white" if val > 52 else "#111827")
    plt.tight_layout()
    save_figure(fig, "fig6_confusion_matrices")

    # Fig 7: Real Training & Validation Curves from Cached Final Runs
    pn_cache_files = sorted((EXP_DIR / "E8_E9_final_pn" / "cache").glob("*.json"))
    bci_cache_files = sorted((EXP_DIR / "E8_E9_final_bci_loso" / "cache").glob("*.json"))

    def _agg_curves(files: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tr_l, va_b = [], []
        for p in files:
            h = load_json(p)["history"]
            tr_l.append(h["train_loss"])
            va_b.append(h["val_bal_acc"])
        max_e = max(len(x) for x in tr_l)
        tr_pad = np.full((len(tr_l), max_e), np.nan)
        va_pad = np.full((len(va_b), max_e), np.nan)
        for i, (tl, vb) in enumerate(zip(tr_l, va_b)):
            tr_pad[i, : len(tl)] = tl
            va_pad[i, : len(vb)] = vb
        return np.nanmean(tr_pad, axis=0), np.nanstd(tr_pad, axis=0), np.nanmean(va_pad, axis=0), np.nanstd(va_pad, axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, files, title in [
        (ax1, pn_cache_files, f"(a) PhysioNet E8/E9 Training Curves (n={len(pn_cache_files)} runs)"),
        (ax2, bci_cache_files, f"(b) BCI IV 2a LOSO E8/E9 Curves (n={len(bci_cache_files)} runs)"),
    ]:
        if files:
            tr_m, tr_s, va_m, va_s = _agg_curves(files)
            ep = np.arange(1, len(tr_m) + 1)
            ax.plot(ep, tr_m, color="#1d4ed8", label="Train Loss (Mean)")
            ax.fill_between(ep, tr_m - tr_s, tr_m + tr_s, color="#93c5fd", alpha=0.35)
            ax_r = ax.twinx()
            ax_r.plot(ep, va_m, color="#047857", linestyle="--", label="Val Bal Acc (%)")
            ax_r.fill_between(ep, va_m - va_s, va_m + va_s, color="#6ee7b7", alpha=0.25)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Training Cross-Entropy Loss", color="#1d4ed8")
            ax_r.set_ylabel("Validation Balanced Accuracy (%)", color="#047857")
            ax.set_title(title, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.4)
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax_r.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=7.8)
    plt.tight_layout()
    save_figure(fig, "fig7_training_curves")


def build_ablation_report(exps: dict[str, Any]) -> None:
    e8e9_pn = exps["E8_E9_final_pn"]
    e8e9_bci = exps["E8_E9_final_bci_loso"]
    e8_ws = exps["E8_final_bci_ws"]
    doc = f"""# NEURALIS Controlled Ablation Study Report (E1 -- E9)

**Generated Directly from Verified Experiment Outputs (`reports/experiments/`)**

## 1. Key Findings Across Controlled Experiments

1. **Multi-Scale Feature Extraction (`E3` vs. `E3_single_scale`):** Replacing single-scale $k=[5]$ with parallel multi-scale kernels $k=[3, 7, 15]$ improved PhysioNet test accuracy from `{exps['E3_single_scale']['physionet']['test_accuracy']['mean']:.2f}%` to `{exps['E3']['physionet']['test_accuracy']['mean']:.2f}%` (`+{exps['E3']['physionet']['test_accuracy']['mean'] - exps['E3_single_scale']['physionet']['test_accuracy']['mean']:.2f}%`), BCI LOSO from `{exps['E3_single_scale']['bci_loso']['test_accuracy']['mean']:.2f}%` to `{exps['E3']['bci_loso']['test_accuracy']['mean']:.2f}%`, and BCI within-subject from `{exps['E3_single_scale']['bci_within_subject']['test_accuracy']['mean']:.2f}%` to `{exps['E3']['bci_within_subject']['test_accuracy']['mean']:.2f}%`.
2. **Efficient Channel Attention vs. Squeeze-and-Excitation (`E4` vs. `E4_se`):** ECA (`142,616` params on PN) outperformed SE (`144,420` params) on PhysioNet (`{exps['E4']['physionet']['test_accuracy']['mean']:.2f}%` vs `{exps['E4_se']['physionet']['test_accuracy']['mean']:.2f}%`) and BCI LOSO (`{exps['E4']['bci_loso']['test_accuracy']['mean']:.2f}%` vs `{exps['E4_se']['bci_loso']['test_accuracy']['mean']:.2f}%`) with fewer parameters.
3. **Why Temporal Attention Before Band-Energy Pooling Failed (`E5` Rejected):** Adding `TemporalAttentionBlock` (`E5`) reduced PhysioNet accuracy to `{exps['E5']['physionet']['test_accuracy']['mean']:.2f}%`, BCI LOSO to `{exps['E5']['bci_loso']['test_accuracy']['mean']:.2f}%`, and BCI within-subject to `{exps['E5']['bci_within_subject']['test_accuracy']['mean']:.2f}%`, because multiplicative time-step gating suppresses temporal variance structure before `log(var)` pooling.
4. **Train-Only Stochastic Augmentation (`E6`):** Adding 560-sample random crops, Gaussian jitter, scaling, and time shifts strictly during training improved PhysioNet from `{exps['E4']['physionet']['test_accuracy']['mean']:.2f}%` to `{exps['E6']['physionet']['test_accuracy']['mean']:.2f}%` and BCI within-subject from `{exps['E4']['bci_within_subject']['test_accuracy']['mean']:.2f}%` to `{exps['E6']['bci_within_subject']['test_accuracy']['mean']:.2f}%`.
5. **Euclidean Alignment for Cross-Subject Shift (`E7` & `E7_trainref`):** On BCI IV 2a 9-fold LOSO, unaligned `E4` achieved `{exps['E4']['bci_loso']['test_accuracy']['mean']:.2f}%`, training-reference-only whitening (`E7_trainref`, zero target covariance) achieved `{exps['E7_trainref']['bci_loso']['test_accuracy']['mean']:.2f}%`, and standard label-free per-subject covariance whitening (`E7`, He & Wu IEEE TBME 2020) raised accuracy to `{exps['E7']['bci_loso']['test_accuracy']['mean']:.2f}%` (`Macro F1` `{exps['E7']['bci_loso']['test_macro_f1']['mean']:.2f}%`).
6. **Soft-Vote Ensemble Gain and Validation Calibrator Finding (`E8` vs. `E9`):**
   - PhysioNet: `E8` single `{e8e9_pn['e8_single_acc']['mean']:.2f} ± {e8e9_pn['e8_single_acc']['std']:.2f}%` -> `E9` Soft-Vote **`{e8e9_pn['e9_soft_acc']['mean']:.2f} ± {e8e9_pn['e9_soft_acc']['std']:.2f}%`** (`Macro F1` `{e8e9_pn['e9_soft_macro_f1']['mean']:.2f}%`, `Kappa` `{e8e9_pn['e9_soft_kappa']['mean']:.3f}`).
   - BCI IV 2a LOSO: `E8` single `{e8e9_bci['e8_single_acc']['mean']:.2f} ± {e8e9_bci['e8_single_acc']['std']:.2f}%` -> `E9` Soft-Vote **`{e8e9_bci['e9_soft_acc']['mean']:.2f} ± {e8e9_bci['e9_soft_acc']['std']:.2f}%`** (`Macro F1` `{e8e9_bci['e9_soft_macro_f1']['mean']:.2f}%`, `Kappa` `{e8e9_bci['e9_soft_kappa']['mean']:.3f}`).
   - BCI IV 2a Chronological Run 6 (`E8`): **`{e8_ws['test_accuracy']['mean']:.2f} ± {e8_ws['test_accuracy']['std']:.2f}%`** (`Macro F1` `{e8_ws['test_macro_f1']['mean']:.2f}%`), improving `+{e8_ws['test_accuracy']['mean'] - exps['E1_baseline']['bci_within_subject']['test_accuracy']['mean']:.2f}%` over `E1`.
   - Validation-fitted linear calibration (`E9-Cal`) degraded slightly compared to unweighted logit soft-voting (`{e8e9_pn['e9_valcal_acc']['mean']:.2f}%` vs `{e8e9_pn['e9_soft_acc']['mean']:.2f}%` on PN; `{e8e9_bci['e9_valcal_acc']['mean']:.2f}%` vs `{e8e9_bci['e9_soft_acc']['mean']:.2f}%` on BCI LOSO), validating our rejection of linear post-hoc meta-calibrators when validation folds are modest (`190`--`288` trials).

## 2. Generated Artifacts

- Tables (`reports/tables/` and `docs/conference_paper/tables/`): `table1_datasets` through `table8_literature_context` (`.md` & `.tex`).
- Figures (`reports/figures/` and `docs/conference_paper/figures/`): `fig1_neuralis_architecture.png` through `fig7_training_curves.png`.
"""
    (ROOT / "docs" / "research" / "ABLATION_STUDY.md").write_text(doc, encoding="utf-8")


def main() -> None:
    torch.set_num_threads(4)
    needed = ["E1_baseline", "E2", "E3_single_scale", "E3", "E4_se", "E4", "E5", "E6", "E7_trainref", "E7", "E8_E9_final_pn", "E8_final_bci_ws", "E8_E9_final_bci_loso"]
    exps = {name: load_json(EXP_DIR / name / "summary.json") for name in needed}
    audit = load_json(EXP_DIR / "dataset_audit.json")
    eval_pn = load_json(EXP_DIR / "final_eval_physionet.json")
    eval_bci = load_json(EXP_DIR / "final_eval_bci.json")

    build_all_tables(exps, audit, eval_pn, eval_bci)
    build_all_figures(exps, eval_pn, eval_bci)
    build_ablation_report(exps)
    print("Generated all tables, figures, and docs/research/ABLATION_STUDY.md successfully.")


if __name__ == "__main__":
    main()
