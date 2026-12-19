"""Stage 3-7 Orchestrator for Phase 3 BCI Competition IV 2a Subject-Dependent T -> E Benchmarks & Ablations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.phase3_bci_runner import run_bci_te_experiment

BASE_FB_SPEC = {
    "arch": "fb_neuralis",
    "band_mode": "fb9_160",
    "spatial_mult": 32,
    "kernel_sizes": (3, 7),
    "branch_channels": 8,
    "use_depthwise_spatial": True,
    "use_multiscale_temporal": True,
    "attn_type": "eca",
    "use_temporal_mhsa": False,
    "use_tcn": False,
    "use_adaptive_freq_fusion": True,
    "n_energy_windows": 4,
    "hidden_dim": 0,
    "ea_mode": "unsupervised_te",
    "norm_mode": "train_channel",
    "aug_mode": "gaussian_only",
    "lr": 1.5e-3,
    "weight_decay": 1e-3,
    "batch_size": 32,
    "epochs": 90,
    "patience": 24,
    "dropout": 0.5,
}


def sp(**overrides) -> dict:
    d = dict(BASE_FB_SPEC)
    d.update(overrides)
    return d


def ab_sp(**overrides) -> dict:
    """Controlled fast CPU ablation base on fb9_160 (identical hyperparameters across H2..H9b)."""
    d = dict(BASE_FB_SPEC)
    d.update({"spatial_mult": 24, "temporal_pool": 2, "epochs": 60, "patience": 16})
    d.update(overrides)
    return d


EXPERIMENTS: dict[str, dict] = {
    # Phase B frequency-band ablations (with core depthwise spatial + multiscale + ECA + per_trial)
    "B1_full_8_30": sp(band_mode="bp8_30", attn_type="eca", use_adaptive_freq_fusion=False),
    "B2_mu_8_12": sp(band_mode="mu", attn_type="eca", use_adaptive_freq_fusion=False),
    "B3_beta_12_30": sp(band_mode="beta", attn_type="eca", use_adaptive_freq_fusion=False),
    "B4_fb_mu_beta6": sp(band_mode="fb_mu_beta"),
    "B5_fb_4_32_7": sp(band_mode="fb_4_32"),
    "B6_fb9_250": sp(band_mode="fb9"),
    "B7_fb9_160": sp(band_mode="fb9_160"),

    # Phase H component ablations (controlled on fb9_160)
    "H1_orig_bci_neuroswift": {"arch": "bci_original", "band_mode": "bp8_30", "ea_mode": "none", "norm_mode": "per_trial", "aug_mode": "sr_and_noise", "lr": 1e-3, "epochs": 70, "patience": 20, "batch_size": 32},
    "H2_no_spatial": ab_sp(use_depthwise_spatial=False, use_multiscale_temporal=False, attn_type="none", use_adaptive_freq_fusion=False),
    "H3_depth_spatial_only": ab_sp(use_depthwise_spatial=True, use_multiscale_temporal=False, attn_type="none", use_adaptive_freq_fusion=False),
    "H4_multiscale_temporal": ab_sp(use_depthwise_spatial=True, use_multiscale_temporal=True, attn_type="none", use_adaptive_freq_fusion=False),
    "H5a_se_attn": ab_sp(attn_type="se", use_adaptive_freq_fusion=False),
    "H5_eca_attn": ab_sp(attn_type="eca", use_adaptive_freq_fusion=False),
    "H6_temp_mhsa": ab_sp(attn_type="eca", use_temporal_mhsa=True, use_adaptive_freq_fusion=False),
    "H7_tcn": ab_sp(attn_type="eca", use_tcn=True, use_adaptive_freq_fusion=False),
    "H8_adaptive_fusion": ab_sp(attn_type="eca", use_adaptive_freq_fusion=True),
    "H9_no_ea": ab_sp(ea_mode="none"),
    "H9a_ea_train_only": ab_sp(ea_mode="train_only_ref"),
    "H9b_ea_unsupervised_te": ab_sp(ea_mode="unsupervised_te"),

    # Phase F literature comparisons (matched T -> E protocol, 5-fold T-CV + E inference)
    "L1_eegnet": {"arch": "eegnet", "band_mode": "bp8_30", "ea_mode": "unsupervised_te", "norm_mode": "train_channel", "aug_mode": "gaussian_only", "lr": 1.5e-3, "epochs": 90, "patience": 24, "batch_size": 32, "dropout": 0.5},
    "L2_shallowconvnet": {"arch": "shallowconvnet", "band_mode": "bp8_30", "ea_mode": "unsupervised_te", "norm_mode": "train_channel", "aug_mode": "gaussian_only", "lr": 1.5e-3, "epochs": 90, "patience": 24, "batch_size": 32, "dropout": 0.5},
    "L3_deepconvnet": {"arch": "deepconvnet", "band_mode": "bp8_30", "ea_mode": "unsupervised_te", "norm_mode": "train_channel", "aug_mode": "gaussian_only", "lr": 1.5e-3, "epochs": 90, "patience": 24, "batch_size": 32, "dropout": 0.5},
    "L4_fbcnet": {"arch": "fbcnet", "band_mode": "fb9_160", "ea_mode": "unsupervised_te", "norm_mode": "train_channel", "aug_mode": "gaussian_only", "lr": 1.5e-3, "epochs": 90, "patience": 24, "batch_size": 32, "dropout": 0.5},
    "L5_eegtcnet": {"arch": "eegtcnet", "band_mode": "bp8_30", "ea_mode": "unsupervised_te", "norm_mode": "train_channel", "aug_mode": "gaussian_only", "lr": 1.5e-3, "epochs": 90, "patience": 24, "batch_size": 32, "dropout": 0.3},
    "L6_atcnet": {"arch": "atcnet", "band_mode": "bp8_30", "ea_mode": "unsupervised_te", "norm_mode": "train_channel", "aug_mode": "gaussian_only", "lr": 1.5e-3, "epochs": 90, "patience": 24, "batch_size": 32, "dropout": 0.3},
    "L7_eegconformer": {"arch": "conformer", "band_mode": "bp8_30", "ea_mode": "unsupervised_te", "norm_mode": "train_channel", "aug_mode": "gaussian_only", "lr": 1.5e-3, "epochs": 90, "patience": 24, "batch_size": 32, "dropout": 0.5},
    "L8_msstnet_recon": {"arch": "msstnet", "band_mode": "fb9_160", "ea_mode": "unsupervised_te", "norm_mode": "train_channel", "aug_mode": "gaussian_only", "lr": 1.5e-3, "epochs": 90, "patience": 24, "batch_size": 32, "dropout": 0.5},
    "L9_ctnet_2024": {"arch": "ctnet", "band_mode": "bp8_30", "ea_mode": "unsupervised_te", "norm_mode": "train_channel", "aug_mode": "sr_and_noise", "lr": 1.5e-3, "epochs": 90, "patience": 24, "batch_size": 32, "dropout": 0.5},

    # Phase H E10 / E11 Final Proposed FB-NEURALIS (single & 5-fold T-CV ensemble)
    "E10_E11_fb_neuralis_final": sp(
        band_mode="fb9_160",
        spatial_mult=32,
        kernel_sizes=(3, 7),
        n_energy_windows=4,
        hidden_dim=0,
        ea_mode="unsupervised_te",
        norm_mode="train_channel",
        aug_mode="gaussian_only",
        lr=1.5e-3,
        weight_decay=1e-3,
        epochs=80,
        patience=20,
        dropout=0.5,
    ),
    # Phase 3.5 Controlled Neural Improvement: Multi-scale k=(3,7,15) + S&R Augmentation
    "E12a_fb_neuralis_sr": sp(
        band_mode="fb9_160",
        spatial_mult=32,
        kernel_sizes=(3, 7, 15),
        n_energy_windows=4,
        hidden_dim=0,
        ea_mode="unsupervised_te",
        norm_mode="train_channel",
        aug_mode="sr_and_noise",
        lr=1.5e-3,
        weight_decay=1e-3,
        epochs=70,
        patience=18,
        dropout=0.5,
    ),
}

GROUPS = {
    "bands": ["B1_full_8_30", "B2_mu_8_12", "B3_beta_12_30", "B4_fb_mu_beta6", "B5_fb_4_32_7", "B6_fb9_250", "B7_fb9_160"],
    "ablation": ["H1_orig_bci_neuroswift", "H2_no_spatial", "H3_depth_spatial_only", "H4_multiscale_temporal", "H5a_se_attn", "H5_eca_attn", "H6_temp_mhsa", "H7_tcn", "H8_adaptive_fusion", "H9_no_ea", "H9a_ea_train_only", "H9b_ea_unsupervised_te"],
    "baselines": ["L1_eegnet", "L2_shallowconvnet", "L3_deepconvnet", "L4_fbcnet", "L5_eegtcnet", "L6_atcnet", "L7_eegconformer", "L8_msstnet_recon", "L9_ctnet_2024"],
    "final": ["E10_E11_fb_neuralis_final", "E12a_fb_neuralis_sr"],
}


def main() -> None:
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description="Run Phase 3 BCI IV 2a T->E experiments.")
    parser.add_argument("--group", choices=["bands", "ablation", "baselines", "final", "all"], default="final")
    parser.add_argument("--exp", type=str, default=None, help="Run a specific experiment ID.")
    parser.add_argument("--single-only", action="store_true", help="Run 1 fold only per subject (faster exploration).")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    exp_ids = [args.exp] if args.exp else (
        GROUPS["bands"] + GROUPS["ablation"] + GROUPS["baselines"] + GROUPS["final"]
        if args.group == "all" else GROUPS[args.group]
    )

    for eid in exp_ids:
        spec = EXPERIMENTS[eid]
        ckpt_dir = (ROOT / "checkpoints" / "phase3" / "bci_te_final") if eid == "E10_E11_fb_neuralis_final" else None
        print(f"\n=== Running {eid} ({spec['arch']}, band={spec['band_mode']}, ea={spec['ea_mode']}) ===", flush=True)
        res = run_bci_te_experiment(
            eid,
            spec,
            n_cv_folds=5,
            run_all_folds_ensemble=(not args.single_only),
            save_ckpt_dir=ckpt_dir,
            force=args.force,
        )
        print(
            f"=> {eid}: Params={res['n_params']:,} | Lat={res['latency_b1_ms']:.2f}ms | "
            f"E-Single={res['single_accuracy']['mean']:.2f}±{res['single_accuracy']['std']:.2f}% | "
            f"E-Ens={res['ensemble_accuracy']['mean']:.2f}±{res['ensemble_accuracy']['std']:.2f}% "
            f"(Kappa={res['ensemble_kappa']['mean']:.3f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
