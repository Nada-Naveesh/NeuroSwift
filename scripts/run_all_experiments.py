"""End-to-end resumable orchestrator for all NEURALIS audit, preprocessing, training, evaluation, and reporting scripts."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(cmd: list[str]) -> None:
    print(f"\n=== Running: {' '.join(cmd)} ===", flush=True)
    res = subprocess.run([sys.executable, *cmd], cwd=ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed with exit code {res.returncode}: {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full NEURALIS leak-free reproducible experiment pipeline.")
    parser.add_argument("--force", action="store_true", help="Recompute cached experiments instead of resuming.")
    parser.add_argument("--n-ensemble", type=int, default=5, help="Number of ensemble members for E9.")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip E1-E7 ablations and run audit/train/eval/report.")
    args = parser.parse_args()

    run_step(["scripts/audit_dataset.py"])
    run_step(["scripts/prepare_physionet.py"])
    run_step(["scripts/prepare_bci_iv_2a.py"])

    if not args.skip_ablation:
        ablation_cmd = ["scripts/run_ablation.py"]
        if args.force:
            ablation_cmd.append("--force")
        run_step(ablation_cmd)

    train_cmd = ["scripts/train_neuroswift.py", "--part", "all", "--n-ensemble", str(args.n_ensemble)]
    if args.force:
        train_cmd.append("--force")
    run_step(train_cmd)

    run_step(["scripts/evaluate_physionet.py", "--n-ensemble", str(args.n_ensemble)])
    run_step(["scripts/evaluate_bci_clean.py", "--mode", "all", "--n-ensemble", str(args.n_ensemble)])
    run_step(["scripts/generate_results.py"])
    print("\nAll NEURALIS reproducible pipeline stages completed successfully.")


if __name__ == "__main__":
    main()
