"""Generate zero-leakage LOSO and within-subject chronological run manifests for BCI IV 2a."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.leakage_free import (
    build_bci_loso_manifests,
    build_bci_within_subject_manifests,
    save_json,
)


def extract_artifacts_vector() -> np.ndarray:
    """Extract trial-level artifact flags aligned with X_bci.npy from A01T..A09T.mat."""
    flags = []
    mat_dir = ROOT / "data" / "bci_iv_2a"
    for s in range(1, 10):
        mf = mat_dir / f"A{s:02d}T.mat"
        d = sio.loadmat(str(mf))
        for r in d["data"][0]:
            if "trial" in r.dtype.names and len(r["trial"][0, 0].flatten()) > 0:
                trials = r["trial"][0, 0].flatten()
                art = r["artifacts"][0, 0].flatten() if "artifacts" in r.dtype.names else np.zeros(len(trials))
                fs = float(r["fs"][0, 0][0, 0])
                continuous = r["X"][0, 0]
                for t_start, a_val in zip(trials, art):
                    s_start = int(t_start + 2.0 * fs)
                    s_end = s_start + int(4.0 * fs)
                    if s_end <= len(continuous):
                        flags.append(int(a_val))
    return np.asarray(flags, dtype=np.int64)


def main() -> None:
    y_bci = np.load(ROOT / "data" / "processed_bci" / "y_bci.npy")
    subjects = np.load(ROOT / "data" / "processed_bci" / "subjects_bci.npy")
    artifacts = extract_artifacts_vector()
    if len(artifacts) != len(y_bci):
        raise RuntimeError(f"Artifact vector length {len(artifacts)} != y_bci length {len(y_bci)}")

    loso_folds = build_bci_loso_manifests(subjects, artifacts=artifacts)
    within_subj = build_bci_within_subject_manifests(subjects, trials_per_run=48)

    manifest = {
        "dataset": "BCI_Competition_IV_2a_T_Sessions",
        "total_trials": int(len(y_bci)),
        "clean_trials": int((artifacts == 0).sum()),
        "artifact_trials": int((artifacts != 0).sum()),
        "artifacts_per_trial": artifacts.tolist(),
        "e_sessions_available": False,
        "loso_folds": loso_folds,
        "within_subject_runs": within_subj,
    }
    out_path = ROOT / "reports" / "experiments" / "manifests" / "bci_iv_2a_manifest.json"
    save_json(manifest, out_path)
    print(f"BCI IV 2a manifest saved: {out_path}")
    print(f"Total trials: {len(y_bci)} | Clean: {manifest['clean_trials']} | Marked artifacts: {manifest['artifact_trials']}")
    print(f"Generated {len(loso_folds)} LOSO folds and {len(within_subj)} chronological within-subject splits.")


if __name__ == "__main__":
    main()
