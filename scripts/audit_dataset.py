"""Audit PhysioNet and BCI Competition IV 2a datasets for duplicates, artifacts, and split integrity."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.leakage_free import deduplicate_indices, save_json, trial_hashes


def audit_physionet() -> dict:
    x_path = ROOT / "data" / "processed" / "X.npy"
    y_path = ROOT / "data" / "processed" / "y.npy"
    xt_path = ROOT / "data" / "processed" / "X_test.npy"
    if not (x_path.exists() and y_path.exists()):
        return {"present": False}

    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path)
    uniq_idx, summary = deduplicate_indices(X)

    per_class = {}
    for c in range(5):
        xc_idx = np.where(y == c)[0]
        per_class[str(c)] = {
            "total": int(len(xc_idx)),
            "unique": int(len(set(trial_hashes(X[xc_idx])))),
        }

    legacy_overlap = None
    if xt_path.exists():
        from sklearn.model_selection import train_test_split
        X_te = np.load(xt_path)
        X_tr, X_tv, _, y_tv = train_test_split(np.arange(len(y)), y, test_size=0.2, random_state=42, stratify=y)
        X_va, _, _, _ = train_test_split(X_tv, y_tv, test_size=0.5, random_state=42, stratify=y_tv)
        h_tr = set(trial_hashes(X[X_tr]))
        h_va = set(trial_hashes(X[X_va]))
        h_te = trial_hashes(X_te)
        legacy_overlap = {
            "legacy_test_total": int(len(X_te)),
            "legacy_test_unique": int(len(set(h_te))),
            "overlap_with_train_or_val": int(sum(1 for h in h_te if (h in h_tr) or (h in h_va))),
            "strictly_unseen_unique": int(len(set(h for h in h_te if (h not in h_tr) and (h not in h_va)))),
        }

    return {
        "present": True,
        "shape": list(X.shape),
        "summary": summary,
        "per_class": per_class,
        "legacy_test_overlap": legacy_overlap,
    }


def audit_bci() -> dict:
    x_path = ROOT / "data" / "processed_bci" / "X_bci.npy"
    y_path = ROOT / "data" / "processed_bci" / "y_bci.npy"
    s_path = ROOT / "data" / "processed_bci" / "subjects_bci.npy"
    if not (x_path.exists() and y_path.exists()):
        return {"present": False}

    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path)
    subjects = np.load(s_path) if s_path.exists() else np.zeros(len(y))
    _, summary = deduplicate_indices(X)

    artifacts = []
    mat_dir = ROOT / "data" / "bci_iv_2a"
    for s in range(1, 10):
        mf = mat_dir / f"A{s:02d}T.mat"
        if mf.exists():
            d = sio.loadmat(str(mf))
            for r in d["data"][0]:
                if "trial" in r.dtype.names and len(r["trial"][0, 0].flatten()) > 0:
                    art = r["artifacts"][0, 0].flatten() if "artifacts" in r.dtype.names else np.zeros(len(r["trial"][0, 0].flatten()))
                    artifacts.extend(int(a) for a in art)

    return {
        "present": True,
        "shape": list(X.shape),
        "summary": summary,
        "subjects": [int(s) for s in np.unique(subjects)],
        "class_counts": np.bincount(y).tolist(),
        "raw_artifacts_marked": int(sum(1 for a in artifacts if a != 0)) if artifacts else None,
        "e_sessions_present": bool(list(mat_dir.glob("A*E.mat"))),
    }


def main() -> None:
    report = {"physionet": audit_physionet(), "bci_iv_2a": audit_bci()}
    out_path = ROOT / "reports" / "experiments" / "dataset_audit.json"
    save_json(report, out_path)
    print(json.dumps(report, indent=2))
    print(f"\nSaved audit report to {out_path}")


if __name__ == "__main__":
    main()
