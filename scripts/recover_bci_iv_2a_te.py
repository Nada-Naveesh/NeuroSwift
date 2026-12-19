"""Stage 2 (Part A): Verify and extract full official BCI Competition IV Dataset 2a (A01T-A09T & A01E-A09E)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
T_DIR = ROOT / "data" / "bci_iv_2a"
E_DIR = Path("D:/Neuroswift_Phase3_Data/bci_iv_2a")
OUT_DIR = Path("D:/Neuroswift_Phase3_Data/processed_bci_te")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_session_file(path: Path, subject: int, session: str, pre_cue_s: float = 0.5, post_cue_s: float = 4.0) -> tuple[dict, dict]:
    """
    Extract all 288 MI trials at native 250 Hz preserving subject, run, trial, label, and artifact metadata.
    Epoch span: [cue - pre_cue_s, cue + post_cue_s], where cue = trial_start + 2.0 * fs.
    Wait: for pre_cue_s=0.5s, post_cue_s=4.0s at 250 Hz -> 1125 samples ([1.5s, 6.0s] from trial onset).
    """
    mat = sio.loadmat(path)
    runs = mat["data"][0]
    X_list, y_list, art_list, run_list = [], [], [], []
    n_channels_raw = None
    fs_val = None

    for run_idx, r in enumerate(runs):
        trials = r["trial"][0, 0].flatten()
        labels = r["y"][0, 0].flatten()
        artifacts = r["artifacts"][0, 0].flatten() if "artifacts" in r.dtype.names else np.zeros(len(trials), dtype=np.int64)
        fs = float(r["fs"][0, 0][0, 0])
        fs_val = fs
        raw_x = r["X"][0, 0]
        n_channels_raw = int(raw_x.shape[1])
        if len(trials) == 0:
            continue
        if len(labels) != len(trials):
            raise ValueError(f"{path.name} run {run_idx}: label count {len(labels)} != trials {len(trials)}")

        pre_samp = int(round((2.0 - pre_cue_s) * fs))
        total_samp = int(round((pre_cue_s + post_cue_s) * fs))
        eeg_only = raw_x[:, :22]

        for t0, yv, art in zip(trials, labels, artifacts):
            s0 = int(t0) + pre_samp
            s1 = s0 + total_samp
            if s0 < 0:
                s0 = 0
                s1 = total_samp
            if s1 > len(eeg_only):
                raise RuntimeError(f"{path.name} run {run_idx}: epoch overflows recording ({s1} > {len(eeg_only)})")
            X_list.append(eeg_only[s0:s1, :].T.astype(np.float32))
            y_list.append(int(yv) - 1)
            art_list.append(int(art))
            run_list.append(int(run_idx))

    X_arr = np.stack(X_list, axis=0).astype(np.float32)
    y_arr = np.asarray(y_list, dtype=np.int64)
    art_arr = np.asarray(art_list, dtype=np.int64)
    run_arr = np.asarray(run_list, dtype=np.int64)
    subj_arr = np.full(len(y_arr), subject, dtype=np.int64)

    class_dist = {str(c): int(np.sum(y_arr == c)) for c in range(4)}
    manifest_entry = {
        "file_name": path.name,
        "path": str(path),
        "dataset": "BCI_IV_2a",
        "subject_id": f"A0{subject}",
        "session_id": session,
        "recording_id": f"A0{subject}{session}",
        "n_runs_total": int(len(runs)),
        "n_channels_raw": n_channels_raw,
        "n_eeg_channels": 22,
        "n_eog_channels": (n_channels_raw - 22) if n_channels_raw else 0,
        "sampling_rate_hz": fs_val,
        "n_trials": int(len(y_arr)),
        "n_artifacts": int(np.sum(art_arr != 0)),
        "labels_available": True,
        "class_distribution": class_dist,
        "file_size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "status": "verified_local",
    }
    arrays = {"X": X_arr, "y": y_arr, "artifacts": art_arr, "runs": run_arr, "subjects": subj_arr}
    return manifest_entry, arrays


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    X_t, y_t, a_t, r_t, s_t = [], [], [], [], []
    X_e, y_e, a_e, r_e, s_e = [], [], [], [], []

    for s in range(1, 10):
        tp = T_DIR / f"A0{s}T.mat"
        ep = E_DIR / f"A0{s}E.mat"
        if not tp.exists():
            raise FileNotFoundError(f"Missing {tp}")
        if not ep.exists():
            raise FileNotFoundError(f"Missing {ep}")

        mt, at = extract_session_file(tp, s, "T")
        me, ae = extract_session_file(ep, s, "E")
        manifest.extend([mt, me])

        X_t.append(at["X"]); y_t.append(at["y"]); a_t.append(at["artifacts"]); r_t.append(at["runs"]); s_t.append(at["subjects"])
        X_e.append(ae["X"]); y_e.append(ae["y"]); a_e.append(ae["artifacts"]); r_e.append(ae["runs"]); s_e.append(ae["subjects"])
        print(
            f"A0{s}: T=({at['X'].shape}, arts={mt['n_artifacts']}, cls={mt['class_distribution']}) | "
            f"E=({ae['X'].shape}, arts={me['n_artifacts']}, cls={me['class_distribution']})"
        )

    np.save(OUT_DIR / "X_T_250hz.npy", np.concatenate(X_t, axis=0))
    np.save(OUT_DIR / "y_T.npy", np.concatenate(y_t, axis=0))
    np.save(OUT_DIR / "artifacts_T.npy", np.concatenate(a_t, axis=0))
    np.save(OUT_DIR / "runs_T.npy", np.concatenate(r_t, axis=0))
    np.save(OUT_DIR / "subjects_T.npy", np.concatenate(s_t, axis=0))

    np.save(OUT_DIR / "X_E_250hz.npy", np.concatenate(X_e, axis=0))
    np.save(OUT_DIR / "y_E.npy", np.concatenate(y_e, axis=0))
    np.save(OUT_DIR / "artifacts_E.npy", np.concatenate(a_e, axis=0))
    np.save(OUT_DIR / "runs_E.npy", np.concatenate(r_e, axis=0))
    np.save(OUT_DIR / "subjects_E.npy", np.concatenate(s_e, axis=0))

    manifest_path = ROOT / "reports" / "phase3" / "bci_iv_2a_recovery_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved full 250Hz T+E arrays -> {OUT_DIR} and manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
