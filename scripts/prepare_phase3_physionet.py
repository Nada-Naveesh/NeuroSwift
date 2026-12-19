"""Stage 2/6: Extract complete 109-subject PhysioNet 5-class MI + Rest dataset onto D:/Neuroswift_Phase3_Data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path("D:/Neuroswift_Phase3_Data/physionet_raw")
OUT_DIR = Path("D:/Neuroswift_Phase3_Data/processed_pn_109")

# Standard PhysioNet Motor Imagery runs:
# R02 = eyes-closed baseline; R04/08/12 = Left vs Right Fist; R06/10/14 = Both Fists vs Both Feet
LEFT_RIGHT_MI_RUNS = ("R04", "R08", "R12")
FISTS_FEET_MI_RUNS = ("R06", "R10", "R14")


def extract_subject(subj_id: int) -> dict | None:
    subj_str = f"S{subj_id:03d}"
    s_dir = RAW_DIR / subj_str
    X_mi, y_mi, run_mi = [], [], []
    X_t0, run_t0 = [], []

    # 1. Extract MI runs (R04, R06, R08, R10, R12, R14) at unified 160 Hz, 4.0 s = 640 samples
    for run_str in LEFT_RIGHT_MI_RUNS + FISTS_FEET_MI_RUNS:
        edf_p = s_dir / f"{subj_str}{run_str}.edf"
        if not edf_p.exists():
            continue
        raw = mne.io.read_raw_edf(str(edf_p), preload=True, verbose=False)
        if abs(float(raw.info["sfreq"]) - 160.0) > 1e-3:
            raw.resample(160.0, verbose=False)
        data = raw.get_data()
        if data.shape[0] < 64:
            continue
        data = data[:64].astype(np.float32)
        n_samp = data.shape[1]
        events, ev_id = mne.events_from_annotations(raw, verbose=False)
        run_num = int(run_str[1:])

        for ev_sample, _, code in events:
            lbl_str = next((k for k, v in ev_id.items() if v == code), None)
            if lbl_str is None:
                continue
            s0 = int(ev_sample)
            s1 = s0 + 640  # 4.0s at 160 Hz
            if s1 > n_samp:
                continue
            ep = data[:, s0:s1]
            if lbl_str == "T0":
                X_t0.append(ep)
                run_t0.append(run_num)
            elif lbl_str == "T1":
                cls = 1 if run_str in LEFT_RIGHT_MI_RUNS else 3  # 1=Left Fist, 3=Both Fists
                X_mi.append(ep); y_mi.append(cls); run_mi.append(run_num)
            elif lbl_str == "T2":
                cls = 2 if run_str in LEFT_RIGHT_MI_RUNS else 4  # 2=Right Fist, 4=Both Feet
                X_mi.append(ep); y_mi.append(cls); run_mi.append(run_num)

    # 2. Extract R02 continuous eyes-closed resting recording (cropped/padded to 9600 samples = 60s at 160Hz)
    r02_p = s_dir / f"{subj_str}R02.edf"
    r02_data = None
    if r02_p.exists():
        raw_r2 = mne.io.read_raw_edf(str(r02_p), preload=True, verbose=False)
        if abs(float(raw_r2.info["sfreq"]) - 160.0) > 1e-3:
            raw_r2.resample(160.0, verbose=False)
        d2 = raw_r2.get_data()[:64].astype(np.float32)
        if d2.shape[0] == 64:
            r02_data = d2[:, :9600]  # up to 60s

    if len(X_mi) == 0:
        return None
    return {
        "subject_id": subj_id,
        "X_mi": np.stack(X_mi, axis=0),
        "y_mi": np.asarray(y_mi, dtype=np.int64),
        "run_mi": np.asarray(run_mi, dtype=np.int64),
        "X_t0": np.stack(X_t0, axis=0) if X_t0 else np.empty((0, 64, 640), dtype=np.float32),
        "run_t0": np.asarray(run_t0, dtype=np.int64),
        "r02_rest": r02_data,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subj_meta = []
    # Save per-subject clean compressed npz for zero memory bloat and instant subject-level CV/splits
    subj_dir = OUT_DIR / "subjects"
    subj_dir.mkdir(parents=True, exist_ok=True)

    for sid in range(1, 110):
        out_p = subj_dir / f"S{sid:03d}.npz"
        if out_p.exists():
            d = np.load(out_p)
            cls_counts = {str(c): int(np.sum(d["y_mi"] == c)) for c in (1, 2, 3, 4)}
            subj_meta.append({"subject_id": sid, "n_mi": int(len(d["y_mi"])), "n_t0": int(len(d["X_t0"])), "r02_len": int(d["r02_rest"].shape[1]), "mi_counts": cls_counts})
            continue

        res = extract_subject(sid)
        if res is None:
            print(f"WARNING: S{sid:03d} yielded 0 MI trials", flush=True)
            continue
        r02 = res["r02_rest"] if res["r02_rest"] is not None else np.empty((64, 0), dtype=np.float32)
        np.savez(
            out_p,
            X_mi=res["X_mi"],
            y_mi=res["y_mi"],
            run_mi=res["run_mi"],
            X_t0=res["X_t0"],
            run_t0=res["run_t0"],
            r02_rest=r02,
        )
        cls_counts = {str(c): int(np.sum(res["y_mi"] == c)) for c in (1, 2, 3, 4)}
        subj_meta.append({"subject_id": sid, "n_mi": int(len(res["y_mi"])), "n_t0": int(len(res["X_t0"])), "r02_len": int(r02.shape[1]), "mi_counts": cls_counts})
        if sid % 15 == 0 or sid == 109:
            print(f"Extracted PhysioNet up to S{sid:03d} (MI={len(res['y_mi'])}, T0={len(res['X_t0'])}, R02={r02.shape[1]})", flush=True)

    summary = {
        "n_subjects_extracted": len(subj_meta),
        "total_mi_trials": sum(m["n_mi"] for m in subj_meta),
        "total_t0_trials": sum(m["n_t0"] for m in subj_meta),
        "subjects": subj_meta,
    }
    (OUT_DIR / "physionet_109_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPhysioNet 109-Subject Extraction Complete: {summary['n_subjects_extracted']} subjects | MI trials={summary['total_mi_trials']} | T0 trials={summary['total_t0_trials']}")


if __name__ == "__main__":
    main()
