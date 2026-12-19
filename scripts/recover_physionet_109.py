"""Stage 2 (Part B): Recover and verify all 109 subjects of PhysioNet EEGMMIDB onto D:/Neuroswift_Phase3_Data."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path

import mne
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_OUT = Path("D:/Neuroswift_Phase3_Data/physionet_raw")
BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"
S3_URL = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0"

MI_RUNS = {"R01", "R02", "R04", "R06", "R08", "R10", "R12", "R14"}
ALL_RUNS = {f"R{i:02d}" for i in range(1, 15)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_sha256_map() -> dict[str, str]:
    RAW_OUT.mkdir(parents=True, exist_ok=True)
    sums_path = RAW_OUT / "SHA256SUMS.txt"
    if not sums_path.exists():
        r = requests.get(f"{BASE_URL}/SHA256SUMS.txt", timeout=30)
        r.raise_for_status()
        sums_path.write_text(r.text, encoding="utf-8")
    mapping = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].endswith(".edf"):
            mapping[parts[1]] = parts[0].lower()
    return mapping


def download_and_verify_edf(item: tuple[str, str]) -> dict:
    rel_path, expected_sha = item
    local_p = RAW_OUT / rel_path
    local_p.parent.mkdir(parents=True, exist_ok=True)
    subj = rel_path.split("/")[0]
    run_id = Path(rel_path).stem.replace(subj, "")

    status = "cached_verified"
    need_dl = True
    if local_p.exists() and local_p.stat().st_size > 0:
        actual = sha256_file(local_p)
        if actual == expected_sha:
            need_dl = False
        else:
            status = "redownloaded_checksum_mismatch"

    if need_dl:
        for attempt in range(4):
            url = f"{S3_URL}/{rel_path}" if attempt < 3 else f"{BASE_URL}/{rel_path}"
            try:
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                local_p.write_bytes(r.content)
                actual = hashlib.sha256(r.content).hexdigest()
                if actual == expected_sha:
                    status = "downloaded_verified"
                    break
            except Exception:
                import time

                time.sleep(0.5 * (attempt + 1))
                if attempt == 3:
                    return {
                        "file_name": Path(rel_path).name,
                        "rel_path": rel_path,
                        "subject_id": subj,
                        "session_id": "S1",
                        "recording_id": run_id,
                        "n_trials": 0,
                        "file_size_bytes": 0,
                        "sha256": None,
                        "expected_sha256": expected_sha,
                        "status": "download_failed",
                    }
        else:
            return {
                "file_name": Path(rel_path).name,
                "rel_path": rel_path,
                "subject_id": subj,
                "session_id": "S1",
                "recording_id": run_id,
                "n_trials": 0,
                "file_size_bytes": local_p.stat().st_size if local_p.exists() else 0,
                "sha256": sha256_file(local_p) if local_p.exists() else None,
                "expected_sha256": expected_sha,
                "status": "checksum_failed",
            }

    # Inspect EDF header + annotations via MNE (fast, no preload)
    try:
        raw = mne.io.read_raw_edf(str(local_p), preload=False, verbose=False)
        sfreq = float(raw.info["sfreq"])
        n_ch = int(raw.info["nchan"])
        dur_s = float(raw.n_times / sfreq)
        ann = raw.annotations
        descs = list(ann.description) if ann is not None else []
        n_trials = int(len(descs))
        t_counts = {lbl: int(descs.count(lbl)) for lbl in sorted(set(descs))}
    except Exception as exc:
        return {
            "file_name": Path(rel_path).name,
            "rel_path": rel_path,
            "subject_id": subj,
            "session_id": "S1",
            "recording_id": run_id,
            "n_trials": 0,
            "file_size_bytes": int(local_p.stat().st_size),
            "sha256": expected_sha,
            "expected_sha256": expected_sha,
            "status": f"corrupted_edf:{exc}",
        }

    return {
        "file_name": Path(rel_path).name,
        "rel_path": rel_path,
        "subject_id": subj,
        "session_id": "S1",
        "recording_id": run_id,
        "sfreq": sfreq,
        "n_channels": n_ch,
        "duration_s": round(dur_s, 3),
        "n_trials": n_trials,
        "annotation_counts": t_counts,
        "file_size_bytes": int(local_p.stat().st_size),
        "sha256": expected_sha,
        "status": status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Recover full 109-subject PhysioNet EEGMMIDB EDF archive.")
    parser.add_argument("--runs", choices=["mi", "all"], default="mi", help="Recover R01/R02+MI runs (mi) or R01-R14 (all).")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    sha_map = fetch_sha256_map()
    target_runs = MI_RUNS if args.runs == "mi" else ALL_RUNS
    targets = sorted(
        (rel, sha)
        for rel, sha in sha_map.items()
        if Path(rel).stem[4:] in target_runs
    )
    print(f"Recovering {len(targets)} PhysioNet EDFs across 109 subjects (mode={args.runs}) into {RAW_OUT}...", flush=True)

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, entry in enumerate(ex.map(download_and_verify_edf, targets), 1):
            results.append(entry)
            if i % 50 == 0 or i == len(targets):
                ok = sum(1 for r in results if "verified" in r["status"])
                print(f"  Progress: {i}/{len(targets)} processed ({ok} verified)", flush=True)

    out_manifest = ROOT / "reports" / "phase3" / "physionet_recovery_manifest.json"
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Summary anomalies (e.g., 128 Hz subjects S088/S089/S092/S100 or failed downloads)
    bad = [r for r in results if "verified" not in r["status"]]
    anomalous_sfreq = sorted({(r["subject_id"], r.get("sfreq")) for r in results if r.get("sfreq") not in (None, 160.0)})
    print(f"\nPhysioNet Recovery Complete -> Verified: {len(results)-len(bad)}/{len(results)} | Failed/Corrupt: {len(bad)}")
    print(f"Non-160Hz recordings detected: {anomalous_sfreq}")
    print(f"Manifest saved -> {out_manifest}")


if __name__ == "__main__":
    main()
