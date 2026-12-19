"""Generate zero-leakage deduplicated split manifests for PhysioNet EEGMMIDB."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.leakage_free import (
    deduplicate_indices,
    save_json,
    stratified_dedup_split,
    verify_zero_hash_overlap,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create zero-leakage PhysioNet split manifests.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    args = parser.parse_args()

    x_path = ROOT / "data" / "processed" / "X.npy"
    y_path = ROOT / "data" / "processed" / "y.npy"
    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path)

    uniq_idx, dedup_summary = deduplicate_indices(X)
    splits = {}
    for seed in args.seeds:
        sp = stratified_dedup_split(uniq_idx, y, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=seed)
        if not verify_zero_hash_overlap(X, sp):
            raise RuntimeError(f"Leakage detected for seed {seed}!")
        splits[str(seed)] = {
            **sp,
            "train_counts": np.bincount(y[sp["train_idx"]], minlength=5).tolist(),
            "val_counts": np.bincount(y[sp["val_idx"]], minlength=5).tolist(),
            "test_counts": np.bincount(y[sp["test_idx"]], minlength=5).tolist(),
        }

    manifest = {
        "dataset": "PhysioNet_EEGMMIDB_Deduplicated",
        "source_array": "data/processed/X.npy",
        "deduplication": dedup_summary,
        "unique_class_counts": np.bincount(y[uniq_idx], minlength=5).tolist(),
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "zero_overlap_verified": True,
        "splits_by_seed": splits,
    }
    out_path = ROOT / "reports" / "experiments" / "manifests" / "physionet_manifest.json"
    save_json(manifest, out_path)
    print(f"PhysioNet manifest saved: {out_path}")
    print(f"Deduplication: {dedup_summary} | Unique counts: {manifest['unique_class_counts']}")
    for s, sp in splits.items():
        print(f"  Seed {s}: train={len(sp['train_idx'])}, val={len(sp['val_idx'])}, test={len(sp['test_idx'])}, overlap=0")


if __name__ == "__main__":
    main()
