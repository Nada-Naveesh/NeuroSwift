"""Precompute zero-edge-artifact filtered arrays for full BCI IV 2a T+E (250 Hz & 160 Hz) on D:/Neuroswift_Phase3_Data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.filter_bank import filter_bank_decompose, resample_trials

DATA_DIR = Path("D:/Neuroswift_Phase3_Data/processed_bci_te")


def main() -> None:
    X_T = np.load(DATA_DIR / "X_T_250hz.npy")  # (2592, 22, 1125)
    X_E = np.load(DATA_DIR / "X_E_250hz.npy")  # (2592, 22, 1125)
    print(f"Loaded native 250 Hz T+E padded epochs: T={X_T.shape}, E={X_E.shape}", flush=True)

    # Extract 9-band [4-40 Hz] and 8-30 Hz at 250 Hz, slicing [125:1125] -> [2.0s, 6.0s] (1000 samples) after filtering
    for tag, bands in [("fb9", "bands_9"), ("bp8_30", "full_8_30"), ("mu", "mu_8_12"), ("beta", "beta_12_30")]:
        t_p = DATA_DIR / f"X_T_{tag}_250hz.npy"
        e_p = DATA_DIR / f"X_E_{tag}_250hz.npy"
        if not t_p.exists() or not e_p.exists():
            print(f"Filtering {tag} ({bands}) at 250 Hz...", flush=True)
            f_t = filter_bank_decompose(X_T, fs=250.0, bands=bands, crop_slice=(125, 1125))
            f_e = filter_bank_decompose(X_E, fs=250.0, bands=bands, crop_slice=(125, 1125))
            if f_t.shape[1] == 1:
                f_t = f_t[:, 0]
                f_e = f_e[:, 0]
            np.save(t_p, f_t)
            np.save(e_p, f_e)
            print(f"  Saved {t_p.name}: {f_t.shape}, {e_p.name}: {f_e.shape}", flush=True)

    # Also prepare 160 Hz resampled [2.0s, 6.0s] (640 samples) to compare sampling frequency impact & MSSTNet protocol
    t160_p = DATA_DIR / "X_T_fb9_160hz.npy"
    e160_p = DATA_DIR / "X_E_fb9_160hz.npy"
    if not t160_p.exists() or not e160_p.exists():
        print("Resampling 9-band 250 Hz -> 160 Hz (640 samples)...", flush=True)
        f_t250 = np.load(DATA_DIR / "X_T_fb9_250hz.npy")
        f_e250 = np.load(DATA_DIR / "X_E_fb9_250hz.npy")
        np.save(t160_p, resample_trials(f_t250, 250.0, 160.0))
        np.save(e160_p, resample_trials(f_e250, 250.0, 160.0))
        print(f"  Saved 160 Hz fb9 caches: {(2592, 9, 22, 640)}", flush=True)

    print("All Phase 3 BCI IV 2a T+E caches ready.")


if __name__ == "__main__":
    main()
