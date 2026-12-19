"""Unit tests for Phase 3 PhysioNet 109-subject non-leaking 7:1:2 pre-windowing splitter."""

from __future__ import annotations

import hashlib
import numpy as np

from training.phase3_pn_runner import load_subject_5class_splits, slice_r02_windows, slice_windows


def test_slice_r02_windows_zero_boundary_overlap():
    r02 = np.random.default_rng(7).normal(size=(64, 9600)).astype(np.float32)
    w_tr, w_va, w_te = slice_r02_windows(r02, win_len=320, stride=40)
    assert len(w_tr) > 0 and len(w_va) > 0 and len(w_te) > 0

    def _hashes(arr: np.ndarray) -> set[str]:
        return {hashlib.sha256(np.round(arr[i], 4).tobytes()).hexdigest() for i in range(len(arr))}

    h_tr, h_va, h_te = _hashes(w_tr), _hashes(w_va), _hashes(w_te)
    assert len(h_tr & h_va) == 0
    assert len(h_tr & h_te) == 0
    assert len(h_va & h_te) == 0


def test_load_subject_5class_splits_zero_leak():
    spl = load_subject_5class_splits(1, rest_source="r02", win_len=320, stride=80, bands="opt_4_bands", seed=42)
    assert spl is not None
    assert spl["X_tr"].ndim == 4 and spl["X_tr"].shape[1:] == (4, 64, 320)
    assert len(np.unique(spl["y_te"])) == 5
    # Verify exact zero overlap across splits by window hash
    def _h(arr: np.ndarray) -> set[str]:
        return {hashlib.sha256(np.round(arr[i], 4).tobytes()).hexdigest() for i in range(len(arr))}

    assert len(_h(spl["X_tr"]) & _h(spl["X_te"])) == 0
    assert len(_h(spl["X_va"]) & _h(spl["X_te"])) == 0
