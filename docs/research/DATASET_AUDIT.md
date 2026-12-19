# NEURALIS — Stage 1 Dataset & Provenance Audit

**Audit Date:** December 17, 2026  
**Objective:** Establish exact trial counts, uniqueness, subject/session metadata, artifact flags, and leakage risks for both datasets on disk.

---

## 1. PhysioNet EEGMMIDB Audit (`data/raw/` and `data/processed/`)

### 1.1 Raw Storage Status (`data/raw/`)
- **Files listed:** `44` `.edf` filenames spanning 4 subjects (`S001`, `S002`, `S003`, `S005`), plus `2` incomplete temp downloads (`S002R04.edfalx9fxc_.tmp`, `S003R14.edf0mhk7o68.tmp`) and `3` root `.edf` files (`S001R01.edf`, `S001R03.edf`, `S004R04.edf`).
- **OneDrive Cloud-Placeholder Finding:** Inspecting Win32 file attributes revealed `38` of `44` EDF files in `data/raw/` carry `FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS` (`0x400020`, cloud-only placeholders that raise `[Errno 22] Invalid argument` during local `mne.io.read_raw_edf`), leaving only `6` locally readable EDFs in `data/raw/` (`S001R01, R03, R04, R10` and `S002R04, R06`, yielding `135` raw trials) plus `S004R04.edf` in the root.

### 1.2 Processed Array Status (`data/processed/X.npy`, `y.npy`, `trials.npz`)
- `X.npy`: Shape `(1500, 64, 640)`, `float32`, size `245.76 MB`, identical to `trials.npz`.
- **Distribution & Exact Duplicate Audit:**

| Class Index | Label | Total Trials in `X.npy` | Unique Trials (SHA/Bytes Hash) | Duplicated Rows | Overlap in Current `X_test.npy` (`n=30/cls`) |
|:---:|---|:---:|:---:|:---:|:---:|
| `0` | Left Hand | 300 | **237** | 63 | Exact overlap across `train` / `val` / `test`: **38 / 150 total** (`37` in train, `6` in val; `3` internal test duplicates) |
| `1` | Right Hand | 300 | **236** | 64 |  |
| `2` | Both Hands | 300 | **249** | 51 |  |
| `3` | Both Feet | 300 | **245** | 55 |  |
| `4` | Rest | 300 | **300** | 0 |  |
| **Total** | **5 Classes** | **1,500** | **1,267** | **233** | **`112` strictly unseen unique test trials** |

- **Missing Metadata Limitation:** `data/processed/` does **not** include a `subjects.npy` or `runs.npy` provenance file, and `38/44` raw EDFs are OneDrive dehydrated while free disk space is `2.16 GB`. Therefore:
  1. On the `1,267` unique trials in `data/processed/X.npy`, true **subject-independent LOSO** is **blocked by missing subject IDs** (unless all EDFs are re-downloaded locally when disk space permits).
  2. However, we **can** eliminate 100% of duplicate trial leakage on `data/processed/X.npy` by deduplicating `X.npy` first (`1,267` strictly unique trials), keeping indices in a JSON split manifest (zero array copying!), and never allowing oversampling/augmentation outside the training fold. We will clearly label this PhysioNet evaluation as **Deduplicated Pooled Trial-Level Evaluation** (and NOT claim it is subject-independent LOSO).

---

## 2. BCI Competition IV Dataset 2a Audit (`data/bci_iv_2a/` and `data/processed_bci/`)

### 2.1 Raw `.mat` Inventory (`data/bci_iv_2a/`)
- **Files present:** `A01T.mat` through `A09T.mat` (`9` subjects, Training `T` sessions, ~`43 MB` each, all 100% locally pinned and readable).
- **Missing sessions:** Evaluation session files `A01E.mat`–`A09E.mat` (and Graz true-label evaluation `.mat` files) are **not present** on disk.

| Subject | Runs with Trials | Total Trials | Marked Artifacts (`artifacts != 0`) | Clean Trials (`artifacts == 0`) | Class Counts `[L, R, F, T]` |
|:---:|:---:|:---:|:---:|:---:|:---:|
| `A01T` | 6 / 9 | 288 | 15 | 273 | `[72, 72, 72, 72]` |
| `A02T` | 6 / 9 | 288 | 18 | 270 | `[72, 72, 72, 72]` |
| `A03T` | 6 / 9 | 288 | 18 | 270 | `[72, 72, 72, 72]` |
| `A04T` | 6 / 7 | 288 | 26 | 262 | `[72, 72, 72, 72]` |
| `A05T` | 6 / 9 | 288 | 26 | 262 | `[72, 72, 72, 72]` |
| `A06T` | 6 / 9 | 288 | 69 | 219 | `[72, 72, 72, 72]` |
| `A07T` | 6 / 9 | 288 | 17 | 271 | `[72, 72, 72, 72]` |
| `A08T` | 6 / 9 | 288 | 24 | 264 | `[72, 72, 72, 72]` |
| `A09T` | 6 / 9 | 288 | 51 | 237 | `[72, 72, 72, 72]` |
| **All 9** | **54 runs** | **2,592** | **264 (10.2%)** | **2,328 (89.8%)** | **`[648, 648, 648, 648]`** |

### 2.2 Processed Array Status (`data/processed_bci/`)
- `X_bci.npy`: Shape `(2592, 22, 640)`, `float32`, size `145.98 MB`.
- **Uniqueness:** **2,592 / 2,592** trials are strictly unique (`0` duplicates).
- **Contiguous Structure:** Subjects `1..9` appear contiguously in blocks of `288` trials (`6` runs $\times$ `48` trials/run).
- **Evaluation Protocols Supported Without Leakage on On-Disk Data:**
  1. **Cross-Subject Evaluation (9-Fold Leave-One-Subject-Out, LOSO):** For each held-out subject $s \in \{1..9\}$ (`288` trials completely unseen), train and validate strictly on the remaining 8 subjects (`2,304` trials, split by subject or stratified runs for early-stopping validation). Supports **Zero-Test-Access** and **Unsupervised Target-Subject Euclidean Alignment** [He & Wu, 2020] (computed solely from unlabeled covariances without touching labels!).
  2. **Within-Subject Chronological Cross-Run Evaluation (Per-Subject Temporal Holdout):** Because `A01E–A09E` are absent on disk, within each subject (`288` trials across `6` sequential runs of `48` trials), **Runs 1–4 (`192` trials)** form Training, **Run 5 (`48` trials)** forms Validation, and **Run 6 (`48` trials)** forms untouched chronological Test—eliminating temporal session leakage while evaluating subject-specific adaptation.
