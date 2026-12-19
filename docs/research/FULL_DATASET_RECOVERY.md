# NEURALIS Phase 3 — Complete Dataset Recovery & Manifest Report

Generated directly from SHA-256 verified manifests (`reports/phase3/bci_iv_2a_recovery_manifest.json` and `reports/phase3/physionet_recovery_manifest.json`).

---

## 1. BCI Competition IV Dataset 2a (`A01T`–`A09T` & `A01E`–`A09E`)

- **Sources:** Official Graz/BNCI Horizon 2020 distribution (`https://bnci-horizon-2020.eu/database/data-sets/001-2014/`) + local `data/bci_iv_2a/A01T.mat–A09T.mat`.
- **Storage Locations:** `T`-sessions in `data/bci_iv_2a/`; recovered `E`-sessions and 250 Hz / 160 Hz extracted arrays in `D:\Neuroswift_Phase3_Data\` (`C:` drive had only 1.44 GB free vs 73.75 GB on `D:`).
- **Verification Totals:** `18 / 18` files verified (`9` subjects, `22` EEG + `3` EOG channels = `25` raw channels, native `250.0 Hz`, `4` motor imagery classes, **`2592` `T` trials + `2592` `E` trials = `5184` total labeled trials**). Official ground-truth evaluation labels (`y ∈ {1..4}`) and artifact flags were verified present in every `A01E`–`A09E.mat` file.

| File Name | Subject | Session | Runs | Raw Ch (EEG/EOG) | Sampling (Hz) | Trials | Artifacts | File Size (B) | SHA-256 (Prefix) | Status |
|---|---|---|---:|---|---:|---:|---:|---:|---|---|
| `A01T.mat` | A01 | T | 9 | 25 (22/3) | 250.0 | 288 | 15 | 42,806,453 | `054f02e70cf9c4ad...` | verified_local |
| `A01E.mat` | A01 | E | 9 | 25 (22/3) | 250.0 | 288 | 7 | 43,772,146 | `53d415f39c3d7b0c...` | verified_local |
| `A02T.mat` | A02 | T | 9 | 25 (22/3) | 250.0 | 288 | 18 | 43,068,077 | `5ddd5cb520b1692c...` | verified_local |
| `A02E.mat` | A02 | E | 9 | 25 (22/3) | 250.0 | 288 | 5 | 44,218,409 | `d63c454005d3a9b4...` | verified_local |
| `A03T.mat` | A03 | T | 9 | 25 (22/3) | 250.0 | 288 | 18 | 44,057,065 | `7e731ee8b681d5da...` | verified_local |
| `A03E.mat` | A03 | E | 9 | 25 (22/3) | 250.0 | 288 | 15 | 42,316,292 | `d4229267ec7624fa...` | verified_local |
| `A04T.mat` | A04 | T | 7 | 25 (22/3) | 250.0 | 288 | 26 | 37,150,377 | `15850d81b95fc88c...` | verified_local |
| `A04E.mat` | A04 | E | 9 | 25 (22/3) | 250.0 | 288 | 60 | 41,730,824 | `81916dff2c129979...` | verified_local |
| `A05T.mat` | A05 | T | 9 | 25 (22/3) | 250.0 | 288 | 26 | 42,452,392 | `77387d3b669f4ed9...` | verified_local |
| `A05E.mat` | A05 | E | 9 | 25 (22/3) | 250.0 | 288 | 12 | 44,392,496 | `8b357470865610c2...` | verified_local |
| `A06T.mat` | A06 | T | 9 | 25 (22/3) | 250.0 | 288 | 69 | 44,581,256 | `4dc3be1b0d602791...` | verified_local |
| `A06E.mat` | A06 | E | 9 | 25 (22/3) | 250.0 | 288 | 73 | 43,395,510 | `bf67a40621b74b6a...` | verified_local |
| `A07T.mat` | A07 | T | 9 | 25 (22/3) | 250.0 | 288 | 17 | 42,809,746 | `43b6bbef0be78f0a...` | verified_local |
| `A07E.mat` | A07 | E | 9 | 25 (22/3) | 250.0 | 288 | 11 | 42,242,294 | `b9aaec73dcee002f...` | verified_local |
| `A08T.mat` | A08 | T | 9 | 25 (22/3) | 250.0 | 288 | 24 | 45,032,065 | `7a4b3bd602d5bc30...` | verified_local |
| `A08E.mat` | A08 | E | 9 | 25 (22/3) | 250.0 | 288 | 17 | 46,282,127 | `0eedbd89790c7d62...` | verified_local |
| `A09T.mat` | A09 | T | 9 | 25 (22/3) | 250.0 | 288 | 51 | 44,785,478 | `b28d8a262c779c8c...` | verified_local |
| `A09E.mat` | A09 | E | 9 | 25 (22/3) | 250.0 | 288 | 24 | 44,780,912 | `5d79649a42df9d51...` | verified_local |

---

## 2. PhysioNet EEGMMIDB Complete 109-Subject Recovery

- **Source:** Official PhysioNet v1.0.0 Open Data S3 mirror (`https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/`) verified against official `SHA256SUMS.txt`.
- **Scope Recovered:** All 109 subjects (`S001`–`S109`), `8` Motor Imagery + Baseline runs per subject (`R01`, `R02`, `R04`, `R06`, `R08`, `R10`, `R12`, `R14`) staged in `D:\Neuroswift_Phase3_Data\physionet_raw\`.
- **Verification Totals:** **`872 / 872` EDF files verified cryptographically via SHA-256 (`0` failed/corrupted)**.
- **Annotation Totals Across 872 EDFs:** `{'T0': 10056, 'T1': 4947, 'T2': 4893}` (`19896` total annotated events).
- **Sampling-Rate Anomalies Detected:** `[('S088', 128.0), ('S092', 128.0), ('S100', 128.0)]` (`S088`, `S092`, `S100` recorded at `128.0 Hz` instead of `160.0 Hz` — handled explicitly via polyphase resampling / clean-105-vs-full-109 reporting).
- **Channel Count Anomalies Detected:** `None (all 64 EEG channels)`.
- **Full File-Level Manifest:** Every file name, subject ID, session ID, run ID, trial count, file size, SHA-256 checksum, and verification status is recorded in [`reports/phase3/physionet_recovery_manifest.json`](../../reports/phase3/physionet_recovery_manifest.json) (sample rows below):

| File Name | Subject | Session | Run | Sampling (Hz) | Channels | Events | Size (B) | SHA-256 (Prefix) | Status |
|---|---|---|---|---:|---:|---:|---:|---|---|
| `S001R01.edf` | S001 | S1 | R01 | 160.0 | 64 | 1 | 1,275,936 | `4743b736131a7e14...` | cached_verified |
| `S001R02.edf` | S001 | S1 | R02 | 160.0 | 64 | 1 | 1,275,936 | `31a95e0a880e6c3d...` | cached_verified |
| `S001R04.edf` | S001 | S1 | R04 | 160.0 | 64 | 30 | 2,596,896 | `3d161f88e1c00632...` | cached_verified |
| `S001R06.edf` | S001 | S1 | R06 | 160.0 | 64 | 30 | 2,596,896 | `5369364f2c4e81ca...` | cached_verified |
| `S001R08.edf` | S001 | S1 | R08 | 160.0 | 64 | 30 | 2,596,896 | `358fb51892207251...` | cached_verified |
| `S001R10.edf` | S001 | S1 | R10 | 160.0 | 64 | 30 | 2,596,896 | `20de1c7746c2349d...` | cached_verified |
| `S001R12.edf` | S001 | S1 | R12 | 160.0 | 64 | 30 | 2,596,896 | `2b281c9b687b4c41...` | cached_verified |
| `S001R14.edf` | S001 | S1 | R14 | 160.0 | 64 | 30 | 2,596,896 | `2110c48e3106898e...` | cached_verified |
| `S002R01.edf` | S002 | S1 | R01 | 160.0 | 64 | 1 | 1,275,936 | `d542689b31c97783...` | cached_verified |
| `S002R02.edf` | S002 | S1 | R02 | 160.0 | 64 | 1 | 1,275,936 | `666a9299341ece77...` | cached_verified |
| `S002R04.edf` | S002 | S1 | R04 | 160.0 | 64 | 30 | 2,555,616 | `fcd37831378c411d...` | cached_verified |
| `S002R06.edf` | S002 | S1 | R06 | 160.0 | 64 | 30 | 2,555,616 | `08b07a8495a51ddc...` | cached_verified |
| `S002R08.edf` | S002 | S1 | R08 | 160.0 | 64 | 30 | 2,555,616 | `02d64941f6bcd163...` | cached_verified |
| `S002R10.edf` | S002 | S1 | R10 | 160.0 | 64 | 30 | 2,555,616 | `817961f28a7acfeb...` | cached_verified |
| `S002R12.edf` | S002 | S1 | R12 | 160.0 | 64 | 30 | 2,555,616 | `a3d166b23375942a...` | cached_verified |
| `S002R14.edf` | S002 | S1 | R14 | 160.0 | 64 | 30 | 2,555,616 | `21e20c72ae3f52cc...` | cached_verified |
| *... (856 additional verified entries)* | `S003`–`S109` | S1 | R01..R14 | 160 / 128 | 64 | — | — | See JSON | verified |
