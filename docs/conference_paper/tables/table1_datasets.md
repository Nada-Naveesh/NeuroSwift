# Table I: Dataset Characteristics and Leakage Audit Summary

| Attribute | PhysioNet EEGMMIDB (Local Processed) | BCI Competition IV Dataset 2a |
|---|---|---|
| Source Format | Derived processed arrays (`X.npy`, `y.npy`) | Raw Graz `.mat` (`A01T.mat`--`A09T.mat`; E-sessions absent) |
| EEG Channels | 64 scalp channels | 22 scalp channels |
| Sampling Rate & Window | 160 Hz, 4.0 s (640 samples) | 250 Hz -> 160 Hz, 4.0 s (640 samples) |
| Motor Imagery Classes | 5 (Rest, Left Fist, Right Fist, Both Fists, Both Feet) | 4 (Left Hand, Right Hand, Both Feet, Tongue) |
| Total Stored Trials | 1500 (oversampled 300/class) | 2592 (288/subject across 9 subjects) |
| Exact SHA-256 Duplicates | 233 removed | 0 (all 2,592 unique) |
| Clean Unique Trials Used | 1267 | 2592 (264 artifact-flagged excluded in LOSO train/val only) |
| Leak-Free Split Protocol | 3-seed stratified 70/15/15 (886 / 190 / 191, zero hash overlap) | (A) 9-Fold LOSO (7 train / 1 val / 1 test); (B) Chronological Run 6 test |
