# Table VII: Single-Model vs. Ensemble Comparison and Computational Efficiency (CPU)

| Model Variant | Dataset | Params | MACs (M) | CPU Latency b=1 (ms) | CPU Latency b=32 (ms) | Test Acc (%) |
|---|---|---|---|---|---|---|
| E1 Baseline (`NeuroSwiftModel`) | PhysioNet | 332,426 | 63.15 | 2.89 ± 0.64 | 37.38 | 69.98 |
| E8 Single `NEURALISNet` | PhysioNet | 142,616 | 50.24 | 1.91 ± 0.41 | 36.35 | 70.51 |
| E9 Hard-Vote (5x) | PhysioNet | 713,080 | 251.20 | ~9.54 | ~181.76 | 72.77 |
| **E9 Soft-Vote (5x)** | PhysioNet | 713,080 | 251.20 | ~9.54 | ~181.76 | **75.92** |
| E1 Baseline (`BCINeuroSwiftModel`) | BCI LOSO | 291,849 | 37.34 | 1.63 ± 0.57 | 36.23 | 32.56 |
| E8 Single `NEURALISNet` | BCI LOSO | 100,359 | 23.36 | 1.39 ± 0.17 | 34.48 | 39.89 |
| E9 Hard-Vote (5x) | BCI LOSO | 501,795 | 116.79 | ~6.97 | ~172.38 | 42.40 |
| **E9 Soft-Vote (5x)** | BCI LOSO | 501,795 | 116.79 | ~6.97 | ~172.38 | **43.06** |
