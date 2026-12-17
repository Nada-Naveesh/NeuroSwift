# NEURALIS Architecture & Experimental Diagrams

All figures in this folder were generated directly from the verified PyTorch model definitions, preprocessing code, and saved evaluation checkpoints in the NeuroSwift/NEURALIS repository:

1. `fig1_system_architecture.png` (300 DPI): Overall NEURALIS dual-pipeline system architecture (`NeuroSwiftModel` 64-ch 5-class ensemble + `BCINeuroSwiftModel` 22-ch 4-class model).
2. `fig2_multiscale_eca.png` (300 DPI): Detailed layer-by-layer structure of `MultiScaleCNN` (`k in {3, 5, 7}`) and `ECABlock` (`k=5` for `C=192`).
3. `fig3_preprocessing_pipeline.png` (300 DPI): Side-by-side verified signal conditioning and epoch extraction workflows for PhysioNet EEGMMIDB and BCI Competition IV 2a.
4. `fig4_confusion_matrices.png` (300 DPI): Empirical test-split confusion matrices for PhysioNet (`n=150`, `91.33%`) and BCI Competition IV 2a (`n=389`, `85.60%`).
