# Fovea

## Eye-gaze classification pipeline (left vs right)

This repo implements an end-to-end Computer Vision pipeline for gaze-direction classification:
1. Dataset preparation (filter needed classes, split train/val/test, handle corrupted images)
2. Train **Scratch CNN** (built layer-by-layer)
3. Train **Transfer Learning** model (pretrained backbone + custom head built explicitly in code)
4. Thorough evaluation (accuracy/precision/recall/F1 + confusion matrix heatmap + training curves)
5. Minimal deployment demo via **Streamlit** (upload image → predict)

### Folder structure (matches professor requirements)
- `data/`: dataset files
  - `data/raw/`: Kaggle dataset you downloaded/unzipped (raw, no preprocessing)
  - `data/processed/`: manifests + any preprocessing outputs
- `notebooks/`: training/evaluation scripts/notebooks
- `models/`: saved model checkpoints
- `results/`: metrics + plots exported by evaluation

### Quick start (minimal plan)
1. Put MPIIGaze in `data/raw/` (already done).
2. Build a clean two-class dataset from raw annotations:
   ```bash
   python prepare_mpiigaze.py --mpii-root "data/raw" --output-dir "data/raw/mpiigaze_left_right" --clean-output --max-per-class 8000
   ```
   This keeps only confident `left` / `right` samples and ignores ambiguous center samples.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Train and evaluate both models (scratch CNN + manual transfer learning):
   ```bash
   python run_pipeline.py --raw-dir "data/raw/mpiigaze_left_right" --output-dir "."
   ```
5. Run the demo app:
   ```bash
   streamlit run streamlit_app.py
   ```

### Outputs for report/slides
- `results/metrics/comparison_table.csv` (scratch vs transfer comparison)
- `results/metrics/summary_metrics.json` (all main metrics)
- `results/plots/*confusion_matrix.png` (required heatmaps)
- `results/plots/*_acc.png` and `results/plots/*_loss.png` (training curves)

### Runtime expectation
- Dataset preparation: ~15-40 minutes (depends on disk speed, because files are copied)
- Training + evaluation:
  - CUDA GPU: ~20-50 minutes
  - CPU only: ~2-5 hours
