# AI Model Directory – RoadShield AI

## Model Selection Hierarchy (Automatic)

`utils/detector.py` automatically selects the highest-capability model present on disk:

1. **Tier 1 — YOLOv8 / YOLOv11 Object Detection (`model/best.pt`)**
   - Enabled when `ultralytics` is installed and `model/best.pt` exists.
   - Outputs true neural-network bounding boxes, class names, and confidence scores.
   - Train with: `python train_model.py --mode yolo --epochs 50 --imgsz 640`

2. **Tier 2 — Trained Scikit-learn Visual Classifier (`model/hazard_classifier.joblib`)**
   - Enabled when `model/hazard_classifier.joblib` exists.
   - Uses deterministic OpenCV/NumPy image features (color histograms, edge density,
     gradient texture, specular reflection, dark-blob contrast) fed into a trained
     Scikit-learn pipeline (`StandardScaler` + `RandomForestClassifier`).
   - Train with: `python train_model.py --mode sklearn --data-dir dataset/classification`

3. **Tier 3 — Demonstration Mode (Heuristic Computer-Vision Analysis)**
   - Active out of the box when no external trained weights are present in `model/`.
   - Uses deterministic pixel/edge/color/texture analysis (OpenCV if installed, otherwise
     NumPy + SciPy + Pillow) to localize candidate road anomalies and suggest a likely
     hazard category.
   - **Important Honesty Notice:** Demonstration Mode is NOT a trained deep-learning
     model. It does NOT claim validated accuracy, precision, recall, or mAP values.
     The web UI clearly labels all outputs with a `"DEMONSTRATION MODE"` badge so
     users and judges know exactly what is running.

## Evaluation Policy

- Zero fake accuracy values.
- Zero random predictions.
- `model/evaluation_metrics.json` is written **only** by `train_model.py` after
  evaluating a trained model on a held-out **test** split.
