# Dataset Guide – RoadShield AI

No large copyrighted or scraped dataset is bundled inside this ZIP archive.
To train a real production AI model, download one or more publicly available,
appropriately licensed road hazard datasets below, keep strict train/validation/test
splits, and run `train_model.py`.

## Recommended Publicly Available & Licensed Datasets

| Dataset | Hazards Covered | License | Source |
| :--- | :--- | :--- | :--- |
| **RDD2022 (Road Damage Dataset 2022)** | Potholes (`D40`), Longitudinal/Transverse/Alligator cracks (`D00`, `D10`, `D20`) — 47,000+ images including India, Japan, US, Norway, Czech Republic, China | **CC BY-SA 4.0** (attribution required) | https://github.com/sekilab/RoadDamageDetector · https://doi.org/10.6084/m9.figshare.21431547 |
| **EDK Global Potholes Dataset** | GPS-tagged real-world potholes | **CC BY 4.0** | Hugging Face: `EDK-Earth/global-potholes-dataset` |
| **EDK Global Trash & Debris Index** | Road debris & litter | **CC BY 4.0** | Hugging Face: `EDK-Earth/global-trash-and-debris-index` |
| **Roboflow Universe Road Hazard / Waterlogging Sets** | Potholes, waterlogging, road debris (verify license per dataset) | **CC BY 4.0 / MIT** (check dataset card) | https://universe.roboflow.com |

## Folder Layout for YOLO Training

```
dataset/
├── data.yaml
├── images/
│   ├── train/   (70% of data)
│   ├── val/     (15% of data)
│   └── test/    (15% of data - held out, never used in training)
└── labels/
    ├── train/   (matching .txt files in YOLO format)
    ├── val/
    └── test/
```

## Folder Layout for Scikit-learn Classification Training

```
dataset/
└── classification/
    ├── pothole/
    ├── debris/
    ├── waterlogging/
    ├── damaged_road/
    └── normal_road/     (optional)
```

`train_model.py --mode sklearn` automatically performs a stratified
70% train / 15% validation / 15% test split and saves real precision,
recall, F1-score, and confusion matrix metrics to `model/evaluation_metrics.json`.

## Preparing RDD2022 XML Annotations

```bash
python train_model.py --mode prepare-rdd --source /path/to/RDD2022/train
```

This converts Pascal VOC `.xml` bounding boxes into YOLO `.txt` labels, maps:
- `D40` -> `0` (`pothole`)
- `D00`, `D10`, `D20` -> `3` (`damaged_road`)

and splits images deterministically into `train` (70%), `val` (15%), and `test` (15%).
