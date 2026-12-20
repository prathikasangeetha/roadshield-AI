"""Real Training & Evaluation Pipeline for RoadShield AI.

Supports three modes:
  1. prepare-rdd : Convert RDD2022 Pascal VOC XML annotations to YOLO format
                   and split deterministically into train (70%) / val (15%) / test (15%).
  2. yolo        : Fine-tune Ultralytics YOLOv8/YOLOv11 on dataset/data.yaml, evaluate
                   Precision, Recall, mAP@0.5, and mAP@0.5:0.95 on the held-out test split,
                   save model/best.pt, and write model/evaluation_metrics.json.
  3. sklearn     : Train a Scikit-learn RandomForest visual-feature classifier using a
                   strict stratified 70/15/15 train/val/test split on dataset/classification/,
                   evaluate real Precision, Recall, F1-score, and Confusion Matrix on the
                   held-out test split, save model/hazard_classifier.joblib, and write
                   model/evaluation_metrics.json.

Examples:
  python train_model.py --mode prepare-rdd --source /path/to/RDD2022/India/train
  python train_model.py --mode yolo --model yolov8n.pt --epochs 50 --imgsz 640
  python train_model.py --mode sklearn --data-dir dataset/classification
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
import xml.etree.ElementTree as ET

from config import Config

# RDD2022 label mapping -> RoadShield AI 4-class schema
RDD_TO_ROADSHIELD = {
    "D40": 0,  # pothole
    "D00": 3,  # longitudinal crack -> damaged_road
    "D10": 3,  # transverse crack   -> damaged_road
    "D20": 3,  # alligator crack    -> damaged_road
}

CLASS_NAMES = ["pothole", "debris", "waterlogging", "damaged_road"]


def write_model_metadata(tier: str, mode_name: str, metrics: dict, dataset_source: str) -> None:
    """Persist real evaluation metrics and update active model metadata."""
    Config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    Config.EVAL_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    info = {
        "active_tier": tier,
        "mode_name": mode_name,
        "is_trained_model": True,
        "supports_bounding_boxes": True,
        "classes": CLASS_NAMES,
        "evaluation_metrics": metrics,
        "dataset_source": dataset_source,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    Config.MODEL_INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")


def prepare_rdd2022(source_dir: Path, seed: int = 42) -> None:
    """
    Convert RDD2022 images + Pascal VOC XML annotations into YOLO format
    with strict 70% train / 15% validation / 15% test splits.
    """
    img_dir = source_dir / "images"
    ann_dir = source_dir / "annotations" / "xmls"
    if not img_dir.exists() or not ann_dir.exists():
        raise FileNotFoundError(
            f"Expected {img_dir} and {ann_dir}. Pass the country train folder from RDD2022."
        )

    pairs = []
    for xml_path in sorted(ann_dir.glob("*.xml")):
        stem = xml_path.stem
        img_path = None
        for ext in (".jpg", ".jpeg", ".png"):
            candidate = img_dir / f"{stem}{ext}"
            if candidate.exists():
                img_path = candidate
                break
        if img_path is None:
            continue
        pairs.append((img_path, xml_path))

    if not pairs:
        raise RuntimeError("No matching image/XML pairs found.")

    rng = random.Random(seed)
    rng.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train : n_train + n_val],
        "test": pairs[n_train + n_val :],
    }

    total_boxes = 0
    for split_name, items in splits.items():
        out_img = Config.DATASET_DIR / "images" / split_name
        out_lbl = Config.DATASET_DIR / "labels" / split_name
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        for img_path, xml_path in items:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            size = root.find("size")
            if size is None:
                continue
            w = float(size.findtext("width", "0"))
            h = float(size.findtext("height", "0"))
            if w <= 0 or h <= 0:
                continue

            lines = []
            for obj in root.findall("object"):
                name = (obj.findtext("name") or "").strip()
                if name not in RDD_TO_ROADSHIELD:
                    continue
                cls_id = RDD_TO_ROADSHIELD[name]
                box = obj.find("bndbox")
                if box is None:
                    continue
                xmin = float(box.findtext("xmin", "0"))
                ymin = float(box.findtext("ymin", "0"))
                xmax = float(box.findtext("xmax", "0"))
                ymax = float(box.findtext("ymax", "0"))
                xc = max(0.0, min(1.0, ((xmin + xmax) / 2.0) / w))
                yc = max(0.0, min(1.0, ((ymin + ymax) / 2.0) / h))
                bw = max(0.0, min(1.0, (xmax - xmin) / w))
                bh = max(0.0, min(1.0, (ymax - ymin) / h))
                if bw > 0 and bh > 0:
                    lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                    total_boxes += 1

            shutil.copy2(img_path, out_img / img_path.name)
            (out_lbl / f"{img_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    print(
        f"Prepared {n} RDD2022 images ({total_boxes} hazard boxes) into "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}."
    )


def train_yolo(base_model: str, epochs: int, imgsz: int, batch: int, data_yaml: Path) -> None:
    """Train and evaluate a real Ultralytics YOLO detector."""
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is not installed. Run: pip install ultralytics opencv-python-headless torch"
        ) from exc

    train_dir = Config.DATASET_DIR / "images" / "train"
    if not train_dir.exists() or not any(train_dir.iterdir()):
        raise SystemExit(
            f"No training images found in {train_dir}. Download a dataset first (see dataset/README.md)."
        )

    model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(Config.MODEL_DIR / "runs"),
        name="roadshield_yolo",
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        raise RuntimeError(f"Expected trained weights at {best_pt} but file was not found.")
    shutil.copy2(best_pt, Config.YOLO_WEIGHTS_PATH)

    # Evaluate on held-out test split if present, else validation split
    test_dir = Config.DATASET_DIR / "images" / "test"
    eval_split = "test" if test_dir.exists() and any(test_dir.iterdir()) else "val"
    eval_model = YOLO(str(Config.YOLO_WEIGHTS_PATH))
    val_metrics = eval_model.val(data=str(data_yaml), split=eval_split, imgsz=imgsz)

    metrics = {
        "model_type": f"YOLO ({base_model})",
        "evaluated_on_split": eval_split,
        "precision": round(float(val_metrics.box.mp), 4),
        "recall": round(float(val_metrics.box.mr), 4),
        "mAP50": round(float(val_metrics.box.map50), 4),
        "mAP50_95": round(float(val_metrics.box.map), 4),
        "epochs": epochs,
        "imgsz": imgsz,
    }
    write_model_metadata(
        tier="yolo",
        mode_name=f"YOLO Object Detection ({base_model})",
        metrics=metrics,
        dataset_source=str(data_yaml),
    )
    print("Training complete! Real held-out metrics:")
    print(json.dumps(metrics, indent=2))


def train_sklearn(data_dir: Path, seed: int = 42) -> None:
    """Train and honestly evaluate a Scikit-learn classifier on real labeled folders."""
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from utils.image_features import extract_visual_features

    if not data_dir.exists():
        raise SystemExit(
            f"Classification dataset directory not found: {data_dir}\n"
            "Expected subfolders: pothole/, debris/, waterlogging/, damaged_road/ (see dataset/README.md)."
        )

    X_list, y_list = [], []
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    for cls_dir in sorted(d for d in data_dir.iterdir() if d.is_dir()):
        cls_name = cls_dir.name.strip().lower()
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in valid_exts:
                continue
            vec, _ = extract_visual_features(img_path)
            X_list.append(vec)
            y_list.append(cls_name)

    if len(X_list) < 20 or len(set(y_list)) < 2:
        raise SystemExit(
            f"Found only {len(X_list)} images across {len(set(y_list))} class(es). "
            "Provide at least 20 real labeled images across at least 2 classes for honest evaluation."
        )

    X = np.vstack(X_list)
    y = np.array(y_list)

    # Strict 70% train / 15% validation / 15% test stratified split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=16,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    val_pred = pipeline.predict(X_val)
    test_pred = pipeline.predict(X_test)
    labels = sorted(list(set(y)))

    metrics = {
        "model_type": "Scikit-learn RandomForestClassifier",
        "split_sizes": {"train": int(len(X_train)), "val": int(len(X_val)), "test": int(len(X_test))},
        "validation_accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
        "test_precision_macro": round(float(precision_score(y_test, test_pred, average="macro", zero_division=0)), 4),
        "test_recall_macro": round(float(recall_score(y_test, test_pred, average="macro", zero_division=0)), 4),
        "test_f1_macro": round(float(f1_score(y_test, test_pred, average="macro", zero_division=0)), 4),
        "classes": labels,
        "confusion_matrix": confusion_matrix(y_test, test_pred, labels=labels).tolist(),
        "classification_report": classification_report(y_test, test_pred, zero_division=0, output_dict=True),
    }

    Config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, Config.SKLEARN_MODEL_PATH)
    write_model_metadata(
        tier="sklearn",
        mode_name="Scikit-learn RandomForest Classifier",
        metrics=metrics,
        dataset_source=str(data_dir),
    )
    print("Scikit-learn training complete! Real held-out test metrics:")
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate RoadShield AI hazard models.")
    parser.add_argument(
        "--mode",
        choices=["prepare-rdd", "yolo", "sklearn"],
        required=True,
        help="Training pipeline mode.",
    )
    parser.add_argument("--source", type=Path, default=Path("RDD2022/India/train"), help="RDD2022 source directory.")
    parser.add_argument("--data-dir", type=Path, default=Config.DATASET_DIR / "classification", help="Sklearn image folders.")
    parser.add_argument("--data-yaml", type=Path, default=Config.DATASET_DIR / "data.yaml", help="YOLO data.yaml path.")
    parser.add_argument("--model", default="yolov8n.pt", help="Base YOLO checkpoint.")
    parser.add_argument("--epochs", type=int, default=50, help="YOLO training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO input resolution.")
    parser.add_argument("--batch", type=int, default=16, help="YOLO batch size.")
    args = parser.parse_args()

    if args.mode == "prepare-rdd":
        prepare_rdd2022(args.source)
    elif args.mode == "yolo":
        train_yolo(args.model, args.epochs, args.imgsz, args.batch, args.data_yaml)
    elif args.mode == "sklearn":
        train_sklearn(args.data_dir)


if __name__ == "__main__":
    main()
