"""Tiered AI Road Hazard Detector for RoadShield AI.

Tier 1: Ultralytics YOLOv8/YOLOv11 object detection (when `ultralytics` and `model/best.pt` exist).
Tier 2: Trained Scikit-learn visual classifier (when `model/hazard_classifier.joblib` exists).
Tier 3: Clearly-labeled Demonstration Mode using deterministic computer-vision analysis
        (OpenCV if installed, otherwise NumPy/SciPy/Pillow). Never uses random predictions
        and never claims fake accuracy metrics.
"""
from __future__ import annotations

import json
from pathlib import Path
import uuid
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from config import Config
from utils.image_features import (
    HAS_OPENCV,
    compute_edge_mask,
    extract_visual_features,
    load_rgb_image,
)
from utils.validators import CATEGORY_LABELS, SEVERITY_COLORS

try:
    import joblib  # type: ignore
    HAS_JOBLIB = True
except ImportError:
    joblib = None
    HAS_JOBLIB = False

try:
    from ultralytics import YOLO  # type: ignore
    HAS_ULTRALYTICS = True
except ImportError:
    YOLO = None
    HAS_ULTRALYTICS = False

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

_YOLO_CACHE = None
_SKLEARN_CACHE = None

BOX_COLORS_RGB = {
    "pothole": (239, 68, 68),        # red
    "debris": (245, 158, 11),        # amber
    "waterlogging": (34, 211, 238),  # cyan
    "damaged_road": (249, 115, 22),  # orange
}


def get_model_status() -> dict:
    """Return honest, real-time metadata about which detection tier is active."""
    eval_metrics = None
    if Config.EVAL_METRICS_PATH.exists():
        try:
            eval_metrics = json.loads(Config.EVAL_METRICS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            eval_metrics = None

    if HAS_ULTRALYTICS and Config.YOLO_WEIGHTS_PATH.exists():
        return {
            "active_tier": "yolo",
            "mode_name": "YOLOv8/YOLOv11 Object Detection",
            "is_trained_model": True,
            "supports_bounding_boxes": True,
            "cv_backend": "OpenCV" if HAS_OPENCV else "Pillow/SciPy",
            "weights_path": str(Config.YOLO_WEIGHTS_PATH.name),
            "evaluation_metrics": eval_metrics,
            "honesty_note": "Running real neural-network object detection weights loaded from model/best.pt.",
        }

    if HAS_JOBLIB and Config.SKLEARN_MODEL_PATH.exists():
        return {
            "active_tier": "sklearn",
            "mode_name": "Scikit-learn Trained Classifier",
            "is_trained_model": True,
            "supports_bounding_boxes": True,
            "cv_backend": "OpenCV" if HAS_OPENCV else "Pillow/SciPy",
            "weights_path": str(Config.SKLEARN_MODEL_PATH.name),
            "evaluation_metrics": eval_metrics,
            "honesty_note": (
                "Running a trained Scikit-learn image-feature classifier loaded from "
                "model/hazard_classifier.joblib with candidate-region localization."
            ),
        }

    return {
        "active_tier": "demo",
        "mode_name": "Demonstration Mode (Heuristic Image Analysis)",
        "is_trained_model": False,
        "supports_bounding_boxes": True,
        "cv_backend": "OpenCV" if HAS_OPENCV else "Pillow/SciPy",
        "weights_path": None,
        "evaluation_metrics": eval_metrics,
        "honesty_note": (
            "No trained external-dataset weights (model/best.pt or model/hazard_classifier.joblib) "
            "are currently installed. Running deterministic computer-vision heuristic analysis in "
            "DEMONSTRATION MODE — NOT a trained AI model. No accuracy/mAP claims are made. "
            "See README.md and dataset/README.md to train on RDD2022 or a custom dataset."
        ),
    }


def _suggest_severity(category: str, score: float, area_ratio: float) -> str:
    """Estimate initial severity suggestion from hazard type, score, and visible area."""
    if category == "pothole":
        if area_ratio >= 0.08 or score >= 0.80:
            return "critical"
        if area_ratio >= 0.04 or score >= 0.62:
            return "high"
        return "medium"
    if category == "waterlogging":
        if area_ratio >= 0.25:
            return "critical"
        if area_ratio >= 0.14:
            return "high"
        return "medium"
    if category == "debris":
        if area_ratio >= 0.09 or score >= 0.78:
            return "high"
        return "medium"
    # damaged_road
    if area_ratio >= 0.22 or score >= 0.78:
        return "high"
    if area_ratio >= 0.10:
        return "medium"
    return "low"


def _load_yolo_model():
    global _YOLO_CACHE
    if _YOLO_CACHE is None and HAS_ULTRALYTICS and Config.YOLO_WEIGHTS_PATH.exists():
        _YOLO_CACHE = YOLO(str(Config.YOLO_WEIGHTS_PATH))
    return _YOLO_CACHE


def _load_sklearn_model():
    global _SKLEARN_CACHE
    if _SKLEARN_CACHE is None and HAS_JOBLIB and Config.SKLEARN_MODEL_PATH.exists():
        _SKLEARN_CACHE = joblib.load(Config.SKLEARN_MODEL_PATH)
    return _SKLEARN_CACHE


def _normalize_class_name(raw_name: str) -> str:
    name = raw_name.strip().lower().replace(" ", "_").replace("-", "_")
    if "pothole" in name or name == "d40":
        return "pothole"
    if "water" in name or "flood" in name or "puddle" in name:
        return "waterlogging"
    if "debris" in name or "trash" in name or "obstacle" in name or "litter" in name:
        return "debris"
    if "crack" in name or "damage" in name or name in {"d00", "d10", "d20"}:
        return "damaged_road"
    return "damaged_road"


def _extract_candidate_boxes(image_path: str | Path, category: str) -> list[dict]:
    """
    Locate deterministic candidate hazard regions using OpenCV or SciPy/NumPy
    segmentation for the predicted/suggested hazard category.
    """
    rgb = load_rgb_image(image_path, max_side=640)
    h, w, _ = rgb.shape
    road_start = int(h * 0.30)
    road_rgb = rgb[road_start:, :, :]
    rh, rw, _ = road_rgb.shape

    gray = (
        cv2.cvtColor(road_rgb, cv2.COLOR_RGB2GRAY)
        if HAS_OPENCV
        else np.clip(
            0.299 * road_rgb[..., 0] + 0.587 * road_rgb[..., 1] + 0.114 * road_rgb[..., 2],
            0,
            255,
        ).astype(np.uint8)
    )
    gray_f = gray.astype(np.float32) / 255.0

    r = road_rgb[..., 0].astype(np.float32) / 255.0
    g = road_rgb[..., 1].astype(np.float32) / 255.0
    b = road_rgb[..., 2].astype(np.float32) / 255.0
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    sat = np.where(maxc > 1e-6, (maxc - minc) / np.maximum(maxc, 1e-6), 0.0)

    local_mean = ndimage.uniform_filter(gray_f, size=21)
    local_sq = ndimage.uniform_filter(gray_f ** 2, size=21)
    local_std = np.sqrt(np.maximum(local_sq - local_mean ** 2, 0.0))

    if category == "pothole":
        median_l = float(np.median(gray_f))
        mask = (gray_f < min(0.36, median_l - 0.13)) & (gray_f < 0.42)
        mask = ndimage.binary_opening(mask, structure=np.ones((7, 7)))
        mask = ndimage.binary_closing(mask, structure=np.ones((9, 9)))
    elif category == "waterlogging":
        blue_reflect = (b > r * 1.05) & (b > 0.25) & (local_std < 0.095)
        pale_sheet = (gray_f > 0.42) & (gray_f < 0.85) & (sat < 0.22) & (local_std < 0.06)
        mask = blue_reflect | pale_sheet
        mask = ndimage.binary_opening(mask, structure=np.ones((9, 9)))
        mask = ndimage.binary_closing(mask, structure=np.ones((11, 11)))
    elif category == "debris":
        high_sat = (sat > 0.28) & (gray_f > 0.16)
        high_tex = local_std > 0.15
        mask = high_sat | high_tex
        mask = ndimage.binary_opening(mask, structure=np.ones((5, 5)))
        mask = ndimage.binary_closing(mask, structure=np.ones((7, 7)))
    else:  # damaged_road
        edges = compute_edge_mask(gray)
        edge_density_map = ndimage.uniform_filter(edges.astype(np.float32), size=23)
        thresh = max(0.08, float(np.percentile(edge_density_map, 78)))
        mask = edge_density_map > thresh
        mask = ndimage.binary_closing(mask, structure=np.ones((11, 11)))

    labeled, count = ndimage.label(mask)
    boxes = []
    min_area = rw * rh * 0.012
    max_area = rw * rh * 0.78

    if count > 0:
        slices = ndimage.find_objects(labeled)
        for idx, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            ys, xs = sl
            bw = xs.stop - xs.start
            bh = ys.stop - ys.start
            box_area = bw * bh
            if box_area < min_area or box_area > max_area:
                continue
            region_mask = labeled[ys, xs] == idx
            fill_ratio = float(np.mean(region_mask))
            if fill_ratio < 0.18:
                continue
            boxes.append(
                {
                    "x1": int(xs.start),
                    "y1": int(ys.start + road_start),
                    "x2": int(xs.stop),
                    "y2": int(ys.stop + road_start),
                    "area_ratio": float(box_area) / float(w * h),
                    "fill_ratio": fill_ratio,
                }
            )

    boxes.sort(key=lambda bx: bx["area_ratio"] * (0.5 + bx["fill_ratio"]), reverse=True)
    # Keep top 4 non-overlapping major regions
    selected = []
    for cand in boxes:
        if len(selected) >= 4:
            break
        selected.append(cand)
    return selected, (w, h)


def _draw_annotations(
    image_path: str | Path,
    detections: list[dict],
    mode: str,
    output_dir: Path,
) -> str:
    """Draw bounding boxes and honest mode badge on a copy of the image."""
    with Image.open(image_path) as img:
        base = img.convert("RGB")
    bw, bh = base.size
    draw = ImageDraw.Draw(base, "RGBA")

    try:
        font = ImageFont.truetype("arial.ttf", max(14, int(bw * 0.024)))
        badge_font = ImageFont.truetype("arial.ttf", max(12, int(bw * 0.019)))
    except OSError:
        font = ImageFont.load_default()
        badge_font = font

    for det in detections:
        bbox = det.get("bbox_norm")
        if not bbox or len(bbox) != 4:
            continue
        x1 = int(bbox[0] * bw)
        y1 = int(bbox[1] * bh)
        x2 = int(bbox[2] * bw)
        y2 = int(bbox[3] * bh)
        cat = det.get("category", "damaged_road")
        color = BOX_COLORS_RGB.get(cat, (34, 211, 238))
        score_pct = int(round(det.get("confidence", 0.0) * 100))
        prefix = "CANDIDATE: " if mode == "demo" else ""
        label = f"{prefix}{CATEGORY_LABELS.get(cat, cat)} ({score_pct}%)"

        thickness = max(3, int(min(bw, bh) * 0.006))
        draw.rectangle([x1, y1, x2, y2], outline=(*color, 255), width=thickness)
        draw.rectangle([x1, y1, x2, y2], fill=(*color, 28))

        text_bbox = draw.textbbox((x1, y1), label, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        ty = max(0, y1 - th - 10)
        draw.rectangle([x1, ty, min(bw, x1 + tw + 14), ty + th + 8], fill=(8, 17, 34, 225))
        draw.text((x1 + 7, ty + 3), label, fill=(255, 255, 255, 255), font=font)

    # Top-left status watermark so screenshots stay honest
    if mode == "demo":
        badge_text = "DEMO MODE - HEURISTIC CV (NOT TRAINED AI)"
        badge_bg = (245, 158, 11, 220)
        badge_fg = (8, 17, 34, 255)
    elif mode == "yolo":
        badge_text = "ROADSHIELD AI - YOLOv8 DETECTION"
        badge_bg = (6, 182, 212, 220)
        badge_fg = (8, 17, 34, 255)
    else:
        badge_text = "ROADSHIELD AI - SCIKIT-LEARN CLASSIFIER"
        badge_bg = (34, 197, 94, 220)
        badge_fg = (8, 17, 34, 255)

    bb = draw.textbbox((0, 0), badge_text, font=badge_font)
    btw = bb[2] - bb[0]
    bth = bb[3] - bb[1]
    draw.rectangle([10, 10, 26 + btw, 20 + bth], fill=badge_bg)
    draw.text((18, 14), badge_text, fill=badge_fg, font=badge_font)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"ann_{uuid.uuid4().hex}.jpg"
    out_path = output_dir / out_name
    base.save(out_path, format="JPEG", quality=88, optimize=True)
    return out_name


def _run_yolo(image_path: str | Path, conf_threshold: float, output_dir: Path) -> dict:
    model = _load_yolo_model()
    results = model.predict(source=str(image_path), conf=conf_threshold, verbose=False)
    r0 = results[0]
    names = r0.names
    h, w = r0.orig_shape

    detections = []
    if r0.boxes is not None:
        for box in r0.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            raw_label = str(names.get(cls_id, cls_id))
            cat = _normalize_class_name(raw_label)
            area_ratio = max(0.0, ((x2 - x1) * (y2 - y1)) / float(max(1, w * h)))
            detections.append(
                {
                    "category": cat,
                    "category_label": CATEGORY_LABELS.get(cat, cat),
                    "raw_label": raw_label,
                    "confidence": round(conf, 4),
                    "bbox_norm": [
                        round(x1 / w, 4),
                        round(y1 / h, 4),
                        round(x2 / w, 4),
                        round(y2 / h, 4),
                    ],
                    "area_ratio": round(area_ratio, 4),
                }
            )

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    annotated_name = _draw_annotations(image_path, detections, "yolo", output_dir)

    if detections:
        top = detections[0]
        suggested_severity = _suggest_severity(
            top["category"], top["confidence"], top["area_ratio"]
        )
        summary = (
            f"YOLO detected {len(detections)} hazard region(s). "
            f"Primary: {top['category_label']} ({top['confidence'] * 100:.1f}% confidence)."
        )
        return {
            "mode": "yolo",
            "mode_label": "YOLOv8/YOLOv11 Object Detection",
            "is_trained_model": True,
            "detected_category": top["category"],
            "detected_category_label": top["category_label"],
            "confidence": top["confidence"],
            "suggested_severity": suggested_severity,
            "detections": detections,
            "annotated_filename": annotated_name,
            "summary": summary,
            "disclaimer": "Automated object detection may miss hazards or produce false positives. Confirm before submitting.",
        }

    return {
        "mode": "yolo",
        "mode_label": "YOLOv8/YOLOv11 Object Detection",
        "is_trained_model": True,
        "detected_category": None,
        "detected_category_label": "No hazard above threshold",
        "confidence": 0.0,
        "suggested_severity": "low",
        "detections": [],
        "annotated_filename": annotated_name,
        "summary": f"No road hazards exceeded the {conf_threshold:.2f} confidence threshold.",
        "disclaimer": "A clear prediction does not guarantee the road is safe. You may still submit a manual report.",
    }


def _run_sklearn(image_path: str | Path, output_dir: Path) -> dict:
    model = _load_sklearn_model()
    vec, feats = extract_visual_features(image_path)
    probs = model.predict_proba([vec])[0]
    classes = list(model.classes_)
    ranking = sorted(zip(classes, probs), key=lambda pair: pair[1], reverse=True)
    raw_cat, top_prob = ranking[0]
    cat = _normalize_class_name(str(raw_cat))
    conf = float(top_prob)

    raw_boxes, (cw, ch) = _extract_candidate_boxes(image_path, cat)
    detections = []
    if raw_boxes:
        for bx in raw_boxes[:2]:
            detections.append(
                {
                    "category": cat,
                    "category_label": CATEGORY_LABELS.get(cat, cat),
                    "confidence": round(conf, 4),
                    "bbox_norm": [
                        round(bx["x1"] / cw, 4),
                        round(bx["y1"] / ch, 4),
                        round(bx["x2"] / cw, 4),
                        round(bx["y2"] / ch, 4),
                    ],
                    "area_ratio": round(bx["area_ratio"], 4),
                }
            )
    top_area = detections[0]["area_ratio"] if detections else 0.06
    annotated_name = _draw_annotations(image_path, detections, "sklearn", output_dir)

    return {
        "mode": "sklearn",
        "mode_label": "Scikit-learn Trained Classifier",
        "is_trained_model": True,
        "detected_category": cat,
        "detected_category_label": CATEGORY_LABELS.get(cat, cat),
        "confidence": round(conf, 4),
        "suggested_severity": _suggest_severity(cat, conf, top_area),
        "detections": detections,
        "class_probabilities": {str(c): round(float(p), 4) for c, p in ranking},
        "annotated_filename": annotated_name,
        "summary": (
            f"Scikit-learn classifier predicted {CATEGORY_LABELS.get(cat, cat)} "
            f"({conf * 100:.1f}% class probability) with {len(detections)} localized candidate region(s)."
        ),
        "disclaimer": (
            "Bounding boxes are localized using deterministic CV heuristics around the "
            "Scikit-learn predicted category. Confirm the category before submitting."
        ),
    }


def _run_demo_heuristic(image_path: str | Path, output_dir: Path) -> dict:
    """
    Deterministic computer-vision heuristic analysis for Demonstration Mode.
    Scores are rule-based visual indicator indices (0.0-1.0), NOT trained neural
    network probabilities and NOT validated accuracy values.
    """
    _, feats = extract_visual_features(image_path)

    # Transparent rule-based visual indicator scores using physical CV features
    # (color hue, edge density, dark depression blobs, and smooth reflections).
    blue_excess = max(0.0, feats["b_mean"] - feats["r_mean"] - 0.10)
    pothole_signal = (
        0.44 * min(1.0, feats["dark_blob_area_ratio"] / 0.12)
        + 0.28 * min(1.0, max(0.0, feats["very_dark_ratio"] - 0.05) / 0.11)
        + 0.18 * min(1.0, max(0.0, feats["center_darkness_delta"] + 0.03) / 0.06)
        + 0.10 * min(1.0, max(0.0, feats["dark_pixel_ratio"] - 0.28) / 0.18)
    )
    waterlogging_signal = (
        0.58 * min(1.0, max(0.0, feats["blue_grey_smooth_ratio"] - 0.08) / 0.22)
        + 0.24 * min(1.0, blue_excess / 0.10)
        + 0.18 * max(0.0, 1.0 - min(1.0, max(0.0, feats["edge_density_lower"] - 0.06) / 0.08))
    )
    debris_signal = (
        0.52 * min(1.0, feats["brown_debris_ratio"] / 0.045)
        + 0.34 * min(1.0, max(0.0, feats["small_blob_count_norm"] - 0.12) / 0.40)
        + 0.14 * min(1.0, max(0.0, feats["r_std"] - 0.09) / 0.06)
    )
    damaged_road_signal = (
        0.48 * min(1.0, max(0.0, feats["edge_density_lower"] - 0.065) / 0.065)
        + 0.28 * min(1.0, max(0.0, feats["local_contrast_p95"] - 0.17) / 0.11)
        + 0.24 * min(1.0, max(0.0, feats["texture_variance"] - 0.045) / 0.025)
    )

    scores = {
        "pothole": round(float(np.clip(pothole_signal, 0.05, 0.92)), 4),
        "waterlogging": round(float(np.clip(waterlogging_signal, 0.05, 0.92)), 4),
        "debris": round(float(np.clip(debris_signal, 0.05, 0.92)), 4),
        "damaged_road": round(float(np.clip(damaged_road_signal, 0.05, 0.92)), 4),
    }

    ranking = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_cat, top_score = ranking[0]

    raw_boxes, (cw, ch) = _extract_candidate_boxes(image_path, top_cat)
    detections = []
    for i, bx in enumerate(raw_boxes[:3]):
        # Slightly lower secondary box indicator scores deterministically
        box_score = max(0.15, round(top_score * (1.0 - i * 0.12), 4))
        detections.append(
            {
                "category": top_cat,
                "category_label": CATEGORY_LABELS.get(top_cat, top_cat),
                "confidence": box_score,
                "bbox_norm": [
                    round(bx["x1"] / cw, 4),
                    round(bx["y1"] / ch, 4),
                    round(bx["x2"] / cw, 4),
                    round(bx["y2"] / ch, 4),
                ],
                "area_ratio": round(bx["area_ratio"], 4),
                "is_demo_candidate": True,
            }
        )

    top_area = detections[0]["area_ratio"] if detections else 0.05
    annotated_name = _draw_annotations(image_path, detections, "demo", output_dir)

    return {
        "mode": "demo",
        "mode_label": "Demonstration Mode (Heuristic CV — Not Trained AI)",
        "is_trained_model": False,
        "detected_category": top_cat,
        "detected_category_label": CATEGORY_LABELS.get(top_cat, top_cat),
        "confidence": top_score,
        "suggested_severity": _suggest_severity(top_cat, top_score, top_area),
        "detections": detections,
        "heuristic_scores": scores,
        "feature_diagnostics": {
            "edge_density_lower": round(feats["edge_density_lower"], 4),
            "dark_blob_area_ratio": round(feats["dark_blob_area_ratio"], 4),
            "blue_grey_smooth_ratio": round(feats["blue_grey_smooth_ratio"], 4),
            "high_sat_ratio": round(feats["high_sat_ratio"], 4),
            "texture_variance": round(feats["texture_variance"], 4),
        },
        "annotated_filename": annotated_name,
        "summary": (
            f"DEMONSTRATION MODE: Heuristic image analysis highlighted "
            f"{CATEGORY_LABELS.get(top_cat, top_cat)} as the strongest visual indicator "
            f"(index: {top_score:.2f}, {len(detections)} candidate region(s)). "
            "This is NOT a trained AI model prediction."
        ),
        "disclaimer": (
            "No trained YOLO or Scikit-learn weights are currently loaded. Results come from "
            "deterministic visual feature heuristics in Demonstration Mode for hackathon "
            "workflow testing. Always verify manually before reporting."
        ),
    }


def analyze_road_image(
    image_path: str | Path,
    output_dir: Path | None = None,
    conf_threshold: float | None = None,
) -> dict:
    """Run the highest available detection tier on an uploaded road image."""
    target_dir = output_dir or Config.ANNOTATED_FOLDER
    threshold = conf_threshold if conf_threshold is not None else Config.DEFAULT_CONFIDENCE_THRESHOLD

    if HAS_ULTRALYTICS and Config.YOLO_WEIGHTS_PATH.exists():
        return _run_yolo(image_path, threshold, target_dir)

    if HAS_JOBLIB and Config.SKLEARN_MODEL_PATH.exists():
        return _run_sklearn(image_path, target_dir)

    return _run_demo_heuristic(image_path, target_dir)
