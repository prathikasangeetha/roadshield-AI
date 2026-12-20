"""Configuration settings for RoadShield AI."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Base application configuration."""

    SECRET_KEY = os.environ.get("ROADSHIELD_SECRET_KEY", "roadshield-ai-dev-secret-change-in-production")

    # SQLite Database
    DATABASE_DIR = BASE_DIR / "database"
    DATABASE_PATH = DATABASE_DIR / "roadshield.db"
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", f"sqlite:///{DATABASE_PATH.as_posix()}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Upload Directories
    UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
    ORIGINALS_FOLDER = UPLOAD_FOLDER / "originals"
    ANNOTATED_FOLDER = UPLOAD_FOLDER / "annotated"
    SAMPLES_FOLDER = BASE_DIR / "static" / "images" / "samples"
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB upload limit
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

    # Model & Dataset Directories
    MODEL_DIR = BASE_DIR / "model"
    YOLO_WEIGHTS_PATH = MODEL_DIR / "best.pt"
    SKLEARN_MODEL_PATH = MODEL_DIR / "hazard_classifier.joblib"
    MODEL_INFO_PATH = MODEL_DIR / "model_info.json"
    EVAL_METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"
    DATASET_DIR = BASE_DIR / "dataset"

    # Detection Defaults
    DEFAULT_CONFIDENCE_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", "0.35"))

    # Default Alert Settings (meters)
    DEFAULT_ALERT_RADIUS_M = 1500
    MAX_ALERT_RADIUS_M = 20000

    # Session & Cookie Security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    REMEMBER_COOKIE_HTTPONLY = True
    WTF_CSRF_TIME_LIMIT = 3600

    # Domain constants
    HAZARD_CATEGORIES = [
        ("pothole", "Pothole"),
        ("debris", "Road Debris"),
        ("waterlogging", "Waterlogging"),
        ("damaged_road", "Damaged Road Surface"),
    ]
    HAZARD_SEVERITIES = [
        ("low", "Low"),
        ("medium", "Medium"),
        ("high", "High"),
        ("critical", "Critical"),
    ]
    VERIFICATION_STATUSES = [
        ("pending", "Pending Review"),
        ("verified", "Verified"),
        ("rejected", "Rejected"),
        ("resolved", "Resolved"),
    ]

    # Safety disclaimer displayed on alerts and maps
    SAFETY_DISCLAIMER = (
        "RoadShield AI alerts are crowd-sourced and/or assisted by automated image analysis "
        "for situational awareness only. Alerts do NOT guarantee road safety, may miss "
        "unreported or newly formed hazards, and are not a substitute for careful riding, "
        "walking, obeying traffic laws, and maintaining a safe speed."
    )

    @classmethod
    def ensure_directories(cls) -> None:
        """Create required runtime directories if missing."""
        for folder in (
            cls.DATABASE_DIR,
            cls.ORIGINALS_FOLDER,
            cls.ANNOTATED_FOLDER,
            cls.SAMPLES_FOLDER,
            cls.MODEL_DIR,
            cls.DATASET_DIR,
        ):
            folder.mkdir(parents=True, exist_ok=True)
