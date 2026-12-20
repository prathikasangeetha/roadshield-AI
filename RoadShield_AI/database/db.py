"""SQLAlchemy models and SQLite initialization for RoadShield AI."""
from datetime import datetime, timezone
import json
from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

db = SQLAlchemy()


def utcnow() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class User(UserMixin, db.Model):
    """Registered RoadShield AI user (rider, pedestrian, or admin)."""

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(160), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="user")  # 'user' | 'admin'
    travel_mode = db.Column(db.String(30), nullable=False, default="two_wheeler")
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)

    reports = db.relationship(
        "HazardReport",
        back_populates="reporter",
        foreign_keys="HazardReport.user_id",
        lazy="dynamic",
    )

    def set_password(self, raw_password: str) -> None:
        """Hash and store password securely using Werkzeug."""
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        """Verify raw password against stored password hash."""
        return check_password_hash(self.password_hash, raw_password)

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "full_name": self.full_name,
            "email": self.email,
            "role": self.role,
            "travel_mode": self.travel_mode,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class HazardReport(db.Model):
    """Crowd-sourced and AI-analyzed road hazard report."""

    __tablename__ = "hazard_reports"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)

    title = db.Column(db.String(160), nullable=False)
    category = db.Column(db.String(40), nullable=False, index=True)
    severity = db.Column(db.String(20), nullable=False, index=True)
    description = db.Column(db.Text, nullable=True)

    latitude = db.Column(db.Float, nullable=False, index=True)
    longitude = db.Column(db.Float, nullable=False, index=True)
    address_hint = db.Column(db.String(240), nullable=True)

    # Stored relative to /static/ (e.g., "uploads/originals/abc.jpg")
    original_image_path = db.Column(db.String(300), nullable=True)
    annotated_image_path = db.Column(db.String(300), nullable=True)

    # AI / Detection outputs
    detected_category = db.Column(db.String(40), nullable=True)
    detection_confidence = db.Column(db.Float, nullable=True)
    detection_mode = db.Column(db.String(30), nullable=False, default="manual")
    detection_summary = db.Column(db.String(300), nullable=True)
    detections_json = db.Column(db.Text, nullable=True)

    # Admin moderation lifecycle
    status = db.Column(db.String(20), nullable=False, default="pending", index=True)
    admin_notes = db.Column(db.Text, nullable=True)
    verified_by_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    verified_at = db.Column(db.DateTime(timezone=True), nullable=True)

    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    updated_at = db.Column(
        db.DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    reporter = db.relationship("User", back_populates="reports", foreign_keys=[user_id])
    verifier = db.relationship("User", foreign_keys=[verified_by_id])

    @property
    def detections(self) -> list:
        """Parse stored JSON bounding-box detections safely."""
        if not self.detections_json:
            return []
        try:
            data = json.loads(self.detections_json)
            return data if isinstance(data, list) else []
        except (TypeError, ValueError):
            return []

    @property
    def category_label(self) -> str:
        mapping = {
            "pothole": "Pothole",
            "debris": "Road Debris",
            "waterlogging": "Waterlogging",
            "damaged_road": "Damaged Road Surface",
        }
        return mapping.get(self.category, self.category.replace("_", " ").title())

    @property
    def severity_label(self) -> str:
        return self.severity.title()

    @property
    def status_label(self) -> str:
        mapping = {
            "pending": "Pending Review",
            "verified": "Verified",
            "rejected": "Rejected",
            "resolved": "Resolved",
        }
        return mapping.get(self.status, self.status.title())

    @property
    def detection_mode_label(self) -> str:
        mapping = {
            "yolo": "YOLO Object Detection",
            "sklearn": "Scikit-learn Classifier",
            "demo": "Demonstration Mode (Heuristic CV)",
            "manual": "Manual Report",
        }
        return mapping.get(self.detection_mode, self.detection_mode.title())

    def to_dict(self, distance_m: float | None = None) -> dict:
        """Serialize report for JSON APIs (map markers, alerts, dashboard)."""
        payload = {
            "id": self.id,
            "title": self.title,
            "category": self.category,
            "category_label": self.category_label,
            "severity": self.severity,
            "severity_label": self.severity_label,
            "description": self.description or "",
            "latitude": self.latitude,
            "longitude": self.longitude,
            "address_hint": self.address_hint or "",
            "original_image_url": f"/static/{self.original_image_path}" if self.original_image_path else None,
            "annotated_image_url": f"/static/{self.annotated_image_path}" if self.annotated_image_path else None,
            "detected_category": self.detected_category,
            "detection_confidence": round(self.detection_confidence, 4) if self.detection_confidence is not None else None,
            "detection_mode": self.detection_mode,
            "detection_mode_label": self.detection_mode_label,
            "detection_summary": self.detection_summary or "",
            "detections": self.detections,
            "status": self.status,
            "status_label": self.status_label,
            "admin_notes": self.admin_notes or "",
            "reporter_name": self.reporter.full_name if self.reporter else "Community Reporter",
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
        if distance_m is not None:
            payload["distance_m"] = round(distance_m, 1)
        return payload


def init_db(app) -> None:
    """Bind SQLAlchemy and create SQLite tables if they do not exist."""
    db.init_app(app)
    with app.app_context():
        db.create_all()
