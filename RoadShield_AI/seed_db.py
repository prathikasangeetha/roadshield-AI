"""Seed script for RoadShield AI.

Creates:
- Demo Admin account:  admin@roadshield.ai / Admin@123
- Demo Rider account:  rider@roadshield.ai / Rider@123
- 4 clearly watermarked synthetic sample images (UI testing only)
- 10 realistic demo hazard reports around Bengaluru (for immediate map/alerts demo)

Safe to run multiple times (idempotent).
"""
from __future__ import annotations

from datetime import timedelta
import json
import shutil
import uuid

from config import Config
from database.db import HazardReport, User, db, utcnow
from utils.detector import analyze_road_image
from utils.sample_generator import generate_sample_images


SAMPLE_HAZARDS = [
    {
        "title": "Deep Pothole Near MG Road Metro Exit",
        "category": "pothole",
        "severity": "critical",
        "description": "Wide depression (~60 cm) right in the left two-wheeler lane after the metro exit. Dangerous after dusk.",
        "latitude": 12.9756,
        "longitude": 77.6066,
        "address_hint": "MG Road, near Trinity/MG Road Metro Corridor",
        "status": "verified",
        "sample_file": "sample_pothole.jpg",
        "hours_ago": 3,
    },
    {
        "title": "Waterlogging Across Pedestrian Crossing",
        "category": "waterlogging",
        "severity": "high",
        "description": "Standing rainwater hides curb edges and surface unevenness. Riders and pedestrians must cross slowly.",
        "latitude": 12.9718,
        "longitude": 77.5948,
        "address_hint": "Cubbon Park Gate / Kasturba Road Junction",
        "status": "verified",
        "sample_file": "sample_waterlogging.jpg",
        "hours_ago": 6,
    },
    {
        "title": "Scattered Construction Debris on Shoulder",
        "category": "debris",
        "severity": "high",
        "description": "Loose bricks, gravel, and plastic barrier fragments spilling into the outer lane near repair work.",
        "latitude": 12.9684,
        "longitude": 77.5982,
        "address_hint": "Residency Road, near Cash Pharmacy Signal",
        "status": "verified",
        "sample_file": "sample_debris.jpg",
        "hours_ago": 10,
    },
    {
        "title": "Alligator Cracking Along Bus Stop Approach",
        "category": "damaged_road",
        "severity": "medium",
        "description": "Heavy network of surface cracks causing scooter front-wheel wobble during braking.",
        "latitude": 12.9742,
        "longitude": 77.5895,
        "address_hint": "Dr Ambedkar Veedhi, near Vidhana Soudha West",
        "status": "verified",
        "sample_file": "sample_damaged_road.jpg",
        "hours_ago": 18,
    },
    {
        "title": "Cluster of Potholes Before Flyover Ramp",
        "category": "pothole",
        "severity": "high",
        "description": "Three consecutive potholes positioned on the curving approach ramp. Hard to spot in traffic.",
        "latitude": 12.9625,
        "longitude": 77.6012,
        "address_hint": "Richmond Road Flyover Ramp",
        "status": "pending",
        "sample_file": "sample_pothole.jpg",
        "hours_ago": 2,
    },
    {
        "title": "Blocked Drain Causing Ankle-Deep Puddle",
        "category": "waterlogging",
        "severity": "medium",
        "description": "Stagnant water stretching 12 meters along the footpath edge; splashes passing two-wheelers.",
        "latitude": 12.9791,
        "longitude": 77.5998,
        "address_hint": "Queen's Road, near Minsk Square",
        "status": "verified",
        "sample_file": "sample_waterlogging.jpg",
        "hours_ago": 24,
    },
    {
        "title": "Fallen Tree Branches & Gravel Patch",
        "category": "debris",
        "severity": "medium",
        "description": "Storm debris occupying half of the pedestrian walkway and left curb lane.",
        "latitude": 12.9662,
        "longitude": 77.5871,
        "address_hint": "Lavelle Road Cross",
        "status": "pending",
        "sample_file": "sample_debris.jpg",
        "hours_ago": 5,
    },
    {
        "title": "Broken Asphalt Edge Near School Zone",
        "category": "damaged_road",
        "severity": "critical",
        "description": "Severe rutting and crumbling pavement shoulder posing tripping and skidding risk to students.",
        "latitude": 12.9702,
        "longitude": 77.6115,
        "address_hint": "Ulsoor / Halasuru Main Road",
        "status": "verified",
        "sample_file": "sample_damaged_road.jpg",
        "hours_ago": 32,
    },
    {
        "title": "Small Surface Dip Near Traffic Island",
        "category": "pothole",
        "severity": "low",
        "description": "Early-stage pothole forming near lane divider. Monitor before monsoon worsens it.",
        "latitude": 12.9815,
        "longitude": 77.5934,
        "address_hint": "High Grounds Circle",
        "status": "verified",
        "sample_file": "sample_pothole.jpg",
        "hours_ago": 44,
    },
    {
        "title": "Repaired Patch & Resurfaced Corner",
        "category": "damaged_road",
        "severity": "low",
        "description": "Previously damaged stretch patched by municipal crew; kept for audit history.",
        "latitude": 12.9645,
        "longitude": 77.6085,
        "address_hint": "Shanthala Nagar Cross",
        "status": "resolved",
        "sample_file": "sample_damaged_road.jpg",
        "hours_ago": 72,
    },
]


def seed_database(app) -> None:
    """Populate initial demo accounts, sample images, and sample hazard reports."""
    Config.ensure_directories()
    generate_sample_images(Config.SAMPLES_FOLDER)

    with app.app_context():
        admin = User.query.filter_by(email="admin@roadshield.ai").first()
        if not admin:
            admin = User(
                full_name="RoadShield Admin",
                email="admin@roadshield.ai",
                role="admin",
                travel_mode="two_wheeler",
            )
            admin.set_password("Admin@123")
            db.session.add(admin)

        rider = User.query.filter_by(email="rider@roadshield.ai").first()
        if not rider:
            rider = User(
                full_name="Aarav Nair (Demo Rider)",
                email="rider@roadshield.ai",
                role="user",
                travel_mode="two_wheeler",
            )
            rider.set_password("Rider@123")
            db.session.add(rider)

        db.session.commit()

        if HazardReport.query.count() == 0:
            now = utcnow()
            for item in SAMPLE_HAZARDS:
                src_sample = Config.SAMPLES_FOLDER / item["sample_file"]
                orig_name = f"seed_{uuid.uuid4().hex[:10]}.jpg"
                orig_dest = Config.ORIGINALS_FOLDER / orig_name
                shutil.copy2(src_sample, orig_dest)

                analysis = analyze_road_image(orig_dest, output_dir=Config.ANNOTATED_FOLDER)
                report_time = now - timedelta(hours=item["hours_ago"])

                report = HazardReport(
                    user_id=rider.id,
                    title=item["title"],
                    category=item["category"],
                    severity=item["severity"],
                    description=f"[Demo Seed Record] {item['description']}",
                    latitude=item["latitude"],
                    longitude=item["longitude"],
                    address_hint=item["address_hint"],
                    original_image_path=f"uploads/originals/{orig_name}",
                    annotated_image_path=f"uploads/annotated/{analysis['annotated_filename']}",
                    detected_category=analysis["detected_category"],
                    detection_confidence=analysis["confidence"],
                    detection_mode=analysis["mode"],
                    detection_summary=analysis["summary"],
                    detections_json=json.dumps(analysis["detections"]),
                    status=item["status"],
                    admin_notes=(
                        "Verified in demo dataset for map and alert showcase."
                        if item["status"] == "verified"
                        else ("Marked resolved in demo dataset." if item["status"] == "resolved" else "")
                    ),
                    verified_by_id=admin.id if item["status"] in ("verified", "resolved") else None,
                    verified_at=report_time + timedelta(minutes=25) if item["status"] in ("verified", "resolved") else None,
                    created_at=report_time,
                    updated_at=report_time,
                )
                db.session.add(report)
            db.session.commit()
            print(f"Seeded {len(SAMPLE_HAZARDS)} demo hazard reports and 2 demo user accounts.")
        else:
            print("Database already contains hazard reports; skipping report seeding.")


if __name__ == "__main__":
    from app import create_app

    flask_app = create_app()
    seed_database(flask_app)
