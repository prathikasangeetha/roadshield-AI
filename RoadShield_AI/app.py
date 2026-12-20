"""Main Flask application for RoadShield AI.

RoadShield AI – Smart Road Hazard Detection and Early-Warning System
Hackathon Theme: Protecting Two-Wheeler Riders and Pedestrians
"""
from __future__ import annotations

from collections import Counter
from functools import wraps
import json
from pathlib import Path
import shutil
import uuid

from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import (
    LoginManager,
    current_user,
    login_required,
    login_user,
    logout_user,
)
from flask_wtf.csrf import CSRFProtect, generate_csrf
from sqlalchemy import desc

from config import Config
from database.db import HazardReport, User, db, init_db, utcnow
from utils.detector import analyze_road_image, get_model_status
from utils.geo import find_nearby_hazards
from utils.validators import (
    CATEGORY_LABELS,
    SEVERITY_COLORS,
    VALID_CATEGORIES,
    VALID_SEVERITIES,
    VALID_STATUSES,
    VALID_TRAVEL_MODES,
    parse_coordinates,
    save_validated_image,
)

csrf = CSRFProtect()
login_manager = LoginManager()
login_manager.login_view = "login"
login_manager.login_message = "Please sign in to access that page."
login_manager.login_message_category = "warning"


def admin_required(view_func):
    """Restrict route access to authenticated administrator accounts."""
    @wraps(view_func)
    @login_required
    def wrapped(*args, **kwargs):
        if not current_user.is_admin:
            abort(403)
        return view_func(*args, **kwargs)
    return wrapped


def _build_dashboard_stats(user: User | None = None) -> dict:
    """Compute real statistics directly from SQLite records."""
    all_reports = HazardReport.query.all()
    total = len(all_reports)
    verified = sum(1 for r in all_reports if r.status == "verified")
    pending = sum(1 for r in all_reports if r.status == "pending")
    resolved = sum(1 for r in all_reports if r.status == "resolved")
    rejected = sum(1 for r in all_reports if r.status == "rejected")
    high_risk = sum(
        1
        for r in all_reports
        if r.severity in ("high", "critical") and r.status not in ("rejected", "resolved")
    )
    my_reports_count = sum(1 for r in all_reports if user and r.user_id == user.id)

    cat_counts = Counter(r.category for r in all_reports if r.status != "rejected")
    sev_counts = Counter(r.severity for r in all_reports if r.status != "rejected")
    status_counts = Counter(r.status for r in all_reports)

    # Active high-risk clusters (group rounded ~500m cells)
    zone_map: dict[tuple[float, float], dict] = {}
    for r in all_reports:
        if r.status in ("rejected", "resolved"):
            continue
        key = (round(r.latitude, 3), round(r.longitude, 3))
        if key not in zone_map:
            zone_map[key] = {
                "label": r.address_hint or f"{r.latitude:.4f}, {r.longitude:.4f}",
                "latitude": r.latitude,
                "longitude": r.longitude,
                "count": 0,
                "max_severity": r.severity,
            }
        zone_map[key]["count"] += 1
        order = {"low": 1, "medium": 2, "high": 3, "critical": 4}
        if order.get(r.severity, 1) > order.get(zone_map[key]["max_severity"], 1):
            zone_map[key]["max_severity"] = r.severity

    high_risk_zones = sorted(
        zone_map.values(),
        key=lambda z: (
            {"low": 1, "medium": 2, "high": 3, "critical": 4}.get(z["max_severity"], 1),
            z["count"],
        ),
        reverse=True,
    )[:5]

    return {
        "total_reports": total,
        "verified_hazards": verified,
        "pending_reports": pending,
        "resolved_reports": resolved,
        "rejected_reports": rejected,
        "high_risk_locations": high_risk,
        "my_reports": my_reports_count,
        "registered_users": User.query.count(),
        "by_category": {cat: cat_counts.get(cat, 0) for cat in ("pothole", "debris", "waterlogging", "damaged_road")},
        "by_severity": {sev: sev_counts.get(sev, 0) for sev in ("low", "medium", "high", "critical")},
        "by_status": {st: status_counts.get(st, 0) for st in ("pending", "verified", "rejected", "resolved")},
        "high_risk_zones": high_risk_zones,
    }


def _safe_remove_static(rel_path: str | None) -> None:
    """Safely delete an uploaded image under static/uploads/."""
    if not rel_path or not rel_path.startswith("uploads/"):
        return
    full_path = (Config.UPLOAD_FOLDER.parent / rel_path).resolve()
    try:
        if Config.UPLOAD_FOLDER.resolve() in full_path.parents and full_path.exists():
            full_path.unlink(missing_ok=True)
    except OSError:
        pass


def create_app(test_config: dict | None = None) -> Flask:
    """Application factory for RoadShield AI."""
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    Config.ensure_directories()
    init_db(app)
    csrf.init_app(app)
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id: str) -> User | None:
        return db.session.get(User, int(user_id))

    @app.context_processor
    def inject_globals():
        return {
            "model_status": get_model_status(),
            "safety_disclaimer": Config.SAFETY_DISCLAIMER,
            "category_labels": CATEGORY_LABELS,
            "severity_colors": SEVERITY_COLORS,
            "csrf_token_value": generate_csrf,
            "hazard_categories": Config.HAZARD_CATEGORIES,
            "hazard_severities": Config.HAZARD_SEVERITIES,
        }

    # ------------------------------------------------------------------
    # Error Handlers
    # ------------------------------------------------------------------
    @app.errorhandler(403)
    def forbidden(_err):
        return render_template("errors/403.html"), 403

    @app.errorhandler(404)
    def not_found(_err):
        return render_template("errors/404.html"), 404

    @app.errorhandler(413)
    def file_too_large(_err):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "Image file exceeds the 10 MB upload limit."}), 413
        flash("Image file is too large. Maximum allowed size is 10 MB.", "danger")
        return redirect(request.referrer or url_for("report_hazard"))

    @app.errorhandler(500)
    def server_error(_err):
        db.session.rollback()
        return render_template("errors/500.html"), 500

    # ------------------------------------------------------------------
    # Public Landing Page
    # ------------------------------------------------------------------
    @app.route("/")
    def landing():
        stats = _build_dashboard_stats(current_user if current_user.is_authenticated else None)
        recent = (
            HazardReport.query.filter(HazardReport.status != "rejected")
            .order_by(desc(HazardReport.created_at))
            .limit(4)
            .all()
        )
        return render_template("landing.html", stats=stats, recent_reports=recent)

    # ------------------------------------------------------------------
    # Module 1: Authentication (Register / Login / Logout)
    # ------------------------------------------------------------------
    @app.route("/register", methods=["GET", "POST"])
    def register():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            full_name = request.form.get("full_name", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")
            travel_mode = request.form.get("travel_mode", "two_wheeler").strip()

            errors = []
            if len(full_name) < 2:
                errors.append("Please enter your full name (at least 2 characters).")
            if not email or "@" not in email or "." not in email.split("@")[-1]:
                errors.append("Please provide a valid email address.")
            if len(password) < 6:
                errors.append("Password must be at least 6 characters long.")
            if password != confirm_password:
                errors.append("Passwords do not match.")
            if travel_mode not in VALID_TRAVEL_MODES:
                travel_mode = "two_wheeler"
            if User.query.filter_by(email=email).first():
                errors.append("An account with this email already exists. Please sign in.")

            if errors:
                for msg in errors:
                    flash(msg, "danger")
                return render_template("auth/register.html", form_data=request.form), 400

            user = User(full_name=full_name, email=email, role="user", travel_mode=travel_mode)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()

            login_user(user)
            flash(f"Welcome to RoadShield AI, {user.full_name}! Stay alert on every journey.", "success")
            return redirect(url_for("dashboard"))

        return render_template("auth/register.html", form_data={})

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("admin_dashboard") if current_user.is_admin else url_for("dashboard"))

        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            remember = bool(request.form.get("remember"))

            user = User.query.filter_by(email=email).first()
            if not user or not user.check_password(password):
                flash("Invalid email or password. Please try again.", "danger")
                return render_template("auth/login.html", email=email), 401

            login_user(user, remember=remember)
            flash(f"Signed in as {user.full_name}.", "success")
            next_page = request.args.get("next", "")
            if next_page and next_page.startswith("/") and not next_page.startswith("//"):
                return redirect(next_page)
            return redirect(url_for("admin_dashboard") if user.is_admin else url_for("dashboard"))

        return render_template("auth/login.html", email="")

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout():
        logout_user()
        flash("You have been signed out safely.", "info")
        return redirect(url_for("landing"))

    # ------------------------------------------------------------------
    # Module 2: User Dashboard
    # ------------------------------------------------------------------
    @app.route("/dashboard")
    @login_required
    def dashboard():
        stats = _build_dashboard_stats(current_user)
        recent_reports = (
            HazardReport.query.filter(HazardReport.status != "rejected")
            .order_by(desc(HazardReport.created_at))
            .limit(8)
            .all()
        )
        return render_template("dashboard.html", stats=stats, recent_reports=recent_reports)

    # ------------------------------------------------------------------
    # Module 3: AI Road Hazard Detection Studio
    # ------------------------------------------------------------------
    @app.route("/detect")
    def detect_page():
        sample_images = []
        sample_meta = [
            ("sample_pothole.jpg", "Pothole Sample", "Synthetic demo road crater"),
            ("sample_waterlogging.jpg", "Waterlogging Sample", "Synthetic demo flooded patch"),
            ("sample_debris.jpg", "Road Debris Sample", "Synthetic demo scattered obstacles"),
            ("sample_damaged_road.jpg", "Damaged Surface Sample", "Synthetic demo cracked asphalt"),
        ]
        for filename, title, subtitle in sample_meta:
            if (Config.SAMPLES_FOLDER / filename).exists():
                sample_images.append(
                    {"filename": filename, "title": title, "subtitle": subtitle, "url": f"/static/images/samples/{filename}"}
                )
        return render_template("detect.html", sample_images=sample_images)

    # ------------------------------------------------------------------
    # Modules 4 & 5: Hazard Reporting with GPS + Image Upload + AI Scan
    # ------------------------------------------------------------------
    @app.route("/report", methods=["GET", "POST"])
    @login_required
    def report_hazard():
        if request.method == "POST":
            title = request.form.get("title", "").strip()
            category = request.form.get("category", "").strip()
            severity = request.form.get("severity", "").strip()
            description = request.form.get("description", "").strip()
            address_hint = request.form.get("address_hint", "").strip()
            lat_raw = request.form.get("latitude", "")
            lng_raw = request.form.get("longitude", "")
            run_ai = request.form.get("run_ai", "1") == "1"

            errors = []
            if len(title) < 4:
                errors.append("Please enter a short descriptive title (at least 4 characters).")
            if category not in VALID_CATEGORIES:
                errors.append("Please select a valid hazard category.")
            if severity not in VALID_SEVERITIES:
                errors.append("Please select a valid severity level.")
            try:
                lat, lng = parse_coordinates(lat_raw, lng_raw)
            except ValueError as exc:
                lat = lng = None
                errors.append(str(exc))

            uploaded = request.files.get("image")
            sample_choice = request.form.get("sample_image", "").strip()
            has_image = bool(uploaded and uploaded.filename) or bool(sample_choice)

            if errors:
                for msg in errors:
                    flash(msg, "danger")
                return render_template("report.html", form_data=request.form), 400

            orig_rel_path = None
            ann_rel_path = None
            det_cat = None
            det_conf = None
            det_mode = "manual"
            det_summary = "Submitted manually without an image."
            det_json = "[]"

            if has_image:
                try:
                    if uploaded and uploaded.filename:
                        saved_path, unique_name = save_validated_image(
                            uploaded, Config.ORIGINALS_FOLDER, Config.ALLOWED_EXTENSIONS
                        )
                    else:
                        safe_sample = Path(sample_choice).name
                        src_sample = Config.SAMPLES_FOLDER / safe_sample
                        if not src_sample.exists():
                            raise ValueError("Selected sample image was not found.")
                        unique_name = f"sample_{uuid.uuid4().hex[:10]}.jpg"
                        saved_path = Config.ORIGINALS_FOLDER / unique_name
                        shutil.copy2(src_sample, saved_path)

                    orig_rel_path = f"uploads/originals/{unique_name}"

                    if run_ai:
                        result = analyze_road_image(saved_path, output_dir=Config.ANNOTATED_FOLDER)
                        ann_rel_path = f"uploads/annotated/{result['annotated_filename']}"
                        det_cat = result["detected_category"]
                        det_conf = result["confidence"]
                        det_mode = result["mode"]
                        det_summary = result["summary"]
                        det_json = json.dumps(result["detections"])
                except ValueError as exc:
                    flash(str(exc), "danger")
                    return render_template("report.html", form_data=request.form), 400

            report = HazardReport(
                user_id=current_user.id,
                title=title,
                category=category,
                severity=severity,
                description=description,
                latitude=lat,
                longitude=lng,
                address_hint=address_hint,
                original_image_path=orig_rel_path,
                annotated_image_path=ann_rel_path,
                detected_category=det_cat,
                detection_confidence=det_conf,
                detection_mode=det_mode,
                detection_summary=det_summary,
                detections_json=det_json,
                status="pending",
            )
            db.session.add(report)
            db.session.commit()

            flash(
                "Hazard report submitted successfully! It is now visible on the map and queued for admin verification.",
                "success",
            )
            return redirect(url_for("report_detail", report_id=report.id))

        prefill = {
            "category": request.args.get("category", "pothole"),
            "severity": request.args.get("severity", "medium"),
            "latitude": request.args.get("lat", ""),
            "longitude": request.args.get("lng", ""),
        }
        return render_template("report.html", form_data=prefill)

    @app.route("/my-reports")
    @login_required
    def my_reports():
        reports = (
            HazardReport.query.filter_by(user_id=current_user.id)
            .order_by(desc(HazardReport.created_at))
            .all()
        )
        return render_template("my_reports.html", reports=reports)

    @app.route("/reports/<int:report_id>")
    def report_detail(report_id: int):
        report = db.session.get(HazardReport, report_id)
        if not report:
            abort(404)
        return render_template("report_detail.html", report=report)

    @app.route("/reports/<int:report_id>/delete", methods=["POST"])
    @login_required
    def delete_own_report(report_id: int):
        report = db.session.get(HazardReport, report_id)
        if not report:
            abort(404)
        if report.user_id != current_user.id and not current_user.is_admin:
            abort(403)
        _safe_remove_static(report.original_image_path)
        _safe_remove_static(report.annotated_image_path)
        db.session.delete(report)
        db.session.commit()
        flash("Report removed successfully.", "info")
        return redirect(url_for("admin_dashboard") if current_user.is_admin else url_for("my_reports"))

    # ------------------------------------------------------------------
    # Module 6: Interactive Hazard Map
    # ------------------------------------------------------------------
    @app.route("/map")
    def hazard_map():
        stats = _build_dashboard_stats(current_user if current_user.is_authenticated else None)
        return render_template("map.html", stats=stats)

    # ------------------------------------------------------------------
    # Module 7: Nearby Hazard Alerts
    # ------------------------------------------------------------------
    @app.route("/alerts")
    def nearby_alerts():
        return render_template(
            "alerts.html",
            default_radius_m=Config.DEFAULT_ALERT_RADIUS_M,
            max_radius_m=Config.MAX_ALERT_RADIUS_M,
        )

    # ------------------------------------------------------------------
    # Module 8: Admin Dashboard & Moderation
    # ------------------------------------------------------------------
    @app.route("/admin")
    @admin_required
    def admin_dashboard():
        status_filter = request.args.get("status", "all").strip()
        category_filter = request.args.get("category", "all").strip()
        severity_filter = request.args.get("severity", "all").strip()
        search_q = request.args.get("q", "").strip()

        query = HazardReport.query
        if status_filter in VALID_STATUSES:
            query = query.filter_by(status=status_filter)
        if category_filter in VALID_CATEGORIES:
            query = query.filter_by(category=category_filter)
        if severity_filter in VALID_SEVERITIES:
            query = query.filter_by(severity=severity_filter)
        if search_q:
            like = f"%{search_q}%"
            query = query.filter(
                (HazardReport.title.ilike(like))
                | (HazardReport.address_hint.ilike(like))
                | (HazardReport.description.ilike(like))
            )

        reports = query.order_by(desc(HazardReport.created_at)).all()
        stats = _build_dashboard_stats(current_user)
        users = User.query.order_by(desc(User.created_at)).limit(20).all()
        return render_template(
            "admin/dashboard.html",
            reports=reports,
            stats=stats,
            users=users,
            filters={
                "status": status_filter,
                "category": category_filter,
                "severity": severity_filter,
                "q": search_q,
            },
        )

    @app.route("/admin/reports/<int:report_id>/update", methods=["POST"])
    @admin_required
    def admin_update_report(report_id: int):
        report = db.session.get(HazardReport, report_id)
        if not report:
            abort(404)

        new_status = request.form.get("status", report.status).strip()
        new_category = request.form.get("category", report.category).strip()
        new_severity = request.form.get("severity", report.severity).strip()
        admin_notes = request.form.get("admin_notes", report.admin_notes or "").strip()

        if new_status not in VALID_STATUSES:
            flash("Invalid status value.", "danger")
            return redirect(url_for("admin_dashboard"))
        if new_category in VALID_CATEGORIES:
            report.category = new_category
        if new_severity in VALID_SEVERITIES:
            report.severity = new_severity

        report.status = new_status
        report.admin_notes = admin_notes
        if new_status in ("verified", "rejected", "resolved"):
            report.verified_by_id = current_user.id
            report.verified_at = utcnow()
        report.updated_at = utcnow()
        db.session.commit()

        flash(f"Report #{report.id} updated to '{report.status_label}'.", "success")
        return redirect(request.referrer or url_for("admin_dashboard"))

    @app.route("/admin/reports/<int:report_id>/delete", methods=["POST"])
    @admin_required
    def admin_delete_report(report_id: int):
        report = db.session.get(HazardReport, report_id)
        if not report:
            abort(404)
        _safe_remove_static(report.original_image_path)
        _safe_remove_static(report.annotated_image_path)
        db.session.delete(report)
        db.session.commit()
        flash(f"Report #{report_id} permanently deleted.", "info")
        return redirect(url_for("admin_dashboard"))

    # ------------------------------------------------------------------
    # JSON REST API Endpoints
    # ------------------------------------------------------------------
    @app.route("/api/model-status")
    def api_model_status():
        return jsonify({"ok": True, "model": get_model_status()})

    @app.route("/api/stats")
    def api_stats():
        user = current_user if current_user.is_authenticated else None
        return jsonify({"ok": True, "stats": _build_dashboard_stats(user)})

    @app.route("/api/hazards")
    def api_hazards():
        category = request.args.get("category", "all").strip()
        severity = request.args.get("severity", "all").strip()
        status = request.args.get("status", "active").strip()

        query = HazardReport.query
        if status == "active":
            query = query.filter(HazardReport.status.in_(["verified", "pending"]))
        elif status in VALID_STATUSES:
            query = query.filter_by(status=status)

        if category in VALID_CATEGORIES:
            query = query.filter_by(category=category)
        if severity in VALID_SEVERITIES:
            query = query.filter_by(severity=severity)

        reports = query.order_by(desc(HazardReport.created_at)).all()
        return jsonify(
            {
                "ok": True,
                "count": len(reports),
                "hazards": [r.to_dict() for r in reports],
                "disclaimer": Config.SAFETY_DISCLAIMER,
            }
        )

    @app.route("/api/alerts/nearby")
    def api_nearby_alerts():
        try:
            lat, lng = parse_coordinates(request.args.get("lat"), request.args.get("lng"))
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        try:
            radius_m = float(request.args.get("radius", Config.DEFAULT_ALERT_RADIUS_M))
        except ValueError:
            radius_m = float(Config.DEFAULT_ALERT_RADIUS_M)

        active_reports = HazardReport.query.filter(
            HazardReport.status.in_(["verified", "pending"])
        ).all()
        nearby = find_nearby_hazards(active_reports, lat, lng, radius_m=radius_m)

        urgent_count = sum(1 for item in nearby if item["alert_level"] == "urgent")
        warning_count = sum(1 for item in nearby if item["alert_level"] == "warning")

        return jsonify(
            {
                "ok": True,
                "user_location": {"latitude": lat, "longitude": lng},
                "radius_m": max(100.0, min(radius_m, float(Config.MAX_ALERT_RADIUS_M))),
                "total_nearby": len(nearby),
                "urgent_count": urgent_count,
                "warning_count": warning_count,
                "alerts": nearby,
                "disclaimer": Config.SAFETY_DISCLAIMER,
            }
        )

    @app.route("/api/detect", methods=["POST"])
    def api_detect():
        """Analyze an uploaded road image (or a sample demo image) and return JSON."""
        temp_path = None
        try:
            uploaded = request.files.get("image")
            sample_name = request.form.get("sample_image", "").strip()

            if uploaded and uploaded.filename:
                temp_path, temp_filename = save_validated_image(
                    uploaded, Config.ORIGINALS_FOLDER, Config.ALLOWED_EXTENSIONS
                )
                orig_url = f"/static/uploads/originals/{temp_filename}"
            elif sample_name:
                safe_name = Path(sample_name).name
                src = Config.SAMPLES_FOLDER / safe_name
                if not src.exists():
                    return jsonify({"ok": False, "error": "Selected sample image not found."}), 404
                temp_filename = f"scan_{uuid.uuid4().hex[:10]}.jpg"
                temp_path = Config.ORIGINALS_FOLDER / temp_filename
                shutil.copy2(src, temp_path)
                orig_url = f"/static/images/samples/{safe_name}"
            else:
                return jsonify({"ok": False, "error": "Please upload a road image or choose a demo sample."}), 400

            result = analyze_road_image(temp_path, output_dir=Config.ANNOTATED_FOLDER)
            result["original_image_url"] = orig_url
            result["annotated_image_url"] = f"/static/uploads/annotated/{result['annotated_filename']}"
            result["model_status"] = get_model_status()
            return jsonify({"ok": True, "result": result})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": f"Image analysis failed: {exc}"}), 500

    return app


app = create_app()

if __name__ == "__main__":
    # Auto-seed demo data on first run so beginners get a ready-to-explore app
    from seed_db import seed_database

    seed_database(app)
    app.run(debug=True, host="127.0.0.1", port=5000)
