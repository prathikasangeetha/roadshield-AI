"""Geospatial helpers for distance calculation and nearby hazard alerts."""
import math
from config import Config

EARTH_RADIUS_M = 6_371_000.0

SEVERITY_WEIGHTS = {
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in meters between two GPS coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_M * c


def compute_alert_level(distance_m: float, severity: str, status: str) -> str:
    """
    Determine warning urgency from proximity and severity.
    Note: This is an informational alert only and never guarantees safety.
    """
    weight = SEVERITY_WEIGHTS.get(severity, 1)
    if distance_m <= 200 and weight >= 3:
        return "urgent"
    if distance_m <= 350 and weight >= 4:
        return "urgent"
    if distance_m <= 500 and weight >= 2:
        return "warning"
    if status == "verified" and distance_m <= 800 and weight >= 3:
        return "warning"
    return "caution"


def build_alert_message(report, distance_m: float) -> str:
    """Generate clear rider/pedestrian advisory text for a nearby hazard."""
    dist_text = f"{int(round(distance_m))} m" if distance_m < 1000 else f"{distance_m / 1000.0:.2f} km"
    advice_map = {
        "pothole": "Slow down and scan the lane surface ahead; avoid sudden swerving.",
        "debris": "Watch for sharp objects or loose obstacles; keep extra stopping distance.",
        "waterlogging": "Depth may hide potholes or slick surfaces; proceed carefully or reroute.",
        "damaged_road": "Uneven pavement can destabilize two-wheelers; reduce speed and stay alert.",
    }
    advice = advice_map.get(report.category, "Proceed cautiously and stay alert.")
    verification_note = "Verified report" if report.status == "verified" else "Unverified community report"
    return (
        f"{report.severity_label} {report.category_label.lower()} reported approx. {dist_text} away "
        f"({verification_note}). {advice}"
    )


def find_nearby_hazards(
    reports: list,
    user_lat: float,
    user_lng: float,
    radius_m: float = Config.DEFAULT_ALERT_RADIUS_M,
) -> list[dict]:
    """
    Filter reports within radius_m (excluding rejected and resolved hazards),
    attach distance and advisory level, and sort by urgency + distance.
    """
    radius_m = max(100.0, min(float(radius_m), float(Config.MAX_ALERT_RADIUS_M)))
    results = []
    for report in reports:
        if report.status in ("rejected", "resolved"):
            continue
        dist = haversine_distance_m(user_lat, user_lng, report.latitude, report.longitude)
        if dist <= radius_m:
            alert_level = compute_alert_level(dist, report.severity, report.status)
            item = report.to_dict(distance_m=dist)
            item["alert_level"] = alert_level
            item["advisory"] = build_alert_message(report, dist)
            item["priority_score"] = (
                SEVERITY_WEIGHTS.get(report.severity, 1) * 1000
                + (500 if report.status == "verified" else 0)
                - dist * 0.4
            )
            results.append(item)

    results.sort(key=lambda r: (-r["priority_score"], r["distance_m"]))
    return results
