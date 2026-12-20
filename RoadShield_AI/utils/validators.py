"""Input, file upload, and coordinate validation helpers."""
from pathlib import Path
import uuid
from PIL import Image
from werkzeug.utils import secure_filename

VALID_CATEGORIES = {"pothole", "debris", "waterlogging", "damaged_road"}
VALID_SEVERITIES = {"low", "medium", "high", "critical"}
VALID_STATUSES = {"pending", "verified", "rejected", "resolved"}
VALID_TRAVEL_MODES = {"two_wheeler", "pedestrian", "cyclist", "other"}

CATEGORY_LABELS = {
    "pothole": "Pothole",
    "debris": "Road Debris",
    "waterlogging": "Waterlogging",
    "damaged_road": "Damaged Road Surface",
}

SEVERITY_COLORS = {
    "low": "#22d3ee",       # cyan
    "medium": "#f59e0b",    # amber
    "high": "#f97316",      # orange
    "critical": "#ef4444",  # red
}


def allowed_file(filename: str, allowed_extensions: set[str]) -> bool:
    """Check whether filename has an allowed image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions


def save_validated_image(file_storage, destination_dir: Path, allowed_extensions: set[str]) -> tuple[Path, str]:
    """
    Validate an uploaded file is a genuine image, save under a unique filename,
    and return (absolute_path, filename).
    """
    if not file_storage or not file_storage.filename:
        raise ValueError("No image file was provided.")

    if not allowed_file(file_storage.filename, allowed_extensions):
        allowed = ", ".join(sorted(allowed_extensions))
        raise ValueError(f"Unsupported image format. Allowed formats: {allowed}.")

    original_safe = secure_filename(file_storage.filename)
    ext = original_safe.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    destination_dir.mkdir(parents=True, exist_ok=True)
    save_path = destination_dir / unique_name

    # Verify uploaded bytes can actually be opened as an image
    try:
        img = Image.open(file_storage.stream)
        img.verify()
        file_storage.stream.seek(0)
        with Image.open(file_storage.stream) as pil_img:
            if pil_img.mode not in ("RGB", "RGBA", "L"):
                pil_img = pil_img.convert("RGB")
            elif pil_img.mode == "RGBA" and ext in ("jpg", "jpeg"):
                pil_img = pil_img.convert("RGB")
            # Resize overly large phone photos for fast processing and small storage
            max_side = 1600
            if max(pil_img.size) > max_side:
                pil_img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            pil_img.save(save_path, optimize=True)
    except Exception as exc:
        if save_path.exists():
            save_path.unlink(missing_ok=True)
        raise ValueError(f"Uploaded file is not a valid image: {exc}") from exc

    return save_path, unique_name


def parse_coordinates(lat_raw, lng_raw) -> tuple[float, float]:
    """Validate and parse latitude/longitude strings into floats."""
    try:
        lat = float(lat_raw)
        lng = float(lng_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Latitude and longitude must be valid decimal numbers.") from exc

    if not (-90.0 <= lat <= 90.0):
        raise ValueError("Latitude must be between -90 and 90.")
    if not (-180.0 <= lng <= 180.0):
        raise ValueError("Longitude must be between -180 and 180.")
    return round(lat, 6), round(lng, 6)
