"""Shared deterministic computer-vision feature extraction for RoadShield AI.

Automatically uses OpenCV (cv2) when installed, and seamlessly falls back to
NumPy + SciPy + Pillow when OpenCV is not available.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

try:
    import cv2  # type: ignore
    HAS_OPENCV = True
except ImportError:
    cv2 = None
    HAS_OPENCV = False

FEATURE_NAMES = [
    "gray_mean",
    "gray_std",
    "dark_pixel_ratio",
    "very_dark_ratio",
    "bright_pixel_ratio",
    "edge_density",
    "edge_density_lower",
    "horizontal_edge_ratio",
    "vertical_edge_ratio",
    "high_sat_ratio",
    "blue_grey_smooth_ratio",
    "brown_debris_ratio",
    "texture_variance",
    "local_contrast_p95",
    "r_mean",
    "g_mean",
    "b_mean",
    "r_std",
    "g_std",
    "b_std",
    "smooth_region_ratio",
    "small_blob_count_norm",
    "dark_blob_area_ratio",
    "center_darkness_delta",
]


def load_rgb_image(image_path: str | Path, max_side: int = 640) -> np.ndarray:
    """Load an image as an RGB uint8 numpy array, scaled to max_side."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.asarray(rgb, dtype=np.uint8)


def _rgb_to_hsv_norm(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert RGB uint8 image to normalized H [0, 1], S [0, 1], V [0, 1]."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    hue = np.zeros_like(cmax)
    mask = delta > 1e-6
    r_mask = mask & (cmax == r)
    g_mask = mask & (cmax == g)
    b_mask = mask & (cmax == b)

    hue[r_mask] = ((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6.0
    hue[g_mask] = ((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0
    hue[b_mask] = ((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0
    hue /= 6.0

    sat = np.zeros_like(cmax)
    sat[cmax > 1e-6] = delta[cmax > 1e-6] / cmax[cmax > 1e-6]
    val = cmax
    return hue, sat, val


def compute_gradient_maps(gray_float: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Sobel gx, gy, and gradient magnitude maps (0..1 approx scale)."""
    if HAS_OPENCV:
        gx = cv2.Sobel(gray_float, cv2.CV_32F, 1, 0, ksize=3) / 4.0
        gy = cv2.Sobel(gray_float, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    else:
        gx = ndimage.sobel(gray_float, axis=1).astype(np.float32) / 4.0
        gy = ndimage.sobel(gray_float, axis=0).astype(np.float32) / 4.0
    mag = np.hypot(gx, gy)
    return gx, gy, mag


def compute_edge_mask(gray_uint8: np.ndarray) -> np.ndarray:
    """Compute binary edge map using OpenCV Canny or Sobel percentile threshold."""
    if HAS_OPENCV:
        blurred = cv2.GaussianBlur(gray_uint8, (5, 5), 0)
        return cv2.Canny(blurred, 60, 160) > 0
    gray_f = gray_uint8.astype(np.float32) / 255.0
    smoothed = ndimage.gaussian_filter(gray_f, sigma=1.1)
    _, _, mag = compute_gradient_maps(smoothed)
    thresh = max(0.08, float(np.percentile(mag, 88)))
    return mag > thresh


def extract_visual_features(image_path: str | Path) -> tuple[np.ndarray, dict]:
    """
    Extract a fixed-length numeric feature vector (for Scikit-learn ML)
    and a human-readable diagnostics dictionary (for transparent CV analysis).
    """
    rgb = load_rgb_image(image_path, max_side=512)
    h, w, _ = rgb.shape
    gray_u8 = (
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if HAS_OPENCV
        else np.clip(
            0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2], 0, 255
        ).astype(np.uint8)
    )
    gray_f = gray_u8.astype(np.float32) / 255.0
    hue, sat, val = _rgb_to_hsv_norm(rgb)

    gx, gy, mag = compute_gradient_maps(gray_f)
    edges = compute_edge_mask(gray_u8)

    # Lower 65% of frame focuses primarily on road surface
    road_start = int(h * 0.35)
    road_gray = gray_f[road_start:, :]
    road_edges = edges[road_start:, :]
    road_mag = mag[road_start:, :]
    road_hue = hue[road_start:, :]
    road_sat = sat[road_start:, :]
    road_val = val[road_start:, :]

    # Local contrast via Gaussian blur difference
    local_mean = ndimage.uniform_filter(road_gray, size=21)
    local_sq_mean = ndimage.uniform_filter(road_gray ** 2, size=21)
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean ** 2, 0.0))

    # Color masks on road region
    dark_mask = road_gray < 0.28
    very_dark_mask = road_gray < 0.16
    bright_mask = road_gray > 0.78
    high_sat_mask = (road_sat > 0.32) & (road_val > 0.18)

    # Specular / blue-cyan-grey smooth surface indicator (waterlogging)
    smooth_mask = local_std < 0.065
    blue_tint = (road_hue >= 0.48) & (road_hue <= 0.70) & (road_sat >= 0.08)
    blue_grey_smooth = smooth_mask & (
        blue_tint | ((road_val > 0.40) & (road_val < 0.85) & (road_sat < 0.22))
    )

    # Earth/orange/wood/trash contrast indicator (debris)
    warm_hue = (road_hue <= 0.16) | (road_hue >= 0.90)
    brown_debris = warm_hue & (road_sat > 0.22) & (road_val > 0.18) & (road_val < 0.88)

    # Connected dark blobs (pothole candidates)
    dark_cleaned = ndimage.binary_opening(
        (road_gray < (np.median(road_gray) - 0.16)) & (road_gray < 0.36),
        structure=np.ones((5, 5)),
    )
    labeled_dark, num_dark = ndimage.label(dark_cleaned)
    dark_blob_area = 0.0
    total_road_px = float(max(1, road_gray.size))
    if num_dark > 0:
        sizes = ndimage.sum(dark_cleaned, labeled_dark, range(1, num_dark + 1))
        meaningful = [s for s in sizes if s >= total_road_px * 0.008 and s <= total_road_px * 0.55]
        dark_blob_area = float(sum(meaningful)) / total_road_px

    # Small scattered high-contrast blobs (debris candidates)
    contrast_mask = (local_std > 0.14) | high_sat_mask
    contrast_clean = ndimage.binary_opening(contrast_mask, structure=np.ones((3, 3)))
    labeled_c, num_c = ndimage.label(contrast_clean)
    small_blobs = 0
    if num_c > 0:
        c_sizes = ndimage.sum(contrast_clean, labeled_c, range(1, num_c + 1))
        small_blobs = sum(1 for s in c_sizes if total_road_px * 0.0015 <= s <= total_road_px * 0.08)

    # Center vs outer darkness delta (single centered pothole/pit signal)
    cy0, cy1 = int(road_gray.shape[0] * 0.2), int(road_gray.shape[0] * 0.8)
    cx0, cx1 = int(road_gray.shape[1] * 0.2), int(road_gray.shape[1] * 0.8)
    center_mean = float(np.mean(road_gray[cy0:cy1, cx0:cx1]))
    center_darkness_delta = float(np.mean(road_gray) - center_mean)

    # Gradient orientation balance
    gx_mean = float(np.mean(np.abs(gx[road_start:, :])))
    gy_mean = float(np.mean(np.abs(gy[road_start:, :])))
    g_sum = gx_mean + gy_mean + 1e-6

    r_f = rgb[..., 0].astype(np.float32) / 255.0
    g_f = rgb[..., 1].astype(np.float32) / 255.0
    b_f = rgb[..., 2].astype(np.float32) / 255.0

    feats = {
        "gray_mean": float(np.mean(gray_f)),
        "gray_std": float(np.std(gray_f)),
        "dark_pixel_ratio": float(np.mean(dark_mask)),
        "very_dark_ratio": float(np.mean(very_dark_mask)),
        "bright_pixel_ratio": float(np.mean(bright_mask)),
        "edge_density": float(np.mean(edges)),
        "edge_density_lower": float(np.mean(road_edges)),
        "horizontal_edge_ratio": gy_mean / g_sum,
        "vertical_edge_ratio": gx_mean / g_sum,
        "high_sat_ratio": float(np.mean(high_sat_mask)),
        "blue_grey_smooth_ratio": float(np.mean(blue_grey_smooth)),
        "brown_debris_ratio": float(np.mean(brown_debris)),
        "texture_variance": float(np.mean(local_std)),
        "local_contrast_p95": float(np.percentile(road_mag, 95)),
        "r_mean": float(np.mean(r_f)),
        "g_mean": float(np.mean(g_f)),
        "b_mean": float(np.mean(b_f)),
        "r_std": float(np.std(r_f)),
        "g_std": float(np.std(g_f)),
        "b_std": float(np.std(b_f)),
        "smooth_region_ratio": float(np.mean(smooth_mask)),
        "small_blob_count_norm": min(1.0, small_blobs / 12.0),
        "dark_blob_area_ratio": float(dark_blob_area),
        "center_darkness_delta": center_darkness_delta,
    }

    vector = np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float32)
    return vector, feats
