"""Generates clearly-labeled synthetic sample images for UI testing ONLY.

These images are NOT real photographs, NOT training data, and are clearly
watermarked so users and judges know they are for quick interactive testing.
"""
from __future__ import annotations

from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _base_road_canvas(w: int = 800, h: int = 520, seed: int = 1) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    # Sky gradient top 30%
    sky_h = int(h * 0.30)
    for y in range(sky_h):
        t = y / max(1, sky_h - 1)
        arr[y, :, 0] = int(38 + 45 * t)
        arr[y, :, 1] = int(68 + 65 * t)
        arr[y, :, 2] = int(112 + 70 * t)
    # Asphalt base bottom 70%
    noise = rng.integers(-12, 13, size=(h - sky_h, w, 1))
    road_val = np.clip(92 + noise, 55, 135).astype(np.uint8)
    arr[sky_h:, :, 0] = road_val[..., 0]
    arr[sky_h:, :, 1] = np.clip(road_val[..., 0] + 2, 0, 255)
    arr[sky_h:, :, 2] = np.clip(road_val[..., 0] + 6, 0, 255)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    # Perspective road edges & dashed center line
    draw.polygon([(0, h), (w * 0.25, sky_h), (0, sky_h)], fill=(48, 66, 54, 255))
    draw.polygon([(w, h), (w * 0.75, sky_h), (w, sky_h)], fill=(48, 66, 54, 255))
    draw.line([(w * 0.25, sky_h), (w * 0.04, h)], fill=(220, 224, 230, 175), width=4)
    draw.line([(w * 0.75, sky_h), (w * 0.96, h)], fill=(220, 224, 230, 175), width=4)
    for i in range(5):
        y0 = sky_h + 25 + i * 74
        y1 = y0 + 38
        draw.line([(w * 0.5, y0), (w * 0.5, y1)], fill=(235, 200, 90, 180), width=5)
    return img


def _stamp_sample_label(img: Image.Image, text: str) -> Image.Image:
    draw = ImageDraw.Draw(img, "RGBA")
    font = _load_font(16)
    draw.rectangle([12, img.height - 40, img.width - 12, img.height - 10], fill=(8, 17, 34, 200))
    draw.text((22, img.height - 34), text, fill=(148, 229, 255, 255), font=font)
    return img


def generate_sample_images(output_dir: Path) -> list[str]:
    """Create 4 clearly watermarked synthetic demo road hazard images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = []

    # 1. Pothole sample
    img = _base_road_canvas(seed=11)
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([260, 275, 535, 420], fill=(32, 34, 38, 255), outline=(65, 62, 58, 255), width=9)
    d.ellipse([292, 300, 500, 405], fill=(16, 18, 22, 255))
    d.ellipse([325, 325, 465, 390], fill=(8, 9, 12, 255))
    rng = random.Random(11)
    for _ in range(45):
        px, py = rng.randint(240, 560), rng.randint(260, 435)
        d.ellipse([px, py, px + 5, py + 4], fill=(135, 130, 124, 220))
    _stamp_sample_label(img, "SYNTHETIC DEMO SAMPLE: Pothole (for UI testing only, not training data)")
    p1 = output_dir / "sample_pothole.jpg"
    img.save(p1, quality=90)
    files.append(p1.name)

    # 2. Waterlogging sample
    img = _base_road_canvas(seed=22)
    d = ImageDraw.Draw(img, "RGBA")
    d.polygon(
        [(130, 325), (340, 290), (620, 315), (690, 445), (380, 470), (110, 430)],
        fill=(72, 132, 168, 220),
        outline=(110, 170, 200, 180),
    )
    d.polygon(
        [(205, 345), (470, 325), (595, 385), (365, 430), (195, 398)],
        fill=(112, 176, 208, 190),
    )
    for ry in (348, 372, 398):
        d.line([(230, ry), (510, ry)], fill=(205, 238, 252, 125), width=2)
    _stamp_sample_label(img, "SYNTHETIC DEMO SAMPLE: Waterlogging (for UI testing only, not training data)")
    p2 = output_dir / "sample_waterlogging.jpg"
    img.save(p2, quality=90)
    files.append(p2.name)

    # 3. Debris sample
    img = _base_road_canvas(seed=33)
    d = ImageDraw.Draw(img, "RGBA")
    # Scattered orange/brown rocks, wood, and fallen barrier pieces
    pieces = [
        [(250, 320), (315, 300), (340, 355), (270, 370)],
        [(390, 335), (485, 318), (510, 358), (410, 372)],
        [(320, 382), (378, 372), (392, 412), (328, 420)],
        [(520, 290), (575, 282), (590, 318), (530, 326)],
    ]
    colors = [(214, 120, 42, 255), (168, 92, 44, 255), (235, 168, 45, 255), (195, 72, 38, 255)]
    for poly, col in zip(pieces, colors):
        d.polygon(poly, fill=col, outline=(45, 32, 24, 255))
    for _ in range(30):
        px, py = rng.randint(220, 600), rng.randint(280, 435)
        r = rng.randint(4, 10)
        d.rectangle([px, py, px + r, py + r], fill=(185, 112, 52, 240))
    _stamp_sample_label(img, "SYNTHETIC DEMO SAMPLE: Road Debris (for UI testing only, not training data)")
    p3 = output_dir / "sample_debris.jpg"
    img.save(p3, quality=90)
    files.append(p3.name)

    # 4. Damaged road / alligator cracking sample
    img = _base_road_canvas(seed=44)
    d = ImageDraw.Draw(img, "RGBA")
    crack_paths = [
        [(180, 240), (245, 290), (210, 350), (295, 420), (350, 465)],
        [(245, 290), (335, 315), (415, 280), (495, 340), (590, 310)],
        [(335, 315), (365, 378), (445, 408), (520, 455)],
        [(415, 280), (455, 235), (530, 260), (610, 295)],
        [(295, 420), (390, 395), (445, 408), (565, 382)],
        [(170, 360), (260, 340), (365, 378), (480, 350), (640, 415)],
        [(260, 250), (310, 285), (275, 365), (335, 435)],
        [(495, 340), (520, 400), (600, 435)],
    ]
    for path in crack_paths:
        d.line(path, fill=(22, 24, 28, 255), width=5)
        shifted = [(x + 4, y + 3) for x, y in path]
        d.line(shifted, fill=(142, 146, 152, 180), width=2)
    _stamp_sample_label(img, "SYNTHETIC DEMO SAMPLE: Damaged Road (for UI testing only, not training data)")
    p4 = output_dir / "sample_damaged_road.jpg"
    img.save(p4, quality=90)
    files.append(p4.name)

    return files
