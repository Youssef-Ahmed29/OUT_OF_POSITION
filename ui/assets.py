"""Branding images, loaded with Pillow from paths relative to the project."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageTk

PROJECT_DIR = Path(__file__).resolve().parent.parent
ICON_PATH = PROJECT_DIR / "out_of_position_icon.png"
SPLASH_PATH = PROJECT_DIR / "out_of_position_splash.jpg"

# the splash JPG is a dark rounded card (with a light bezel) on a white page: keep only the card's inside
SPLASH_CARD_BOX = (78, 78, 944, 944)


def load(path: Path) -> Image.Image | None:
    """The image as RGB, or None when the file is missing/unreadable (the app still runs)."""
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except OSError:
        return None


def fit(image: Image.Image, max_w: int, max_h: int) -> Image.Image:
    """Resize to fit inside max_w x max_h, keeping the aspect ratio."""
    ratio = min(max_w / image.width, max_h / image.height)
    size = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
    return image.resize(size, Image.LANCZOS)


def rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    """Antialiased rounded-rectangle mask (drawn 4x larger, then downsampled)."""
    k = 4
    big = Image.new("L", (size[0] * k, size[1] * k), 0)
    ImageDraw.Draw(big).rounded_rectangle((0, 0, big.width - 1, big.height - 1), radius * k, fill=255)
    return big.resize(size, Image.LANCZOS)


def rounded_on(image: Image.Image, radius: int, background: str) -> Image.Image:
    """Round the image's corners over a solid background colour."""
    base = Image.new("RGB", image.size, background)
    base.paste(image, (0, 0), rounded_mask(image.size, radius))
    return base


def window_icons() -> list[ImageTk.PhotoImage]:
    """The app icon in the sizes Windows asks for (title bar, taskbar, alt-tab)."""
    icon = load(ICON_PATH)
    if icon is None:
        return []
    return [ImageTk.PhotoImage(icon.resize((s, s), Image.LANCZOS)) for s in (256, 64, 48, 32, 24, 16)]


def logo(size: int, background: str) -> ImageTk.PhotoImage | None:
    icon = load(ICON_PATH)
    if icon is None:
        return None
    return ImageTk.PhotoImage(rounded_on(icon.resize((size, size), Image.LANCZOS), size // 4, background))


def splash_card() -> Image.Image | None:
    image = load(SPLASH_PATH)
    return image.crop(SPLASH_CARD_BOX) if image else None
