"""Perturbations simulating social-media re-uploads (Instagram / WhatsApp): JPEG, resize, blur."""
from __future__ import annotations

import io

from PIL import Image, ImageFilter


def jpeg(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def resize(im: Image.Image, scale: float) -> Image.Image:
    w, h = im.size
    return im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)


def blur(im: Image.Image, sigma: float) -> Image.Image:
    return im.filter(ImageFilter.GaussianBlur(radius=sigma))


def whatsapp_like(im: Image.Image) -> Image.Image:
    """Long side to 1600px then JPEG q=75 (approximation of WhatsApp 'standard quality')."""
    w, h = im.size
    s = min(1.0, 1600 / max(w, h))
    return jpeg(resize(im, s) if s < 1 else im, 75)


PERTURBATIONS = {
    "clean": lambda im: im.convert("RGB"),
    "jpeg_q90": lambda im: jpeg(im, 90),
    "jpeg_q75": lambda im: jpeg(im, 75),
    "jpeg_q50": lambda im: jpeg(im, 50),
    "resize_0.5": lambda im: resize(im, 0.5),
    "resize_0.25": lambda im: resize(im, 0.25),
    "blur_1": lambda im: blur(im, 1.0),
    "blur_2": lambda im: blur(im, 2.0),
    "whatsapp": whatsapp_like,
}
