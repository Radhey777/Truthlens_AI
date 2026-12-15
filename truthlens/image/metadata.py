"""EXIF / C2PA metadata check: a WEAK signal (platforms usually strip metadata)."""
from __future__ import annotations

from pathlib import Path

GENERATOR_HINTS = ("stable diffusion", "midjourney", "dall-e", "dall·e", "firefly", "novelai", "comfyui",
                   "automatic1111", "invokeai", "imagen", "flux", "leonardo", "sdxl", "gpt-image")


def inspect(image_path: str | Path) -> dict:
    """Return {has_exif, camera, software, datetime_original, ai_hint, c2pa_present, signal}.

    signal: +1 metadata suggests AI, -1 suggests camera capture, 0 no information.
    """
    from PIL import ExifTags, Image

    out = {"has_exif": False, "camera": None, "software": None, "datetime_original": None,
           "ai_hint": None, "c2pa_present": False, "png_text": {}, "signal": 0}
    try:
        im = Image.open(image_path)
    except Exception:
        return out
    exif = im.getexif()
    if exif:
        out["has_exif"] = len(exif) > 0
        tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
        try:
            sub = exif.get_ifd(0x8769)
            tags.update({ExifTags.TAGS.get(k, k): v for k, v in sub.items()})
        except Exception:
            pass
        make, model = tags.get("Make"), tags.get("Model")
        out["camera"] = " ".join(str(x) for x in (make, model) if x) or None
        out["software"] = str(tags.get("Software")) if tags.get("Software") else None
        out["datetime_original"] = str(tags.get("DateTimeOriginal") or tags.get("DateTime") or "") or None
    # PNG text chunks (A1111 / ComfyUI write prompts into "parameters"/"prompt")
    info = {k: str(v)[:300] for k, v in (im.info or {}).items() if isinstance(v, (str, bytes))}
    out["png_text"] = {k: v for k, v in info.items() if k.lower() in ("parameters", "prompt", "workflow", "software", "comment")}
    blob = " ".join([str(out["software"] or "")] + list(out["png_text"].values())).lower()
    hint = next((h for h in GENERATOR_HINTS if h in blob), None)
    out["ai_hint"] = hint
    # C2PA manifests live in JUMBF boxes (JPEG APP11 / PNG caBX). Presence check only: we do
    # not validate signatures here; use the `c2pa-python` library for full validation.
    try:
        raw = Path(image_path).read_bytes()
        out["c2pa_present"] = b"c2pa" in raw or b"jumb" in raw[:200000]
    except Exception:
        pass
    if hint or ("parameters" in out["png_text"]):
        out["signal"] = 1
    elif out["camera"] and out["datetime_original"]:
        out["signal"] = -1
    return out
