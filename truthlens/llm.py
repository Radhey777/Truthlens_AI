"""Minimal client for a locally running Ollama server (open-source LLM / VLM).

Every caller must handle `OllamaUnavailable` and fall back to a non-LLM path,
so the pipeline still runs (degraded) without a GPU or without Ollama.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Any

import requests

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL

DEFAULT_LLM = os.environ.get("TRUTHLENS_LLM", "qwen2.5:7b-instruct-q4_K_M")
DEFAULT_VLM = os.environ.get("TRUTHLENS_VLM", "qwen2.5vl:7b")


class OllamaUnavailable(RuntimeError):
    pass


def is_available(timeout: float = 2.0) -> bool:
    try:
        return requests.get(f"{OLLAMA_URL}/api/tags", timeout=timeout).ok
    except requests.RequestException:
        return False


def _encode_image(image: Any) -> str:
    """Accept a path, bytes or PIL image; return base64 JPEG/PNG."""
    if isinstance(image, (str, os.PathLike)):
        with open(image, "rb") as f:
            return base64.b64encode(f.read()).decode()
    if isinstance(image, bytes):
        return base64.b64encode(image).decode()
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


_DOWN_UNTIL = 0.0  # when Ollama is not running, don't retry the connection on every request


def generate(
    prompt: str,
    model: str | None = None,
    system: str | None = None,
    images: list | None = None,
    json_mode: bool = False,
    temperature: float = 0.0,
    num_ctx: int = 8192,
    timeout: float = 60.0,
    seed: int = 42,
) -> str:
    payload = {
        "model": model or (DEFAULT_VLM if images else DEFAULT_LLM),
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": num_ctx, "seed": seed},
    }
    if system:
        payload["system"] = system
    if images:
        payload["images"] = [_encode_image(im) for im in images]
    if json_mode:
        payload["format"] = "json"
    global _DOWN_UNTIL
    import time

    if time.time() < _DOWN_UNTIL:
        raise OllamaUnavailable("Ollama not running (cached)")
    try:
        r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=timeout)
    except requests.RequestException as e:
        if isinstance(e, requests.ConnectionError):
            _DOWN_UNTIL = time.time() + 120
        raise OllamaUnavailable(str(e)) from e
    if not r.ok:
        raise OllamaUnavailable(f"HTTP {r.status_code}: {r.text[:200]}")
    return r.json().get("response", "")


def generate_json(prompt: str, **kw) -> dict:
    """Generate and parse a JSON object. Returns {} if the model output is unparsable."""
    raw = generate(prompt, json_mode=True, **kw)
    return parse_json_object(raw)


def parse_json_object(raw: str) -> dict:
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", raw or "", flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}
