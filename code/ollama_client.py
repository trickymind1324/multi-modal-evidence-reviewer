"""Thin Ollama chat client: vision call + on-disk cache + retry/backoff.

Uses the /api/chat endpoint with base64 images. Responses are cached by a hash
of (model, prompt, image bytes) so re-runs and any sample/test overlap never
repeat a call -- key for reproducibility, cost, and latency.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import time
from pathlib import Path
from typing import List, Optional, Tuple

import requests
from PIL import Image

import config


class OllamaUnavailable(RuntimeError):
    """Raised when the Ollama server/model cannot be reached."""


# --- image handling -------------------------------------------------------
def encode_image(path: Path) -> Optional[str]:
    """Downscale + JPEG-encode an image to base64. Returns None if unreadable."""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((config.MAX_IMAGE_EDGE, config.MAX_IMAGE_EDGE))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


# --- cache ----------------------------------------------------------------
def _cache_key(model: str, prompt: str, images_b64: List[str]) -> str:
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(prompt.encode())
    for b in images_b64:
        h.update(b.encode())
    return h.hexdigest()


def _cache_path(key: str) -> Path:
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return config.CACHE_DIR / f"{key}.json"


# --- chat -----------------------------------------------------------------
def is_available() -> bool:
    try:
        r = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=5)
        return r.ok
    except Exception:
        return False


def chat_json(
    system_prompt: str,
    user_prompt: str,
    images_b64: List[str],
    *,
    model: Optional[str] = None,
    use_cache: bool = True,
) -> Tuple[dict, bool]:
    """Call the model and return (parsed_json, from_cache).

    Retries with backoff on transport errors and on responses that don't parse
    as JSON. Raises OllamaUnavailable if the server can't be reached at all.
    """
    model = model or config.OLLAMA_MODEL
    key = _cache_key(model, user_prompt, images_b64)
    cpath = _cache_path(key)
    if use_cache and cpath.exists():
        return json.loads(cpath.read_text()), True

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt, "images": images_b64},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": config.TEMPERATURE},
    }

    last_err: Optional[Exception] = None
    for attempt in range(config.MAX_RETRIES + 1):
        try:
            r = requests.post(
                f"{config.OLLAMA_HOST}/api/chat",
                json=payload,
                timeout=config.REQUEST_TIMEOUT,
            )
            r.raise_for_status()
            content = r.json()["message"]["content"]
            parsed = json.loads(content)
            if use_cache:
                cpath.write_text(json.dumps(parsed))
            return parsed, False
        except requests.exceptions.ConnectionError as e:
            raise OllamaUnavailable(str(e)) from e
        except (json.JSONDecodeError, KeyError, requests.HTTPError) as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))  # linear backoff
        except requests.exceptions.RequestException as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Model returned unusable output after retries: {last_err}")
