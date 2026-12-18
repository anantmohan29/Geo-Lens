"""Ollama-backed VLM analysis.

Mirrors the vision_gemini contract exactly: same system prompt, same
VisionAnalysis return shape. Intended as a self-hosted fallback (or
primary, if GEMINI_API_KEY is unset) when running without network.

Reads OLLAMA_URL (default http://localhost:11434) and OLLAMA_VISION_MODEL
(default qwen2.5vl:7b). If the host is unreachable or the model is not
pulled, returns ok=False — caller falls back to OCR as it does for Gemini.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import time

import requests

from models.schemas import VisionAnalysis

log = logging.getLogger("vision_ollama")

OLLAMA_URL   = os.environ.get("OLLAMA_URL",   "http://localhost:11434").rstrip("/")
MODEL        = os.environ.get("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")
TIMEOUT      = int(os.environ.get("OLLAMA_TIMEOUT", "120"))
RETRIES      = 2  # local inference is reliable; just one retry

SYSTEM_INSTRUCTION = """You are a forensic photo analyst. Given a photograph,
extract structured geographic clues. Do NOT guess coordinates. Do NOT invent
landmark identities you are not confident about.

Return a single JSON object. No prose, no code fences, no markdown. Use this
exact shape:

{
  "scene_description": "<1-2 sentence plain English>",
  "detected_languages": ["<ISO-ish language name or script, e.g. 'English', 'Chinese (Simplified)', 'Cyrillic'>"],
  "visible_text": ["<each distinct string of text visible in the image>"],
  "architectural_style": "<e.g. 'colonial Spanish', 'brutalist', 'traditional Chinese' or null>",
  "vegetation": "<e.g. 'palm trees + tropical broadleaf', 'coniferous', 'arid scrub' or null>",
  "terrain": "<e.g. 'sandy coastal', 'alpine', 'rolling farmland' or null>",
  "climate_indicators": "<e.g. 'tropical humid', 'monsoon season', 'desert' or null>",
  "vehicle_hints": "<e.g. 'left-hand traffic', 'yellow license plates', 'olive-drab military trucks' or null>",
  "landmark_candidates": ["<named places you are >70% confident about; empty if none>"],
  "hemisphere_hint": "<'northern'|'southern'|null based on sun angle, flora, etc.>",
  "reasoning": "<one short paragraph explaining what clues drove the above>"
}

Rules:
- Omit fields by using null (for strings) or [] (for lists). Never make things up.
- `landmark_candidates` must be real place names; if unsure, leave it empty.
- `visible_text` is for actual on-image text (signs, license plates, banners), not captions.
- No coordinates, no addresses, no "I think this is in X".
"""


def available() -> bool:
    """Is a local Ollama server reachable and does it have our model?"""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        if r.status_code != 200:
            return False
        names = {m.get("name", "") for m in r.json().get("models", [])}
        return MODEL in names or any(n.startswith(MODEL.split(":")[0]) for n in names)
    except Exception:
        return False


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _call_once(image_b64: str) -> str:
    """One request to /api/chat. Returns the assistant's content string."""
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": "Analyze this photograph.", "images": [image_b64]},
        ],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 8192},
    }
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json().get("message", {}).get("content", "")


def analyze(image_bytes: bytes, mime: str = "image/jpeg") -> VisionAnalysis:
    if not image_bytes:
        return VisionAnalysis(ok=False, error="empty image", model=MODEL, provider="ollama")
    image_b64 = base64.b64encode(image_bytes).decode("ascii")

    last_err = ""
    data: dict | None = None

    for attempt in range(RETRIES + 1):
        try:
            text = _call_once(image_b64)
            parsed = _extract_json(text)
            if parsed:
                data = parsed
                if attempt > 0:
                    log.info("Ollama succeeded on attempt %d", attempt + 1)
                break
            last_err = f"non-JSON reply ({len(text)} chars)"
            log.warning("Ollama attempt %d/%d: %s", attempt + 1, RETRIES + 1, last_err)
            time.sleep(0.5)
        except Exception as e:
            last_err = str(e)
            log.warning("Ollama attempt %d/%d failed: %s", attempt + 1, RETRIES + 1, e)
            if attempt < RETRIES:
                time.sleep(1.0)

    if not data:
        return VisionAnalysis(
            ok=False,
            error=f"Ollama returned non-JSON after {RETRIES + 1} attempts: {last_err}",
            model=MODEL,
            provider="ollama",
        )

    return VisionAnalysis(
        scene_description     = _s(data.get("scene_description")) or "",
        detected_languages    = _list_str(data.get("detected_languages")),
        visible_text          = _list_str(data.get("visible_text")),
        architectural_style   = _s(data.get("architectural_style")),
        vegetation            = _s(data.get("vegetation")),
        terrain               = _s(data.get("terrain")),
        climate_indicators    = _s(data.get("climate_indicators")),
        vehicle_hints         = _s(data.get("vehicle_hints")),
        landmark_candidates   = _list_str(data.get("landmark_candidates")),
        hemisphere_hint       = _s(data.get("hemisphere_hint")),
        reasoning             = _s(data.get("reasoning")) or "",
        model                 = MODEL,
        provider              = "ollama",
        ok                    = True,
    )


def _s(v):
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def _list_str(v) -> list[str]:
    if not isinstance(v, list):
        return []
    return [str(x).strip() for x in v if str(x).strip()]
