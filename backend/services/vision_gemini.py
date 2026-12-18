"""Gemini-based visual intelligence service.

Returns STRUCTURED observations, not prose. Never emits coordinates — the
job of this service is to surface geographic clues (visible text, language,
architecture, vegetation, landmark names). The ranking service decides what
to do with them.

Reads GEMINI_API_KEY from env. If missing or the call fails, returns an
`ok=False` result with an error and continues the pipeline (brief: no
silent failures, but a Gemini outage shouldn't block geolocation).
"""
from __future__ import annotations

import base64
import json
import logging
import os
import random
import re
import time

from google import genai
from google.genai import types

from models.schemas import VisionAnalysis

log = logging.getLogger("vision_gemini")

MODEL = "gemini-flash-lite-latest"

# Retry policy for transient Gemini failures (503 UNAVAILABLE under load,
# 429 RESOURCE_EXHAUSTED, network hiccups, empty non-JSON replies). Each
# delay is seconds before that attempt starts; the first attempt is 0.
# Length of RETRY_DELAYS - 1 == number of retries. Keep this short: the
# whole pipeline budget is ~15 s, and the OCR fallback kicks in after.
RETRY_DELAYS = (0.0, 0.8, 3.0)   # 3 attempts total, worst case 3.8 s wait
JITTER_FRAC  = 0.3                # ±30% on each delay

# Error signatures that SHOULD be retried. Anything else (auth/4xx with no
# known transient class, schema-parse logic bugs) fails fast.
_RETRYABLE_SUBSTRINGS = (
    "503", "unavailable",
    "429", "resource_exhausted", "resource exhausted", "rate limit",
    "500", "internal",
    "504", "deadline_exceeded", "deadline exceeded", "timeout",
    "connection reset", "connection aborted",
    "temporarily unavailable",
)
# Error signatures that are definitely NOT retryable (bad request, auth).
_FATAL_SUBSTRINGS = (
    "api key", "api_key", "invalid_argument", "401", "403",
    "permission_denied", "unauthenticated",
)


_RETRYABLE_EXC_NAMES = {
    "connectionreseterror", "connectionabortederror", "connectionerror",
    "timeouterror", "sockettimeout", "httperror", "httpxerror",
    "serviceunavailable", "readtimeout", "writetimeout",
    "deadlineexceeded", "unavailable",
}


def _is_retryable(exc: BaseException) -> bool:
    s = str(exc).lower()
    if any(fs in s for fs in _FATAL_SUBSTRINGS):
        return False
    if any(rs in s for rs in _RETRYABLE_SUBSTRINGS):
        return True
    return type(exc).__name__.lower() in _RETRYABLE_EXC_NAMES


def _jittered(delay: float) -> float:
    if delay <= 0:
        return 0.0
    j = delay * JITTER_FRAC
    return max(0.0, delay + random.uniform(-j, j))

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


def _client() -> genai.Client | None:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    try:
        return genai.Client(api_key=key)
    except Exception as e:
        log.warning("Failed to init Gemini client: %s", e)
        return None


def _extract_json(text: str) -> dict | None:
    """Gemini occasionally wraps JSON in fences despite instructions."""
    if not text:
        return None
    # Strip code fences
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    # Grab the first {...} block
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _call_once(client, image_bytes: bytes, mime: str):
    return client.models.generate_content(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            temperature=0.2,
        ),
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime),
                    types.Part.from_text(text="Analyze this photograph."),
                ],
            )
        ],
    )


def analyze(image_bytes: bytes, mime: str = "image/jpeg") -> VisionAnalysis:
    client = _client()
    if client is None:
        return VisionAnalysis(ok=False, error="GEMINI_API_KEY not set", model=MODEL)

    last_err: str = ""
    last_text: str = ""
    data: dict | None = None

    for attempt_idx, base_delay in enumerate(RETRY_DELAYS):
        delay = _jittered(base_delay)
        if delay > 0:
            time.sleep(delay)
        try:
            resp = _call_once(client, image_bytes, mime)
            text = getattr(resp, "text", "") or ""
            last_text = text
            parsed = _extract_json(text)
            if parsed:
                data = parsed
                if attempt_idx > 0:
                    log.info("Gemini succeeded on attempt %d/%d",
                             attempt_idx + 1, len(RETRY_DELAYS))
                break
            # Empty / non-JSON response: treat as retryable (model
            # sometimes returns a partial stream under load).
            last_err = f"non-JSON response ({len(text)} chars)"
            log.warning("Gemini attempt %d/%d returned non-JSON", attempt_idx + 1, len(RETRY_DELAYS))
            continue
        except Exception as e:
            last_err = str(e)
            if _is_retryable(e) and attempt_idx < len(RETRY_DELAYS) - 1:
                log.warning("Gemini attempt %d/%d retryable error: %s",
                            attempt_idx + 1, len(RETRY_DELAYS), e)
                continue
            # Non-retryable or out of attempts.
            log.warning("Gemini call failed (attempt %d/%d, %s): %s",
                        attempt_idx + 1, len(RETRY_DELAYS),
                        "non-retryable" if not _is_retryable(e) else "exhausted",
                        e)
            return VisionAnalysis(ok=False,
                                  error=f"Gemini call failed after {attempt_idx + 1} attempt(s): {e}",
                                  model=MODEL)

    if not data:
        return VisionAnalysis(
            ok=False,
            error=f"Gemini returned non-JSON after {len(RETRY_DELAYS)} attempts: {last_err}",
            model=MODEL,
            reasoning=last_text[:500],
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
        provider              = "gemini",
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
