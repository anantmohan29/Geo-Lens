"""Open-weight OCR fallback for the vision pipeline.

When Gemini is unreachable (503, quota, no API key) the pipeline still
needs *something* to feed the re-ranker's language / watermark / emblem
priors. This module provides a minimum-viable VisionAnalysis using
RapidOCR — ONNX runtime, ~1-2s per image on CPU, strong CJK/Latin, built
on the PaddleOCR detection + recognition models (Apache 2.0).

What we return:
  - visible_text        — OCR lines, exactly as detected
  - detected_languages  — inferred from Unicode script of the OCR output
  - scene_description   — brief, OCR-derived note (no VLM reasoning)
  - all other fields    — None/empty (we honestly don't know without a VLM)
  - ok=True when OCR produced any text, False otherwise
  - provider="rapidocr", model="PP-OCRv4" so the UI shows provenance

This loses Gemini's structured scene/vehicle/architecture observations
but keeps the single highest-leverage signal for the re-ranker (OCR'd
text → language prior and watermark prior) alive. The tank case fix
specifically needs this branch to catch the "中国军号" watermark when
Gemini is down.
"""
from __future__ import annotations

import io
import logging
import threading
import time
from typing import Final

import numpy as np
from PIL import Image

from models.schemas import VisionAnalysis

log = logging.getLogger("vision_ocr")

MODEL_ID: Final = "rapidocr-onnxruntime (PP-OCRv4)"

_lock = threading.Lock()
_engine = None


def _ensure_loaded() -> bool:
    global _engine
    if _engine is not None:
        return True
    with _lock:
        if _engine is not None:
            return True
        try:
            from rapidocr_onnxruntime import RapidOCR
            log.info("Loading RapidOCR (first use) …")
            t0 = time.perf_counter()
            _engine = RapidOCR()
            log.info("RapidOCR ready in %.1fs", time.perf_counter() - t0)
            return True
        except Exception as e:
            log.exception("Failed to load RapidOCR: %s", e)
            _engine = None
            return False


# ---------------------------------------------------------------------------
# Script-based language inference. Pure Python, no extra deps.
# Keys here must match entries in services.priors.LANGUAGE_TO_COUNTRY.
# ---------------------------------------------------------------------------
def _detect_languages(text: str) -> list[str]:
    if not text:
        return []
    counts: dict[str, int] = {}
    def bump(k: str, n: int = 1):
        counts[k] = counts.get(k, 0) + n

    for ch in text:
        cp = ord(ch)
        if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0xF900 <= cp <= 0xFAFF:
            bump("Chinese")                                     # CJK Unified
        elif 0x3040 <= cp <= 0x309F or 0x30A0 <= cp <= 0x30FF:
            bump("Japanese")                                    # Kana
        elif 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
            bump("Korean")                                      # Hangul
        elif 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F:
            bump("Arabic")
        elif 0x0400 <= cp <= 0x04FF:
            bump("Cyrillic")
        elif 0x0E00 <= cp <= 0x0E7F:
            bump("Thai")
        elif 0x0590 <= cp <= 0x05FF:
            bump("Hebrew")
        elif 0x0900 <= cp <= 0x097F:
            bump("Devanagari")
        elif 0x0370 <= cp <= 0x03FF:
            bump("Greek")
        elif ch.isalpha() and cp < 0x80:
            bump("English")

    # Japanese kana presence overrides pure CJK → Japanese.
    if counts.get("Japanese", 0) >= 2:
        counts.pop("Chinese", None)

    # Require ≥2 characters of a script to count (reduces single-char noise).
    strong = {k: v for k, v in counts.items() if v >= 2}
    return sorted(strong, key=strong.get, reverse=True)[:3]


# ---------------------------------------------------------------------------
# Public API — same shape as vision_gemini.analyze
# ---------------------------------------------------------------------------
def analyze(image_bytes: bytes, mime: str = "image/jpeg") -> VisionAnalysis:
    if not _ensure_loaded():
        return VisionAnalysis(
            ok=False, error="RapidOCR unavailable",
            provider="rapidocr", model=MODEL_ID,
        )

    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        t0 = time.perf_counter()
        result, _elapse = _engine(np.array(img))
        elapsed = time.perf_counter() - t0
    except Exception as e:
        log.exception("RapidOCR inference failed: %s", e)
        return VisionAnalysis(
            ok=False, error=f"RapidOCR inference failed: {e}",
            provider="rapidocr", model=MODEL_ID,
        )

    # `result` is list of [polygon, text, confidence] or None if nothing found.
    lines: list[str] = []
    if result:
        for item in result:
            if not item or len(item) < 2: continue
            text = (item[1] or "").strip()
            if text:
                lines.append(text)

    joined = " ".join(lines)
    languages = _detect_languages(joined)

    scene = ""
    if lines:
        scene = (f"OCR-fallback vision ({elapsed:.1f}s): {len(lines)} text line(s) "
                 f"({', '.join(languages) or 'unclassified'}). "
                 f"Full vision model was unavailable; scene/architecture/vehicle hints not extracted.")

    return VisionAnalysis(
        scene_description=scene,
        detected_languages=languages,
        visible_text=lines[:50],
        architectural_style=None,
        vegetation=None,
        terrain=None,
        climate_indicators=None,
        vehicle_hints=None,
        landmark_candidates=[],
        hemisphere_hint=None,
        reasoning="OCR-only fallback; no visual scene reasoning performed.",
        provider="rapidocr",
        model=MODEL_ID,
        ok=bool(lines),
        error=None if lines else "RapidOCR returned no text",
    )
