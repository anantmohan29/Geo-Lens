"""Google Cloud Vision Web Detection — optional, key-gated OSINT signal.

What this gives us: a text blob built from Google's reverse-image search
(bestGuessLabels like "Eiffel Tower, Paris" + webEntities describing the
subject + page titles of matching pages). That blob feeds our NER module
to produce extra (lat, lon) candidates the re-ranker can fuse.

Pricing (Dec 2026): first 1,000 requests/month free, then $3.50 per 1,000.
    https://cloud.google.com/vision/pricing

Auth: a plain API key via `GOOGLE_VISION_API_KEY`. This is the REST API
flow, no OAuth, no service-account JSON, no gcloud install — just a key
pasted into `backend/.env`. When the key is empty or missing, this module
is a graceful no-op (`available()` returns False and `analyze()` returns
an empty result with `ok=False`), so the pipeline keeps working on the
rest of the stack unchanged.

Image transport: inline base-64 in the request body (REST API accepts up
to 20 MB that way). No self-hosted upload bucket needed — the research
report's Section #2 called for a 15-minute-TTL bucket, but inline bytes
skip the entire hosting question.

The returned `WebDetectionResult.text_blob` is the concatenation callers
hand to `ner.extract_candidates`.
"""
from __future__ import annotations

import base64
import logging
import os
from dataclasses import dataclass, field

import requests

log = logging.getLogger("web_detection")

ENDPOINT = "https://vision.googleapis.com/v1/images:annotate"
TIMEOUT = 15
# Soft size cap. The REST endpoint accepts ~20 MB inline, but very large
# payloads inflate wall time without improving the signal for our use case.
MAX_BYTES = 8 * 1024 * 1024


@dataclass
class WebDetectionResult:
    ok: bool
    best_guess_labels: list[str] = field(default_factory=list)
    web_entities: list[tuple[str, float]] = field(default_factory=list)  # (description, score)
    page_titles: list[str] = field(default_factory=list)
    text_blob: str = ""        # joined text → feed to NER
    error: str | None = None


def available() -> bool:
    """Is Web Detection configured for this process?"""
    return bool((os.environ.get("GOOGLE_VISION_API_KEY") or "").strip())


def analyze(image_bytes: bytes) -> WebDetectionResult:
    """Call Web Detection on the given image; empty result if not configured."""
    key = (os.environ.get("GOOGLE_VISION_API_KEY") or "").strip()
    if not key:
        return WebDetectionResult(ok=False, error="GOOGLE_VISION_API_KEY not set")

    if not image_bytes:
        return WebDetectionResult(ok=False, error="empty image bytes")
    if len(image_bytes) > MAX_BYTES:
        return WebDetectionResult(
            ok=False,
            error=f"image too large for inline send ({len(image_bytes)} > {MAX_BYTES})",
        )

    body = {
        "requests": [{
            "image":    {"content": base64.b64encode(image_bytes).decode("ascii")},
            "features": [{"type": "WEB_DETECTION", "maxResults": 15}],
        }],
    }

    try:
        r = requests.post(f"{ENDPOINT}?key={key}", json=body, timeout=TIMEOUT)
    except Exception as e:
        log.warning("Web Detection HTTP failed: %s", e)
        return WebDetectionResult(ok=False, error=f"HTTP error: {e}")

    if r.status_code != 200:
        # Google returns a structured error — bubble a short version up.
        msg = r.text[:400] if r.text else f"HTTP {r.status_code}"
        log.warning("Web Detection returned HTTP %s: %s", r.status_code, msg)
        return WebDetectionResult(ok=False, error=f"HTTP {r.status_code}: {msg}")

    try:
        payload = r.json()
        responses = payload.get("responses") or []
        if not responses:
            return WebDetectionResult(ok=False, error="empty responses")
        wd = (responses[0] or {}).get("webDetection") or {}
    except Exception as e:
        return WebDetectionResult(ok=False, error=f"malformed response: {e}")

    best_guess = [b.get("label", "").strip()
                  for b in (wd.get("bestGuessLabels") or [])
                  if (b.get("label") or "").strip()]

    entities: list[tuple[str, float]] = []
    for e in (wd.get("webEntities") or []):
        desc = (e.get("description") or "").strip()
        score = float(e.get("score") or 0.0)
        if desc and score > 0.1:                # drop extreme low-confidence noise
            entities.append((desc, score))

    pages = [p.get("pageTitle", "").strip()
             for p in (wd.get("pagesWithMatchingImages") or [])[:10]
             if (p.get("pageTitle") or "").strip()]

    # Build the text blob the NER module consumes. Order matters — earlier
    # tokens will be inspected first by the regex extractor.
    blob_parts = (
        best_guess
        + [desc for desc, _ in entities]
        + pages
    )
    text_blob = " . ".join(blob_parts)

    return WebDetectionResult(
        ok=True,
        best_guess_labels=best_guess,
        web_entities=entities,
        page_titles=pages,
        text_blob=text_blob,
    )
