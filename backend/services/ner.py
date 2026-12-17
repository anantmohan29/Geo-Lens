"""Place-name extraction from free text (NER) + geocoding resolution.

This module is Phase-2 research-report item #2: turn textual OSINT signals
into (lat, lon, confidence) tuples the ranker can consume. Text sources
accepted (in order of trust, highest → lowest):

  1. Gemini VisionAnalysis.landmark_candidates  (already extracted, high conf)
  2. Web Detection bestGuessLabels / webEntities (when key configured)
  3. Gemini VisionAnalysis.scene_description, reasoning, visible_text
  4. OCR visible_text lines (from the fallback OCR path)

Design choices (deliberate):
- NO new heavy dependencies. We use a regex proper-noun extractor + the
  Nominatim forward-geocoder we already throttle. spaCy and GLiNER are
  nice-to-have but a 500 MB model is not justified for the signal gain
  measurable on our current 15-case hard bench.
- Resolution verifies every candidate through Nominatim. A span that does
  not resolve is dropped — we never emit a lat/lon we can't ground.
- Country-context awareness: an optional `country_hint` biases resolution
  by preferring matches inside that CC. Hint comes from the re-ranker's
  posterior when it is peaked (>= 0.7 on one country).

The output is a list of `NerCandidate` objects; `ranking.py` promotes
them to `GeoPrediction(provider="ner:<name>")` entries and the re-ranker
treats each as another evidence source with its own α weight.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable

from services import geocoding

log = logging.getLogger("ner")


# ---------------------------------------------------------------------------
# Proper-noun extraction. Regex-first; swappable for spaCy/GLiNER later
# without changing callers.
# ---------------------------------------------------------------------------

# Multi-word Title Case span of 1–4 words, including accented letters and
# common joiners (de, del, la, al, van, von, der). Captures:
#   "Eiffel Tower", "Red Square", "Masjid al-Haram", "Mount Kilimanjaro",
#   "Place du Trocadéro", "Souq Waqif", "Angkor Wat".
_SPAN_RE = re.compile(
    r"\b[A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ'’\-]+"
    r"(?:\s+(?:de|del|des|du|da|do|dos|das|la|le|les|al|el|van|von|der|den"
    r"|zu|zur|zum|an|am|bin|ibn|di|dei|degli|della|of|the|and|&|"
    r"[A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ'’\-]+))"
    r"{0,3}\b"
)

# Spans that look like proper nouns but are NEVER place names — these are
# the biggest source of Nominatim false positives in our vision output.
_STOP_SPANS: frozenset[str] = frozenset(x.lower() for x in [
    # Common English openers / pronouns that happen to land Title Case
    "The", "A", "An", "I", "This", "That", "These", "Those",
    "Military", "Army", "Navy", "Air Force", "Marine",
    "Chinese", "Russian", "American", "British", "French", "German",
    "Japanese", "Korean", "Arabic", "Thai", "Indian", "European",
    "Asian", "African",
    # Military / vehicle jargon common in our test images
    "PLA", "People's Liberation Army", "Red Army",
    "ZBD", "ZBD-05", "T-14", "T-90", "T-72", "Armata",
    "AK", "AK-47", "AK-74", "MIG", "SU",
    # Scene-description cliches
    "Beach", "Hill", "Mountain", "River", "Ocean", "Sea", "Forest",
    "City", "Town", "Village",
    "Image", "Photo", "Picture", "Photograph",
    # Bare continent / ocean / region names — resolve to continent-centroid
    # pins (thousands of km off), so they must be excluded.
    "Antarctica", "Asia", "Europe", "Africa", "Oceania", "Americas",
    "North America", "South America", "Middle East", "Southeast Asia",
    "Central Asia", "East Asia", "West Asia", "North Africa",
    "Sub-Saharan Africa", "Western Europe", "Eastern Europe",
    "Atlantic", "Pacific", "Arctic", "Mediterranean", "Caribbean",
    "Sahara", "Himalayas", "Alps", "Andes", "Rockies",
    # Watermark-style generic captions
    "Reuters", "Associated Press", "AP", "AFP", "Getty",
    "Getty Images", "Xinhua", "News", "Media",
    # Generic "Place" is a Nominatim false-positive magnet (resolves to
    # "Placé, Mayenne, France" and similar). Named squares/places use a
    # longer span — "Place de la Concorde" — which is still allowed.
    "Place",
])

# Additional stopwords when the token is a single word in Title Case.
_SINGLE_WORD_STOPS: frozenset[str] = frozenset(x.lower() for x in [
    "Soldier", "Soldiers", "Troops", "Tank", "Tanks", "Vehicle", "Vehicles",
    "Helicopter", "Plane", "Ship", "Boat", "Weapon",
    "Flag", "Emblem", "Banner", "Uniform",
    "Scene", "View", "Area", "Region", "Country",
    "North", "South", "East", "West",
])


def _candidate_spans(text: str) -> list[str]:
    """Pull plausible proper-noun spans out of free text."""
    if not text or not text.strip():
        return []
    seen: set[str] = set()
    out: list[str] = []
    for m in _SPAN_RE.finditer(text):
        span = m.group(0).strip()
        low = span.lower()
        if low in _STOP_SPANS:
            continue
        # Single words need to be meaningful (not "Beach", "Soldier").
        if " " not in span and low in _SINGLE_WORD_STOPS:
            continue
        # Strip trailing joiner words accidentally captured.
        while span.split() and span.split()[-1].lower() in {"of", "the", "and", "de", "la", "le", "al", "el", "del", "van", "von", "der", "den"}:
            span = " ".join(span.split()[:-1])
        if len(span) < 3 or not span:
            continue
        if span.lower() in seen:
            continue
        seen.add(span.lower())
        out.append(span)
    return out


# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------
@dataclass
class NerCandidate:
    name: str                     # original text span
    resolved_name: str            # Nominatim display name
    lat: float
    lon: float
    country_code: str | None      # ISO alpha-2 from Nominatim
    importance: float             # Nominatim importance [0, 1]
    source: str                   # 'landmark_candidates' | 'reasoning' | 'web_detection' | ...
    confidence: float             # ∈ (0, 1]


# ---------------------------------------------------------------------------
# Resolution. Hits Nominatim's forward endpoint we already rate-limit.
# ---------------------------------------------------------------------------
# Spans shorter than this get skipped (too much noise, poor resolution).
_MIN_SPAN_LEN = 4
# Nominatim importance floor: below this, result is probably a wrong match.
_MIN_IMPORTANCE = 0.30
# Hard cap on how many spans per-source we send to Nominatim, respecting
# the 1 req/s throttle and keeping total pipeline latency bounded.
_MAX_SPANS_PER_SOURCE = 5


def _is_country_level_pin(display_name: str) -> bool:
    """A Nominatim display_name with no ', ' in it is a bare country-level
    pin (e.g. "Antarctica" or "조선민주주의인민공화국"). Pins like these
    place at the country centroid, hundreds of km from any real city — we
    drop them so they never outrank a precise GeoCLIP/landmark candidate.
    """
    if not display_name:
        return True
    return "," not in display_name


def _resolve_span(span: str, country_hint: str | None) -> NerCandidate | None:
    """One-shot Nominatim resolution with country-context bias."""
    hits = geocoding.forward(span)
    if not hits:
        return None

    # Strong preference for a hit inside the hinted country.
    if country_hint:
        hinted = [h for h in hits if (h.get("name", "")).endswith(country_hint)
                  or _looks_like_country(h, country_hint)]
        if hinted:
            hits = hinted

    best = hits[0]
    importance = float(best.get("importance") or 0.0)
    if importance < _MIN_IMPORTANCE:
        return None

    resolved = best.get("name", "")
    # Reject bare continent/country-centroid pins — they add noise, not signal.
    if _is_country_level_pin(resolved):
        return None

    cc = _extract_cc_from_display(resolved)
    return NerCandidate(
        name=span,
        resolved_name=resolved,
        lat=float(best["lat"]),
        lon=float(best["lon"]),
        country_code=cc,
        importance=importance,
        source="",
        confidence=min(1.0, 0.4 + 0.6 * importance),
    )


# Nominatim's display_name is "…, Country" — cheap CC extraction.
# We don't store a CC on the forward result today; a follow-up is to call
# geocoding.reverse on the lat/lon to get the ISO code. For now we try a
# name-suffix match against a short alias table, and otherwise leave cc=None.
_COUNTRY_SUFFIX_TO_CC = {
    "China": "CN", "中国": "CN",
    "Japan": "JP", "日本": "JP",
    "Russia": "RU", "Россия": "RU", "Russian Federation": "RU",
    "United States": "US", "United States of America": "US", "USA": "US",
    "United Kingdom": "GB", "UK": "GB", "England": "GB", "Scotland": "GB",
    "France": "FR", "Germany": "DE", "Spain": "ES", "Italy": "IT",
    "Saudi Arabia": "SA", "المملكة العربية السعودية": "SA",
    "Qatar": "QA", "قطر": "QA",
    "Egypt": "EG", "مصر": "EG",
    "Morocco": "MA", "المغرب": "MA",
    "North Korea": "KP", "조선민주주의인민공화국": "KP",
    "South Korea": "KR", "대한민국": "KR", "Korea, Republic of": "KR",
    "Tanzania": "TZ", "Antarctica": "AQ",
    "Mongolia": "MN", "Монгол Улс": "MN",
    "Libya": "LY", "ليبيا": "LY",
    "Taiwan": "TW", "臺灣": "TW", "台灣": "TW",
    "Hong Kong": "HK", "香港": "HK",
    "Thailand": "TH", "Iran": "IR", "Israel": "IL", "Turkey": "TR",
    "Ukraine": "UA", "Belarus": "BY", "Kazakhstan": "KZ",
    "Brazil": "BR", "Mexico": "MX", "Canada": "CA", "Australia": "AU",
    "New Zealand": "NZ", "India": "IN", "Indonesia": "ID",
    "Philippines": "PH", "Vietnam": "VN", "Malaysia": "MY", "Singapore": "SG",
    "South Africa": "ZA", "Kenya": "KE", "Nigeria": "NG", "Ethiopia": "ET",
}


def _extract_cc_from_display(display: str) -> str | None:
    if not display:
        return None
    # The last comma-separated token in Nominatim's display_name is the country.
    last = display.rsplit(",", 1)[-1].strip()
    if last in _COUNTRY_SUFFIX_TO_CC:
        return _COUNTRY_SUFFIX_TO_CC[last]
    # Try a fuzzy contains match — "Islamic Republic of Iran" → "Iran"
    for name, cc in _COUNTRY_SUFFIX_TO_CC.items():
        if name in last:
            return cc
    return None


def _looks_like_country(hit: dict, cc: str) -> bool:
    name = (hit.get("name") or "").lower()
    cc = (cc or "").lower()
    for k, v in _COUNTRY_SUFFIX_TO_CC.items():
        if v.lower() == cc and k.lower() in name:
            return True
    return False


# ---------------------------------------------------------------------------
# Public API: extract place candidates from a bundle of text sources
# ---------------------------------------------------------------------------
@dataclass
class TextSource:
    label: str            # 'landmark_candidates', 'reasoning', 'web_detection', …
    text: str
    base_confidence: float = 1.0   # scales the final candidate confidence


def extract_candidates(
    sources: Iterable[TextSource],
    country_hint: str | None = None,
    max_total: int = 8,
) -> list[NerCandidate]:
    """Extract and resolve place names from an ordered list of text sources.

    Sources earlier in the list get higher priority: a candidate resolved
    from `landmark_candidates` outranks the same resolved from `reasoning`.
    """
    out: list[NerCandidate] = []
    seen_keys: set[tuple[float, float]] = set()

    for src in sources:
        if len(out) >= max_total:
            break
        if not src.text or not src.text.strip():
            continue
        spans = _candidate_spans(src.text)[: _MAX_SPANS_PER_SOURCE]
        if not spans:
            continue
        log.debug("[ner] %s: %d spans: %s", src.label, len(spans), spans)
        for span in spans:
            if len(out) >= max_total:
                break
            cand = _resolve_span(span, country_hint)
            if cand is None:
                continue
            # Dedup within a tight radius: same latlon rounded to 0.1 degrees.
            key = (round(cand.lat, 1), round(cand.lon, 1))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            cand.source = src.label
            cand.confidence = min(1.0, cand.confidence * src.base_confidence)
            out.append(cand)

    return out


# ---------------------------------------------------------------------------
# Convenience: build the usual bundle of sources from a VisionAnalysis
# ---------------------------------------------------------------------------
def sources_from_vision(vision) -> list[TextSource]:
    srcs: list[TextSource] = []
    if not vision or not vision.ok:
        return srcs
    # NOTE: vision.landmark_candidates is intentionally NOT included here —
    # ranking.py already forward-geocodes those directly as `landmark:*`
    # predictions with full-string Nominatim resolution. Re-parsing them
    # through the NER span regex loses context (splits "Place du Trocadéro"
    # into "Place" which resolves to "Placé, Mayenne, France"). This keeps
    # the two pathways distinct.
    #
    # NER focuses on text sources ranking.py doesn't touch: OCR'd signs,
    # VLM reasoning, scene description, and Web Detection results.

    # OCR'd visible text — place names on signs are high-signal.
    for vt in (vision.visible_text or [])[:8]:
        srcs.append(TextSource(label="visible_text", text=vt,
                               base_confidence=0.85))
    # Gemini reasoning + scene_description — lower trust, free-form.
    if vision.reasoning:
        srcs.append(TextSource(label="reasoning", text=vision.reasoning,
                               base_confidence=0.70))
    if vision.scene_description:
        srcs.append(TextSource(label="scene_description", text=vision.scene_description,
                               base_confidence=0.65))
    return srcs
