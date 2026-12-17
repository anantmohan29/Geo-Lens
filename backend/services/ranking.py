"""Evidence fusion → single ranked candidate list.

Design per Section 4 Step 5 of the mission brief:
- Verifiable evidence (EXIF GPS, named landmarks resolved to known coords)
  is NOT averaged with model confidences — those scores aren't comparable.
- Instead, evidence is promoted into a predictions list with a rank BOOST,
  and we keep the raw provider score alongside for display. The final order
  is: [EXIF GPS if present] → [landmark matches] → [GeoCLIP top-N].
- Duplicate pins (within ~15 km) are collapsed.
- Landmark hypotheses from the vision model are FORWARD-geocoded via
  Nominatim; only those that actually resolve become evidence.
"""
from __future__ import annotations

import logging
import math

from models.schemas import Evidence, ExifMetadata, GeoPrediction, VisionAnalysis
from services import geocoding

log = logging.getLogger("ranking")

LANDMARK_RADIUS_KM = 15.0   # dedup window


def _haversine_km(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    R = 6371.0
    la1, la2 = math.radians(a_lat), math.radians(b_lat)
    dlat = math.radians(b_lat - a_lat)
    dlon = math.radians(b_lon - a_lon)
    h = math.sin(dlat / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlon / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(h)))


def _dedup(preds: list[GeoPrediction]) -> list[GeoPrediction]:
    out: list[GeoPrediction] = []
    for p in preds:
        dup = next((o for o in out if _haversine_km(p.lat, p.lon, o.lat, o.lon) < LANDMARK_RADIUS_KM), None)
        if dup is None:
            out.append(p)
        else:
            # Keep the stronger-provider version; sum nothing.
            if _provider_rank(p.provider) < _provider_rank(dup.provider):
                out.remove(dup)
                out.append(p)
    return out


def _provider_rank(name: str) -> int:
    """Lower = more trusted. Used only for tie-breaking on dedup."""
    if name == "exif":
        return 0
    if name.startswith("landmark:"):
        return 1
    if name == "geoclip":
        return 2
    return 9


def rank(
    exif: ExifMetadata,
    vision: VisionAnalysis,
    geoclip_preds: list[dict],
    top_k: int = 10,
) -> tuple[list[GeoPrediction], list[Evidence]]:
    """Return (ranked predictions, evidence list).

    Both are ordered best-first. `evidence` is for the UI's "Supporting
    evidence" panel; it is a superset of the verifiable claims used to
    boost rankings (plus vision observations that didn't produce coords).
    """
    evidence: list[Evidence] = []
    predictions: list[GeoPrediction] = []

    # --- 1. EXIF GPS (strongest signal, but could be forged) ---
    if exif.gps_lat is not None and exif.gps_lon is not None:
        place = geocoding.reverse(round(exif.gps_lat, 4), round(exif.gps_lon, 4))
        predictions.append(GeoPrediction(
            lat=exif.gps_lat, lon=exif.gps_lon,
            confidence=1.0, provider="exif", rank=0, place=place,
        ))
        evidence.append(Evidence(
            kind="exif_gps",
            label=f"EXIF GPS: {exif.gps_lat:.5f}, {exif.gps_lon:.5f}",
            detail="Camera-embedded GPS coordinates. Trusted but spoofable.",
            lat=exif.gps_lat, lon=exif.gps_lon, confidence=1.0,
        ))

    # --- 2. Landmark hypotheses from vision → forward geocode ---
    if vision.ok and vision.landmark_candidates:
        for name in vision.landmark_candidates[:3]:  # keep Nominatim load low
            hits = geocoding.forward(name)
            if not hits:
                evidence.append(Evidence(
                    kind="vision_observation",
                    label=f"Landmark hypothesis: {name}",
                    detail="Vision model suggested this landmark, but no geocoding match was found.",
                    confidence=0.3,
                ))
                continue
            best = hits[0]
            predictions.append(GeoPrediction(
                lat=best["lat"], lon=best["lon"],
                confidence=min(1.0, 0.5 + 0.5 * best.get("importance", 0.0)),
                provider=f"landmark:{name}",
                rank=len(predictions),
                place=geocoding.reverse(round(best["lat"], 4), round(best["lon"], 4)),
            ))
            evidence.append(Evidence(
                kind="landmark_match",
                label=f"Landmark resolved: {name}",
                detail=best["name"],
                lat=best["lat"], lon=best["lon"],
                confidence=min(1.0, 0.5 + 0.5 * best.get("importance", 0.0)),
            ))

    # --- 3. GeoCLIP model predictions (keep raw confidence, don't mix with above) ---
    for i, p in enumerate(geoclip_preds):
        predictions.append(GeoPrediction(
            lat=p["lat"], lon=p["lon"],
            confidence=p["confidence"],
            provider="geoclip",
            rank=1000 + i,     # sort-tail so trusted signals stay on top
        ))

    # --- 4. Dedup and reverse-geocode the top predictions only (rate limit) ---
    predictions = _dedup(predictions)
    predictions.sort(key=lambda x: (x.rank, -x.confidence))
    for i, p in enumerate(predictions[:top_k]):
        if p.place is None:
            p.place = geocoding.reverse(round(p.lat, 4), round(p.lon, 4))
        p.rank = i

    # --- 5. Collect remaining vision observations as supporting evidence ---
    if vision.ok:
        for field, label in [
            ("architectural_style", "Architecture"),
            ("vegetation", "Vegetation"),
            ("terrain", "Terrain"),
            ("climate_indicators", "Climate"),
            ("vehicle_hints", "Vehicles / traffic"),
            ("hemisphere_hint", "Hemisphere"),
        ]:
            v = getattr(vision, field, None)
            if v:
                evidence.append(Evidence(
                    kind="vision_observation",
                    label=label,
                    detail=str(v),
                    confidence=0.5,
                ))
        for lang in vision.detected_languages[:3]:
            evidence.append(Evidence(
                kind="vision_observation",
                label=f"Detected language: {lang}",
                detail="Language cues from visible text",
                confidence=0.5,
            ))
        for text in vision.visible_text[:5]:
            evidence.append(Evidence(
                kind="vision_observation",
                label="Visible text (OCR)",
                detail=text,
                confidence=0.6,
            ))

    return predictions[:top_k], evidence
