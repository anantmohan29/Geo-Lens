"""Pydantic schemas for the investigation API.

Separates verifiable evidence (EXIF GPS, named landmarks with known coords)
from model predictions (GeoCLIP hypotheses) so the ranking service can
weight them differently. This mirrors Section 4 Step 5 of the mission brief.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
class RefinementHints(BaseModel):
    """Optional user-supplied constraints sent with /api/investigate."""
    suspected_country: str | None = None
    suspected_region:  str | None = None
    approximate_lat:   float | None = None
    approximate_lon:   float | None = None
    search_radius_km:  float | None = None
    additional_clues:  str | None = None


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
class ExifMetadata(BaseModel):
    camera_make: str | None = None
    camera_model: str | None = None
    lens_model: str | None = None
    software: str | None = None
    datetime_original: str | None = None
    datetime: str | None = None
    width: int | None = None
    height: int | None = None
    orientation: int | None = None
    gps_lat: float | None = None
    gps_lon: float | None = None
    gps_altitude: float | None = None
    raw_tags_count: int = 0


# ---------------------------------------------------------------------------
# Vision analysis (Gemini)
# ---------------------------------------------------------------------------
class VisionAnalysis(BaseModel):
    """Structured observations from the vision model.

    Observations are evidence; landmark_candidates are hypotheses the vision
    model guessed from visible clues — they are NOT geolocation predictions.
    """
    scene_description: str = ""
    detected_languages: list[str] = Field(default_factory=list)
    visible_text: list[str] = Field(default_factory=list)
    architectural_style: str | None = None
    vegetation: str | None = None
    terrain: str | None = None
    climate_indicators: str | None = None
    vehicle_hints: str | None = None
    landmark_candidates: list[str] = Field(default_factory=list)
    hemisphere_hint: str | None = None
    reasoning: str = ""
    provider: str = "gemini"
    model: str = "gemini-flash-lite-latest"
    ok: bool = True
    error: str | None = None


# ---------------------------------------------------------------------------
# Geolocation predictions
# ---------------------------------------------------------------------------
class GeoPrediction(BaseModel):
    lat: float
    lon: float
    confidence: float      # raw model score, NOT comparable across providers
    provider: str          # "geoclip", "exif", "landmark:<name>", etc.
    rank: int
    place: dict | None = None   # reverse-geocoded {city, state, country, country_code, display_name}


# ---------------------------------------------------------------------------
# Evidence (independently verifiable claims)
# ---------------------------------------------------------------------------
class Evidence(BaseModel):
    kind: Literal["exif_gps", "landmark_match", "vision_observation"]
    label: str              # short human-readable
    detail: str = ""        # longer explanation
    lat: float | None = None
    lon: float | None = None
    confidence: float = 1.0 # 1.0 = verifiable fact, < 1.0 = probabilistic


# ---------------------------------------------------------------------------
# Full investigation record
# ---------------------------------------------------------------------------
class Investigation(BaseModel):
    id: str
    created_at: datetime
    image_url: str                      # served under /api/uploads/<name>
    image_width: int | None = None
    image_height: int | None = None
    metadata: ExifMetadata
    vision: VisionAnalysis
    predictions: list[GeoPrediction]    # ranked, best-first (merged across providers)
    evidence: list[Evidence]
    top_candidate: GeoPrediction | None = None
    refinement: RefinementHints | None = None
    processing_ms: int = 0
    notes: list[str] = Field(default_factory=list)  # user-visible caveats / failures
