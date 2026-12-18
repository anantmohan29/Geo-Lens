"""FastAPI backend for GeoLens.

Endpoints:
  POST /api/investigate     → full pipeline (metadata + vision + geoclip + ranking)
  POST /api/share           → EXPLICIT opt-in upload to anonymous public host
  GET  /api/reverse         → reverse geocode
  GET  /api/uploads/<name>  → serve a stored image
  GET  /api/health          → readiness
  GET  /api/providers       → which models are active

Investigation storage is deferred to Phase F (SQLite); for now we return
the full investigation record in the HTTP response and keep the uploaded
image under backend/uploads/ so the frontend can display it.
"""
from __future__ import annotations

import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # make `models`/`services` importable without a package

load_dotenv(HERE / ".env")

from models.schemas import (  # noqa: E402
    Evidence,
    ExifMetadata,
    GeoPrediction,
    Investigation,
    RefinementHints,
    VisionAnalysis,
)
from services import (  # noqa: E402
    geocoding, geolocation, local_lookup, metadata, ner, osint, ranking, reranker,
    script_detector, streetclip, tineye, vision_gemini, vision_ollama,
    vision_ocr, web_detection, yandex_ris,
)
from storage import db  # noqa: E402

RERANKER_ENABLED        = os.environ.get("GEOLENS_RERANKER",        "1") != "0"
OCR_FALLBACK_ENABLED    = os.environ.get("GEOLENS_OCR_FALLBACK",    "1") != "0"
NER_ENABLED             = os.environ.get("GEOLENS_NER",             "1") != "0"
WEB_DETECTION_ENABLED   = os.environ.get("GEOLENS_WEB_DETECTION",   "1") != "0"
OLLAMA_COEQUAL_ENABLED  = os.environ.get("GEOLENS_OLLAMA_COEQUAL",  "1") != "0"
OLLAMA_FALLBACK_ENABLED = os.environ.get("GEOLENS_OLLAMA_FALLBACK", "1") != "0"
STREETCLIP_ENABLED      = os.environ.get("GEOLENS_STREETCLIP",      "1") != "0"
SCRIPT_DETECTOR_ENABLED = os.environ.get("GEOLENS_SCRIPT_DETECTOR", "1") != "0"
TINEYE_ENABLED          = os.environ.get("GEOLENS_TINEYE",          "1") != "0"
YANDEX_RIS_ENABLED      = os.environ.get("GEOLENS_YANDEX_RIS",      "1") != "0"
LOCAL_LOOKUP_ENABLED    = os.environ.get("GEOLENS_LOCAL_LOOKUP",    "1") != "0"
# StreetCLIP firing thresholds — tightened after a sample-set regression
# where neighbouring-country classes peaked at 30–50 % on generic landscape
# photos. Require a higher top-1 mass AND a margin over top-2 so flat-ish
# distributions are filtered rather than committing to the plurality.
STREETCLIP_MIN_TOP1 = float(os.environ.get("STREETCLIP_MIN_TOP1", "0.15"))
STREETCLIP_MIN_MARGIN = float(os.environ.get("STREETCLIP_MIN_MARGIN", "0.05"))
STREETCLIP_SATURATION = float(os.environ.get("STREETCLIP_SATURATION", "0.75"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger("main")

UPLOAD_DIR = HERE / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="GeoLens", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Lifespan: warm up GeoCLIP so first request isn't a 60s wait
# ---------------------------------------------------------------------------
@app.on_event("startup")
def _warmup():
    log.info("Initializing SQLite store…")
    db.init()
    log.info("Warming up GeoCLIP…")
    try:
        geolocation.get_provider("geoclip")._ensure_loaded()
        log.info("GeoCLIP ready.")
    except Exception as e:
        log.exception("GeoCLIP warm-up failed: %s", e)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"ok": True, "gemini_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip())}


@app.get("/api/providers")
def providers():
    vision_providers: list[str] = []
    if os.environ.get("GEMINI_API_KEY"):
        vision_providers.append("gemini")
    if (OLLAMA_COEQUAL_ENABLED or OLLAMA_FALLBACK_ENABLED) and vision_ollama.available():
        tag = "ollama-coequal" if OLLAMA_COEQUAL_ENABLED else "ollama-fallback"
        vision_providers.append(f"{tag}:{vision_ollama.MODEL}")
    geolocation_providers = list(geolocation.active_providers())
    if STREETCLIP_ENABLED and streetclip.available():
        geolocation_providers.append("streetclip")
    reverse_image = []
    if TINEYE_ENABLED and tineye.available():
        reverse_image.append("tineye")
    if YANDEX_RIS_ENABLED and yandex_ris.available():
        reverse_image.append("yandex_ris")
    if LOCAL_LOOKUP_ENABLED and local_lookup.available():
        reverse_image.append("local_lookup")
    return {
        "geolocation":   geolocation_providers,
        "vision":        vision_providers,
        "geocoding":     ["nominatim-self-hosted" if os.environ.get("NOMINATIM_URL") else "nominatim"],
        "osint":         [h for h, _ in osint.HOSTS],
        "ner":           ["regex+nominatim"] if NER_ENABLED else [],
        "web_detection": (["google_cloud_vision"]
                          if WEB_DETECTION_ENABLED and web_detection.available()
                          else []),
        "reverse_image": reverse_image,
        "script_detector": SCRIPT_DETECTOR_ENABLED,
    }


@app.get("/api/reverse")
def reverse(lat: float, lon: float):
    return geocoding.reverse(round(lat, 4), round(lon, 4))


@app.get("/api/uploads/{name}")
def uploaded(name: str):
    path = UPLOAD_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path)


@app.post("/api/share")
async def share(image: UploadFile = File(...)):
    """EXPLICIT opt-in. The frontend must only call this when the user asks."""
    payload = await image.read()
    result = osint.share(
        payload=payload,
        filename=image.filename or "upload.jpg",
        mime=image.content_type or "image/jpeg",
    )
    if "url" not in result:
        return JSONResponse(result, status_code=502)
    result["reverse_search"] = osint.reverse_search_urls(result["url"])
    return result


@app.post("/api/investigate", response_model=Investigation)
async def investigate(
    image: UploadFile = File(...),
    top_k: int = Form(10),
    suspected_country: str | None = Form(None),
    suspected_region:  str | None = Form(None),
    approximate_lat:   float | None = Form(None),
    approximate_lon:   float | None = Form(None),
    search_radius_km:  float | None = Form(None),
    additional_clues:  str | None = Form(None),
):
    t0 = time.perf_counter()
    payload = await image.read()
    if not payload:
        raise HTTPException(status_code=400, detail="empty upload")

    # Normalise to JPEG for storage + GeoCLIP (handles PNG/HEIC/etc if PIL can).
    try:
        from io import BytesIO
        pil = Image.open(BytesIO(payload)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"invalid image: {e}")

    inv_id = uuid.uuid4().hex
    saved_name = f"{inv_id}.jpg"
    saved_path = UPLOAD_DIR / saved_name
    pil.save(saved_path, "JPEG", quality=90)

    # Re-read normalised bytes so every service sees the same thing.
    with open(saved_path, "rb") as fh:
        norm_bytes = fh.read()

    notes: list[str] = []
    extra_rerank_evidence: list[reranker.EvidenceItem] = []

    # --- metadata (pyexiftool → Pillow fallback, c2pa claims when present) ---
    md = metadata.extract(payload, filename_hint=getattr(image, "filename", None))
    exif = ExifMetadata(
        camera_make=md.make,
        camera_model=md.model,
        lens_model=md.lens,
        software=md.software,
        datetime_original=md.created_at,
        datetime=md.created_at,
        width=md.width,
        height=md.height,
        orientation=md.orientation,
        gps_lat=md.lat,
        gps_lon=md.lon,
        gps_altitude=md.altitude,
        raw_tags_count=len(md.raw),
    )
    if md.warnings:
        notes.extend(f"Metadata: {w}" for w in md.warnings)
    if md.c2pa_claims:
        for claim in md.c2pa_claims:
            extra_rerank_evidence.append(reranker.EvidenceItem(
                source="c2pa",
                distribution={},
                label=f"c2pa: {claim.get('claim_generator') or claim.get('id', '?')}",
                detail=(f"issuer={claim.get('signature_issuer')} "
                        f"assertions={claim.get('assertions')}"),
                confidence=0.9,
            ))

    # --- vision: Gemini + Ollama run co-equally (parallel threads).
    # When both succeed their outputs are merged; when one fails the other
    # stands alone. OCR is still a last-resort if both fail.
    def _merge_vision(primary, secondary):
        """Union visible_text and detected_languages across both VLMs;
        prefer primary's structured fields (scene, terrain, etc.) since
        Gemini tends to be richer there, but fall back to secondary when
        primary's field is empty."""
        merged = primary.model_copy()
        seen_text = {t.strip().lower() for t in (merged.visible_text or []) if t.strip()}
        for t in (secondary.visible_text or []):
            if t and t.strip().lower() not in seen_text:
                merged.visible_text.append(t)
                seen_text.add(t.strip().lower())
        seen_lang = {l.strip().lower() for l in (merged.detected_languages or []) if l.strip()}
        for l in (secondary.detected_languages or []):
            if l and l.strip().lower() not in seen_lang:
                merged.detected_languages.append(l)
                seen_lang.add(l.strip().lower())
        seen_lm = {m.strip().lower() for m in (merged.landmark_candidates or []) if m.strip()}
        for m in (secondary.landmark_candidates or []):
            if m and m.strip().lower() not in seen_lm:
                merged.landmark_candidates.append(m)
                seen_lm.add(m.strip().lower())
        for attr in ("architectural_style", "vegetation", "terrain",
                     "climate_indicators", "vehicle_hints", "hemisphere_hint"):
            if not getattr(merged, attr, None) and getattr(secondary, attr, None):
                setattr(merged, attr, getattr(secondary, attr))
        if secondary.reasoning:
            merged.reasoning = (merged.reasoning + "\n\n[ollama] " + secondary.reasoning).strip()
        merged.provider = f"{primary.provider}+{secondary.provider}"
        return merged

    from concurrent.futures import ThreadPoolExecutor
    futures: dict[str, object] = {}
    with ThreadPoolExecutor(max_workers=2) as _ex:
        if os.environ.get("GEMINI_API_KEY"):
            futures["gemini"] = _ex.submit(vision_gemini.analyze, norm_bytes, "image/jpeg")
        if OLLAMA_COEQUAL_ENABLED and vision_ollama.available():
            futures["ollama"] = _ex.submit(vision_ollama.analyze, norm_bytes, "image/jpeg")
        results: dict[str, object] = {}
        for name, fut in futures.items():
            try:
                results[name] = fut.result(timeout=180)
            except Exception as e:
                notes.append(f"{name} vision crashed: {e}")
                results[name] = None

    gem = results.get("gemini")
    oll = results.get("ollama")
    if gem and getattr(gem, "ok", False) and oll and getattr(oll, "ok", False):
        vision = _merge_vision(gem, oll)
        notes.append(
            f"Vision co-equal: Gemini + Ollama merged "
            f"({len(vision.visible_text)} text lines, "
            f"languages: {', '.join(vision.detected_languages) or '(none)'})."
        )
    elif gem and getattr(gem, "ok", False):
        vision = gem
    elif oll and getattr(oll, "ok", False):
        vision = oll
        notes.append(f"Gemini failed; Ollama {vision_ollama.MODEL} covered.")
    else:
        # Fall back to ollama-as-fallback if co-equal was disabled and Gemini failed
        vision = gem if gem else (oll if oll else None)
        if vision is None:
            # Nothing ran — fabricate a failed-vision stub so OCR fallback can fire
            vision = VisionAnalysis(ok=False, error="no vision provider available",
                                    provider="none", model="none")
        if not vision.ok and OLLAMA_FALLBACK_ENABLED and not OLLAMA_COEQUAL_ENABLED \
                and vision_ollama.available():
            ollama_result = vision_ollama.analyze(norm_bytes, mime="image/jpeg")
            if ollama_result.ok:
                vision = ollama_result
                notes.append(f"Ollama {vision_ollama.MODEL} covered: "
                             f"{len(vision.visible_text)} text line(s).")
            else:
                notes.append(f"Ollama fallback also failed: {ollama_result.error}")

    if not vision.ok and OCR_FALLBACK_ENABLED:
        notes.append("All VLM providers failed; using OCR last-resort fallback.")
        fallback = vision_ocr.analyze(norm_bytes, mime="image/jpeg")
        if fallback.ok:
            vision = fallback
            notes.append(
                f"OCR fallback found {len(vision.visible_text)} text line(s), "
                f"languages: {', '.join(vision.detected_languages) or '(none)'}."
            )
        else:
            notes.append(f"OCR fallback also failed: {fallback.error}")
    elif not vision.ok:
        notes.append(f"Vision analysis unavailable: {vision.error}")

    # --- geoclip ---
    try:
        geoclip_preds = geolocation.get_provider("geoclip").predict(norm_bytes, top_k=25)
    except Exception as e:
        log.exception("GeoCLIP failed")
        geoclip_preds = []
        notes.append(f"GeoCLIP prediction failed: {e}")

    # --- Web Detection (optional, key-gated OSINT signal) ---
    # Produces a text blob (bestGuessLabels + webEntities + page titles)
    # that NER mines for additional place-name candidates. No-op when
    # GOOGLE_VISION_API_KEY is unset — pipeline keeps working as before.
    wd_result = None
    if WEB_DETECTION_ENABLED and web_detection.available():
        wd_result = web_detection.analyze(norm_bytes)
        if wd_result.ok:
            notes.append(
                f"Web Detection: {len(wd_result.best_guess_labels)} best-guess "
                f"label(s), {len(wd_result.web_entities)} entity/entities, "
                f"{len(wd_result.page_titles)} page title(s)."
            )
        else:
            notes.append(f"Web Detection unavailable: {wd_result.error}")

    # --- NER: pull place-name candidates out of free-text signals ---
    # Country hint derived from a cheap pre-fusion over watermark/emblem/
    # language evidence only (fast, no need for GeoCLIP aggregation).
    ner_candidates: list[ner.NerCandidate] = []
    if NER_ENABLED and vision.ok:
        country_hint_pair = reranker.cheap_country_hint(vision)
        country_hint = country_hint_pair[0] if country_hint_pair else None
        sources = ner.sources_from_vision(vision)
        if wd_result and wd_result.ok and wd_result.text_blob:
            # Web Detection text is highest-trust free text we have access
            # to (it IS a reverse-image match with a place label), so insert
            # it at the front of the source list with full base confidence.
            sources.insert(0, ner.TextSource(
                label="web_detection", text=wd_result.text_blob,
                base_confidence=1.0,
            ))
        try:
            ner_candidates = ner.extract_candidates(sources, country_hint=country_hint)
        except Exception as e:
            log.exception("NER extraction failed")
            notes.append(f"NER failed: {e}")
            ner_candidates = []
        if ner_candidates:
            notes.append(
                f"NER: {len(ner_candidates)} place candidate(s) resolved — "
                + ", ".join(f"{c.name}→{c.country_code or '??'}" for c in ner_candidates[:5])
            )
        # NB: NER evidence for the re-ranker is only built AFTER we know
        # which NER candidates are GeoCLIP-confirmed (see injection block
        # below). An unconfirmed NER candidate (e.g. Nominatim picking
        # "Saint Petersburg, Florida" when the image is actually a Russian
        # landmark) must NOT contribute a country-prior vote, because its
        # resolution is the suspect step.

    # --- ranking / evidence fusion ---
    # Pass wider_k=25 so the re-ranker has a long tail of GeoCLIP candidates
    # to pick from when evidence points to a country the visual model missed
    # (e.g. PRC-flag image where GeoCLIP's own top-10 is all in Europe).
    wider_k = max(25, top_k * 2)
    predictions, evidence = ranking.rank(exif, vision, geoclip_preds, top_k=wider_k)

    # --- Inject NER predictions ---
    # Promotion rule: an NER pin is promoted ABOVE the GeoCLIP tier when
    # there's an INDEPENDENT cross-signal that its country is correct.
    # Two acceptable confirmations:
    #   (A) Visual confirmation — a GeoCLIP neighbour of the same country
    #       within NER_PROMOTION_RADIUS_KM.
    #   (B) Evidence confirmation — the cheap-fusion country hint (over
    #       watermark + emblem + language priors ONLY, no GeoCLIP mass)
    #       agrees with NER's country. This path matters for scenes where
    #       GeoCLIP mis-localises to a neighbouring country but the visible
    #       textual / emblem cues plainly state the correct one.
    # If neither fires the NER pin stays below GeoCLIP as a dim alternate.
    NER_PROMOTION_RADIUS_KM = 150.0
    if ner_candidates:
        from services.ranking import _haversine_km as _hv

        hint_cc = country_hint if NER_ENABLED else None  # from cheap_country_hint

        def _confirmed_by_geoclip(nc) -> bool:
            if not nc.country_code:
                return False
            for p in predictions:
                if p.provider != "geoclip":
                    continue
                pl = p.place or {}
                if (pl.get("country_code") or "").upper() != nc.country_code:
                    continue
                if _hv(nc.lat, nc.lon, p.lat, p.lon) <= NER_PROMOTION_RADIUS_KM:
                    return True
            return False

        def _confirmed_by_evidence(nc) -> bool:
            # Agreement between NER's resolved country and the pre-fusion
            # hint derived from watermark / emblem / language signals.
            return bool(hint_cc and nc.country_code and nc.country_code == hint_cc)

        for nc in ner_candidates:
            confirmed_visual   = _confirmed_by_geoclip(nc)
            confirmed_evidence = _confirmed_by_evidence(nc)
            confirmed = confirmed_visual or confirmed_evidence
            # NB: `ranking.rank` has already renumbered its own output to
            # ranks 0..N, so to place NER ABOVE GeoCLIP we need a rank
            # below 0, and to place it BELOW GeoCLIP we need a rank above
            # any GeoCLIP's (which is at most ~25). Historical values of
            # 500 / 1500 both landed BELOW every GeoCLIP after the
            # renumber — the "confirmed" branch was silently broken.
            rank = -1 if confirmed else 999_999
            predictions.append(GeoPrediction(
                lat=nc.lat, lon=nc.lon,
                confidence=nc.confidence,
                provider=f"ner:{nc.source}",
                rank=rank,
                place={
                    "country_code": nc.country_code or "",
                    "display_name": nc.resolved_name,
                },
            ))
            if confirmed_visual:
                confirmation_tag = "GeoCLIP-confirmed"
            elif confirmed_evidence:
                confirmation_tag = "evidence-confirmed"
            else:
                confirmation_tag = "unconfirmed"
            evidence.append(Evidence(
                kind="landmark_match",
                label=f"Place extracted: {nc.name}",
                detail=(f"{nc.resolved_name} (NER from {nc.source}, "
                        f"Nominatim importance {nc.importance:.2f}, "
                        f"{confirmation_tag})"),
                lat=nc.lat, lon=nc.lon,
                confidence=nc.confidence,
            ))
            if confirmed and nc.country_code:
                extra_rerank_evidence.append(reranker.EvidenceItem(
                    source="ner",
                    distribution={nc.country_code: 1.0},
                    confidence=nc.confidence,
                    label=f"Place: {nc.name}",
                    detail=(f"resolved via Nominatim → {nc.resolved_name} "
                            f"(importance {nc.importance:.2f}, "
                            f"src: {nc.source}, GeoCLIP-confirmed)"),
                ))
        # Re-sort so NER slots in correctly.
        predictions.sort(key=lambda x: (x.rank, -x.confidence))
        for i, p in enumerate(predictions):
            p.rank = i

    # --- StreetCLIP: second visual provider as a zero-shot country classifier ---
    # Tightened thresholds vs. the first pass: top-1 must clear STREETCLIP_MIN_TOP1
    # (default 15%) AND beat top-2 by STREETCLIP_MIN_MARGIN (default 5%).
    # Saturation point lifted to 75%, so a 47% peak maps to 0.63 confidence
    # rather than ~0.94 (the earlier setting over-counted ambiguous top-1s).
    if STREETCLIP_ENABLED and streetclip.available():
        try:
            sc_dist = streetclip.predict_country_distribution(norm_bytes, top_k=15)
            sc_top1 = streetclip.confidence_from_distribution(sc_dist)
            sc_top_cc = max(sc_dist, key=sc_dist.get) if sc_dist else None
            sc_sorted = sorted(sc_dist.values(), reverse=True) if sc_dist else []
            sc_top2 = sc_sorted[1] if len(sc_sorted) > 1 else 0.0
            sc_margin = sc_top1 - sc_top2
            notes.append(
                f"StreetCLIP: top={sc_top_cc or '-'} ({sc_top1:.0%}, margin {sc_margin:.0%})"
            )
            if (sc_dist
                and sc_top1 >= STREETCLIP_MIN_TOP1
                and sc_margin >= STREETCLIP_MIN_MARGIN):
                extra_rerank_evidence.append(reranker.EvidenceItem(
                    source="streetclip",
                    distribution=sc_dist,
                    confidence=min(1.0, sc_top1 / STREETCLIP_SATURATION),
                    label=f"StreetCLIP: {sc_top_cc} ({sc_top1:.0%})",
                    detail=(f"Zero-shot CLIP country classification "
                            f"(Street View trained; margin {sc_margin:.0%})."),
                ))
            else:
                notes.append(
                    f"StreetCLIP gated (top1<{STREETCLIP_MIN_TOP1:.0%} or "
                    f"margin<{STREETCLIP_MIN_MARGIN:.0%})"
                )
        except Exception as e:
            log.exception("StreetCLIP failed")
            notes.append(f"StreetCLIP failed: {e}")

    # --- Script detector: Unicode-range inspection on OCR output ---
    # Fires on pathognomonic script combinations that narrow country
    # strongly (minority-script + majority-script mixes, in particular).
    # A hit contributes a country prior with high confidence; the Bayesian
    # re-ranker fuses it with StreetCLIP / NER votes rather than overriding.
    if SCRIPT_DETECTOR_ENABLED and vision.ok:
        try:
            se = script_detector.detect(
                visible_text=vision.visible_text,
                scene_description=vision.scene_description or "",
                reasoning=vision.reasoning or "",
            )
            if se is not None:
                top_cc = max(se.distribution, key=se.distribution.get)
                notes.append(
                    f"Script: {se.label} → {top_cc} ({se.distribution[top_cc]:.0%})"
                )
                extra_rerank_evidence.append(reranker.EvidenceItem(
                    source="script",
                    distribution=dict(se.distribution),
                    confidence=se.confidence,
                    label=f"Script: {se.label}",
                    detail=se.detail,
                ))
        except Exception as e:
            log.exception("Script detector failed")
            notes.append(f"Script detector failed: {e}")

    # --- TinEye reverse-image lookup (country via match-page TLDs) ---
    # Only fires when GEOLENS_TINEYE=1 AND a paid API key is set. No-op
    # otherwise — TinEye has no free tier.
    if TINEYE_ENABLED and tineye.available():
        try:
            te = tineye.lookup(norm_bytes)
            if te.ok and te.inferred_countries:
                top_cc_te = max(te.inferred_countries, key=te.inferred_countries.get)
                top_p_te = te.inferred_countries[top_cc_te]
                notes.append(
                    f"TinEye: {len(te.matches)} hits, top={top_cc_te} ({top_p_te:.0%})"
                )
                extra_rerank_evidence.append(reranker.EvidenceItem(
                    source="tineye",
                    distribution=dict(te.inferred_countries),
                    confidence=min(1.0, len(te.matches) / 10.0),
                    label=f"TinEye: {top_cc_te} ({top_p_te:.0%}, {len(te.matches)} hits)",
                    detail=(f"Reverse-image lookup — "
                            f"{len(te.matches)} domain-attributed matches."),
                ))
            elif te.ok:
                notes.append(f"TinEye: {len(te.matches)} hits, no TLD-attributable domains")
            else:
                notes.append(f"TinEye failed: {te.error}")
        except Exception as e:
            log.exception("TinEye lookup failed")
            notes.append(f"TinEye failed: {e}")

    # --- Yandex Images reverse-image lookup (headless Chromium, free) ---
    # Uses async_playwright under the hood (alookup) to co-exist with
    # FastAPI's event loop. Returns match-page URLs + TLD-inferred country
    # distribution. Guarded by available() — module falls back cleanly when
    # playwright/chromium are missing, so no-op on hosts that haven't run
    # `playwright install`. Captcha responses surface as ok=False
    # error="captcha" (NOT retried).
    if YANDEX_RIS_ENABLED and yandex_ris.available():
        try:
            yr = await yandex_ris.alookup(norm_bytes)
            if yr.ok and yr.inferred_countries:
                top_cc_yr = max(yr.inferred_countries, key=yr.inferred_countries.get)
                top_p_yr = yr.inferred_countries[top_cc_yr]
                notes.append(
                    f"Yandex RIS: {len(yr.matches)} hits, "
                    f"top={top_cc_yr} ({top_p_yr:.0%})"
                )
                extra_rerank_evidence.append(reranker.EvidenceItem(
                    source="yandex_ris",
                    distribution=dict(yr.inferred_countries),
                    confidence=min(1.0, len(yr.matches) / 10.0),
                    label=(f"Yandex RIS: {top_cc_yr} "
                           f"({top_p_yr:.0%}, {len(yr.matches)} hits)"),
                    detail=("Reverse-image lookup via Yandex "
                            "(headless Chromium, TLD-inferred countries)."),
                ))
            elif yr.ok:
                notes.append(
                    f"Yandex RIS: {len(yr.matches)} hits, "
                    "no TLD-attributable domains"
                )
            else:
                notes.append(f"Yandex RIS failed: {yr.error}")
        except Exception as e:
            log.exception("Yandex RIS lookup failed")
            notes.append(f"Yandex RIS failed: {e}")

    # --- Local landmark lookup (CLIP + FAISS over GLDv2) ---
    # Self-hosted reverse-image: OpenCLIP ViT-L/14 encodes the query image,
    # FAISS retrieves the top-K nearest GLDv2 classes. Each hit carries a
    # pre-resolved (lat, lon, country_code), so we get both a country prior
    # (cos_sim-weighted) and, when confidence is high, a landmark:* pin.
    # Guarded by available() so the pipeline still works before the index
    # is built (set GEOLENS_LOCAL_LOOKUP=0 to force-disable).
    if LOCAL_LOOKUP_ENABLED and local_lookup.available():
        try:
            lr = local_lookup.lookup(norm_bytes, top_k=10)
            if lr.ok and lr.inferred_countries:
                top_cc_ll = max(lr.inferred_countries, key=lr.inferred_countries.get)
                top_p_ll = lr.inferred_countries[top_cc_ll]
                m0 = lr.matches[0] if lr.matches else None
                top_match_cc = (m0.get("country_code") or "").upper() if m0 else ""
                top_cos = float(m0.get("cos_sim") or 0.0) if m0 else 0.0
                second_cos = (float(lr.matches[1].get("cos_sim") or 0.0)
                              if len(lr.matches) > 1 else 0.0)
                cos_margin = top_cos - second_cos
                notes.append(
                    f"Local lookup: {len(lr.matches)} hits, "
                    f"top_cc={top_cc_ll} ({top_p_ll:.0%}) entity={lr.top_entity or '-'} "
                    f"(cos={top_cos:.2f}, margin={cos_margin:.3f}, "
                    f"entity_cc={top_match_cc or '-'})"
                )
                # Gate the EvidenceItem on the same margin criteria as the
                # landmark-pin. Without this, local_lookup's country-prior
                # vote fires on low-margin kNN hits (where the top class only
                # weakly resembles anything in the index) and drags the
                # Bayesian re-ranker toward wrong countries even though no
                # pin is injected. The country-accuracy regressed by two
                # images on a text/scene-heavy sample set until this gate
                # was added. The notes line above stays out of the gate so
                # the debug trail still shows what was seen.
                if top_cos >= 0.50 and cos_margin >= 0.05:
                    extra_rerank_evidence.append(reranker.EvidenceItem(
                        source="local_lookup",
                        distribution=dict(lr.inferred_countries),
                        confidence=float(top_p_ll),
                        label=f"Local landmark: {lr.top_entity or top_cc_ll} ({top_p_ll:.0%})",
                        detail=f"CLIP+FAISS kNN over GLDv2 ({len(lr.matches)} neighbours).",
                    ))
                else:
                    notes.append(
                        f"Local lookup: evidence suppressed "
                        f"(top_cos={top_cos:.2f}, margin={cos_margin:.3f} below guard)"
                    )
                # Landmark-pin injection: only fire when all four hold —
                #   (a) top match's country agrees with the inferred-top country
                #   (b) top cos_sim ≥ 0.50 (absolute confidence floor)
                #   (c) top_cos - second_cos ≥ 0.05 (margin over the runner-up)
                #   (d) coords present on the top match
                # The agreement check (a) catches the "one strong wrong-country
                # match + many weaker right-country matches" case. The margin
                # check (c) catches semantic-lookalike-near-tie cases — two
                # famous sites in the same country that look near-identical to
                # CLIP but sit hundreds of kilometres apart; the top-1 pin can
                # be correct-country but wrong-instance, flipping top-1 median
                # error by orders of magnitude without this guard.
                if (m0 is not None
                        and top_cos >= 0.50
                        and cos_margin >= 0.05
                        and top_match_cc and top_match_cc == top_cc_ll
                        and m0.get("lat") is not None and m0.get("lon") is not None):
                    predictions.append(GeoPrediction(
                        lat=float(m0["lat"]), lon=float(m0["lon"]),
                        confidence=float(top_cos),
                        provider=f"landmark:{m0['class_name']}",
                        rank=-1,
                        place={
                            "country_code": top_match_cc,
                            "display_name": m0["class_name"],
                        },
                    ))
                    predictions.sort(key=lambda x: (x.rank, -x.confidence))
                    for i, p in enumerate(predictions):
                        p.rank = i
            elif lr.ok:
                notes.append("Local lookup: no matches above threshold")
            else:
                notes.append(f"Local lookup failed: {lr.error}")
        except Exception as e:
            log.exception("Local lookup failed")
            notes.append(f"Local lookup failed: {e}")

    # --- Bayesian re-ranker: country prior from language / watermark / emblem / NER ---
    rerank_info: dict | None = None
    if RERANKER_ENABLED and predictions:
        try:
            rr = reranker.rerank(predictions, vision,
                                 extra_evidence=extra_rerank_evidence or None)
            predictions = rr.predictions[:top_k]
            for i, p in enumerate(predictions):
                p.rank = i
            if rr.evidence:
                for ev in rr.evidence:
                    top_c = max(ev.distribution, key=ev.distribution.get)
                    evidence.append(Evidence(
                        kind="vision_observation",
                        label=ev.label,
                        detail=f"{ev.detail} → prior top: {top_c} ({ev.distribution[top_c]:.2f})",
                        confidence=ev.confidence,
                    ))
            rerank_info = {
                "evidence_count": len(rr.evidence),
                "top_country_before": rr.top_country_before,
                "top_country_after":  rr.top_country_after,
                "visible_top_before": rr.visible_top_before,
                "visible_top_after":  rr.visible_top_after,
                "gate_passed": rr.gate_passed,
                "note": rr.note,
            }
            if rr.evidence:
                notes.append(f"Re-ranker: {rr.note}.")
        except Exception as e:
            log.exception("Re-ranker failed, keeping baseline order")
            notes.append(f"Re-ranker failed: {e}")
    if len(predictions) > top_k:
        predictions = predictions[:top_k]

    refinement = RefinementHints(
        suspected_country=suspected_country,
        suspected_region=suspected_region,
        approximate_lat=approximate_lat,
        approximate_lon=approximate_lon,
        search_radius_km=search_radius_km,
        additional_clues=additional_clues,
    ) if any([suspected_country, suspected_region, approximate_lat, approximate_lon,
             search_radius_km, additional_clues]) else None

    # Simple refinement: if user gave an approximate center + radius, we
    # down-rank predictions outside that circle (they aren't dropped, just
    # pushed to the bottom with a note). Evidence is preserved.
    if refinement and refinement.approximate_lat is not None \
            and refinement.approximate_lon is not None \
            and refinement.search_radius_km:
        lat0, lon0, r = refinement.approximate_lat, refinement.approximate_lon, refinement.search_radius_km
        from services.ranking import _haversine_km as hv
        for p in predictions:
            if hv(p.lat, p.lon, lat0, lon0) > r:
                p.rank += 10_000
        predictions.sort(key=lambda x: (x.rank, -x.confidence))
        for i, p in enumerate(predictions):
            p.rank = i
        notes.append(f"Predictions outside {r} km of ({lat0:.3f}, {lon0:.3f}) down-ranked.")

    inv = Investigation(
        id=inv_id,
        created_at=datetime.now(timezone.utc),
        image_url=f"/api/uploads/{saved_name}",
        image_width=pil.width,
        image_height=pil.height,
        metadata=exif,
        vision=vision,
        predictions=predictions,
        evidence=evidence,
        top_candidate=predictions[0] if predictions else None,
        refinement=refinement,
        processing_ms=int((time.perf_counter() - t0) * 1000),
        notes=notes,
    )
    try:
        db.save(inv)
    except Exception as e:
        log.exception("Failed to persist investigation %s: %s", inv_id, e)
        inv.notes.append(f"Server-side history save failed: {e}")
    return inv


@app.get("/api/investigations")
def list_investigations(limit: int = 50, offset: int = 0):
    limit = max(1, min(limit, 200))
    return {"items": db.list_recent(limit=limit, offset=max(0, offset)), "total": db.count()}


@app.get("/api/investigations/{inv_id}")
def get_investigation(inv_id: str):
    rec = db.get(inv_id)
    if not rec:
        raise HTTPException(status_code=404, detail="not found")
    return rec


@app.delete("/api/investigations/{inv_id}")
def delete_investigation(inv_id: str):
    ok = db.delete(inv_id)
    if not ok:
        raise HTTPException(status_code=404, detail="not found")
    return {"ok": True}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run("main:app", host=host, port=port, reload=False, log_level="info")
