"""Image metadata extraction — EXIF + HEIF + c2pa.

Pipeline:
  1. pyexiftool (richest; needs the `exiftool` binary on PATH)
  2. Pillow `getexif()` fallback when the binary is missing
  3. c2pa.Reader for content-provenance manifests when embedded
  4. pillow_heif registered at import so Pillow transparently opens HEIF/HEIC/AVIF

Returns a `MetadataResult` dataclass (NOT the Pydantic `ExifMetadata`); see
the integration note at the bottom of this file for the field mapping that
keeps `main.py`'s `ExifMetadata` contract intact.

EXIF and c2pa can be forged or stripped; downstream code decides trust.
"""
from __future__ import annotations

import io
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field

from PIL import ExifTags, Image

log = logging.getLogger("metadata")

# -----------------------------------------------------------------------------
# HEIF/HEIC/AVIF — register at import so PIL.Image.open "just works"
# -----------------------------------------------------------------------------
try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
    _HEIF_OK = True
except Exception as e:  # pragma: no cover
    log.info("pillow_heif unavailable: %s", e)
    _HEIF_OK = False

# -----------------------------------------------------------------------------
# pyexiftool — the `exiftool` CLI must exist on PATH
# -----------------------------------------------------------------------------
_EXIFTOOL_BIN = shutil.which("exiftool")
try:
    import exiftool as _pyexiftool  # type: ignore

    _PYEXIFTOOL_OK = True
except Exception as e:  # pragma: no cover
    log.info("pyexiftool unavailable: %s", e)
    _pyexiftool = None
    _PYEXIFTOOL_OK = False

# -----------------------------------------------------------------------------
# c2pa provenance — optional
# -----------------------------------------------------------------------------
try:
    from c2pa import Reader as _C2paReader  # type: ignore

    _C2PA_OK = True
except Exception as e:  # pragma: no cover
    log.info("c2pa unavailable: %s", e)
    _C2paReader = None
    _C2PA_OK = False


_TAG = {v: k for k, v in ExifTags.TAGS.items()}
_GPSTAG = {v: k for k, v in ExifTags.GPSTAGS.items()}

# Tags we drop from `raw` to keep the result JSON-small
_RAW_DROP_KEYS = {
    "MakerNote",
    "MakerNoteApple",
    "UserComment",
    "ImageUniqueID",
    "ThumbnailImage",
    "PreviewImage",
    "JpgFromRaw",
    "OtherImage",
}
_RAW_MAX_VAL_LEN = 240  # truncate any single tag value past this


# -----------------------------------------------------------------------------
# Public dataclass (directive-specified shape)
# -----------------------------------------------------------------------------
@dataclass
class MetadataResult:
    lat: float | None = None
    lon: float | None = None
    altitude: float | None = None
    make: str | None = None
    model: str | None = None
    lens: str | None = None
    software: str | None = None
    created_at: str | None = None  # ISO-8601 UTC when parseable
    orientation: int | None = None
    width: int | None = None
    height: int | None = None
    c2pa_claims: list[dict] | None = None  # None if c2pa unavailable
    warnings: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)


def available() -> bool:
    """Minimal readiness check: Pillow + pillow_heif load.
    exiftool and c2pa are optional; absence degrades gracefully.
    """
    return _HEIF_OK or True  # Pillow is a hard dep; HEIF just extends it


# -----------------------------------------------------------------------------
# Core
# -----------------------------------------------------------------------------
def extract(image_bytes: bytes, filename_hint: str | None = None) -> MetadataResult:
    """Pull every field we can; never raise."""
    out = MetadataResult()
    if not image_bytes:
        out.warnings.append("empty payload")
        return out

    # Dimensions + orientation via Pillow — cheap and always safe
    try:
        img = Image.open(io.BytesIO(image_bytes))
        out.width, out.height = img.size
    except Exception as e:
        out.warnings.append(f"pillow open failed: {e}")

    tried_exiftool = False
    if _PYEXIFTOOL_OK and _EXIFTOOL_BIN:
        tried_exiftool = True
        try:
            _fill_from_exiftool(image_bytes, out, filename_hint=filename_hint)
        except Exception as e:
            out.warnings.append(f"exiftool failed: {e}")

    # If exiftool is missing or gave us nothing substantial, use Pillow
    if not tried_exiftool or (out.lat is None and out.make is None and not out.raw):
        try:
            _fill_from_pillow(image_bytes, out)
            if not tried_exiftool:
                out.warnings.append("exiftool binary not found; used Pillow fallback")
        except Exception as e:
            out.warnings.append(f"pillow exif failed: {e}")

    # c2pa (best-effort, needs file path for most formats)
    if _C2PA_OK:
        try:
            _fill_c2pa(image_bytes, out, filename_hint=filename_hint)
        except Exception as e:
            out.warnings.append(f"c2pa read failed: {e}")
    else:
        out.c2pa_claims = None  # explicit "unavailable" signal

    return out


# -----------------------------------------------------------------------------
# Backend 1: pyexiftool
# -----------------------------------------------------------------------------
def _fill_from_exiftool(image_bytes: bytes, out: MetadataResult,
                        filename_hint: str | None) -> None:
    suffix = os.path.splitext(filename_hint or "")[1] or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as fh:
        fh.write(image_bytes)
        fh.flush()
        with _pyexiftool.ExifToolHelper() as et:  # type: ignore[attr-defined]
            meta_list = et.get_metadata(fh.name)
    if not meta_list:
        return
    m = meta_list[0]

    def _g(*keys):
        for k in keys:
            if k in m and m[k] not in (None, ""):
                return m[k]
        return None

    out.make = _str(_g("EXIF:Make", "MakerNotes:Make", "Make"))
    out.model = _str(_g("EXIF:Model", "Model"))
    out.lens = _str(_g("EXIF:LensModel", "MakerNotes:LensModel",
                       "Composite:LensID", "LensModel"))
    out.software = _str(_g("EXIF:Software", "Software"))
    out.orientation = _int(_g("EXIF:Orientation", "Orientation"))
    out.created_at = _iso_datetime(_g(
        "EXIF:DateTimeOriginal", "EXIF:CreateDate",
        "Composite:SubSecDateTimeOriginal",
        "DateTimeOriginal", "CreateDate",
        "XMP:DateCreated", "QuickTime:CreateDate",
    ), tz_hint=_g("EXIF:OffsetTimeOriginal", "EXIF:OffsetTime"))

    # GPS — exiftool gives us Composite:GPSLatitude in decimal already
    lat = _f(_g("Composite:GPSLatitude", "EXIF:GPSLatitude"))
    lon = _f(_g("Composite:GPSLongitude", "EXIF:GPSLongitude"))
    alt = _f(_g("Composite:GPSAltitude", "EXIF:GPSAltitude"))
    if lat is not None and lon is not None:
        lat_ref = str(_g("EXIF:GPSLatitudeRef") or "N").upper()
        lon_ref = str(_g("EXIF:GPSLongitudeRef") or "E").upper()
        # Composite:* already applies sign; EXIF:* raw doesn't
        if _g("Composite:GPSLatitude") is None and lat_ref == "S":
            lat = -lat
        if _g("Composite:GPSLongitude") is None and lon_ref == "W":
            lon = -lon
        out.lat, out.lon = lat, lon
    if alt is not None:
        alt_ref = _g("EXIF:GPSAltitudeRef")
        if alt_ref in (1, "1", "Below Sea Level"):
            alt = -alt
        out.altitude = alt

    # Width/height from exiftool only if Pillow didn't get them
    if out.width is None:
        out.width = _int(_g("EXIF:ExifImageWidth", "File:ImageWidth",
                            "ImageWidth"))
    if out.height is None:
        out.height = _int(_g("EXIF:ExifImageHeight", "File:ImageHeight",
                             "ImageHeight"))

    out.raw = _clean_raw(m)


# -----------------------------------------------------------------------------
# Backend 2: Pillow fallback (matches prior behavior)
# -----------------------------------------------------------------------------
def _fill_from_pillow(image_bytes: bytes, out: MetadataResult) -> None:
    img = Image.open(io.BytesIO(image_bytes))
    exif = None
    try:
        exif = img.getexif()
    except Exception:
        pass
    if not exif:
        return

    def _get(name: str):
        tag = _TAG.get(name)
        return exif.get(tag) if tag else None

    out.make = out.make or _str(_get("Make"))
    out.model = out.model or _str(_get("Model"))
    out.lens = out.lens or _str(_get("LensModel"))
    out.software = out.software or _str(_get("Software"))
    out.orientation = out.orientation if out.orientation is not None \
        else _int(_get("Orientation"))
    out.created_at = out.created_at or _iso_datetime(
        _str(_get("DateTimeOriginal")) or _str(_get("DateTime")))

    gps_tag = _TAG.get("GPSInfo")
    gps_ifd = exif.get_ifd(gps_tag) if gps_tag else None
    if gps_ifd and out.lat is None:
        try:
            lat_tag = _GPSTAG.get("GPSLatitude")
            lat_ref = _GPSTAG.get("GPSLatitudeRef")
            lon_tag = _GPSTAG.get("GPSLongitude")
            lon_ref = _GPSTAG.get("GPSLongitudeRef")
            alt_tag = _GPSTAG.get("GPSAltitude")
            if lat_tag in gps_ifd and lon_tag in gps_ifd:
                out.lat = _dms_to_deg(gps_ifd[lat_tag],
                                     gps_ifd.get(lat_ref, "N"))
                out.lon = _dms_to_deg(gps_ifd[lon_tag],
                                     gps_ifd.get(lon_ref, "E"))
            if alt_tag in gps_ifd and out.altitude is None:
                try:
                    out.altitude = float(gps_ifd[alt_tag])
                except Exception:
                    pass
        except Exception as e:
            out.warnings.append(f"pillow GPS parse: {e}")

    if not out.raw:
        # Compact raw from what Pillow saw — not as rich as exiftool but useful
        try:
            flat = {}
            for k, v in dict(exif).items():
                name = ExifTags.TAGS.get(k, str(k))
                if name in _RAW_DROP_KEYS:
                    continue
                flat[name] = _truncate(v)
            out.raw = flat
        except Exception:
            pass


# -----------------------------------------------------------------------------
# Backend 3: c2pa provenance
# -----------------------------------------------------------------------------
def _fill_c2pa(image_bytes: bytes, out: MetadataResult,
               filename_hint: str | None) -> None:
    suffix = os.path.splitext(filename_hint or "")[1] or ".jpg"
    reader = None
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as fh:
        fh.write(image_bytes)
        fh.flush()
        try:
            reader = _C2paReader(str(fh.name))  # type: ignore[misc]
            raw_json = reader.json()
        except Exception:
            out.c2pa_claims = []
            return
        finally:
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    pass

    try:
        manifest = json.loads(raw_json) if raw_json else {}
    except Exception as e:
        out.warnings.append(f"c2pa json parse: {e}")
        out.c2pa_claims = []
        return

    claims: list[dict] = []
    manifests = manifest.get("manifests") or {}
    for mid, m in manifests.items():
        claims.append({
            "id": mid,
            "claim_generator": m.get("claim_generator"),
            "title": m.get("title"),
            "format": m.get("format"),
            "signature_issuer": (m.get("signature_info") or {}).get("issuer"),
            "assertions": [a.get("label") for a in (m.get("assertions") or [])],
        })
    out.c2pa_claims = claims


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _dms_to_deg(dms, ref: str) -> float:
    deg = float(dms[0]) + float(dms[1]) / 60 + float(dms[2]) / 3600
    if str(ref).upper() in ("S", "W"):
        deg = -deg
    return deg


def _str(v):
    if v is None:
        return None
    try:
        s = str(v).strip("\x00 ").strip()
        return s or None
    except Exception:
        return None


def _int(v):
    try:
        return int(v)
    except Exception:
        return None


def _f(v):
    if v is None:
        return None
    try:
        # exiftool may return a signed-rational string like "41.902 N"
        if isinstance(v, str):
            tok = v.strip().split()
            return float(tok[0])
        return float(v)
    except Exception:
        return None


def _iso_datetime(s, tz_hint: str | None = None) -> str | None:
    """Best-effort ISO-8601 (keeps UTC offset when the source has one)."""
    s = _str(s)
    if not s:
        return None
    # EXIF form: "YYYY:MM:DD HH:MM:SS" → "YYYY-MM-DDTHH:MM:SS"
    try:
        core = s.replace("/", ":")
        if len(core) >= 19 and core[4] == ":" and core[7] == ":":
            date = core[:10].replace(":", "-")
            time = core[11:19]
            tz = ""
            if len(core) > 19 and core[19] in "+-":
                tz = core[19:25]
            elif tz_hint:
                th = tz_hint.strip()
                if th and th[0] in "+-":
                    tz = th[:6]
            return f"{date}T{time}{tz}"
    except Exception:
        pass
    return s


def _truncate(v):
    s = repr(v) if not isinstance(v, (int, float, str, bool, type(None))) else v
    if isinstance(s, str) and len(s) > _RAW_MAX_VAL_LEN:
        return s[:_RAW_MAX_VAL_LEN] + "…"
    return s


def _clean_raw(m: dict) -> dict:
    out = {}
    for k, v in m.items():
        bare = k.split(":", 1)[-1]
        if bare in _RAW_DROP_KEYS:
            continue
        if isinstance(v, (bytes, bytearray)):
            out[k] = f"<{len(v)} bytes>"
            continue
        if isinstance(v, (list, tuple)):
            out[k] = _truncate(str(v))
            continue
        if isinstance(v, (int, float, bool, type(None))):
            out[k] = v
        else:
            out[k] = _truncate(str(v))
    return out


# -----------------------------------------------------------------------------
# ## Integration note for main.py
# -----------------------------------------------------------------------------
# `extract()` now returns a `MetadataResult` dataclass. Callers that still
# need the Pydantic `ExifMetadata` (so the `Investigation.metadata` contract
# does not change) should wrap the call:
#
#     from services import metadata
#     from models.schemas import ExifMetadata
#
#     md = metadata.extract(payload, filename_hint=upload.filename)
#     exif = ExifMetadata(
#         camera_make       = md.make,
#         camera_model      = md.model,
#         lens_model        = md.lens,
#         software          = md.software,
#         datetime_original = md.created_at,
#         datetime          = md.created_at,
#         width             = md.width,
#         height            = md.height,
#         orientation       = md.orientation,
#         gps_lat           = md.lat,
#         gps_lon           = md.lon,
#         gps_altitude      = md.altitude,
#         raw_tags_count    = len(md.raw),
#     )
#     if md.warnings:
#         notes.extend(f"Metadata: {w}" for w in md.warnings)
#     if md.c2pa_claims:
#         # Surface provenance as evidence — one entry per manifest
#         for claim in md.c2pa_claims:
#             extra_rerank_evidence.append(reranker.EvidenceItem(
#                 source="c2pa",
#                 label=f"c2pa: {claim.get('claim_generator') or claim.get('id','?')}",
#                 detail=f"issuer={claim.get('signature_issuer')} "
#                        f"assertions={claim.get('assertions')}",
#                 confidence=0.9,
#             ))
#
# The call site in `main.py` is line 184:
#   `exif = metadata.extract(payload)`
# becomes:
#   `_md = metadata.extract(payload, filename_hint=getattr(image,'filename',None))`
#   followed by the wrapper block above (producing `exif`).
#
# To expose the richer fields natively, extend `models/schemas.py:ExifMetadata`
# with `c2pa_claims: list[dict] | None = None` and `warnings: list[str] = []`
# and map them in the wrapper — zero breakage for existing clients.
