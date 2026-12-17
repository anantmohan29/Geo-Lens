"""Reverse (and forward) geocoding via Nominatim.

Nominatim's usage policy: ≤ 1 req/sec, send a real User-Agent, no bulk
scraping. We cache in-process so repeated clicks on the same prediction
don't re-hit.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from functools import lru_cache

import requests

log = logging.getLogger("geocoding")

NOMINATIM = os.environ.get("NOMINATIM_URL", "https://nominatim.openstreetmap.org").rstrip("/")
USER_AGENT = os.environ.get("NOMINATIM_USER_AGENT", "geolens/0.1 (local-dev; https://github.com/)")
TIMEOUT = int(os.environ.get("NOMINATIM_TIMEOUT", "8"))
_SELF_HOSTED = not NOMINATIM.endswith("openstreetmap.org")

_RATE_LOCK = threading.Lock()
_LAST_CALL = 0.0


def _throttle():
    """Throttle to Nominatim's public-API 1 req/sec policy.

    Self-hosted Nominatim has no such limit, so we skip it when
    NOMINATIM_URL points at anything other than openstreetmap.org.
    """
    if _SELF_HOSTED:
        return
    global _LAST_CALL
    with _RATE_LOCK:
        wait = 1.05 - (time.time() - _LAST_CALL)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL = time.time()


@lru_cache(maxsize=1024)
def reverse(lat: float, lon: float) -> dict:
    _throttle()
    try:
        r = requests.get(
            f"{NOMINATIM}/reverse",
            params={"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 10},
            headers={"User-Agent": USER_AGENT},
            timeout=TIMEOUT,
        )
        if r.status_code != 200:
            log.warning("Nominatim reverse %s %s -> HTTP %s", lat, lon, r.status_code)
            return {}
        data = r.json()
        addr = data.get("address", {}) or {}
        city = (
            addr.get("city") or addr.get("town") or addr.get("village")
            or addr.get("municipality") or addr.get("county") or addr.get("state") or ""
        )
        return {
            "city": city,
            "state": addr.get("state", ""),
            "country": addr.get("country", ""),
            "country_code": (addr.get("country_code") or "").upper(),
            "display_name": data.get("display_name", ""),
        }
    except Exception as e:
        log.warning("Nominatim reverse failed: %s", e)
        return {}


@lru_cache(maxsize=256)
def forward(query: str) -> list[dict]:
    """Return list of candidate locations for a free-text place/landmark query."""
    _throttle()
    try:
        r = requests.get(
            f"{NOMINATIM}/search",
            params={"q": query, "format": "jsonv2", "limit": 5, "addressdetails": 1},
            headers={"User-Agent": USER_AGENT},
            timeout=TIMEOUT,
        )
        if r.status_code != 200:
            return []
        out = []
        for row in r.json():
            try:
                out.append({
                    "name": row.get("display_name", ""),
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "type": row.get("type", ""),
                    "importance": float(row.get("importance", 0.0)),
                })
            except (KeyError, ValueError, TypeError):
                continue
        return out
    except Exception as e:
        log.warning("Nominatim forward failed: %s", e)
        return []
