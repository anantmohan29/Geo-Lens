"""Pluggable geolocation provider interface.

Only GeoCLIP is implemented here. Adding another provider = subclass
`GeoProvider` and register it in `active_providers()`.

GeoCLIP is loaded lazily on first call; HF weights are cached under
~/.cache/huggingface/hub so the second startup is fast.
"""
from __future__ import annotations

import io
import logging
import tempfile
import threading
from abc import ABC, abstractmethod
from pathlib import Path

from PIL import Image

log = logging.getLogger("geolocation")


# ---------------------------------------------------------------------------
# Provider interface
# ---------------------------------------------------------------------------
class GeoProvider(ABC):
    name: str = "base"

    @abstractmethod
    def predict(self, image_bytes: bytes, top_k: int = 10) -> list[dict]:
        """Return list of {lat, lon, confidence} dicts, best first."""


# ---------------------------------------------------------------------------
# GeoCLIP provider
# ---------------------------------------------------------------------------
class GeoCLIPProvider(GeoProvider):
    name = "geoclip"

    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    def _ensure_loaded(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            log.info("Loading GeoCLIP model…")
            from geoclip import GeoCLIP  # heavy import; lazy on purpose
            self._model = GeoCLIP()
            log.info("GeoCLIP loaded.")

    def predict(self, image_bytes: bytes, top_k: int = 10) -> list[dict]:
        self._ensure_loaded()
        # GeoCLIP.predict wants a file path. Write to a temp file.
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img.save(tf, "JPEG", quality=90)
            path = tf.name
        try:
            gps, probs = self._model.predict(path, top_k=top_k)
            out = []
            for (lat, lon), p in zip(gps.tolist(), probs.tolist()):
                out.append({"lat": float(lat), "lon": float(lon), "confidence": float(p)})
            return out
        finally:
            Path(path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
_PROVIDERS: dict[str, GeoProvider] = {}
_PROVIDERS_LOCK = threading.Lock()


def get_provider(name: str) -> GeoProvider:
    with _PROVIDERS_LOCK:
        if name not in _PROVIDERS:
            if name == "geoclip":
                _PROVIDERS[name] = GeoCLIPProvider()
            else:
                raise ValueError(f"unknown geolocation provider: {name}")
        return _PROVIDERS[name]


def active_providers() -> list[str]:
    """Which providers are enabled right now. (Keep it simple; just one.)"""
    return ["geoclip"]
