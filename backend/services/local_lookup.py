"""Local landmark reverse-image lookup via OpenCLIP ViT-L/14 + FAISS.

Self-hosted answer to TinEye/Yandex: no vendor, no key, no outbound traffic
at query time. Indexes a representative image per Google Landmarks v2 class
with OpenCLIP's ViT-L/14 vision encoder, stores the 768-d embeddings in a
FAISS IVF-PQ index, and returns the k nearest classes at query time. Each
class carries a cached (lat, lon, country_code) tuple so a hit turns into
both an evidence vote (country distribution via cos_sim-weighted sum) and,
if confident enough, a concrete landmark:* pin injected upstream.

Design mirrors `services.yandex_ris`:
  - `available()`              — env + checkpoint + index + metadata guards
  - `lookup(bytes, top_k)`     — returns `LookupResult(ok, matches,
                                   inferred_countries, top_entity, error, raw)`
  - `inferred_countries`       — cos_sim-weighted sum per country,
                                   normalized to a prob. dist. in [0, 1]
  - `EvidenceItem` compatible  — drops into the reranker's `local_lookup`
                                   ALPHA slot (same math as `tineye`/`yandex_ris`)

Build the index once with `python scripts/build_landmark_index.py`.
Resumable: re-runs skip classes already in `metadata.parquet`.

Operational notes:
  - Lazy load on first `lookup()`: the model + index together take ~2 GB RAM
    and ~1 GB VRAM, so we don't pay the cost at import time. A module-level
    threading.Lock serializes the warm-up and all subsequent encodes.
  - SHA-256 in-process cache, bounded to CACHE_SIZE. Re-uploads hit cache;
    across restarts the cache is cold.
  - `GEOLENS_LOCAL_LOOKUP=0` disables the module even when the index is
    present (useful for ablation benches).
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("local_lookup")


# ---------------------------------------------------------------------------
# Config / paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent.parent          # backend/
DEFAULT_INDEX    = HERE / "landmark_index" / "index.faiss"
DEFAULT_METADATA = HERE / "landmark_index" / "metadata.parquet"

INDEX_PATH    = Path(os.environ.get("LOCAL_LOOKUP_INDEX_PATH", str(DEFAULT_INDEX)))
METADATA_PATH = Path(os.environ.get("LOCAL_LOOKUP_METADATA",   str(DEFAULT_METADATA)))

MODEL_NAME    = os.environ.get("LOCAL_LOOKUP_MODEL",      "ViT-L-14")
MODEL_PRETRAIN= os.environ.get("LOCAL_LOOKUP_PRETRAINED", "openai")
NPROBE        = int(os.environ.get("LOCAL_LOOKUP_NPROBE", "16"))   # IVF search breadth
CACHE_SIZE    = int(os.environ.get("LOCAL_LOOKUP_CACHE_SIZE", "256"))
MIN_COS_SIM   = float(os.environ.get("LOCAL_LOOKUP_MIN_COS_SIM", "0.20"))


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class LookupResult:
    ok: bool = False
    matches: list[dict] = field(default_factory=list)
    inferred_countries: dict[str, float] = field(default_factory=dict)
    top_entity: str | None = None
    error: str | None = None
    raw: dict | None = None


# ---------------------------------------------------------------------------
# Module-level state (lazy-initialised inside the warm-up lock)
# ---------------------------------------------------------------------------
_lock: threading.Lock = threading.Lock()
_cache: "OrderedDict[str, LookupResult]" = OrderedDict()

_model = None                     # open_clip model
_preprocess = None                # torchvision transform
_device = None                    # "cuda" or "cpu"
_index = None                     # faiss.Index
_meta = None                      # pandas.DataFrame indexed by row_id
_warm = False                     # True once the first load succeeded
_warm_error: str | None = None    # last warm-up failure reason, for diag


def _cache_get(digest: str) -> LookupResult | None:
    if digest in _cache:
        v = _cache.pop(digest)
        _cache[digest] = v
        return v
    return None


def _cache_put(digest: str, result: LookupResult) -> None:
    if digest in _cache:
        _cache.pop(digest)
    _cache[digest] = result
    while len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------
def available() -> bool:
    """True iff the module CAN be used for a lookup right now.

    Checks env flag, presence of the index file, presence of the metadata
    file, and importability of open_clip. Does NOT force a model load —
    that happens lazily on the first `lookup()` call.
    """
    if os.environ.get("GEOLENS_LOCAL_LOOKUP", "1") == "0":
        return False
    if not INDEX_PATH.is_file():
        log.info("local_lookup disabled: index missing at %s", INDEX_PATH)
        return False
    if not METADATA_PATH.is_file():
        log.info("local_lookup disabled: metadata missing at %s", METADATA_PATH)
        return False
    try:
        import open_clip  # noqa: F401
    except Exception as e:
        log.info("local_lookup disabled: open_clip import failed (%s)", e)
        return False
    try:
        import faiss  # noqa: F401
    except Exception as e:
        log.info("local_lookup disabled: faiss import failed (%s)", e)
        return False
    return True


# ---------------------------------------------------------------------------
# Warm-up (lazy, inside _lock)
# ---------------------------------------------------------------------------
def _warmup() -> None:
    """Load model + index + metadata once, idempotent under _lock."""
    global _model, _preprocess, _device, _index, _meta, _warm, _warm_error
    if _warm:
        return
    try:
        import faiss
        import open_clip
        import pandas as pd
        import torch

        _device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("local_lookup warming up on %s (model=%s/%s)",
                 _device, MODEL_NAME, MODEL_PRETRAIN)

        model, _, preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=MODEL_PRETRAIN,
        )
        model = model.to(_device).eval()
        if _device == "cuda":
            model = model.half()           # fp16 inference, half the VRAM
        _model, _preprocess = model, preprocess

        _index = faiss.read_index(str(INDEX_PATH))
        if hasattr(_index, "nprobe"):
            _index.nprobe = NPROBE

        _meta = pd.read_parquet(METADATA_PATH)
        if "row_id" in _meta.columns:
            _meta = _meta.set_index("row_id")

        _warm = True
        _warm_error = None
        log.info("local_lookup ready: %d classes indexed, nprobe=%d, device=%s",
                 len(_meta), NPROBE, _device)
    except Exception as e:
        _warm_error = str(e)
        log.exception("local_lookup warm-up failed: %s", e)
        raise


# ---------------------------------------------------------------------------
# Encode + search
# ---------------------------------------------------------------------------
def _encode(image_bytes: bytes):
    """CLIP-encode one image. Returns a (1, D) float32 numpy array, L2-norm."""
    import numpy as np
    import torch
    from PIL import Image

    pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = _preprocess(pil).unsqueeze(0).to(_device)
    if _device == "cuda":
        tensor = tensor.half()
    with torch.inference_mode():
        feat = _model.encode_image(tensor)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.detach().cpu().to(torch.float32).numpy().astype(np.float32)


def _search(vec, top_k: int) -> list[tuple[int, float]]:
    """FAISS search → list of (row_id, cos_sim) in descending order."""
    # The FAISS index was built with faiss.METRIC_INNER_PRODUCT over
    # L2-normalised vectors, so the returned "distance" IS cos similarity.
    distances, ids = _index.search(vec, top_k)
    out: list[tuple[int, float]] = []
    for idx, dist in zip(ids[0].tolist(), distances[0].tolist()):
        if idx < 0:
            continue
        out.append((int(idx), float(dist)))
    return out


SOFTMAX_TEMPERATURE = float(os.environ.get("LOCAL_LOOKUP_SOFTMAX_T", "0.03"))


def _inferred_countries(matches: list[dict]) -> dict[str, float]:
    """Softmax-weighted country distribution across all hits.

    For each match we compute softmax(cos_sim / T) over the full top-K
    (giving a probability weight between 0 and 1), then sum those weights
    per country. This accomplishes two things at once:

      - Multiple matches in the same country still reinforce each other
        (Mutianyu + Summer Palace + Lingering Garden all in CN → high CN),
      - BUT a single strong top-1 match outweighs several weaker matches
        in another country (V&A Waterfront at 0.80 for ZA beats two
        Brazilian coastal parks at 0.77, 0.75 for BR), because softmax
        concentrates almost all mass on the top few similarities.

    T=0.03 is sharp enough to make a single 0.80 match dominate against
    0.75 competition but soft enough that two 0.78 vs 0.80 matches still
    both contribute. Tunable via LOCAL_LOOKUP_SOFTMAX_T.

    A plain sum (as in the original Yandex/TinEye TLD heuristic) misfires
    here because CLIP returns semantic neighbours, not independent
    evidence: three similar-looking beaches aren't three votes for Brazil.
    """
    if not matches:
        return {}
    import math
    sims = [max(0.0, float(m.get("cos_sim") or 0.0)) for m in matches]
    mx = max(sims) if sims else 0.0
    exps = [math.exp((s - mx) / SOFTMAX_TEMPERATURE) for s in sims]
    z = sum(exps) or 1.0
    weights = [e / z for e in exps]

    out: dict[str, float] = {}
    for m, w in zip(matches, weights):
        cc = (m.get("country_code") or "").upper()
        if not cc:
            continue
        out[cc] = out.get(cc, 0.0) + w
    tot = sum(out.values())
    if tot <= 0:
        return {}
    return {c: v / tot for c, v in out.items()}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def lookup(image_bytes: bytes, top_k: int = 10) -> LookupResult:
    """Return the top-K nearest GLDv2 classes for `image_bytes`.

    Cached by SHA-256 within the process. Serialized by `_lock` so the
    first call warms the model+index exactly once even under concurrent
    FastAPI workers.
    """
    if not image_bytes:
        return LookupResult(ok=False, error="empty image")
    if not available():
        return LookupResult(ok=False, error="local_lookup unavailable")

    digest = hashlib.sha256(image_bytes).hexdigest()
    cached = _cache_get(digest)
    if cached is not None:
        log.info("local_lookup cache hit %s", digest[:12])
        return cached

    with _lock:
        cached = _cache_get(digest)
        if cached is not None:
            return cached
        try:
            _warmup()
        except Exception as e:
            result = LookupResult(ok=False, error=f"warmup failed: {e}")
            _cache_put(digest, result)
            return result

        try:
            vec = _encode(image_bytes)
        except Exception as e:
            log.exception("local_lookup encode failed")
            result = LookupResult(ok=False, error=f"encode failed: {e}")
            _cache_put(digest, result)
            return result

        try:
            hits = _search(vec, top_k=top_k)
        except Exception as e:
            log.exception("local_lookup faiss search failed")
            result = LookupResult(ok=False, error=f"faiss search failed: {e}")
            _cache_put(digest, result)
            return result

        matches: list[dict] = []
        for row_id, sim in hits:
            if sim < MIN_COS_SIM:
                continue
            try:
                row = _meta.loc[row_id]
            except KeyError:
                continue
            lat = row.get("lat") if hasattr(row, "get") else row["lat"]
            lon = row.get("lon") if hasattr(row, "get") else row["lon"]
            cc  = row.get("country_code") if hasattr(row, "get") else row["country_code"]
            # pandas Series values can be <NA>/nan; coerce cleanly.
            def _f(v):
                try:
                    import math as _m
                    f = float(v)
                    return None if _m.isnan(f) else f
                except Exception:
                    return None
            matches.append({
                "landmark_id":   int(row["landmark_id"]) if "landmark_id" in row else int(row_id),
                "class_name":    str(row["class_name"]),
                "wikimedia_url": str(row.get("wikimedia_url") or "") or None,
                "lat":           _f(lat),
                "lon":           _f(lon),
                "country_code":  (str(cc) if cc is not None else "").upper() or None,
                "cos_sim":       float(sim),
            })

        top_entity = matches[0]["class_name"] if matches else None
        result = LookupResult(
            ok=True,
            matches=matches,
            inferred_countries=_inferred_countries(matches),
            top_entity=top_entity,
            error=None,
            raw={"total_indexed": len(_meta), "nprobe": NPROBE, "device": _device},
        )
        _cache_put(digest, result)
        return result


# ---------------------------------------------------------------------------
# ## Integration note for main.py
# ---------------------------------------------------------------------------
# Add to the services import line:
#     from services import ... local_lookup
# Add near the other *_ENABLED flags:
#     LOCAL_LOOKUP_ENABLED = os.environ.get("GEOLENS_LOCAL_LOOKUP", "1") != "0"
# Add to the /api/providers `reverse_image` list (keeping tineye + yandex_ris):
#     if LOCAL_LOOKUP_ENABLED and local_lookup.available():
#         reverse_image.append("local_lookup")
# Add `"local_lookup": 0.9` to `services/reranker.py:ALPHA`.
# Drop the lookup block right after the Yandex RIS section — see the
# parent session's briefing for the full block (it also conditionally
# injects a landmark:* pin when cos_sim ≥ 0.30).
