"""Build the Google Landmarks v2 → OpenCLIP → FAISS index.

Stages (each one's output is cached under `backend/landmark_index/`, so a
re-run skips what is already done):

  1. Download GLDv2 metadata CSVs (train.csv, train_clean.csv,
     train_label_to_category.csv) from Google's S3.
       → caches/metadata/*.csv
  2. Pick top N most-populous classes by image count (default 80000).
     Each row is (landmark_id, class_name, top_image_url).
       → caches/class_list.parquet
  3. Batch-resolve class_name → (lat, lon) via Wikidata's wbgetentities
     API (50 categories per request, polite rate). Falls back to
     `services/geocoding.forward` (Nominatim) for a handful of misses if
     --nominatim-fallback is set. Classes that cannot be resolved to
     coordinates are dropped from the index.
       → caches/class_coords.parquet
  4. Download the top-1 representative image per surviving class, parallel
     8-workers, polite backoff, 404-tolerant. Cached per landmark_id.
       → caches/images/{landmark_id}.jpg
       → caches/download_errors.log
  5. Encode all images with OpenCLIP ViT-L/14 on GPU, batch=64, fp16.
       → caches/embeddings.npy
  6. Build FAISS IVF-PQ (nlist=4*sqrt(N), m=16, nbits=8). Train on 10% sample.
       → landmark_index/index.faiss
  7. Write metadata parquet with final row alignment.
       → landmark_index/metadata.parquet

Run from the backend directory:
    .venv/bin/python scripts/build_landmark_index.py --max-classes 80000

For a smaller/faster first-pass bench run:
    .venv/bin/python scripts/build_landmark_index.py --max-classes 20000
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import os
import random
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent              # backend/scripts
BACKEND = HERE.parent                                # backend/
sys.path.insert(0, str(BACKEND))

OUT_DIR    = BACKEND / "landmark_index"
CACHE_DIR  = OUT_DIR / "caches"
META_DIR   = CACHE_DIR / "metadata"
IMG_DIR    = CACHE_DIR / "images"
ERR_LOG    = CACHE_DIR / "download_errors.log"
EMBEDS     = CACHE_DIR / "embeddings.npy"
INDEX_OUT  = OUT_DIR / "index.faiss"
META_OUT   = OUT_DIR / "metadata.parquet"

GLDv2_BASE = "https://s3.amazonaws.com/google-landmark/metadata"
WD_API     = "https://www.wikidata.org/w/api.php"
HTTP_UA    = "geolens-landmark-indexer/0.1 (local build; https://github.com/)"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger("build_landmark_index")


# ---------------------------------------------------------------------------
# Tiny HTTP helpers
# ---------------------------------------------------------------------------
def _download(url: str, dest: Path, resume_if_present: bool = True) -> None:
    """Stream-download `url` to `dest`. Idempotent on re-run."""
    if resume_if_present and dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": HTTP_UA})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    tmp.rename(dest)


def _api_json(url: str, data: dict | None = None, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": HTTP_UA})
    if data is not None:
        req.data = urllib.parse.urlencode(data).encode()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


# ---------------------------------------------------------------------------
# Stage 1: GLDv2 metadata
# ---------------------------------------------------------------------------
METADATA_FILES = {
    "train.csv":                       f"{GLDv2_BASE}/train.csv",
    "train_clean.csv":                 f"{GLDv2_BASE}/train_clean.csv",
    "train_label_to_category.csv":     f"{GLDv2_BASE}/train_label_to_category.csv",
}


def stage_metadata() -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in METADATA_FILES.items():
        dest = META_DIR / name
        if dest.is_file() and dest.stat().st_size > 0:
            log.info("metadata cached: %s (%d bytes)", name, dest.stat().st_size)
            continue
        log.info("metadata: downloading %s", url)
        _download(url, dest)
        log.info("metadata: wrote %s (%d bytes)", dest, dest.stat().st_size)


# ---------------------------------------------------------------------------
# Stage 2: class list — top N by image count, with top-1 image URL per class
# ---------------------------------------------------------------------------
CLASS_LIST = CACHE_DIR / "class_list.parquet"


def _category_to_class_name(category_url: str) -> str:
    """http://commons.wikimedia.org/wiki/Category:Table_Mountain → 'Table Mountain'."""
    path = urllib.parse.urlparse(category_url).path
    # /wiki/Category:Foo_Bar
    name = path.split("/wiki/Category:")[-1]
    return urllib.parse.unquote(name).replace("_", " ").strip()


def stage_class_list(max_classes: int, clean_only: bool) -> "pandas.DataFrame":
    import pandas as pd

    if CLASS_LIST.is_file():
        df = pd.read_parquet(CLASS_LIST)
        if len(df) >= max_classes:
            log.info("class list cached: %d rows (cap=%d) — reusing", len(df), max_classes)
            return df.head(max_classes).reset_index(drop=True)
        log.info("class list cache has %d rows < requested %d — rebuilding", len(df), max_classes)

    log.info("class list: scanning train.csv for image counts…")
    counts: Counter[int] = Counter()
    first_url: dict[int, str] = {}
    with open(META_DIR / "train.csv", "r", newline="") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader, 1):
            lid = int(row["landmark_id"])
            counts[lid] += 1
            # Keep the FIRST url per class as the top-1 image.
            if lid not in first_url:
                first_url[lid] = row["url"]
            if i % 500_000 == 0:
                log.info("  scanned %d rows (%d unique classes so far)", i, len(counts))

    log.info("class list: %d unique landmark classes in train.csv", len(counts))

    if clean_only:
        clean_ids: set[int] = set()
        with open(META_DIR / "train_clean.csv", "r", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                clean_ids.add(int(row["landmark_id"]))
        log.info("class list: filtering to %d clean landmarks (train_clean.csv)", len(clean_ids))
    else:
        clean_ids = None

    log.info("class list: loading category map (train_label_to_category.csv)")
    cat_map: dict[int, str] = {}
    with open(META_DIR / "train_label_to_category.csv", "r", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cat_map[int(row["landmark_id"])] = row["category"]

    # Rank by image count desc, keep top N.
    ranked = [(lid, n) for lid, n in counts.items()
              if (clean_ids is None or lid in clean_ids) and lid in cat_map]
    ranked.sort(key=lambda t: (-t[1], t[0]))
    ranked = ranked[:max_classes]
    log.info("class list: picked top %d classes (clean_only=%s)",
             len(ranked), clean_only)

    rows = []
    for lid, n in ranked:
        cat_url = cat_map[lid]
        class_name = _category_to_class_name(cat_url)
        rows.append({
            "landmark_id":   lid,
            "class_name":    class_name,
            "wikimedia_url": cat_url,
            "image_count":   n,
            "top_image_url": first_url[lid],
        })

    df = pd.DataFrame(rows)
    CLASS_LIST.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLASS_LIST, index=False)
    log.info("class list: wrote %s (%d rows)", CLASS_LIST, len(df))
    return df


# ---------------------------------------------------------------------------
# Stage 3: resolve coordinates per class via Wikidata (fast, bulk)
# ---------------------------------------------------------------------------
COORDS_CACHE = CACHE_DIR / "class_coords.parquet"
WD_BATCH = 50     # wbgetentities max titles per call


def _wd_resolve_batch(titles: list[str]) -> dict[str, dict]:
    """Return {title → {qid, label, coord, main_topic}} for a batch of Commons category titles."""
    out: dict[str, dict] = {t: {"qid": None, "label": None, "coord": None,
                                "main_topic": None} for t in titles}
    pipe = "|".join(titles)
    url = (
        f"{WD_API}?action=wbgetentities&sites=commonswiki"
        f"&titles={urllib.parse.quote(pipe)}"
        "&props=claims|labels|sitelinks/urls&languages=en&format=json"
    )
    try:
        data = _api_json(url)
    except Exception as e:
        log.warning("wd batch failed: %s", e)
        return out

    # The response is keyed by QID; find back the original title via the
    # commonswiki sitelink.
    for qid, ent in data.get("entities", {}).items():
        if "missing" in ent or qid == "-1":
            continue
        sl = (ent.get("sitelinks") or {}).get("commonswiki") or {}
        title = sl.get("title")
        if not title or title not in out:
            continue
        label = (ent.get("labels") or {}).get("en", {}).get("value")
        coord = None
        for st in (ent.get("claims") or {}).get("P625", []):
            v = ((st.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}
            lat, lon = v.get("latitude"), v.get("longitude")
            if lat is not None and lon is not None:
                coord = (float(lat), float(lon))
                break
        main_topic = None
        if coord is None:
            for st in (ent.get("claims") or {}).get("P301", []):
                v = ((st.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}
                main_topic = v.get("id")
                if main_topic:
                    break
        out[title] = {"qid": qid, "label": label, "coord": coord, "main_topic": main_topic}
    return out


def _wd_follow_main_topics(qids: list[str]) -> dict[str, tuple[float, float]]:
    """Resolve P625 for a list of main-topic QIDs (second-step follow-through)."""
    out: dict[str, tuple[float, float]] = {}
    for i in range(0, len(qids), WD_BATCH):
        chunk = qids[i:i + WD_BATCH]
        url = (
            f"{WD_API}?action=wbgetentities&ids={'|'.join(chunk)}"
            "&props=claims&format=json"
        )
        try:
            data = _api_json(url)
        except Exception as e:
            log.warning("wd follow failed: %s", e)
            continue
        for qid, ent in data.get("entities", {}).items():
            for st in (ent.get("claims") or {}).get("P625", []):
                v = ((st.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}
                lat, lon = v.get("latitude"), v.get("longitude")
                if lat is not None and lon is not None:
                    out[qid] = (float(lat), float(lon))
                    break
        # Polite pacing — WDQS allows roughly 5 req/s per IP; use half that.
        time.sleep(0.2)
    return out


def stage_coords(classes: "pandas.DataFrame",
                 nominatim_fallback: bool,
                 rate_hz: float = 5.0) -> "pandas.DataFrame":
    import pandas as pd

    resumed: dict[int, tuple[float | None, float | None, str | None]] = {}
    if COORDS_CACHE.is_file():
        cached = pd.read_parquet(COORDS_CACHE)
        for _, r in cached.iterrows():
            resumed[int(r["landmark_id"])] = (
                None if pd.isna(r["lat"]) else float(r["lat"]),
                None if pd.isna(r["lon"]) else float(r["lon"]),
                None if pd.isna(r.get("qid")) else str(r["qid"]),
            )
        log.info("coords cache: %d classes already resolved", len(resumed))

    todo = classes[~classes["landmark_id"].isin(resumed.keys())]
    log.info("coords: %d classes to resolve", len(todo))

    sleep_per_req = 1.0 / rate_hz
    pending_main_topics: dict[int, str] = {}
    results: dict[int, tuple[float | None, float | None, str | None]] = dict(resumed)

    # Build title → landmark_id reverse map.
    classes_by_title: dict[str, int] = {}
    for _, row in todo.iterrows():
        title = f"Category:{row['class_name']}"
        classes_by_title[title] = int(row["landmark_id"])

    # Batch through Wikidata.
    batch: list[str] = []
    total = 0
    for title in classes_by_title.keys():
        batch.append(title)
        if len(batch) >= WD_BATCH:
            info = _wd_resolve_batch(batch)
            for t, meta in info.items():
                lid = classes_by_title[t]
                qid = meta.get("qid")
                coord = meta.get("coord")
                if coord is not None:
                    results[lid] = (coord[0], coord[1], qid)
                elif meta.get("main_topic"):
                    pending_main_topics[lid] = meta["main_topic"]
                else:
                    results[lid] = (None, None, qid)
            total += len(batch); batch = []
            time.sleep(sleep_per_req)
            if total % 2000 == 0:
                log.info("  Wikidata resolved: %d/%d (pending-main-topic: %d)",
                         total, len(classes_by_title), len(pending_main_topics))
    if batch:
        info = _wd_resolve_batch(batch)
        for t, meta in info.items():
            lid = classes_by_title[t]
            qid = meta.get("qid")
            coord = meta.get("coord")
            if coord is not None:
                results[lid] = (coord[0], coord[1], qid)
            elif meta.get("main_topic"):
                pending_main_topics[lid] = meta["main_topic"]
            else:
                results[lid] = (None, None, qid)
        total += len(batch)

    log.info("coords: step-1 Wikidata done; following %d P301 main-topics",
             len(pending_main_topics))
    if pending_main_topics:
        resolved = _wd_follow_main_topics(list(set(pending_main_topics.values())))
        for lid, qid in pending_main_topics.items():
            coord = resolved.get(qid)
            if coord is not None:
                results[lid] = (coord[0], coord[1], qid)
            else:
                results[lid] = (None, None, qid)

    # Fill in anything not yet in results.
    for _, row in todo.iterrows():
        lid = int(row["landmark_id"])
        results.setdefault(lid, (None, None, None))

    # Save step-1 cache before Nominatim fallback.
    rows = []
    for lid, (lat, lon, qid) in results.items():
        rows.append({"landmark_id": lid, "lat": lat, "lon": lon, "qid": qid})
    out = pd.DataFrame(rows)
    out.to_parquet(COORDS_CACHE, index=False)
    log.info("coords: wrote %s (%d rows)", COORDS_CACHE, len(out))

    # Optional Nominatim fallback for the stragglers.
    missing = out[out["lat"].isna()]["landmark_id"].tolist()
    log.info("coords: %d/%d resolved via Wikidata (%d missing)",
             len(out) - len(missing), len(out), len(missing))
    if nominatim_fallback and missing:
        from services import geocoding  # type: ignore
        log.info("coords: Nominatim fallback for %d misses (1 req/s)", len(missing))
        class_lookup = {int(r["landmark_id"]): r for _, r in classes.iterrows()}
        for i, lid in enumerate(missing):
            name = class_lookup[lid]["class_name"]
            try:
                hits = geocoding.forward(name)
            except Exception as e:
                log.warning("nominatim forward failed for %s: %s", name, e)
                continue
            if hits:
                best = hits[0]
                lat = best.get("lat"); lon = best.get("lon")
                if lat is not None and lon is not None:
                    results[lid] = (float(lat), float(lon), None)
            if (i + 1) % 100 == 0:
                log.info("  nominatim: %d/%d", i + 1, len(missing))
                # Flush progress to disk periodically.
                rows = [{"landmark_id": l, "lat": v[0], "lon": v[1], "qid": v[2]}
                        for l, v in results.items()]
                pd.DataFrame(rows).to_parquet(COORDS_CACHE, index=False)
        rows = [{"landmark_id": l, "lat": v[0], "lon": v[1], "qid": v[2]}
                for l, v in results.items()]
        out = pd.DataFrame(rows)
        out.to_parquet(COORDS_CACHE, index=False)
        log.info("coords: final wrote %s (%d rows)", COORDS_CACHE, len(out))

    # Return only classes with resolved coords.
    merged = classes.merge(out, on="landmark_id", how="left")
    resolved = merged[merged["lat"].notna() & merged["lon"].notna()].reset_index(drop=True)
    log.info("coords: %d/%d classes have coordinates (kept)",
             len(resolved), len(merged))
    return resolved


# ---------------------------------------------------------------------------
# Stage 4: download top-1 image per class (parallel, resumable, rate-limited)
#
# Wikimedia Commons rate-limits anonymous requests aggressively (HTTP 429
# after a handful of concurrent connections). We serialise behind a lock
# that enforces a minimum inter-request gap; on 429 we respect Retry-After
# and double the backoff for subsequent requests.
# ---------------------------------------------------------------------------
_DL_LOCK = __import__("threading").Lock()
_DL_LAST = 0.0
_DL_MIN_GAP = 0.4           # ~2.5 req/s target; auto-bumps on 429
_DL_GAP_LOCK = __import__("threading").Lock()


def _dl_throttle() -> None:
    """Enforce minimum inter-request gap across all workers."""
    global _DL_LAST
    with _DL_LOCK:
        wait = (_DL_LAST + _DL_MIN_GAP) - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _DL_LAST = time.monotonic()


def _dl_bump_gap(sec: float) -> None:
    """Widen the global gap after a 429; shrinks back quickly via the hot path.

    Cap the bump at 3 s so an occasional 429 does not saturate the gap at
    10 s and keep it there (Wikimedia Retry-After is often 20 s, so
    retry-after/10 ≈ 2 s is a reasonable incremental widening).
    """
    global _DL_MIN_GAP
    with _DL_GAP_LOCK:
        _DL_MIN_GAP = min(3.0, max(_DL_MIN_GAP, sec))


def _dl_shrink_gap() -> None:
    """Relax the gap after each successful fetch (2% per success)."""
    global _DL_MIN_GAP
    with _DL_GAP_LOCK:
        _DL_MIN_GAP = max(0.4, _DL_MIN_GAP * 0.98)


def _dl_one(url: str, dest: Path, max_tries: int = 3) -> tuple[bool, str]:
    if dest.is_file() and dest.stat().st_size > 0:
        return True, "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for attempt in range(max_tries):
        _dl_throttle()
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": HTTP_UA,
                "Accept": "image/*,*/*;q=0.8",
                "Accept-Language": "en",
            })
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
                if len(data) < 1024:
                    return False, "too small"
                dest.write_bytes(data)
                _dl_shrink_gap()
                return True, "ok"
        except urllib.error.HTTPError as e:
            if e.code == 429:
                retry_after = int(e.headers.get("Retry-After", "20") or "20")
                _dl_bump_gap(retry_after / 10.0)
                time.sleep(min(60, retry_after + random.uniform(1, 5)))
                last_err = f"HTTP 429 (retry {attempt+1}/{max_tries})"
                continue
            if e.code in (502, 503, 504):
                time.sleep(2 ** attempt + random.uniform(0, 1))
                last_err = f"HTTP {e.code}"
                continue
            return False, f"HTTP {e.code}"
        except Exception as e:
            last_err = str(e)[:120]
            time.sleep(1.5)
    return False, last_err


def stage_download(classes: "pandas.DataFrame", workers: int = 4) -> list[int]:
    """Download one image per class. Returns surviving landmark_ids (in order)."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    kept: list[int] = []
    jobs = []
    for _, r in classes.iterrows():
        lid = int(r["landmark_id"])
        dest = IMG_DIR / f"{lid}.jpg"
        if dest.is_file() and dest.stat().st_size > 0:
            kept.append(lid)
            continue
        jobs.append((lid, r["top_image_url"], dest))
    log.info("download: %d already cached, %d to fetch (workers=%d)",
             len(kept), len(jobs), workers)

    if not jobs:
        kept_set = set(kept)
        return [int(r["landmark_id"]) for _, r in classes.iterrows()
                if int(r["landmark_id"]) in kept_set]

    errors: list[tuple[int, str, str]] = []
    done = 0
    t_start = time.perf_counter()
    random.shuffle(jobs)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_dl_one, url, dest): (lid, url) for lid, url, dest in jobs}
        for fut in as_completed(futs):
            lid, url = futs[fut]
            ok, msg = fut.result()
            done += 1
            if ok:
                kept.append(lid)
            else:
                errors.append((lid, url, msg))
            if done % 200 == 0:
                dt = time.perf_counter() - t_start
                rate = done / max(dt, 1e-6)
                eta_min = (len(jobs) - done) / max(rate, 1e-6) / 60
                log.info(
                    "  dl %d/%d (ok=%d, err=%d, %.1f req/s, gap=%.2fs, ETA %.0f min)",
                    done, len(jobs), done - len(errors), len(errors),
                    rate, _DL_MIN_GAP, eta_min,
                )

    if errors:
        with open(ERR_LOG, "a") as fh:
            for lid, url, msg in errors:
                fh.write(f"{lid}\t{url}\t{msg}\n")
        log.info("download: %d errors (appended to %s)", len(errors), ERR_LOG)

    kept_set = set(kept)
    return [int(r["landmark_id"]) for _, r in classes.iterrows()
            if int(r["landmark_id"]) in kept_set]


# ---------------------------------------------------------------------------
# Stage 5: encode with OpenCLIP ViT-L/14 (GPU, fp16, batch=64)
# ---------------------------------------------------------------------------
def stage_encode(kept_ids: list[int], batch_size: int = 64) -> "numpy.ndarray":
    import numpy as np
    import torch
    import open_clip
    from PIL import Image

    if EMBEDS.is_file():
        arr = np.load(EMBEDS)
        if len(arr) == len(kept_ids):
            log.info("encode: cached embeddings OK (%d × %d)", *arr.shape)
            return arr
        log.info("encode: cached shape %s != expected %d — re-encoding",
                 arr.shape, len(kept_ids))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("encode: loading OpenCLIP ViT-L/14 on %s", device)
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
    model = model.to(device).eval()
    if device == "cuda":
        model = model.half()

    n = len(kept_ids)
    all_vecs = np.zeros((n, 768), dtype=np.float32)

    batch_imgs: list = []
    batch_pos: list[int] = []
    bad: list[int] = []

    def _flush():
        if not batch_imgs:
            return
        tensor = torch.stack(batch_imgs).to(device)
        if device == "cuda":
            tensor = tensor.half()
        with torch.inference_mode():
            feats = model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        feats = feats.detach().cpu().to(torch.float32).numpy().astype(np.float32)
        for pos, vec in zip(batch_pos, feats):
            all_vecs[pos] = vec
        batch_imgs.clear(); batch_pos.clear()

    t0 = time.perf_counter()
    for i, lid in enumerate(kept_ids):
        p = IMG_DIR / f"{lid}.jpg"
        try:
            img = Image.open(p).convert("RGB")
            batch_imgs.append(preprocess(img))
            batch_pos.append(i)
        except Exception:
            bad.append(lid)
        if len(batch_imgs) >= batch_size:
            _flush()
        if (i + 1) % 2000 == 0:
            dt = time.perf_counter() - t0
            log.info("  encoded %d/%d (%.0f img/s, bad=%d)",
                     i + 1, n, (i + 1) / max(dt, 1e-6), len(bad))
    _flush()

    # Zero out bad rows (we'll drop them from metadata).
    if bad:
        log.info("encode: %d images failed to decode — rows will be dropped", len(bad))
    EMBEDS.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDS, all_vecs)
    log.info("encode: wrote %s (%d × %d, %.1f MB)",
             EMBEDS, *all_vecs.shape, all_vecs.nbytes / 1e6)

    # Save the bad-ids list so stage 6 can skip them.
    (CACHE_DIR / "bad_image_ids.json").write_text(json.dumps(bad))
    return all_vecs


# ---------------------------------------------------------------------------
# Stage 6: build the FAISS IVF-PQ index
# ---------------------------------------------------------------------------
def stage_index(vectors: "numpy.ndarray", kept_ids: list[int]) -> tuple:
    import numpy as np
    import faiss

    bad_ids: set[int] = set()
    bad_path = CACHE_DIR / "bad_image_ids.json"
    if bad_path.is_file():
        bad_ids = set(json.loads(bad_path.read_text() or "[]"))
    good_positions = [i for i, lid in enumerate(kept_ids) if lid not in bad_ids]
    if len(good_positions) < len(kept_ids):
        log.info("faiss: dropping %d bad-decode rows", len(kept_ids) - len(good_positions))
        vectors = vectors[good_positions]
        kept_ids = [kept_ids[i] for i in good_positions]

    n, d = vectors.shape
    # Small-N shortcut: IVF-PQ needs ~40 training vectors per centroid, which
    # forces nlist=50 at n=2000 (still a 15 MB index with worse recall than
    # a 6 MB flat one). Use IndexFlatIP for n < 50K — we have the memory.
    if n < 50_000:
        log.info("faiss: n=%d < 50k, using IndexFlatIP (exact search)", n)
        index = faiss.IndexFlatIP(d)
        index.add(vectors)
    else:
        nlist = max(100, int(4 * math.sqrt(n)))
        nlist = min(nlist, n // 40)   # need ≥40 training vectors per centroid
        m = 16
        nbits = 8
        log.info("faiss: building IVF-PQ(nlist=%d, m=%d, nbits=%d) over %d × %d",
                 nlist, m, nbits, n, d)
        quantizer = faiss.IndexFlatIP(d)
        # METRIC_INNER_PRODUCT on L2-normalised vectors → inner product = cosine.
        index = faiss.IndexIVFPQ(quantizer, d, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
        train_size = min(n, max(nlist * 40, 10_000))
        train_idx = np.random.choice(n, size=train_size, replace=False)
        log.info("faiss: training on %d-sample", train_size)
        index.train(vectors[train_idx])
        log.info("faiss: adding %d vectors", n)
        index.add(vectors)
        index.nprobe = 16

    INDEX_OUT.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_OUT))
    log.info("faiss: wrote %s (%.1f MB)", INDEX_OUT, INDEX_OUT.stat().st_size / 1e6)
    return index, kept_ids


# ---------------------------------------------------------------------------
# Stage 7: write metadata.parquet aligned to final FAISS row order
# ---------------------------------------------------------------------------
def stage_metadata_out(kept_ids: list[int], classes: "pandas.DataFrame") -> None:
    import pandas as pd
    try:
        import reverse_geocoder as rg
    except Exception:
        rg = None

    by_lid = {int(r["landmark_id"]): r for _, r in classes.iterrows()}
    rows = []
    cc_calls = []
    for row_id, lid in enumerate(kept_ids):
        r = by_lid.get(lid)
        if r is None:
            continue
        rows.append({
            "row_id":        row_id,
            "landmark_id":   lid,
            "class_name":    r["class_name"],
            "wikimedia_url": r["wikimedia_url"],
            "lat":           float(r["lat"]),
            "lon":           float(r["lon"]),
            "country_code":  None,          # filled below
            "image_count":   int(r["image_count"]),
        })
        cc_calls.append((row_id, float(r["lat"]), float(r["lon"])))

    if rg is not None and cc_calls:
        log.info("metadata: reverse-geocoding %d coordinates (offline)", len(cc_calls))
        coords = [(a[1], a[2]) for a in cc_calls]
        res = rg.search(coords, mode=1)
        for (row_id, _lat, _lon), rr in zip(cc_calls, res):
            cc = (rr.get("cc") or "").upper() or None
            rows[row_id]["country_code"] = cc
    else:
        log.warning("metadata: reverse_geocoder unavailable — country_code column empty")

    out = __import__("pandas").DataFrame(rows)
    META_OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(META_OUT, index=False)
    log.info("metadata: wrote %s (%d rows)", META_OUT, len(out))

    ccs = (out["country_code"].dropna().value_counts() if "country_code" in out else {})
    if len(ccs):
        top = ccs.head(10)
        log.info("metadata: top-10 countries by class-count:")
        for cc, n in top.items():
            log.info("  %s  %d", cc, n)


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Build GLDv2 landmark index.")
    ap.add_argument("--max-classes", type=int, default=80_000,
                    help="Cap classes by image count (default 80k = full train_clean)")
    ap.add_argument("--clean-only", action="store_true", default=True,
                    help="Filter to train_clean subset (default true)")
    ap.add_argument("--no-clean-only", dest="clean_only", action="store_false")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--nominatim-fallback", action="store_true", default=False,
                    help="Fall back to Nominatim 1 req/s for Wikidata misses")
    ap.add_argument("--only", type=str, default=None,
                    help="Run only one stage: metadata|list|coords|download|encode|index|out")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    stages = ("metadata", "list", "coords", "download", "encode", "index", "out")
    run = set(stages) if args.only is None else {args.only}

    t0 = time.perf_counter()
    if "metadata" in run:
        stage_metadata()
    classes = None
    if "list" in run:
        classes = stage_class_list(args.max_classes, args.clean_only)
    if "coords" in run:
        if classes is None:
            import pandas as pd
            classes = pd.read_parquet(CLASS_LIST)
        classes = stage_coords(classes, args.nominatim_fallback)
    if "download" in run:
        if classes is None:
            import pandas as pd
            classes = pd.read_parquet(CLASS_LIST).merge(
                pd.read_parquet(COORDS_CACHE), on="landmark_id", how="left")
            classes = classes[classes["lat"].notna()].reset_index(drop=True)
        kept_ids = stage_download(classes, workers=args.workers)
    else:
        kept_ids = []
    if "encode" in run:
        if not kept_ids:
            # Derive from on-disk cache.
            kept_ids = sorted(int(p.stem) for p in IMG_DIR.glob("*.jpg"))
            log.info("encode: %d images on disk (no download stage this run)", len(kept_ids))
        stage_encode(kept_ids, batch_size=args.batch_size)
    if "index" in run or "out" in run:
        if not kept_ids:
            kept_ids = sorted(int(p.stem) for p in IMG_DIR.glob("*.jpg"))
        import numpy as np
        vectors = np.load(EMBEDS)
        # Align kept_ids to vectors length (encode may have dropped a bad row).
        if len(kept_ids) != len(vectors):
            log.warning("vectors has %d rows but kept_ids has %d — trusting disk order",
                        len(vectors), len(kept_ids))
            kept_ids = kept_ids[:len(vectors)]
        if "index" in run:
            _, kept_ids = stage_index(vectors, kept_ids)
        if "out" in run:
            if classes is None:
                import pandas as pd
                classes = pd.read_parquet(CLASS_LIST).merge(
                    pd.read_parquet(COORDS_CACHE), on="landmark_id", how="left")
                classes = classes[classes["lat"].notna()].reset_index(drop=True)
            stage_metadata_out(kept_ids, classes)

    log.info("build complete in %.1f min", (time.perf_counter() - t0) / 60)
    log.info("index:     %s (%.1f MB)",
             INDEX_OUT, INDEX_OUT.stat().st_size / 1e6 if INDEX_OUT.is_file() else -1)
    log.info("metadata:  %s (%.1f MB)",
             META_OUT, META_OUT.stat().st_size / 1e6 if META_OUT.is_file() else -1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
