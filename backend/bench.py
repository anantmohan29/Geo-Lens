"""GeoLens benchmark.

Fetches photographs (from Wikipedia hero images or local disk), sends each
to POST /api/investigate, and reports:
  - Top-1 and Top-5 geographic distance error
  - Country-level Top-1 accuracy (ISO-3166 alpha-2)
  - Per-image breakdown with the vision model's extracted signals

Two case sets:
  LANDMARKS — 15 famous places with exact ground-truth lat/lon. Easy for
    GeoCLIP; used as a positive-control regression suite.
  HARD      — 15 cases chosen to stress the failure modes the research
    report flagged: text-dominant (CJK/Arabic/Cyrillic), flag/emblem
    dominant, generic nature, lookalike geography, driving-side signals.
    Ground-truth here is primarily country-level; lat/lon is the city
    centre where applicable, None for cases with no single location
    (e.g. a plain flag image).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import requests

API = "http://127.0.0.1:8000"
UA = "GeoLens-Bench/1.0 (local research)"

BENCH_DIR = Path(__file__).resolve().parent / "bench_cache"
BENCH_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Case definitions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Case:
    label: str
    source: Literal["wiki", "file"]
    source_id: str               # Wikipedia title OR local filename under bench_cache/
    truth_lat: float | None      # None for non-place cases (e.g. plain flag)
    truth_lon: float | None
    truth_country: str           # ISO-3166 alpha-2
    category: str                # 'urban', 'rural', 'mountain', 'desert', 'military',
                                 # 'text', 'flag', 'nature', 'interior', 'lookalike'


LANDMARKS: list[Case] = [
    Case("Eiffel Tower",         "wiki", "Eiffel_Tower",        48.8584,   2.2945,  "FR", "urban"),
    Case("Big Ben",              "wiki", "Big_Ben",             51.5007,  -0.1246,  "GB", "urban"),
    Case("Colosseum",            "wiki", "Colosseum",           41.8902,  12.4922,  "IT", "urban"),
    Case("Sydney Opera House",   "wiki", "Sydney_Opera_House", -33.8568, 151.2153,  "AU", "urban"),
    Case("Statue of Liberty",    "wiki", "Statue_of_Liberty",   40.6892, -74.0445,  "US", "urban"),
    Case("Christ the Redeemer",  "wiki", "Christ_the_Redeemer_(statue)", -22.9519, -43.2105, "BR", "mountain"),
    Case("Taj Mahal",            "wiki", "Taj_Mahal",           27.1751,  78.0421,  "IN", "urban"),
    Case("Great Wall (Mutianyu)","wiki", "Mutianyu",            40.4319, 116.5704,  "CN", "rural"),
    Case("Burj Khalifa",         "wiki", "Burj_Khalifa",        25.1972,  55.2744,  "AE", "urban"),
    Case("Table Mountain",       "wiki", "Table_Mountain",     -33.9628,  18.4098,  "ZA", "mountain"),
    Case("Machu Picchu",         "wiki", "Machu_Picchu",       -13.1631, -72.5450,  "PE", "mountain"),
    Case("Mount Fuji",           "wiki", "Mount_Fuji",          35.3606, 138.7274,  "JP", "mountain"),
    Case("Pyramids of Giza",     "wiki", "Giza_pyramid_complex",29.9792,  31.1342,  "EG", "desert"),
    Case("Hagia Sophia",         "wiki", "Hagia_Sophia",        41.0086,  28.9802,  "TR", "urban"),
    Case("Petra",                "wiki", "Petra",               30.3285,  35.4444,  "JO", "desert"),
]

HARD_CASES: list[Case] = [
    # Text + emblem + flag dominant — the PRC tank baseline failure
    Case("PLA Type 99 tank",     "file", "hard_PLA_Type99_tank.jpg",
         None, None, "CN", "military"),
    # A Russian tank — same scene category, different country signals;
    # tests that we don't just slam everything to CN.
    Case("T-14 Armata",          "wiki", "T-14_Armata",
         None, None, "RU", "military"),
    # Dense CJK text + urban — famous enough that GeoCLIP may get it,
    # but the point is to confirm text evidence doesn't hurt.
    Case("Shibuya Crossing",     "wiki", "Shibuya_Crossing",
         35.6594, 139.7005, "JP", "text"),
    # Arabic signage in a market — no iconic architecture.
    Case("Souq Waqif",           "wiki", "Souq_Waqif",
         25.2866,  51.5333, "QA", "text"),
    # Cyrillic street scene.
    Case("Nevsky Prospekt",      "wiki", "Nevsky_Prospekt",
         59.9343,  30.3351, "RU", "text"),
    # English signs + LHT driving (double-decker bus often in the hero).
    Case("Oxford Street London", "wiki", "Oxford_Street",
         51.5152,  -0.1419, "GB", "text"),
    # Pure landscape, no text, no landmarks, generic mountain —
    # GeoCLIP alone struggles here.
    Case("Mount Kilimanjaro",    "wiki", "Mount_Kilimanjaro",
         -3.0674,  37.3556, "TZ", "nature"),
    # Antarctica — no country in CLDR terms; expect low country confidence.
    Case("Scott Base, Antarctica","wiki", "Scott_Base",
         -77.8497, 166.7682, "AQ", "nature"),
    # Generic Sahara dunes.
    Case("Erg Chebbi (Sahara)",  "wiki", "Erg_Chebbi",
         31.1522,  -4.0247, "MA", "desert"),
    # A photo that is primarily a flag — the pure flag-classifier test.
    Case("Flag of Japan",        "wiki", "Flag_of_Japan",
         None, None, "JP", "flag"),
    # Mongolian steppe — looks visually like Russia/Kazakhstan; the
    # differentiator is text/cultural, which GeoCLIP alone will miss.
    Case("Mongolian steppe",     "wiki", "Mongolian_Plateau",
         46.8625, 103.8467, "MN", "lookalike"),
    # Paris with the Eiffel Tower in frame and a street sign —
    # multi-source agreement case.
    Case("Place du Trocadéro",   "wiki", "Trocadéro,_Paris",
         48.8614,   2.2887, "FR", "urban"),
    # Russian landmark + Cyrillic — strong CJK/Cyrillic prior case.
    Case("Red Square",           "wiki", "Red_Square",
         55.7539,  37.6208, "RU", "urban"),
    # North Korea — rare emblem (Workers' Party star + Kim imagery).
    Case("Juche Tower, Pyongyang","wiki", "Juche_Tower",
         39.0177, 125.7636, "KP", "urban"),
    # Mecca — Arabic text + the Kaaba (very distinctive black cube).
    Case("Masjid al-Haram, Mecca","wiki", "Great_Mosque_of_Mecca",
         21.4225,  39.8262, "SA", "urban"),
]


# Map a reverse-geocoded place dict to ISO-3166 alpha-2 for country-accuracy.
# The reverse geocoder service returns country_code field when available;
# fall back to mapping common country names otherwise.
_NAME_TO_CC = {
    "France": "FR", "United Kingdom": "GB", "England": "GB", "Scotland": "GB",
    "Italy": "IT", "Australia": "AU", "United States": "US", "USA": "US",
    "Brazil": "BR", "India": "IN", "China": "CN", "United Arab Emirates": "AE",
    "South Africa": "ZA", "Peru": "PE", "Japan": "JP", "Egypt": "EG",
    "Turkey": "TR", "Türkiye": "TR", "Jordan": "JO", "Russia": "RU",
    "Russian Federation": "RU", "Qatar": "QA", "Tanzania": "TZ",
    "Morocco": "MA", "Mongolia": "MN", "Saudi Arabia": "SA",
    "North Korea": "KP", "Korea, Democratic People's Republic of": "KP",
    "Kazakhstan": "KZ", "Poland": "PL", "Spain": "ES", "Germany": "DE",
    "Estonia": "EE", "Romania": "RO", "Canada": "CA",
}


def _country_of(place: dict | None) -> str | None:
    if not place:
        return None
    cc = (place.get("country_code") or "").upper()
    if len(cc) == 2:
        return cc
    name = place.get("country")
    if name and name in _NAME_TO_CC:
        return _NAME_TO_CC[name]
    return None


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------
def _strip_query(url: str) -> str:
    return url.split("?", 1)[0]


def _fetch_wiki(title: str) -> bytes:
    local = BENCH_DIR / f"{title}.jpg"
    if local.exists() and local.stat().st_size > 10_000:
        return local.read_bytes()
    summary = requests.get(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}",
        headers={"User-Agent": UA},
        timeout=20,
    )
    summary.raise_for_status()
    s = summary.json()
    candidates = [
        _strip_query(s.get("originalimage", {}).get("source") or ""),
        _strip_query(s.get("thumbnail", {}).get("source") or ""),
    ]
    candidates = [c for c in candidates if c]
    if not candidates:
        raise RuntimeError(f"no image in summary for {title}")
    last_err: Exception | None = None
    for url in candidates:
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
            r.raise_for_status()
            local.write_bytes(r.content)
            return r.content
        except Exception as e:
            last_err = e
    raise RuntimeError(f"all image URLs failed for {title}: {last_err}")


def _load_file(name: str) -> bytes:
    path = BENCH_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found in bench_cache")
    return path.read_bytes()


def load_image(case: Case) -> bytes:
    if case.source == "wiki":
        return _fetch_wiki(case.source_id)
    if case.source == "file":
        return _load_file(case.source_id)
    raise ValueError(f"unknown source {case.source}")


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
def haversine_km(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    R = 6371.0
    la1, la2 = math.radians(a_lat), math.radians(b_lat)
    dlat = la2 - la1
    dlon = math.radians(b_lon - a_lon)
    h = math.sin(dlat / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlon / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def investigate(image_bytes: bytes, filename: str) -> dict:
    files = {"image": (filename, image_bytes, "image/jpeg")}
    data = {"top_k": "10"}
    r = requests.post(f"{API}/api/investigate", files=files, data=data, timeout=180)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(cases: list[Case], out_path: Path) -> dict:
    results: list[dict] = []
    for i, c in enumerate(cases, 1):
        print(f"[{i:2d}/{len(cases)}] {c.label:28s} ({c.category:>9s} / {c.truth_country}) …", flush=True)
        t0 = time.perf_counter()
        try:
            img = load_image(c)
        except Exception as e:
            print(f"    load failed: {e}")
            results.append({"label": c.label, "source": c.source, "source_id": c.source_id,
                            "category": c.category, "truth_country": c.truth_country,
                            "truth": [c.truth_lat, c.truth_lon],
                            "error": f"load: {e}"})
            continue
        try:
            inv = investigate(img, f"{c.source_id}")
        except Exception as e:
            print(f"    investigate failed: {e}")
            results.append({"label": c.label, "source": c.source, "source_id": c.source_id,
                            "category": c.category, "truth_country": c.truth_country,
                            "truth": [c.truth_lat, c.truth_lon],
                            "error": f"investigate: {e}"})
            continue

        preds = inv.get("predictions", [])
        top1 = preds[0] if preds else None
        top5 = preds[:5]

        top1_err = None
        top5_err = None
        if top1 and c.truth_lat is not None and c.truth_lon is not None:
            top1_err = haversine_km(c.truth_lat, c.truth_lon, top1["lat"], top1["lon"])
            top5_err = min(haversine_km(c.truth_lat, c.truth_lon, p["lat"], p["lon"])
                           for p in top5)

        top1_cc = _country_of(top1.get("place") if top1 else None)
        country_match = (top1_cc == c.truth_country) if top1_cc else False

        vision = inv.get("vision", {})
        v_signals = {
            "ok": vision.get("ok", False),
            "languages": vision.get("detected_languages", []),
            "visible_text": vision.get("visible_text", []),
            "landmark_candidates": vision.get("landmark_candidates", []),
            "vehicle_hints": vision.get("vehicle_hints"),
        }

        dur = time.perf_counter() - t0
        results.append({
            "label": c.label,
            "source": c.source, "source_id": c.source_id,
            "category": c.category,
            "truth_country": c.truth_country,
            "truth": [c.truth_lat, c.truth_lon],
            "top1": {"lat": top1["lat"], "lon": top1["lon"],
                     "provider": top1["provider"],
                     "place": top1.get("place"),
                     "country_cc": top1_cc,
                     "confidence": top1["confidence"]} if top1 else None,
            "top1_err_km": top1_err,
            "top5_err_km": top5_err,
            "country_match": country_match,
            "n_predictions": len(preds),
            "evidence_kinds": sorted({e["kind"] for e in inv.get("evidence", [])}),
            "vision": v_signals,
            "processing_ms": inv.get("processing_ms", 0),
            "wall_s": round(dur, 2),
        })

        if top1_err is not None:
            place = top1.get("place") or {}
            where = place.get("city") or place.get("state") or place.get("country") or f"{top1['lat']:.2f},{top1['lon']:.2f}"
            mark = "OK" if country_match else "XX"
            print(f"    [{mark}] top1: {where:28s}  cc={top1_cc or '??'}  err={top1_err:8.1f} km  top5_best={top5_err:.1f} km  {dur:.1f}s")
        elif top1:
            place = top1.get("place") or {}
            where = place.get("city") or place.get("country") or f"{top1['lat']:.2f},{top1['lon']:.2f}"
            mark = "OK" if country_match else "XX"
            print(f"    [{mark}] top1: {where:28s}  cc={top1_cc or '??'}  (no lat/lon truth)  {dur:.1f}s")
        else:
            print(f"    no predictions ({dur:.1f}s)")

    # ---- summary ----
    with_err = [r for r in results if r.get("top1_err_km") is not None]
    with_cc  = [r for r in results if r.get("top1") is not None]
    errs = [r["top1_err_km"] for r in with_err]
    top5s = [r["top5_err_km"] for r in with_err]

    def acc(xs, t): return (sum(1 for x in xs if x <= t) / len(xs)) if xs else 0.0

    summary = {
        "n_total": len(results),
        "n_with_lat_lon_truth": len(with_err),
        "n_with_country_truth": len(with_cc),
        "n_errors": sum(1 for r in results if "error" in r),
        "top1": {
            "median_err_km": statistics.median(errs) if errs else None,
            "mean_err_km":   statistics.mean(errs)   if errs else None,
            "acc_1km":    acc(errs, 1),
            "acc_25km":   acc(errs, 25),
            "acc_200km":  acc(errs, 200),
            "acc_750km":  acc(errs, 750),
            "acc_2500km": acc(errs, 2500),
        },
        "top5": {
            "median_err_km": statistics.median(top5s) if top5s else None,
            "mean_err_km":   statistics.mean(top5s)   if top5s else None,
            "acc_1km":    acc(top5s, 1),
            "acc_25km":   acc(top5s, 25),
            "acc_200km":  acc(top5s, 200),
        },
        "country": {
            "top1_accuracy": sum(1 for r in with_cc if r["country_match"]) / len(with_cc) if with_cc else 0.0,
            "n_matched":     sum(1 for r in with_cc if r["country_match"]),
            "n_mismatched":  sum(1 for r in with_cc if not r["country_match"]),
        },
    }

    out = {"summary": summary, "results": results}
    out_path.write_text(json.dumps(out, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", choices=["landmarks", "hard", "all"], default="all")
    ap.add_argument("--out", default=None, help="results.json output path")
    ap.add_argument("--only", type=str, default=None,
                    help="comma-separated label/source_id filter")
    args = ap.parse_args()

    try:
        requests.get(f"{API}/api/health", timeout=3).raise_for_status()
    except Exception as e:
        print(f"Backend not reachable at {API}: {e}", file=sys.stderr)
        return 2

    if args.cases == "landmarks":
        cases = LANDMARKS
        default_out = "results_landmarks.json"
    elif args.cases == "hard":
        cases = HARD_CASES
        default_out = "results_hard.json"
    else:
        cases = LANDMARKS + HARD_CASES
        default_out = "results.json"

    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c.label in wanted or c.source_id in wanted]

    out_path = Path(args.out) if args.out else BENCH_DIR / default_out
    summary = run(cases, out_path)
    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nFull results → {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
