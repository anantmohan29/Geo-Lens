"""TinEye reverse-image lookup.

Submits the uploaded image to the TinEye API and turns the hit list into a
country distribution via domain-TLD heuristics. Wrapped as an `EvidenceItem`
(source="tineye") by `main.py`, not a coordinate predictor — reverse-image
results are strongest as country-level priors.

Lazy, offline-safe: without `TINEYE_API_KEY` the module stays dormant and
`available()` returns False. No scraping fallback — we do not scrape search
providers without explicit consent.
"""
from __future__ import annotations

import base64
import logging
import os
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import requests

log = logging.getLogger("tineye")

API_KEY = os.environ.get("TINEYE_API_KEY", "").strip()
API_URL = os.environ.get("TINEYE_URL", "https://api.tineye.com/rest/search/").rstrip("/")
TIMEOUT = int(os.environ.get("TINEYE_TIMEOUT", "20"))
RETRIES = 2

# ---------------------------------------------------------------------------
# TLD → ISO-3166-1 alpha-2 (ccTLD only; generic .com/.org/.net left out)
# ---------------------------------------------------------------------------
TLD_TO_CC: dict[str, str] = {
    "ad": "AD", "ae": "AE", "af": "AF", "ag": "AG", "al": "AL", "am": "AM",
    "ao": "AO", "ar": "AR", "at": "AT", "au": "AU", "az": "AZ", "ba": "BA",
    "bb": "BB", "bd": "BD", "be": "BE", "bf": "BF", "bg": "BG", "bh": "BH",
    "bi": "BI", "bj": "BJ", "bn": "BN", "bo": "BO", "br": "BR", "bs": "BS",
    "bt": "BT", "bw": "BW", "by": "BY", "bz": "BZ", "ca": "CA", "cd": "CD",
    "cf": "CF", "cg": "CG", "ch": "CH", "ci": "CI", "cl": "CL", "cm": "CM",
    "cn": "CN", "co": "CO", "cr": "CR", "cu": "CU", "cv": "CV", "cy": "CY",
    "cz": "CZ", "de": "DE", "dj": "DJ", "dk": "DK", "dm": "DM", "do": "DO",
    "dz": "DZ", "ec": "EC", "ee": "EE", "eg": "EG", "er": "ER", "es": "ES",
    "et": "ET", "fi": "FI", "fj": "FJ", "fm": "FM", "fr": "FR", "ga": "GA",
    "gb": "GB", "uk": "GB", "gd": "GD", "ge": "GE", "gh": "GH", "gm": "GM",
    "gn": "GN", "gq": "GQ", "gr": "GR", "gt": "GT", "gw": "GW", "gy": "GY",
    "hk": "HK", "hn": "HN", "hr": "HR", "ht": "HT", "hu": "HU", "id": "ID",
    "ie": "IE", "il": "IL", "in": "IN", "iq": "IQ", "ir": "IR", "is": "IS",
    "it": "IT", "jm": "JM", "jo": "JO", "jp": "JP", "ke": "KE", "kg": "KG",
    "kh": "KH", "ki": "KI", "km": "KM", "kn": "KN", "kp": "KP", "kr": "KR",
    "kw": "KW", "kz": "KZ", "la": "LA", "lb": "LB", "lc": "LC", "li": "LI",
    "lk": "LK", "lr": "LR", "ls": "LS", "lt": "LT", "lu": "LU", "lv": "LV",
    "ly": "LY", "ma": "MA", "mc": "MC", "md": "MD", "me": "ME", "mg": "MG",
    "mh": "MH", "mk": "MK", "ml": "ML", "mm": "MM", "mn": "MN", "mr": "MR",
    "mt": "MT", "mu": "MU", "mv": "MV", "mw": "MW", "mx": "MX", "my": "MY",
    "mz": "MZ", "na": "NA", "ne": "NE", "ng": "NG", "ni": "NI", "nl": "NL",
    "no": "NO", "np": "NP", "nr": "NR", "nz": "NZ", "om": "OM", "pa": "PA",
    "pe": "PE", "pg": "PG", "ph": "PH", "pk": "PK", "pl": "PL", "ps": "PS",
    "pt": "PT", "pw": "PW", "py": "PY", "qa": "QA", "ro": "RO", "rs": "RS",
    "ru": "RU", "rw": "RW", "sa": "SA", "sb": "SB", "sc": "SC", "sd": "SD",
    "se": "SE", "sg": "SG", "si": "SI", "sk": "SK", "sl": "SL", "sm": "SM",
    "sn": "SN", "so": "SO", "sr": "SR", "ss": "SS", "st": "ST", "sv": "SV",
    "sy": "SY", "sz": "SZ", "td": "TD", "tg": "TG", "th": "TH", "tj": "TJ",
    "tl": "TL", "tm": "TM", "tn": "TN", "to": "TO", "tr": "TR", "tt": "TT",
    "tv": "TV", "tw": "TW", "tz": "TZ", "ua": "UA", "ug": "UG", "us": "US",
    "uy": "UY", "uz": "UZ", "va": "VA", "vc": "VC", "ve": "VE", "vn": "VN",
    "vu": "VU", "ws": "WS", "ye": "YE", "za": "ZA", "zm": "ZM", "zw": "ZW",
}

# Known second-level ccTLD patterns ("foo.co.uk" → GB, "bar.com.br" → BR).
# Ordered by longest-first in _domain_to_cc.
SECOND_LEVEL: dict[str, str] = {
    "co.uk": "GB", "org.uk": "GB", "ac.uk": "GB", "gov.uk": "GB",
    "com.au": "AU", "net.au": "AU", "org.au": "AU", "gov.au": "AU",
    "com.br": "BR", "com.cn": "CN", "org.cn": "CN", "gov.cn": "CN",
    "co.jp": "JP", "ac.jp": "JP", "or.jp": "JP", "go.jp": "JP",
    "co.kr": "KR", "co.in": "IN", "co.id": "ID", "co.za": "ZA",
    "co.nz": "NZ", "com.mx": "MX", "com.ar": "AR", "com.tr": "TR",
    "com.sg": "SG", "com.hk": "HK", "com.tw": "TW", "com.ph": "PH",
    "com.vn": "VN", "com.my": "MY", "com.pk": "PK",
}


@dataclass
class TineyeResult:
    ok: bool = False
    matches: list[dict] = field(default_factory=list)
    inferred_countries: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    raw: dict | None = None


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------
def available() -> bool:
    if os.environ.get("GEOLENS_TINEYE", "1") == "0":
        return False
    if not API_KEY:
        log.info("TinEye disabled: no API key set")
        return False
    return True


def _domain_to_cc(domain: str) -> str | None:
    """Return ISO-3166-1 alpha-2 for a URL's hostname, or None for a generic TLD."""
    if not domain:
        return None
    host = domain.lower().strip(".")
    # Longest second-level match first.
    for sld, cc in SECOND_LEVEL.items():
        if host.endswith("." + sld) or host == sld:
            return cc
    tld = host.rsplit(".", 1)[-1]
    return TLD_TO_CC.get(tld)


def _inferred_countries(matches: list[dict]) -> dict[str, float]:
    """Normalize domain→cc counts into a score distribution in [0, 1]."""
    if not matches:
        return {}
    counts: dict[str, int] = {}
    for m in matches:
        cc = _domain_to_cc(m.get("domain", ""))
        if cc:
            counts[cc] = counts.get(cc, 0) + 1
    total = sum(counts.values())
    if total == 0:
        return {}
    return {cc: n / total for cc, n in counts.items()}


def _call_once(image_bytes: bytes) -> dict:
    """POST image to TinEye. Returns parsed JSON body."""
    files = {
        "image_upload": ("query.jpg", image_bytes, "application/octet-stream"),
    }
    # TinEye uses HTTP Basic auth with the API key as username; empty password.
    auth = (API_KEY, "")
    r = requests.post(API_URL, files=files, auth=auth, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def lookup(image_bytes: bytes) -> TineyeResult:
    """Submit image and summarise matches into a country distribution."""
    if not image_bytes:
        return TineyeResult(ok=False, error="empty image")
    if not available():
        return TineyeResult(ok=False, error="TinEye unavailable (no API key or disabled)")

    last_err = ""
    raw: dict | None = None

    for attempt in range(RETRIES + 1):
        try:
            raw = _call_once(image_bytes)
            if attempt > 0:
                log.info("TinEye succeeded on attempt %d", attempt + 1)
            break
        except requests.HTTPError as e:
            status = getattr(e.response, "status_code", 0)
            last_err = f"HTTP {status}: {e}"
            if 500 <= status < 600 and attempt < RETRIES:
                log.warning("TinEye attempt %d/%d retryable: %s",
                            attempt + 1, RETRIES + 1, last_err)
                time.sleep(1.0)
                continue
            log.warning("TinEye attempt %d/%d failed: %s",
                        attempt + 1, RETRIES + 1, last_err)
            return TineyeResult(ok=False, error=last_err)
        except (requests.ConnectionError, requests.Timeout) as e:
            last_err = str(e)
            log.warning("TinEye attempt %d/%d connection error: %s",
                        attempt + 1, RETRIES + 1, last_err)
            if attempt < RETRIES:
                time.sleep(1.0)
                continue
            return TineyeResult(ok=False, error=last_err)
        except Exception as e:
            last_err = str(e)
            log.warning("TinEye attempt %d/%d: %s",
                        attempt + 1, RETRIES + 1, last_err)
            return TineyeResult(ok=False, error=last_err)

    if raw is None:
        return TineyeResult(ok=False, error=last_err or "no response")

    matches: list[dict] = []
    # TinEye's result envelope: {"results": {"matches": [...]}, "stats": {...}, ...}
    results_block = raw.get("results") if isinstance(raw.get("results"), dict) else {}
    for m in (results_block.get("matches") or []):
        # Each match carries `backlinks`, each with `url`, `crawl_date`, `backlink`.
        score = float(m.get("score") or 0.0)
        for bl in (m.get("backlinks") or []):
            url = bl.get("url") or bl.get("backlink") or ""
            if not url:
                continue
            domain = urlparse(url).netloc
            matches.append({
                "url": url,
                "domain": domain,
                "score": score,
                "page_title": bl.get("backlink") or None,
            })

    return TineyeResult(
        ok=True,
        matches=matches,
        inferred_countries=_inferred_countries(matches),
        error=None,
        raw=raw,
    )
