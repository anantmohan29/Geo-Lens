"""OSINT reverse-image search support.

Builds deep links to external search engines, and (opt-in only) uploads
the image to an anonymous host so those engines can fetch it.

Privacy note (per the mission brief, Section 3 Agent 4): the share step
is NEVER called automatically. It happens only when the user explicitly
posts to /api/share.
"""
from __future__ import annotations

import logging
from urllib.parse import quote

import requests

log = logging.getLogger("osint")
USER_AGENT = "geolens/0.1 (local-dev)"


# ---------------------------------------------------------------------------
# Anonymous hosts (tried in order).
# ---------------------------------------------------------------------------
def _upload_0x0(payload: bytes, filename: str, mime: str) -> str | None:
    try:
        r = requests.post(
            "https://0x0.st",
            files={"file": (filename, payload, mime)},
            data={"expires": "24"},
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        )
        if r.status_code == 200 and r.text.strip().startswith("http"):
            return r.text.strip()
    except Exception as e:
        log.warning("0x0.st upload failed: %s", e)
    return None


def _upload_catbox(payload: bytes, filename: str, mime: str) -> str | None:
    try:
        r = requests.post(
            "https://catbox.moe/user/api.php",
            data={"reqtype": "fileupload"},
            files={"fileToUpload": (filename, payload, mime)},
            headers={"User-Agent": USER_AGENT},
            timeout=30,
        )
        if r.status_code == 200 and r.text.strip().startswith("http"):
            return r.text.strip()
    except Exception as e:
        log.warning("catbox upload failed: %s", e)
    return None


def _upload_tmpfiles(payload: bytes, filename: str, mime: str) -> str | None:
    try:
        r = requests.post(
            "https://tmpfiles.org/api/v1/upload",
            files={"file": (filename, payload, mime)},
            headers={"User-Agent": USER_AGENT},
            timeout=30,
        )
        if r.status_code == 200:
            url = (r.json().get("data") or {}).get("url", "")
            if url:
                return url.replace("tmpfiles.org/", "tmpfiles.org/dl/")
    except Exception as e:
        log.warning("tmpfiles upload failed: %s", e)
    return None


HOSTS = (
    ("0x0.st",       _upload_0x0),
    ("catbox.moe",   _upload_catbox),
    ("tmpfiles.org", _upload_tmpfiles),
)


def share(payload: bytes, filename: str, mime: str) -> dict:
    """Try each host in turn. Returns {url, host, attempts} or {error, attempts}."""
    attempts = []
    for name, fn in HOSTS:
        url = fn(payload, filename, mime)
        attempts.append({"host": name, "ok": bool(url)})
        if url:
            return {"url": url, "host": name, "attempts": attempts}
    return {"error": "all upload hosts failed", "attempts": attempts}


# ---------------------------------------------------------------------------
# Reverse-search URL builders (never auto-fired)
# ---------------------------------------------------------------------------
def reverse_search_urls(public_url: str) -> dict[str, str]:
    enc = quote(public_url, safe="")
    return {
        "google_lens":   f"https://lens.google.com/uploadbyurl?url={enc}",
        "google_images": f"https://www.google.com/searchbyimage?image_url={enc}",
        "yandex":        f"https://yandex.com/images/search?rpt=imageview&url={enc}",
        "bing":          f"https://www.bing.com/images/search?view=detailv2&iss=sbi&q=imgurl:{enc}",
        "tineye":        f"https://tineye.com/search?url={enc}",
    }
