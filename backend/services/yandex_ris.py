"""Yandex Images reverse-image lookup.

A free, no-API-key alternative to TinEye's paid endpoint: Yandex has no
image-search API (its `/dev/xml` service is text-only), so this module
drives Yandex's public reverse-image page with a headless Chromium under
Playwright. Picarta/GeoSeer use the same signal under the hood.

Design mirrors `services.tineye`:
  - `available()`             — guard for env + Playwright + chromium binary
  - `lookup(bytes)`           — returns `YandexResult(ok, matches,
                                 inferred_countries, error, raw)`
  - `inferred_countries`      — domain-TLD → ISO alpha-2 distribution
  - `EvidenceItem` compatible — drops into the reranker's `yandex_ris`
                                 ALPHA slot (same math as `tineye`).

Operational notes (documented, not bypassed):
  - Yandex captcha-walls aggressively on repeat/foreign traffic; a captcha
    is returned as `ok=False, error="captcha"` and NOT retried in a loop.
  - Each call spins a headless Chromium (~500 MB RSS), so we serialize via
    a module-level lock. Do NOT run on every API request from a hot path
    without an upstream gate (e.g. only after the cheap providers failed).
  - Results are cached in-process by image SHA-256, bounded to CACHE_SIZE.
    Re-uploads hit cache; across restarts the cache is cold.
  - Playwright's bundled Chromium installs into `~/.cache/ms-playwright/`
    without root; `pip install playwright && playwright install chromium`.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from urllib.parse import urlparse

log = logging.getLogger("yandex_ris")

TIMEOUT          = int(os.environ.get("YANDEX_RIS_TIMEOUT", "30"))
MAX_RESULTS      = int(os.environ.get("YANDEX_RIS_MAX_RESULTS", "30"))
CACHE_SIZE       = int(os.environ.get("YANDEX_RIS_CACHE_SIZE", "128"))
HEADLESS         = os.environ.get("YANDEX_RIS_HEADLESS", "1") != "0"
USER_AGENT       = os.environ.get(
    "YANDEX_RIS_UA",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36",
)
ENTRY_URL        = os.environ.get("YANDEX_RIS_URL", "https://yandex.com/images/")

# Reuse the TLD→country mapping from tineye to stay DRY. Fallback inline if
# tineye isn't importable for any reason (keep this module self-sufficient).
try:
    from services.tineye import _domain_to_cc, _inferred_countries   # type: ignore
except Exception:  # pragma: no cover
    _domain_to_cc = None
    _inferred_countries = None


@dataclass
class YandexResult:
    ok: bool = False
    matches: list[dict] = field(default_factory=list)
    inferred_countries: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    raw: dict | None = None


# ---------------------------------------------------------------------------
# Lock + in-process cache
# ---------------------------------------------------------------------------
_lock: threading.Lock = threading.Lock()
_async_lock: asyncio.Lock | None = None   # lazy — created on first `alookup()`
_cache: "OrderedDict[str, YandexResult]" = OrderedDict()


def _get_async_lock() -> asyncio.Lock:
    """Lazy singleton so module import doesn't need a running event loop."""
    global _async_lock
    if _async_lock is None:
        _async_lock = asyncio.Lock()
    return _async_lock


def _cache_get(digest: str) -> YandexResult | None:
    if digest in _cache:
        v = _cache.pop(digest)
        _cache[digest] = v
        return v
    return None


def _cache_put(digest: str, result: YandexResult) -> None:
    if digest in _cache:
        _cache.pop(digest)
    _cache[digest] = result
    while len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------
def available() -> bool:
    """Whether the module CAN be used (env + playwright + chromium)."""
    if os.environ.get("GEOLENS_YANDEX_RIS", "1") == "0":
        return False
    try:
        import playwright  # noqa: F401
        from playwright.sync_api import sync_playwright  # noqa: F401
    except Exception:
        log.info("Yandex RIS disabled: playwright not installed")
        return False
    pw_cache = os.path.expanduser("~/.cache/ms-playwright")
    if not os.path.isdir(pw_cache):
        log.info("Yandex RIS disabled: ms-playwright cache missing (run `playwright install chromium`)")
        return False
    has_chromium = any(name.startswith("chromium") for name in os.listdir(pw_cache))
    if not has_chromium:
        log.info("Yandex RIS disabled: no chromium in ms-playwright cache")
        return False
    if _domain_to_cc is None or _inferred_countries is None:
        log.info("Yandex RIS disabled: tineye TLD helpers unavailable")
        return False
    return True


# ---------------------------------------------------------------------------
# Scrape
# ---------------------------------------------------------------------------
def _scrape(image_bytes: bytes) -> YandexResult:
    """Drive a headless Chromium through Yandex's reverse-image flow."""
    from playwright.sync_api import TimeoutError as PWTimeoutError, sync_playwright

    tmp_path: str | None = None
    try:
        tmp = tempfile.NamedTemporaryFile(prefix="yandex_ris_", suffix=".jpg", delete=False)
        tmp.write(image_bytes); tmp.flush(); tmp.close()
        tmp_path = tmp.name

        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=HEADLESS,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                ],
            )
            try:
                ctx = browser.new_context(
                    user_agent=USER_AGENT,
                    viewport={"width": 1366, "height": 768},
                    locale="en-US",
                    timezone_id="UTC",
                    java_script_enabled=True,
                    extra_http_headers={
                        "Accept-Language": "en-US,en;q=0.9",
                    },
                )
                # A tiny stealth nudge — hide navigator.webdriver before any
                # page script runs. Full stealth is a bigger plugin; this
                # one line passes the shallowest detection.
                ctx.add_init_script(
                    "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
                )
                page = ctx.new_page()
                page.goto(ENTRY_URL, wait_until="domcontentloaded",
                          timeout=TIMEOUT * 1000)

                # Try to attach the image to the first file input on the page.
                # Yandex's CBIR (content-based image retrieval) input exists
                # in the DOM even when the overlay button is what the user
                # clicks — setInputFiles on the hidden <input> triggers the
                # same upload pipeline without us needing to click anything.
                try:
                    # Yandex's CBIR input ships with `hidden` attribute, so we
                    # must wait for `attached`, not the default `visible`.
                    page.wait_for_selector("input[type=file]",
                                           state="attached", timeout=10_000)
                    page.locator("input[type=file]").first.set_input_files(tmp_path)
                except Exception as e:
                    return YandexResult(ok=False, error=f"upload input not found: {e}")

                # Wait for the results URL (contains cbir_id=) OR a visible
                # "sites" section that lists match pages.
                try:
                    page.wait_for_url("**cbir_id**", timeout=TIMEOUT * 1000)
                except PWTimeoutError:
                    try:
                        page.wait_for_selector(
                            "a[href^='http']", timeout=5_000, state="attached",
                        )
                    except PWTimeoutError:
                        return YandexResult(ok=False, error="timed out waiting for results")

                current = page.url
                if "showcaptcha" in current or "captcha" in current.lower():
                    return YandexResult(ok=False, error="captcha", raw={"url": current})
                # Secondary captcha heuristic: body contains the SmartCaptcha script
                try:
                    if page.locator("div.CheckboxCaptcha").count() > 0 \
                       or page.locator("iframe[src*='captcha']").count() > 0:
                        return YandexResult(ok=False, error="captcha", raw={"url": current})
                except Exception:
                    pass

                # Harvest all outbound anchors; filter out Yandex's own hosts
                # and dedupe by domain.
                _YANDEX_HOSTS = (
                    "yandex.com", "yandex.ru", "yandex.net", "yandex.ua",
                    "ya.ru", "yastatic.net", "clck.ru",
                )
                anchors = page.locator("a[href^='http']").all()
                seen_domains: set[str] = set()
                matches: list[dict] = []
                for a in anchors[:500]:
                    try:
                        href = a.get_attribute("href") or ""
                    except Exception:
                        continue
                    if not href.startswith("http"):
                        continue
                    domain = urlparse(href).netloc.lower()
                    if not domain:
                        continue
                    if any(domain == h or domain.endswith("." + h) for h in _YANDEX_HOSTS):
                        continue
                    if domain in seen_domains:
                        continue
                    seen_domains.add(domain)
                    try:
                        title = (a.inner_text(timeout=200) or "").strip()[:200]
                    except Exception:
                        title = ""
                    matches.append({
                        "url": href,
                        "domain": domain,
                        "score": 1.0,
                        "page_title": title or None,
                    })
                    if len(matches) >= MAX_RESULTS:
                        break

                return YandexResult(
                    ok=True,
                    matches=matches,
                    inferred_countries=_inferred_countries(matches) if _inferred_countries else {},
                    error=None,
                    raw={"url": current, "n_anchors": len(anchors)},
                )
            finally:
                try:
                    browser.close()
                except Exception:
                    pass
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Async scrape — same flow as `_scrape` but uses `async_playwright()` so it
# can be awaited from within a running asyncio loop (FastAPI handlers).
# Kept in parallel with `_scrape` rather than factored: Playwright's sync
# and async Page objects have different call shapes (methods vs awaitables),
# so the shared protocol would need either anyio bridging or a lot of
# conditional-await noise. Two readable implementations beat one clever one.
# ---------------------------------------------------------------------------
async def _scrape_async(image_bytes: bytes) -> YandexResult:
    from playwright.async_api import TimeoutError as PWTimeoutError, async_playwright

    tmp_path: str | None = None
    try:
        tmp = tempfile.NamedTemporaryFile(prefix="yandex_ris_", suffix=".jpg", delete=False)
        tmp.write(image_bytes); tmp.flush(); tmp.close()
        tmp_path = tmp.name

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                headless=HEADLESS,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                ],
            )
            try:
                ctx = await browser.new_context(
                    user_agent=USER_AGENT,
                    viewport={"width": 1366, "height": 768},
                    locale="en-US",
                    timezone_id="UTC",
                    java_script_enabled=True,
                    extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
                )
                await ctx.add_init_script(
                    "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
                )
                page = await ctx.new_page()
                await page.goto(ENTRY_URL, wait_until="domcontentloaded",
                                timeout=TIMEOUT * 1000)

                try:
                    await page.wait_for_selector(
                        "input[type=file]", state="attached", timeout=10_000,
                    )
                    await page.locator("input[type=file]").first.set_input_files(tmp_path)
                except Exception as e:
                    return YandexResult(ok=False, error=f"upload input not found: {e}")

                try:
                    await page.wait_for_url("**cbir_id**", timeout=TIMEOUT * 1000)
                except PWTimeoutError:
                    try:
                        await page.wait_for_selector(
                            "a[href^='http']", timeout=5_000, state="attached",
                        )
                    except PWTimeoutError:
                        return YandexResult(ok=False, error="timed out waiting for results")

                current = page.url
                if "showcaptcha" in current or "captcha" in current.lower():
                    return YandexResult(ok=False, error="captcha", raw={"url": current})
                try:
                    if await page.locator("div.CheckboxCaptcha").count() > 0 \
                       or await page.locator("iframe[src*='captcha']").count() > 0:
                        return YandexResult(ok=False, error="captcha", raw={"url": current})
                except Exception:
                    pass

                _YANDEX_HOSTS = (
                    "yandex.com", "yandex.ru", "yandex.net", "yandex.ua",
                    "ya.ru", "yastatic.net", "clck.ru",
                )
                anchors = await page.locator("a[href^='http']").all()
                seen_domains: set[str] = set()
                matches: list[dict] = []
                for a in anchors[:500]:
                    try:
                        href = await a.get_attribute("href") or ""
                    except Exception:
                        continue
                    if not href.startswith("http"):
                        continue
                    domain = urlparse(href).netloc.lower()
                    if not domain:
                        continue
                    if any(domain == h or domain.endswith("." + h) for h in _YANDEX_HOSTS):
                        continue
                    if domain in seen_domains:
                        continue
                    seen_domains.add(domain)
                    try:
                        title = (await a.inner_text(timeout=200) or "").strip()[:200]
                    except Exception:
                        title = ""
                    matches.append({
                        "url": href,
                        "domain": domain,
                        "score": 1.0,
                        "page_title": title or None,
                    })
                    if len(matches) >= MAX_RESULTS:
                        break

                return YandexResult(
                    ok=True,
                    matches=matches,
                    inferred_countries=_inferred_countries(matches) if _inferred_countries else {},
                    error=None,
                    raw={"url": current, "n_anchors": len(anchors)},
                )
            finally:
                try:
                    await browser.close()
                except Exception:
                    pass
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def lookup(image_bytes: bytes) -> YandexResult:
    """Sync entry — benches, scripts, or anything NOT inside an asyncio loop.

    Cached by SHA-256 within the process. Serialized by a module-level
    threading lock so concurrent callers don't spawn multiple headless
    Chromes. For FastAPI route handlers, call `alookup()` instead — this
    function uses `sync_playwright()` which raises inside a running loop.
    """
    if not image_bytes:
        return YandexResult(ok=False, error="empty image")
    if not available():
        return YandexResult(
            ok=False,
            error="Yandex RIS unavailable (playwright/chromium missing or disabled)",
        )

    digest = hashlib.sha256(image_bytes).hexdigest()
    cached = _cache_get(digest)
    if cached is not None:
        log.info("Yandex RIS cache hit %s", digest[:12])
        return cached

    with _lock:
        # Re-check inside the lock in case another thread filled it.
        cached = _cache_get(digest)
        if cached is not None:
            return cached
        try:
            result = _scrape(image_bytes)
        except Exception as e:
            log.exception("Yandex RIS scrape failed")
            result = YandexResult(ok=False, error=f"scrape exception: {e}")
        _cache_put(digest, result)
        return result


async def alookup(image_bytes: bytes) -> YandexResult:
    """Async entry — for FastAPI route handlers and anything already
    inside an asyncio loop. Uses `async_playwright()` under the hood.

    Shares the SHA-256 cache with `lookup()`, but has its own asyncio
    lock. Don't mix sync `lookup()` and async `alookup()` concurrently
    from the same process — the two locks are independent, so a brief
    race could spawn two headless Chromes. In the normal split (server
    uses `alookup`, benches/scripts use `lookup`) they never coexist.
    """
    if not image_bytes:
        return YandexResult(ok=False, error="empty image")
    if not available():
        return YandexResult(
            ok=False,
            error="Yandex RIS unavailable (playwright/chromium missing or disabled)",
        )

    digest = hashlib.sha256(image_bytes).hexdigest()
    cached = _cache_get(digest)
    if cached is not None:
        log.info("Yandex RIS cache hit %s", digest[:12])
        return cached

    async with _get_async_lock():
        cached = _cache_get(digest)
        if cached is not None:
            return cached
        try:
            result = await _scrape_async(image_bytes)
        except Exception as e:
            log.exception("Yandex RIS async scrape failed")
            result = YandexResult(ok=False, error=f"scrape exception: {e}")
        _cache_put(digest, result)
        return result


# ---------------------------------------------------------------------------
# ## Integration note for main.py
# ---------------------------------------------------------------------------
# Add at the module imports:
#     from services import yandex_ris
# Add an env flag near the other GEOLENS_* flags:
#     YANDEX_RIS_ENABLED = os.environ.get("GEOLENS_YANDEX_RIS", "1") != "0"
#
# IMPORTANT: FastAPI route handlers run inside an asyncio loop, so call
# the async entry point: `await yandex_ris.alookup(norm_bytes)`. The sync
# `lookup()` uses `sync_playwright()` which raises under a running loop.
# (If you need sync from an async context, `asyncio.to_thread(lookup, ...)`
# works too — the thread has no loop.)
#
# Drop this block right after the TinEye block (or before the reranker
# call), gated so it only fires when the cheap providers ran:
#
#     if YANDEX_RIS_ENABLED and yandex_ris.available():
#         try:
#             yr = await yandex_ris.alookup(norm_bytes)
#             if yr.ok and yr.inferred_countries:
#                 top_cc, top_p = max(yr.inferred_countries.items(),
#                                     key=lambda kv: kv[1])
#                 notes.append(f"Yandex RIS: {len(yr.matches)} hits, "
#                              f"top={top_cc} ({top_p:.0%})")
#                 extra_rerank_evidence.append(reranker.EvidenceItem(
#                     source="yandex_ris",
#                     distribution=yr.inferred_countries,
#                     confidence=min(1.0, len(yr.matches) / 10.0),
#                     label=f"Yandex RIS: {top_cc} ({top_p:.0%}, "
#                           f"{len(yr.matches)} hits)",
#                     detail="Reverse-image lookup via Yandex "
#                            "(headless Chromium, TLD-inferred countries).",
#                 ))
#             elif yr.ok:
#                 notes.append(f"Yandex RIS: {len(yr.matches)} hits, "
#                              f"no country-attributable domains")
#             else:
#                 notes.append(f"Yandex RIS failed: {yr.error}")
#         except Exception as e:
#             notes.append(f"Yandex RIS failed: {e}")
#
# Also add `"yandex_ris": 0.7` to `services/reranker.py:ALPHA` (next to
# `"tineye": 0.7`). Expose in `/api/providers` under a new `reverse_image`
# key or keep it under `web_detection` beside tineye — caller's choice.
