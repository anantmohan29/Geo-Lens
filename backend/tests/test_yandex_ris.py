"""Unit tests for services.yandex_ris.

All network-touching tests patch `_scrape` so no real Yandex request fires
during `pytest`. A single live-network smoke lives under `@pytest.mark.network`
and runs only with `pytest --runnet`.

Covered:
  - `available()` — env toggle, missing chromium cache, missing tineye helpers
  - `lookup()`   — empty-bytes guard, unavailable short-circuit
  - cache       — SHA-256 keying, LRU eviction, cross-input miss
  - dataclass   — `YandexResult` defaults
  - integration — TLD→country helper is imported from `services.tineye`
"""
from __future__ import annotations

import os
from unittest import mock

import pytest

from services import yandex_ris


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _clear_cache():
    """Every test starts with an empty in-process cache."""
    yandex_ris._cache.clear()
    yield
    yandex_ris._cache.clear()


@pytest.fixture
def ok_result():
    """A canned successful result for mocking _scrape."""
    return yandex_ris.YandexResult(
        ok=True,
        matches=[
            {"url": "https://example.ru/a.jpg", "domain": "example.ru", "score": 1.0,
             "page_title": "RU page"},
            {"url": "https://example.de/b.jpg", "domain": "example.de", "score": 1.0,
             "page_title": "DE page"},
        ],
        inferred_countries={"RU": 0.5, "DE": 0.5},
        error=None,
        raw={"url": "https://yandex.com/..."},
    )


# ---------------------------------------------------------------------------
# `available()` behavior
# ---------------------------------------------------------------------------
class TestAvailable:
    def test_disabled_by_env(self, monkeypatch):
        monkeypatch.setenv("GEOLENS_YANDEX_RIS", "0")
        assert yandex_ris.available() is False

    def test_disabled_when_tineye_helpers_missing(self, monkeypatch):
        """The TLD→country map lives in `services.tineye`. If it fails to
        import for any reason, we refuse to load — distribution would be
        empty and silently cause ALPHA=0.7 votes for nothing."""
        monkeypatch.setattr(yandex_ris, "_domain_to_cc", None)
        monkeypatch.setattr(yandex_ris, "_inferred_countries", None)
        assert yandex_ris.available() is False

    def test_disabled_when_chromium_cache_missing(self, monkeypatch):
        """If ~/.cache/ms-playwright is empty or absent we can't drive
        Yandex; must stay dormant rather than crash at lookup time."""
        monkeypatch.setattr(os.path, "isdir", lambda p: False)
        assert yandex_ris.available() is False

    def test_disabled_when_no_chromium_flavor_in_cache(self, monkeypatch, tmp_path):
        """Cache dir exists but holds no chromium subdir."""
        fake_cache = tmp_path / "ms-playwright"
        fake_cache.mkdir()
        (fake_cache / "firefox-1234").mkdir()  # wrong browser
        monkeypatch.setattr(os.path, "expanduser", lambda p: str(fake_cache))
        monkeypatch.setattr(os.path, "isdir",
                            lambda p: p == str(fake_cache) or os.path.isdir.__wrapped__(p)
                                      if hasattr(os.path.isdir, "__wrapped__") else p == str(fake_cache))
        # Simpler monkeypatch: override listdir to match the stub
        monkeypatch.setattr(os, "listdir", lambda p: ["firefox-1234"])
        assert yandex_ris.available() is False

    def test_enabled_on_this_host(self):
        """Sanity check — if this fails, the dev box doesn't have chromium."""
        assert yandex_ris.available() is True


# ---------------------------------------------------------------------------
# `lookup()` guards
# ---------------------------------------------------------------------------
class TestLookupGuards:
    def test_empty_bytes(self):
        r = yandex_ris.lookup(b"")
        assert r.ok is False
        assert r.error == "empty image"
        assert r.matches == []
        assert r.inferred_countries == {}

    def test_short_circuits_when_unavailable(self, monkeypatch):
        monkeypatch.setattr(yandex_ris, "available", lambda: False)
        r = yandex_ris.lookup(b"\xff\xd8\xff\xe0")  # JPEG magic, non-empty
        assert r.ok is False
        assert "unavailable" in r.error
        # _scrape must not be called when unavailable
        with mock.patch.object(yandex_ris, "_scrape") as m:
            yandex_ris.lookup(b"\xff\xd8\xff\xe0")
            m.assert_not_called()


# ---------------------------------------------------------------------------
# Cache behavior — the whole point of SHA-256 keying
# ---------------------------------------------------------------------------
class TestCache:
    def test_identical_bytes_hit_cache(self, ok_result):
        """Same bytes twice → `_scrape` called ONCE."""
        with mock.patch.object(yandex_ris, "_scrape",
                               return_value=ok_result) as m:
            r1 = yandex_ris.lookup(b"abc")
            r2 = yandex_ris.lookup(b"abc")
            assert r1 is r2                         # literal cache hit
            assert m.call_count == 1

    def test_different_bytes_miss_cache(self, ok_result):
        """Different bytes → `_scrape` called EACH time."""
        with mock.patch.object(yandex_ris, "_scrape",
                               return_value=ok_result) as m:
            yandex_ris.lookup(b"abc")
            yandex_ris.lookup(b"def")
            yandex_ris.lookup(b"ghi")
            assert m.call_count == 3

    def test_cache_caches_failures_too(self):
        """A failed scrape still gets cached — one captcha doesn't buy
        every subsequent upload of the same image another captcha."""
        fail = yandex_ris.YandexResult(ok=False, error="captcha")
        with mock.patch.object(yandex_ris, "_scrape", return_value=fail) as m:
            yandex_ris.lookup(b"captcha_image")
            yandex_ris.lookup(b"captcha_image")
            assert m.call_count == 1

    def test_lru_eviction_at_capacity(self, monkeypatch, ok_result):
        """At CACHE_SIZE entries the oldest is evicted (LRU). After
        img3 is admitted, img1 is gone. If we then re-scrape img1 it
        pushes the cache over capacity again and img2 gets evicted —
        we keep exactly two at any moment."""
        monkeypatch.setattr(yandex_ris, "CACHE_SIZE", 2)
        with mock.patch.object(yandex_ris, "_scrape",
                               return_value=ok_result):
            yandex_ris.lookup(b"img1")      # [img1]
            yandex_ris.lookup(b"img2")      # [img1, img2]
            yandex_ris.lookup(b"img3")      # [img2, img3] — img1 evicted
            assert len(yandex_ris._cache) == 2
        # Lookup order dictates what survives:
        #   img1 miss → scrape → [img3, img1] (img2 now evicted)
        #   img2 miss → scrape → [img1, img2] (img3 now evicted)
        #   img3 miss → scrape → [img2, img3] (img1 evicted again)
        with mock.patch.object(yandex_ris, "_scrape",
                               return_value=ok_result) as m:
            yandex_ris.lookup(b"img1"); assert m.call_count == 1  # evicted earlier
            yandex_ris.lookup(b"img2"); assert m.call_count == 2  # just evicted
            yandex_ris.lookup(b"img3"); assert m.call_count == 3  # evicted again
        # Cache still holds exactly 2 entries throughout.
        assert len(yandex_ris._cache) == 2

    def test_cache_lru_promotes_on_access(self, monkeypatch, ok_result):
        """Accessing an entry should move it to the MRU end so a later
        put doesn't evict it as if it were stale."""
        monkeypatch.setattr(yandex_ris, "CACHE_SIZE", 2)
        with mock.patch.object(yandex_ris, "_scrape",
                               return_value=ok_result):
            yandex_ris.lookup(b"old")    # [old]
            yandex_ris.lookup(b"new")    # [old, new]
            yandex_ris.lookup(b"old")    # [new, old]  (old promoted)
            yandex_ris.lookup(b"newer")  # [old, newer] — `new` evicted, not `old`
        assert len(yandex_ris._cache) == 2
        # Confirm `old` is still cached, `new` isn't
        with mock.patch.object(yandex_ris, "_scrape",
                               return_value=ok_result) as m:
            yandex_ris.lookup(b"old")
            assert m.call_count == 0
            yandex_ris.lookup(b"new")
            assert m.call_count == 1    # had to re-scrape


# ---------------------------------------------------------------------------
# YandexResult dataclass
# ---------------------------------------------------------------------------
class TestResult:
    def test_defaults(self):
        r = yandex_ris.YandexResult()
        assert r.ok is False
        assert r.matches == []
        assert r.inferred_countries == {}
        assert r.error is None
        assert r.raw is None


# ---------------------------------------------------------------------------
# TLD→country helper (contract with services.tineye)
# ---------------------------------------------------------------------------
class TestTineyeIntegration:
    def test_helpers_imported(self):
        """We rely on tineye's TLD map; if that import ever broke we'd
        silently produce empty distributions."""
        assert yandex_ris._domain_to_cc is not None
        assert yandex_ris._inferred_countries is not None

    def test_tld_mapping_is_live(self):
        """Spot-check a few mappings so this test fails loudly if tineye's
        TLD table regresses."""
        assert yandex_ris._domain_to_cc("example.ru") == "RU"
        assert yandex_ris._domain_to_cc("example.co.uk") == "GB"
        assert yandex_ris._domain_to_cc("example.com.cn") == "CN"
        # Generic TLDs produce no country (not every host is attributable).
        assert yandex_ris._domain_to_cc("example.com") is None

    def test_inferred_countries_normalizes_to_one(self):
        matches = [
            {"domain": "a.ru"}, {"domain": "b.ru"}, {"domain": "c.de"},
            {"domain": "d.com"},  # dropped (generic)
        ]
        dist = yandex_ris._inferred_countries(matches)
        assert dist == {"RU": pytest.approx(2/3), "DE": pytest.approx(1/3)}

    def test_inferred_countries_empty_when_all_generic(self):
        matches = [{"domain": "x.com"}, {"domain": "y.net"}, {"domain": "z.org"}]
        assert yandex_ris._inferred_countries(matches) == {}


# ---------------------------------------------------------------------------
# alookup() — async entry point for FastAPI route handlers
# ---------------------------------------------------------------------------
class TestAlookup:
    @pytest.mark.asyncio
    async def test_empty_bytes(self):
        r = await yandex_ris.alookup(b"")
        assert r.ok is False
        assert r.error == "empty image"

    @pytest.mark.asyncio
    async def test_short_circuits_when_unavailable(self, monkeypatch):
        monkeypatch.setattr(yandex_ris, "available", lambda: False)
        # Patch _scrape_async so a leaked call would be noisy if it ever fired.
        async def _no_scrape(_b):
            raise AssertionError("_scrape_async should not be called when unavailable")
        monkeypatch.setattr(yandex_ris, "_scrape_async", _no_scrape)
        r = await yandex_ris.alookup(b"\xff\xd8\xff\xe0")
        assert r.ok is False
        assert "unavailable" in r.error

    @pytest.mark.asyncio
    async def test_cache_hit_on_same_bytes(self, monkeypatch, ok_result):
        """alookup() called twice with same bytes → _scrape_async once."""
        calls = 0
        async def _fake(_b):
            nonlocal calls
            calls += 1
            return ok_result
        monkeypatch.setattr(yandex_ris, "_scrape_async", _fake)
        r1 = await yandex_ris.alookup(b"async_img")
        r2 = await yandex_ris.alookup(b"async_img")
        assert r1 is r2
        assert calls == 1

    @pytest.mark.asyncio
    async def test_cache_shared_with_sync_lookup(self, monkeypatch, ok_result):
        """A result produced by sync lookup() must hit on async alookup()
        (and vice-versa). Both paths use the same SHA-256-keyed _cache."""
        sync_calls = 0
        async_calls = 0

        def _fake_sync(_b):
            nonlocal sync_calls; sync_calls += 1; return ok_result
        async def _fake_async(_b):
            nonlocal async_calls; async_calls += 1; return ok_result

        monkeypatch.setattr(yandex_ris, "_scrape", _fake_sync)
        monkeypatch.setattr(yandex_ris, "_scrape_async", _fake_async)

        # Populate via sync
        yandex_ris.lookup(b"shared_img")
        assert sync_calls == 1 and async_calls == 0
        # Hit the SAME digest via async — must not re-scrape.
        r = await yandex_ris.alookup(b"shared_img")
        assert r is not None
        assert r.ok is True
        assert async_calls == 0

        # And the reverse direction: alookup a new image, sync lookup hits cache.
        await yandex_ris.alookup(b"shared_img_2")
        assert async_calls == 1
        yandex_ris.lookup(b"shared_img_2")
        assert sync_calls == 1   # unchanged — cache hit

    @pytest.mark.asyncio
    async def test_caches_failures(self, monkeypatch):
        """Same as the sync equivalent: a failed scrape is cached so we
        don't hammer Yandex retrying a captcha-walled image."""
        fail = yandex_ris.YandexResult(ok=False, error="captcha")
        async_calls = 0

        async def _fake(_b):
            nonlocal async_calls; async_calls += 1; return fail
        monkeypatch.setattr(yandex_ris, "_scrape_async", _fake)
        await yandex_ris.alookup(b"captcha_img")
        await yandex_ris.alookup(b"captcha_img")
        assert async_calls == 1


# ---------------------------------------------------------------------------
# Live-network smoke — only runs with `pytest --runnet`
# ---------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.network
def test_live_yandex_lookup():
    """Hit Yandex with a real landmark image. Flaky by nature — captchas,
    rate limits, DOM drift all show up as `ok=False`. Kept here as a
    canary so prod regressions get noticed."""
    import pathlib
    img_path = (pathlib.Path(__file__).resolve().parent.parent
                / "bench_cache" / "Table_Mountain.jpg")
    if not img_path.is_file():
        pytest.skip(f"test image missing: {img_path}")
    r = yandex_ris.lookup(img_path.read_bytes())
    # We don't assert `ok`; a captcha is a legitimate production outcome.
    assert isinstance(r, yandex_ris.YandexResult)
    assert r.error is None or isinstance(r.error, str)
    if r.ok:
        assert isinstance(r.matches, list)
        assert isinstance(r.inferred_countries, dict)
