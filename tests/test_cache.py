"""Tests for the async TTL cache helpers."""

import asyncio
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta

from printer.support.cache import TtlCache, TtlCacheMany


class TestTtlCache:
    async def test_fetches_on_cold_cache(self) -> None:
        cache: TtlCache[int] = TtlCache(ttl_seconds=60)
        calls = 0

        async def fetch() -> int:
            nonlocal calls
            calls += 1
            return 42

        assert await cache.get(fetch) == 42
        assert calls == 1

    async def test_fresh_hit_skips_fetch(self) -> None:
        cache: TtlCache[int] = TtlCache(ttl_seconds=60)

        async def fetch() -> int:
            return 42

        async def boom() -> int:
            raise AssertionError("should not be called on a fresh hit")

        assert await cache.get(fetch) == 42
        assert await cache.get(boom) == 42  # served from fresh cache

    async def test_serves_stale_on_failure(self) -> None:
        cache: TtlCache[int] = TtlCache(ttl_seconds=60)

        async def fetch() -> int:
            return 42

        async def boom() -> int:
            raise RuntimeError("network down")

        assert await cache.get(fetch) == 42
        cache._at = datetime.now(UTC) - timedelta(seconds=120)  # force stale
        assert await cache.get(boom) == 42  # stale value served, no raise

    async def test_none_when_no_cache_and_failure(self) -> None:
        cache: TtlCache[int] = TtlCache(ttl_seconds=60)

        async def boom() -> int:
            raise RuntimeError("down")

        assert await cache.get(boom) is None

    async def test_fetch_returning_none_keeps_prior(self) -> None:
        cache: TtlCache[int] = TtlCache(ttl_seconds=60)

        async def fetch() -> int:
            return 42

        async def empty() -> int | None:
            return None

        assert await cache.get(fetch) == 42
        cache._at = datetime.now(UTC) - timedelta(seconds=120)  # force stale
        assert await cache.get(empty) == 42  # empty result → keep prior

    async def test_none_result_not_cached_when_empty(self) -> None:
        cache: TtlCache[int] = TtlCache(ttl_seconds=60)

        async def empty() -> int | None:
            return None

        assert await cache.get(empty) is None  # nothing cached

    async def test_clear(self) -> None:
        cache: TtlCache[int] = TtlCache(ttl_seconds=60)

        async def fetch() -> int:
            return 42

        await cache.get(fetch)
        cache.clear()
        assert cache._value is None and cache._at is None

    async def test_concurrent_cold_fetch_runs_once(self) -> None:
        cache: TtlCache[int] = TtlCache(ttl_seconds=60)
        calls = 0
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_fetch() -> int:
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            return 42

        first = asyncio.create_task(cache.get(slow_fetch))
        await started.wait()  # first fetch holds the lock
        second = asyncio.create_task(cache.get(slow_fetch))
        await asyncio.sleep(0)  # let the second task reach the lock
        release.set()
        results = await asyncio.gather(first, second)
        assert results[0] == 42
        assert results[1] == 42
        assert calls == 1  # the second waiter got the freshly-cached value


class TestTtlCacheMany:
    async def test_fetches_stale_keys_in_one_batch(self) -> None:
        cache: TtlCacheMany[str] = TtlCacheMany(ttl_seconds=60)
        seen: list[list[str]] = []

        async def fetch(keys: list[str]) -> Mapping[str, str]:
            seen.append(keys)
            return {k: f"v-{k}" for k in keys}

        out = await cache.get_many(["A", "B"], fetch)
        assert out == {"A": "v-A", "B": "v-B"}
        assert seen == [["A", "B"]]  # one batched call

    async def test_fresh_keys_skip_fetch(self) -> None:
        cache: TtlCacheMany[str] = TtlCacheMany(ttl_seconds=60)

        async def fetch(keys: list[str]) -> Mapping[str, str]:
            return {k: f"v-{k}" for k in keys}

        await cache.get_many(["A"], fetch)

        async def only_b(keys: list[str]) -> Mapping[str, str]:
            assert keys == ["B"]  # A is fresh; only B refetched
            return {"B": "v-B"}

        out = await cache.get_many(["A", "B"], only_b)
        assert out == {"A": "v-A", "B": "v-B"}

    async def test_dedupes_keys(self) -> None:
        cache: TtlCacheMany[str] = TtlCacheMany(ttl_seconds=60)

        async def fetch(keys: list[str]) -> Mapping[str, str]:
            assert keys == ["A"]  # deduped
            return {"A": "v-A"}

        out = await cache.get_many(["A", "A"], fetch)
        assert out == {"A": "v-A"}

    async def test_serves_stale_on_missing_key(self) -> None:
        cache: TtlCacheMany[str] = TtlCacheMany(ttl_seconds=60)

        async def fetch(keys: list[str]) -> Mapping[str, str]:
            return {"A": "v1"}

        await cache.get_many(["A"], fetch)
        at, val = cache._entries["A"]
        cache._entries["A"] = (at - timedelta(seconds=120), val)  # force stale

        async def empty(keys: list[str]) -> Mapping[str, str]:
            return {}  # refetch returns nothing for A

        out = await cache.get_many(["A"], empty)
        assert out == {"A": "v1"}  # served stale

    async def test_batch_raise_serves_stale(self) -> None:
        cache: TtlCacheMany[str] = TtlCacheMany(ttl_seconds=60)

        async def fetch(keys: list[str]) -> Mapping[str, str]:
            return {"A": "v1"}

        await cache.get_many(["A"], fetch)
        at, val = cache._entries["A"]
        cache._entries["A"] = (at - timedelta(seconds=120), val)

        async def boom(keys: list[str]) -> Mapping[str, str]:
            raise RuntimeError("down")

        out = await cache.get_many(["A"], boom)
        assert out == {"A": "v1"}  # never raised; stale served

    async def test_missing_key_no_prior_is_omitted(self) -> None:
        cache: TtlCacheMany[str] = TtlCacheMany(ttl_seconds=60)

        async def fetch(keys: list[str]) -> Mapping[str, str]:
            return {"A": "v-A"}  # B not returned, never cached

        out = await cache.get_many(["A", "B"], fetch)
        assert out == {"A": "v-A"}  # B omitted, no error

    async def test_empty_keys(self) -> None:
        cache: TtlCacheMany[str] = TtlCacheMany(ttl_seconds=60)

        async def fetch(keys: list[str]) -> Mapping[str, str]:
            raise AssertionError("should not fetch for empty keys")

        assert await cache.get_many([], fetch) == {}

    async def test_clear(self) -> None:
        cache: TtlCacheMany[str] = TtlCacheMany(ttl_seconds=60)

        async def fetch(keys: list[str]) -> Mapping[str, str]:
            return {"A": "v-A"}

        await cache.get_many(["A"], fetch)
        cache.clear()
        assert cache._entries == {}
