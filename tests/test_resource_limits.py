"""Process resource limits — import footprint, memory readings, completion ceiling."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import printer.support.proc_memory as proc_memory
from printer.support.admission import (
    _MAX_SLOTS,
    MIN_COMPLETION_SLOTS,
    CompletionPool,
    QueueTimeoutError,
    default_completion_limit,
)
from printer.support.proc_memory import (
    MemorySample,
    open_clear_refs,
    reset_peak_rss,
    sample_memory,
)

GB = 1_000_000_000


def _sample(**fields: object) -> MemorySample:
    base: dict[str, object] = {
        "rss_bytes": 1 * GB,
        "swap_bytes": 0,
        "peak_rss_bytes": None,
        "ceiling_source": "host",
        "ceiling_bytes": 4 * GB,
        "available_bytes": 1 * GB,
        "swap_used_bytes": 0,
        "swap_total_bytes": 0,
        "container_anon_bytes": None,
        "oom_kills": None,
    }
    return MemorySample(**(base | fields))  # type: ignore[arg-type]


@pytest.fixture
def fake_proc(monkeypatch: pytest.MonkeyPatch) -> Callable[[dict[Path, str]], None]:
    """Install a fake /proc + /sys filesystem; unlisted paths raise OSError."""

    def install(files: dict[Path, str]) -> None:
        def read(self: Path) -> str:
            if self not in files:
                raise OSError("hidden")
            return files[self]

        monkeypatch.setattr(Path, "read_text", read)

    return install


_STATUS = "Name:\tprinter\nVmHWM:\t   20992 kB\nVmRSS:\t   10496 kB\nVmSwap:\t    2048 kB\n"
_MEMINFO = (
    "MemTotal:        4009984 kB\nMemAvailable:    2879292 kB\n"
    "SwapTotal:       4194300 kB\nSwapFree:        1048576 kB\n"
)


class TestMemorySample:
    def test_available_fraction(self) -> None:
        assert _sample(ceiling_bytes=4 * GB, available_bytes=1 * GB).available_fraction == 0.25

    @pytest.mark.parametrize(
        "sample",
        [
            _sample(ceiling_bytes=None),
            _sample(available_bytes=None),
            _sample(ceiling_bytes=0),
        ],
    )
    def test_fraction_is_none_when_unmeasurable(self, sample: MemorySample) -> None:
        """A missing reading must not become a divide-by-zero or a false alert."""
        assert sample.available_fraction is None


class TestMemoryReadings:
    def test_rss_is_positive_on_every_platform(self) -> None:
        """Linux reads /proc; macOS dev falls back to getrusage."""
        rss = sample_memory().rss_bytes
        assert rss is not None
        assert rss > 0

    def test_parses_real_linux_file_formats(
        self, fake_proc: Callable[[dict[Path, str]], None]
    ) -> None:
        """/proc/self/status separates with a TAB, /proc/meminfo with spaces.

        A dev box has no /proc at all, so a parser that only handles spaces
        looks fine locally and reports None for RSS on every Linux host.
        """
        fake_proc({proc_memory._PROC_SELF_STATUS: _STATUS, proc_memory._PROC_MEMINFO: _MEMINFO})
        sample = sample_memory()
        assert sample.rss_bytes == 10496 * 1024
        assert sample.swap_bytes == 2048 * 1024
        assert sample.peak_rss_bytes == 20992 * 1024
        assert sample.ceiling_bytes == 4009984 * 1024
        assert sample.available_bytes == 2879292 * 1024

    def test_host_tier_reports_host_ceiling_and_swap(
        self, fake_proc: Callable[[dict[Path, str]], None]
    ) -> None:
        """With no container limit the ceiling is host RAM, and says so."""
        fake_proc({proc_memory._PROC_SELF_STATUS: _STATUS, proc_memory._PROC_MEMINFO: _MEMINFO})
        sample = sample_memory()
        assert sample.ceiling_source == "host"
        assert sample.swap_total_bytes == 4194300 * 1024
        assert sample.swap_used_bytes == (4194300 - 1048576) * 1024

    def test_ceiling_is_plausible(self) -> None:
        ceiling = sample_memory().ceiling_bytes
        assert ceiling is not None
        assert ceiling > 100_000_000

    def test_missing_proc_degrades_to_none(
        self, fake_proc: Callable[[dict[Path, str]], None], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A platform without the files must not crash the sampling loop."""
        fake_proc({})
        monkeypatch.setattr(proc_memory.os, "sysconf", MagicMock(side_effect=OSError))
        sample = sample_memory()
        assert sample.ceiling_source is None
        assert sample.ceiling_bytes is None
        assert sample.available_bytes is None
        assert sample.available_fraction is None
        assert sample.swap_used_bytes is None
        assert sample.container_anon_bytes is None
        assert sample.oom_kills is None

    def test_limit_and_headroom_come_from_the_same_tier(
        self, fake_proc: Callable[[dict[Path, str]], None]
    ) -> None:
        """Mixing a cgroup ceiling with host headroom could report >100% free."""
        fake_proc(
            {
                proc_memory._CGROUP_MAX: "4000000000",
                proc_memory._CGROUP_CURRENT: "1000000000",
                proc_memory._PROC_MEMINFO: _MEMINFO,
            }
        )
        sample = sample_memory()
        assert sample.ceiling_source == "cgroup"
        assert sample.ceiling_bytes == 4_000_000_000
        assert sample.available_bytes == 3_000_000_000
        assert sample.available_fraction == 0.75

    @pytest.mark.parametrize(("swap_max", "expected"), [("max", None), ("0", 0)])
    def test_cgroup_tier_reads_its_own_swap(
        self,
        fake_proc: Callable[[dict[Path, str]], None],
        swap_max: str,
        expected: int | None,
    ) -> None:
        """Unbounded cgroup swap has no total; host swap figures never leak in."""
        fake_proc(
            {
                proc_memory._CGROUP_MAX: "4000000000",
                proc_memory._CGROUP_CURRENT: "1000000000",
                proc_memory._CGROUP_SWAP_MAX: swap_max,
                proc_memory._CGROUP_SWAP_CURRENT: "5000000",
                proc_memory._PROC_MEMINFO: _MEMINFO,
            }
        )
        sample = sample_memory()
        assert sample.swap_total_bytes == expected
        assert sample.swap_used_bytes == 5_000_000

    @pytest.mark.parametrize("limited", [True, False])
    def test_container_anon_and_oom_kills_read_in_both_tiers(
        self, fake_proc: Callable[[dict[Path, str]], None], limited: bool
    ) -> None:
        """A container with no memory limit still counts anon and kills in its cgroup."""
        files = {
            proc_memory._CGROUP_MAX: "4000000000" if limited else "max",
            proc_memory._CGROUP_CURRENT: "1000000000",
            proc_memory._CGROUP_STAT: "anon 865000000\nfile 1640000000\n",
            proc_memory._CGROUP_EVENTS: "low 0\nhigh 0\nmax 0\noom 1\noom_kill 2\n",
            proc_memory._PROC_MEMINFO: _MEMINFO,
        }
        fake_proc(files)
        sample = sample_memory()
        assert sample.ceiling_source == ("cgroup" if limited else "host")
        assert sample.container_anon_bytes == 865_000_000
        assert sample.oom_kills == 2

    def test_reclaimable_page_cache_is_not_counted_as_used(
        self, fake_proc: Callable[[dict[Path, str]], None]
    ) -> None:
        """memory.current includes file cache the kernel hands back on demand.

        Charging it as used drifts toward 0 on a busy container and would fire
        a critical alert on a healthy box.
        """
        fake_proc(
            {
                proc_memory._CGROUP_MAX: "4000000000",
                proc_memory._CGROUP_CURRENT: "3500000000",
                proc_memory._CGROUP_STAT: "anon 500000000\ninactive_file 3000000000\n",
            }
        )
        sample = sample_memory()
        # 4.0 - 3.5 + 3.0 reclaimable = 3.5 GB genuinely available.
        assert sample.available_bytes == 3_500_000_000
        assert sample.available_fraction == 0.875


class TestResetPeakRss:
    def test_reports_failure(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(proc_memory, "_PROC_SELF_CLEAR_REFS", tmp_path / "absent" / "x")
        assert open_clear_refs() is None
        assert reset_peak_rss(None) is False


class TestDefaultCompletionLimit:
    @pytest.mark.parametrize(
        ("ceiling_bytes", "expected"),
        [
            (3_916_000_000, 4),  # a small host
            (None, MIN_COMPLETION_SLOTS),  # unmeasurable is not a licence to run unbounded
            (1 * GB, MIN_COMPLETION_SLOTS),
            (64 * GB, _MAX_SLOTS),
        ],
    )
    def test_slots_track_the_ceiling(self, ceiling_bytes: int | None, expected: int) -> None:
        assert default_completion_limit(ceiling_bytes) == expected


class TestCompletionPool:
    def test_rejects_a_zero_limit(self) -> None:
        with pytest.raises(ValueError, match="must be >= 1"):
            CompletionPool(0)

    async def test_concurrency_never_exceeds_the_limit(self) -> None:
        pool = CompletionPool(3)
        peak = 0
        live = 0

        async def work() -> None:
            nonlocal peak, live
            async with pool.slot(timeout=5):
                live += 1
                peak = max(peak, live)
                await asyncio.sleep(0.01)
                live -= 1

        await asyncio.gather(*(work() for _ in range(12)))
        assert peak == 3

    async def test_timeout_when_the_pool_stays_full(self) -> None:
        pool = CompletionPool(1)

        async def hog() -> None:
            async with pool.slot(timeout=5):
                await asyncio.sleep(1)

        task = asyncio.create_task(hog())
        await asyncio.sleep(0.01)
        with pytest.raises(QueueTimeoutError):
            async with pool.slot(timeout=0.05):
                pass  # pragma: no cover — the acquire above raises
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def test_slot_is_released_when_the_body_raises(self) -> None:
        pool = CompletionPool(1)
        with pytest.raises(RuntimeError):
            async with pool.slot(timeout=1):
                raise RuntimeError("boom")
        # Still usable — a failed completion must not leak its slot. With a
        # limit of 1 this only acquires if the raise released it.
        async with pool.slot(timeout=0.05):
            pass

    async def test_queue_timeout_is_not_a_timeouterror(self) -> None:
        """A model-side TimeoutError must stay distinguishable from contention.

        TimeoutError is an OSError, so a socket ETIMEDOUT would otherwise read
        as pool pressure in the logs.
        """
        assert not issubclass(QueueTimeoutError, TimeoutError)


# ── Import footprint ─────────────────────────────────────────────────────

# Heavy transitive deps of the document-conversion stack, each reachable only
# from a lazily-constructed converter, and the PDF reader, which only its worker loads.
_FORBIDDEN = frozenset(
    (
        *("markitdown", "pypdfium2", "rapidocr", "onnxruntime", "pandas", "magika"),
        "printer.support.pdf_reader",
    )
)


def _modules_after_importing(target: str) -> set[str]:
    """The modules importing *target* loads in a fresh interpreter, each by its
    full name and by its top-level package's."""
    code = (
        f"import {target}, json, sys; "
        "print(json.dumps(sorted({n for m in sys.modules for n in (m, m.split('.')[0])})))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return set(json.loads(result.stdout))


def test_mcp_server_import_skips_document_stack() -> None:
    """Building the MCP tool tree must not import the PDF/Office converters.

    They are reachable only from lazily-constructed converters, so anything
    here is resident for the process's life whether or not it is ever used.
    """
    loaded = _modules_after_importing("printer.mcp.server")
    assert not (loaded & _FORBIDDEN), (
        f"heavy modules imported at boot: {sorted(loaded & _FORBIDDEN)}"
    )


def test_dashboard_import_skips_document_stack() -> None:
    """The real boot path, not just the MCP subtree."""
    loaded = _modules_after_importing("printer.dashboard.web")
    assert not (loaded & _FORBIDDEN), (
        f"heavy modules imported at boot: {sorted(loaded & _FORBIDDEN)}"
    )
