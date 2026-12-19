"""Process and host memory readings, for the sampling loop and the completion pool.

Named ``proc_memory`` because "memory" everywhere else in this codebase means the
agent's running memory.

Everything degrades to ``None`` rather than raising — a missing ``/proc`` (macOS
dev) must not take down the loop that reads it.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# cgroup v2 only: current Linux distributions and Docker Desktop both run it unified.
# On a v1 host these simply don't resolve and the host-wide figures are used.
_CGROUP_MAX = Path("/sys/fs/cgroup/memory.max")
_CGROUP_CURRENT = Path("/sys/fs/cgroup/memory.current")
_CGROUP_STAT = Path("/sys/fs/cgroup/memory.stat")
_CGROUP_SWAP_MAX = Path("/sys/fs/cgroup/memory.swap.max")
_CGROUP_SWAP_CURRENT = Path("/sys/fs/cgroup/memory.swap.current")
_CGROUP_EVENTS = Path("/sys/fs/cgroup/memory.events")
_PROC_SELF_STATUS = Path("/proc/self/status")
_PROC_SELF_CLEAR_REFS = Path("/proc/self/clear_refs")
_PROC_MEMINFO = Path("/proc/meminfo")
# A process's "forked, not yet exec'd" flag (PF_FORKNOEXEC in include/linux/sched.h).
_PF_FORKNOEXEC = 0x40


@dataclass(frozen=True, slots=True)
class MemorySample:
    """A point-in-time memory reading. Fields are None when unavailable."""

    rss_bytes: int | None
    # This process's pages in swap — where growth hides once RAM runs short.
    swap_bytes: int | None
    # Highest RSS since the last successful reset_peak_rss(): spikes between samples.
    peak_rss_bytes: int | None
    # What the ceiling is: a container limit, or host RAM when nothing limits the process.
    ceiling_source: Literal["cgroup", "host"] | None
    ceiling_bytes: int | None
    available_bytes: int | None
    # Swap in use, and swap allowed, for the same scope as the ceiling;
    # swap_total_bytes is None when a cgroup leaves swap unbounded.
    swap_used_bytes: int | None
    swap_total_bytes: int | None
    # The container's anonymous memory — what it can't hand back, unlike page cache.
    # Read whenever the process is in a cgroup, limited or not.
    container_anon_bytes: int | None
    # Processes in this container killed by any OOM killer since the container started.
    oom_kills: int | None

    @property
    def available_fraction(self) -> float | None:
        """Free share of the ceiling, or None if either number is missing."""
        if self.ceiling_bytes is None or self.available_bytes is None or self.ceiling_bytes <= 0:
            return None
        return self.available_bytes / self.ceiling_bytes


def to_mb(value: int | None) -> int | None:
    """Bytes as whole megabytes, keeping None."""
    return None if value is None else value // 1_000_000


def _read_int(path: Path) -> int | None:
    """Integer contents of *path*, or None (a cgroup with no limit reads ``max``)."""
    try:
        return int(path.read_text().strip())
    except OSError, ValueError:
        return None


def _read_keyed(path: Path, *keys: str, scale: int = 1) -> tuple[int | None, ...]:
    """Values of ``key N`` lines, in bytes, in the order asked for.

    Covers ``/proc/meminfo``'s ``MemTotal:  N kB``, ``/proc/self/status``'s
    tab-separated ``VmRSS:\tN kB``, and cgroup stat's ``inactive_file N``.
    Split on any whitespace, not a literal space — status uses tabs.
    Takes several keys so one file yields several fields in a single read.
    """
    found: dict[str, int] = {}
    try:
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in keys:
                found[parts[0].rstrip(":")] = int(parts[1]) * scale
    except OSError, IndexError, ValueError:
        return tuple(None for _ in keys)
    return tuple(found.get(k) for k in keys)


def process_memory_bytes(pid: int) -> int | None:
    """Process *pid*'s resident plus swapped-out memory: under pressure growth moves to
    swap. None until its exec has replaced the copy of its parent it starts as, once it
    has exited, or without /proc."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # The flags field. The kernel clears this flag only after exec has switched memory,
    # so the status read after it is the new program's.
    if int(stat.rpartition(")")[2].split()[6]) & _PF_FORKNOEXEC:
        return None
    rss, swap = _read_keyed(Path(f"/proc/{pid}/status"), "VmRSS", "VmSwap", scale=1024)
    return None if rss is None else rss + (swap or 0)


def _darwin_rss_bytes() -> int | None:
    """macOS dev's stand-in for RSS, or None on any other platform.

    macOS-only on purpose: ``ru_maxrss`` is bytes there but kilobytes on Linux,
    so applying it anywhere else would silently report 1000x low rather than
    admitting it doesn't know.
    """
    if sys.platform != "darwin":
        return None
    # A high-water mark, not current RSS — enough to prove the plumbing on dev.
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def sample_memory() -> MemorySample:
    """Read this process's memory, the applicable ceiling, and remaining headroom.

    Ceiling, headroom and swap come from the same tier — resolving them separately
    let a readable cgroup limit pair with host-wide MemAvailable, so the fraction
    compared host headroom against a container ceiling and could exceed 1.0.
    """
    rss, swap, peak = _read_keyed(_PROC_SELF_STATUS, "VmRSS", "VmSwap", "VmHWM", scale=1024)
    if rss is None:
        rss = _darwin_rss_bytes()
    anon, reclaimable = _read_keyed(_CGROUP_STAT, "anon", "inactive_file")
    oom_kills = _read_keyed(_CGROUP_EVENTS, "oom_kill")[0]
    source: Literal["cgroup", "host"] | None
    ceiling: int | None
    available: int | None
    cgroup_limit = _read_int(_CGROUP_MAX)
    if cgroup_limit is not None and (used := _read_int(_CGROUP_CURRENT)) is not None:
        source, ceiling = "cgroup", cgroup_limit
        # memory.current counts the file page cache, which the kernel hands back
        # under pressure. Charging it as used would drift toward 0 on a busy
        # container and alert critical on a healthy box.
        available = max(0, cgroup_limit - used + (reclaimable or 0))
        swap_used = _read_int(_CGROUP_SWAP_CURRENT)
        swap_total = _read_int(_CGROUP_SWAP_MAX)
    else:
        # MemAvailable, not MemFree: it counts the page cache the kernel can reclaim.
        total, available, swap_total, swap_free = _read_keyed(
            _PROC_MEMINFO, "MemTotal", "MemAvailable", "SwapTotal", "SwapFree", scale=1024
        )
        ceiling = total or _sysconf_total()
        source = None if ceiling is None else "host"
        swap_used = None if swap_total is None or swap_free is None else swap_total - swap_free
    return MemorySample(
        rss_bytes=rss,
        swap_bytes=swap,
        peak_rss_bytes=peak,
        ceiling_source=source,
        ceiling_bytes=ceiling,
        available_bytes=available,
        swap_used_bytes=swap_used,
        swap_total_bytes=swap_total,
        container_anon_bytes=anon,
        oom_kills=oom_kills,
    )


def open_clear_refs() -> int | None:
    """A write fd on ``/proc/self/clear_refs`` for ``reset_peak_rss``, or None where it
    can't be opened. Open it before the process turns non-dumpable, which closes the path."""
    try:
        return os.open(_PROC_SELF_CLEAR_REFS, os.O_WRONLY | os.O_CLOEXEC)
    except OSError:
        return None


def reset_peak_rss(clear_refs_fd: int | None) -> bool:
    """Reset this process's peak RSS (VmHWM) to its current RSS through
    ``open_clear_refs``'s fd; False where that fails."""
    if clear_refs_fd is None:
        return False
    try:
        # "5" resets the peak RSS and nothing else (proc(5), clear_refs).
        os.write(clear_refs_fd, b"5")
    except OSError:
        return False
    return True


def _sysconf_total() -> int | None:
    """Host RAM via sysconf — the last resort when /proc/meminfo isn't there."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except OSError, ValueError:
        return None
