"""Dry-run integration test — starts a real printer instance and exercises the lifecycle.

Uses subprocess CLI commands for actions (start/stop) and httpx for polling,
mirroring what a human operator would do.

The noop test case needs Alpaca paper keys but no model login, and validates the
full lifecycle.
Real AI harness tests require live paper/demo API credentials.
"""

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

# (strategy_name, harness, market)
ALL_TESTS: list[tuple[str, str, str]] = [
    ("noop", "noop", "stocks"),
    ("dry-run-claude", "claude_agent_sdk", "stocks"),
    ("dry-run-codex", "codex", "stocks"),
    ("dry-run-claude-kalshi", "claude_agent_sdk", "prediction"),
    ("dry-run-claude-crypto", "claude_agent_sdk", "crypto"),
]


def _wait_for_ready(base_url: str, timeout: float = 30.0, password: str | None = None) -> None:
    """Poll until the dashboard is responding."""
    headers: dict[str, str] = {}
    if password:
        headers["Authorization"] = f"Bearer {password}"

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{base_url}/api/ctl/strategies", headers=headers, timeout=2.0)
            if resp.status_code < 500:
                return
        except httpx.ConnectError:
            pass
        time.sleep(0.5)
    msg = f"Dashboard did not become ready within {timeout}s"
    raise TimeoutError(msg)


def _wait_for_cycle(
    base_url: str, strategy: str, timeout: float, password: str | None = None
) -> None:
    """Poll until the strategy's session has at least one completed cycle."""
    headers: dict[str, str] = {"Accept": "application/json"}
    if password:
        headers["Authorization"] = f"Bearer {password}"

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{base_url}/api/ctl/sessions", headers=headers, timeout=5.0)
            if resp.status_code == 200:
                for s in resp.json().get("sessions", []):
                    if s.get("strategy") == strategy and s.get("cycle_count", 0) >= 1:
                        return
        except httpx.ConnectError:
            pass
        time.sleep(0.5)
    msg = f"Strategy {strategy!r} did not complete a cycle within {timeout}s"
    raise TimeoutError(msg)


def _ctl_cmd(url: str, args: list[str], password: str | None = None) -> int:
    """Run a `printer ctl` command and return exit code."""
    cmd = ["uv", "run", "printer", "ctl", "--url", url]
    if password:
        cmd.extend(["--password", password])
    cmd.extend(args)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        print(f"    ctl {' '.join(args)} failed: {result.stdout} {result.stderr}")
    return result.returncode


def run_test(
    strategy: str, port: int, timeout: int, password: str | None = None
) -> tuple[bool, float]:
    """Run a single dry-run test. Returns (passed, elapsed_seconds)."""
    base_url = f"http://127.0.0.1:{port}"
    start_time = time.monotonic()

    # A file, not a pipe: nothing reads the server's output while the test runs,
    # and a full pipe would block it.
    server_log = Path(tempfile.gettempdir()) / f"printer-dry-run-{strategy}.log"
    with server_log.open("wb") as out:
        proc = subprocess.Popen(
            ["uv", "run", "printer", "start", "--port", str(port)],
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    print(f"    Server output: {server_log}")
    try:
        # Wait for dashboard to be ready
        print(f"    Waiting for dashboard on port {port}...")
        _wait_for_ready(base_url, timeout=30, password=password)
        print("    Dashboard ready")

        # Start the strategy via CLI
        print(f"    Starting strategy {strategy!r}...")
        rc = _ctl_cmd(base_url, ["start", strategy], password)
        if rc != 0:
            return False, time.monotonic() - start_time

        # Wait for at least one cycle to complete
        print(f"    Waiting for cycle (timeout={timeout}s)...")
        _wait_for_cycle(base_url, strategy, timeout, password)
        print("    Cycle completed")

        # Stop the strategy
        print(f"    Stopping strategy {strategy!r}...")
        _ctl_cmd(base_url, ["stop", "--force", strategy], password)

        return True, time.monotonic() - start_time

    except (TimeoutError, subprocess.TimeoutExpired) as e:
        print(f"    Timeout: {e}")
        return False, time.monotonic() - start_time
    finally:
        # Always clean up the background process
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description="Dry-run integration tests")
    parser.add_argument(
        "--harness",
        choices=sorted({harness for _, harness, _ in ALL_TESTS}),
        help="Filter to one harness (default: all)",
    )
    parser.add_argument(
        "--market",
        choices=sorted({market for *_, market in ALL_TESTS}),
        help="Filter to one market (default: all)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Per-test timeout in seconds (default: 180)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=18080,
        help="Base port number (each test gets port + index, default: 18080)",
    )
    args = parser.parse_args()

    password = os.environ.get("PRINTER_API_TOKEN") or os.environ.get("PRINTER_PASSWORD")

    tests = [
        (name, harness, market)
        for name, harness, market in ALL_TESTS
        if (args.harness is None or harness == args.harness)
        and (args.market is None or market == args.market)
    ]

    if not tests:
        print("No tests match the given filters.")
        return 1

    results: list[tuple[str, str, str, bool, float]] = []

    for i, (strategy, harness, market) in enumerate(tests):
        port = args.port + i
        header = f"{harness} + {market} ({strategy})"
        print(f"\n{'=' * 60}")
        print(f"  {header}")
        print(f"{'=' * 60}\n")

        passed, elapsed = run_test(strategy, port, args.timeout, password)
        status = "PASS" if passed else "FAIL"
        print(f"\n  -> {status} ({elapsed:.1f}s)\n")
        results.append((strategy, harness, market, passed, elapsed))

    # Summary
    print(f"\n{'=' * 60}")
    print("  Summary")
    print(f"{'=' * 60}")
    for strategy, harness, market, passed, elapsed in results:
        icon = "✓" if passed else "✗"
        print(f"  {icon} {harness:12s} + {market:6s}  {elapsed:6.1f}s  ({strategy})")

    all_passed = all(p for _, _, _, p, _ in results)
    print()
    if all_passed:
        print("  All tests passed")
    else:
        failed = sum(1 for _, _, _, p, _ in results if not p)
        print(f"  {failed} test(s) FAILED")
    print(f"{'=' * 60}\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
