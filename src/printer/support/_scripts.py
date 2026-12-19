"""Auto-discovery script runner for scripts/*.py files."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

_SCRIPTS_DIR = Path("scripts")


def _available() -> list[str]:
    """Return sorted names of public scripts (excludes _-prefixed files)."""
    return sorted(p.stem for p in _SCRIPTS_DIR.glob("*.py") if not p.name.startswith("_"))


def main() -> None:
    """Entry point for ``uv run s <script> [args...]``."""
    if len(sys.argv) < 2:
        print("Usage: s <script> [args...]")
        print(f"Available: {', '.join(_available())}")
        raise SystemExit(1)

    name = sys.argv[1]
    script = _SCRIPTS_DIR / f"{name}.py"

    if not script.is_file():
        print(f"Unknown script: {name}")
        print(f"Available: {', '.join(_available())}")
        raise SystemExit(1)

    # Shift argv so the target script sees itself as argv[0]
    sys.argv = sys.argv[1:]
    # The repo root, as `python -m` would add it, so scripts can import
    # packages that live beside them.
    sys.path.insert(0, str(_SCRIPTS_DIR.resolve().parent))
    runpy.run_path(str(script), run_name="__main__")
