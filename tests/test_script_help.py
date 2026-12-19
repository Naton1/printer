"""Scripts that regenerate files or call a model answer ``--help`` and do nothing else."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from printer.support.paths import PROJECT_ROOT


@pytest.mark.parametrize("script", ["gen_strategy_docs", "gen_mcp_client", "smoke_compaction"])
def test_help_prints_usage_and_changes_nothing(script: str, tmp_path: Path) -> None:
    # A copy, so the files it would write resolve inside tmp_path; no credentials and
    # no .env in reach, so it couldn't start a model run either.
    copy = tmp_path / "scripts" / f"{script}.py"
    copy.parent.mkdir()
    shutil.copy(PROJECT_ROOT / "scripts" / copy.name, copy)
    home = tmp_path / "home"
    home.mkdir()
    run = subprocess.run(
        [sys.executable, str(copy), "--help"],
        cwd=home,
        env={"PATH": "/usr/bin:/bin", "HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith("usage:")
    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == [
        Path("home"),
        Path("scripts"),
        copy.relative_to(tmp_path),
    ]
