"""Tests for the design doc and code map the ops monitor and codebase subagent read."""

from pathlib import Path

import pytest

from printer.prompts.architecture import code_map


def _package(root: Path, rel: str, source: str) -> None:
    (root / rel).mkdir(parents=True, exist_ok=True)
    (root / rel / "__init__.py").write_text(source)


def test_code_map_lists_each_package_by_its_docstrings_first_line(tmp_path: Path) -> None:
    (tmp_path / "__init__.py").write_text('"""The root itself is not listed."""\n')
    _package(tmp_path, "b", '"""B package — first line.\n\nMore detail."""\n')
    _package(tmp_path, "a/nested", '"""Nested."""\n')
    _package(tmp_path, "a", '"""A."""\n')
    (tmp_path / "a" / "data").mkdir()

    assert code_map(tmp_path) == (
        "- `a/`: A.\n- `a/nested/`: Nested.\n- `b/`: B package — first line."
    )


def test_code_map_refuses_a_package_without_a_docstring(tmp_path: Path) -> None:
    _package(tmp_path, "documented", '"""Documented."""\n')
    _package(tmp_path, "bare", "import os\n")

    with pytest.raises(ValueError, match="bare has no docstring"):
        code_map(tmp_path)
