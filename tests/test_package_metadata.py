"""The package's metadata agrees with the files that ship beside it."""

from __future__ import annotations

import tomllib

from printer.support.paths import PROJECT_ROOT


def test_notice_names_the_author() -> None:
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())["project"]
    (author,) = project["authors"]
    assert (PROJECT_ROOT / "NOTICE").read_text().splitlines() == [
        "Printer",
        f"Copyright 2026 {author['name']}",
    ]
