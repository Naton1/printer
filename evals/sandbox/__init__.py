"""Run one agent role against a frozen situation: an eval trial.

A trial rebuilds the role's input from a session slice at a fixed instant, runs
the role through the same functions prod calls, and records the run in the
slice's store. Its modules run in a child process of their own, started by
``python -m`` with the checkout they belong to.
"""

import sys
from pathlib import Path

import printer


def require_checkout(root: Path) -> None:
    """Exit unless this package and ``printer`` were imported from the checkout at
    *root*: a child must run its arm's code, never whatever came first on the path."""
    for name, file in (("printer", printer.__file__), ("evals", __file__)):
        if file is None or not Path(file).resolve().is_relative_to(root.resolve()):
            sys.exit(f"{name} imported from {file}, not {root}")
