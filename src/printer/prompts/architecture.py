"""The system's design doc and code map, as the agents that study the system read them."""

import ast
from pathlib import Path

from printer.support.paths import ARCHITECTURE_DOC, PACKAGE_DIR


def code_map(root: Path) -> str:
    """One line per package under *root*: its path and its docstring's first line."""
    packages = sorted(init.parent for init in root.rglob("*/__init__.py"))
    lines = []
    for package in packages:
        doc = ast.get_docstring(ast.parse((package / "__init__.py").read_text()))
        if not doc:
            raise ValueError(
                f"package {package} has no docstring; the code map shows its first line"
            )
        lines.append(f"- `{package.relative_to(root).as_posix()}/`: {doc.splitlines()[0]}")
    return "\n".join(lines)


# Built at import: the server imports this with its subagent definitions, so an image
# without the doc fails its boot smoke before a deploy switches to it.
ARCHITECTURE = ARCHITECTURE_DOC.read_text()
CODE_MAP = code_map(PACKAGE_DIR)
