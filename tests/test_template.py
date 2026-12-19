"""Tests for the Jinja template rendering engine."""

from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from jinja2.exceptions import UndefinedError

from printer.prompts.template import TEMPLATE_DIR, _env


def _make_env(tmp_path: Path) -> Environment:
    """Create a Jinja environment matching production settings, rooted at tmp_path."""
    return Environment(
        loader=FileSystemLoader(str(tmp_path)),
        keep_trailing_newline=_env.keep_trailing_newline,
        trim_blocks=_env.trim_blocks,
        lstrip_blocks=_env.lstrip_blocks,
        undefined=StrictUndefined,
    )


def _all_templates() -> list[str]:
    """Discover all .jinja files relative to the template directory."""
    return sorted(str(p.relative_to(TEMPLATE_DIR)) for p in TEMPLATE_DIR.rglob("*.jinja"))


class TestTemplateSyntax:
    """Every .jinja file must parse without syntax errors."""

    @pytest.mark.parametrize("template_name", _all_templates())
    def test_parses_successfully(self, template_name: str) -> None:
        _env.get_template(template_name)


class TestStrictUndefined:
    """Missing template variables should raise, not silently render empty."""

    def test_missing_variable_raises(self, tmp_path: Path) -> None:
        (tmp_path / "test.jinja").write_text("Hello {{ name }}\n")
        env = _make_env(tmp_path)
        with pytest.raises(UndefinedError):
            env.get_template("test.jinja").render()

    def test_provided_variable_works(self, tmp_path: Path) -> None:
        (tmp_path / "test.jinja").write_text("Hello {{ name }}\n")
        env = _make_env(tmp_path)
        assert env.get_template("test.jinja").render(name="world") == "Hello world"
