"""Jinja2 template rendering for prompt construction.

All LLM prompt text lives in .jinja template files under ``templates/``, apart from
the design doc (``docs/architecture.md``), which the ops monitor and the codebase
subagent read whole.
Python code computes dynamic values (formatted positions, risk limits, etc.)
and passes them as context variables to templates.
"""

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

TEMPLATE_DIR = Path(__file__).parent / "templates"

_env = Environment(
    loader=FileSystemLoader(str(TEMPLATE_DIR)),
    keep_trailing_newline=False,
    trim_blocks=True,
    lstrip_blocks=True,
    undefined=StrictUndefined,
)


def render(template_name: str, **kwargs: object) -> str:
    """Render a Jinja template with the given context variables."""
    return _env.get_template(template_name).render(**kwargs)
