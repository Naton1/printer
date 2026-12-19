"""Shared MCP error types."""

from fastmcp.exceptions import ToolError


class BenignToolError(ToolError):
    """A designed domain outcome delivered on the tool-error channel.

    The agent sees an ordinary ``ToolError`` (e.g. "No position in X" from a
    position lookup while flat — kept as an error deliberately: agents poll
    it as a fill signal, and a zero-qty row reads as a ghost position). The
    audit layer marks these rows benign so tool-health error rates count only
    genuine failures, mirroring how designed budget/deadline refusals are
    excluded via ``refused``.
    """


class RefusedToolError(ToolError):
    """A designed refusal by a run gate (tool budget, soft deadline).

    The audit layer marks these rows refused, so they stay visible in the
    trail but out of tool-health error rates.
    """
