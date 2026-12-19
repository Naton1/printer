"""Harness adapters — translate SubagentSpec to the Claude Agent SDK's and Codex's formats."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tomli_w

from printer.agents.subagents.spec import SubagentSpec
from printer.mcp.run_context import MCP_SERVER_NAME, MCP_TOOL_PREFIX, McpConfig

_EMPTY_MCP = McpConfig.empty()


def build_sdk_subagents(
    subagents: Sequence[SubagentSpec],
    mcp_config: McpConfig = _EMPTY_MCP,
) -> dict[str, Any]:
    """Build ``{name: AgentDefinition}`` for ``ClaudeAgentOptions.agents``.

    A subagent with ``mcp_token`` gets an MCP server of its own under its own
    bearer, with the parent's ``trading_*`` tools disallowed so its MCP calls
    only flow through that bearer. Raises ValueError when such a subagent has
    no parent MCP config to isolate it against.
    """
    from claude_agent_sdk import AgentDefinition

    agents: dict[str, Any] = {}
    for spec in subagents:
        kwargs: dict[str, Any] = {
            "description": spec.description,
            "prompt": spec.prompt,
        }
        if spec.mcp_token:
            if mcp_config.is_empty:
                msg = (
                    f"subagent {spec.name!r} has mcp_token but the parent's "
                    f"{MCP_SERVER_NAME!r} MCP config is missing — bearer isolation "
                    "cannot be set up"
                )
                raise ValueError(msg)
            own = McpConfig.for_trading(mcp_config.trading_url, spec.mcp_token)
            # Distinct per subagent: claude dedupes connections by server name, so
            # a shared name would route every tools/call through the parent's bearer.
            kwargs["mcpServers"] = [
                {f"{MCP_SERVER_NAME}_{spec.name}": own.servers_dict()[MCP_SERVER_NAME]}
            ]
            if spec.parent_tool_names:
                kwargs["disallowedTools"] = [
                    f"{MCP_TOOL_PREFIX}{n}" for n in spec.parent_tool_names
                ]
        agents[spec.name] = AgentDefinition(**kwargs)
    return agents


def seed_codex_subagents(
    config_dir: Path,
    subagents: Sequence[SubagentSpec],
    mcp_url: str = "",
    mcp_env: dict[str, str] | None = None,
) -> None:
    """Write subagent TOML files to the Codex agents directory.

    Creates ``{config_dir}/agents/{name}.toml`` for each subagent.
    When a spec has ``mcp_token`` set, the agent TOML gets its own
    ``mcp_servers`` block with a dedicated env var for the token.
    """
    agents_dir = config_dir / "agents"
    agents_dir.mkdir(exist_ok=True)

    for spec in subagents:
        config: dict[str, object] = {
            "name": spec.name,
            "description": spec.description,
            "developer_instructions": spec.prompt,
        }
        if spec.mcp_token and mcp_url and mcp_env is not None:
            # Env-var names must be identifiers ("general-purpose" has a hyphen).
            env_var = "PRINTER_MCP_TOKEN_TRADING_" + re.sub(r"[^A-Z0-9_]", "_", spec.name.upper())
            config["mcp_servers"] = {
                MCP_SERVER_NAME: {
                    "url": mcp_url,
                    "bearer_token_env_var": env_var,
                    "required": True,
                }
            }
            mcp_env[env_var] = spec.mcp_token
        elif spec.mcp_token:
            raise RuntimeError(
                f"Subagent '{spec.name}' has an MCP token but no mcp_url/mcp_env — "
                "would silently write a tool-less subagent"
            )
        (agents_dir / f"{spec.name}.toml").write_text(tomli_w.dumps(config))
