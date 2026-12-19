"""The process-wide services every strategy session runs on."""

# A leaf: agents/sleep/watcher.py imports it, so it must not import core's loop modules.

from dataclasses import dataclass

from printer.agents.sleep.feed_streams import FeedStreamManager
from printer.agents.sleep.relevance import EmbeddingGate
from printer.config import Settings
from printer.harnesses.custom.openai_auth import OpenAIAuth
from printer.mcp.run_context import RunContextRegistry
from printer.support.alerts import AlertManager
from printer.support.credentials import HarnessCredentials
from printer.support.task_registry import BackgroundTaskRegistry
from printer.tracking.store import TrackingStore


@dataclass(frozen=True)
class SessionServices:
    """What a session runs on that every session shares: the settings and
    store, the MCP server its agents call (the registry their bearers resolve
    through, and its URL), alerts, the feeds and relevance gate its watchers
    read, and what its harnesses draw on."""

    settings: Settings
    store: TrackingStore
    run_context_registry: RunContextRegistry
    mcp_http_url: str
    alert_manager: AlertManager
    feed_streams: FeedStreamManager
    embedding_gate: EmbeddingGate
    background_tasks: BackgroundTaskRegistry
    credentials: HarnessCredentials
    openai_auth: OpenAIAuth
