"""Server-Sent Events streaming endpoints."""

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from printer.dashboard.deps import dashboard_state, get_store
from printer.dashboard.output_formatter import OutputFormatter
from printer.tracking.models import AgentRunStatus, EventType
from printer.tracking.store import TrackingStore

router = APIRouter()


def _stream_agent_output(
    run_id: str,
    request: Request,
    store: TrackingStore,
    after: int,
) -> StreamingResponse:
    """Stream events for any agent_runs row; closes when status leaves 'running'."""
    shutdown = dashboard_state(request.app).shutdown_event
    # On reconnect, the browser sends Last-Event-ID with the last seq we yielded
    # — resume from there so we don't replay events already in the DOM.
    last_event_id = request.headers.get("last-event-id")
    if last_event_id:
        with contextlib.suppress(ValueError):
            after = max(-1, int(last_event_id))
    formatter = OutputFormatter(streaming=True)

    async def event_generator() -> AsyncGenerator[str]:
        seq = after
        idle_count = 0
        heartbeat_counter = 0.0
        while not shutdown.is_set():
            run, (new_events, new_max) = await asyncio.gather(
                store.get_agent_run(run_id),
                store.get_live_output_incremental(run_id, after_seq=seq),
            )
            if new_events:
                seq = new_max
                idle_count = 0
                formatted = "".join(
                    formatter.format_event(
                        EventType(et),
                        content,
                        tool_name=tn,
                        timestamp=ts,
                        tool_call_id=tcid,
                        parent_tool_use_id=ptuid,
                    )
                    for et, content, tn, ts, tcid, ptuid in new_events
                )
                if formatted:
                    # SSE spec: each line of multi-line data needs its own "data:" prefix
                    sse_data = formatted.replace("\n", "\ndata: ")
                    yield f"id: {new_max}\nevent: output\ndata: {sse_data}\n\n"
            else:
                idle_count += 1
            if run is None or run["status"] != AgentRunStatus.RUNNING:
                closing = formatter.close()
                if closing:
                    sse_data = closing.replace("\n", "\ndata: ")
                    yield f"event: output\ndata: {sse_data}\n\n"
                yield "event: done\ndata: complete\n\n"
                break
            # Adaptive: 0.5s when active, ramp up to 2s when idle
            delay = min(0.5 + (idle_count * 0.25), 2.0)
            await asyncio.sleep(delay)
            # Heartbeat every ~30s to keep the connection alive through proxies /
            # an SSH tunnel while the agent is quiet (long tool call, thinking).
            heartbeat_counter += delay
            if heartbeat_counter >= 30:
                yield ":heartbeat\n\n"
                heartbeat_counter = 0

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/sse/cycles/{cycle_id}/output")
async def stream_cycle_output(
    cycle_id: str,
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    after: int = -1,
) -> StreamingResponse:
    """Stream agent output lines via Server-Sent Events."""
    return _stream_agent_output(cycle_id, request, store, after)


@router.get("/sse/runs/{run_id}/output")
async def stream_run_output(
    run_id: str,
    request: Request,
    store: Annotated[TrackingStore, Depends(get_store)],
    after: int = -1,
) -> StreamingResponse:
    """Stream agent output for any agent_runs row (cycle, watcher, dream, ops, …)."""
    return _stream_agent_output(run_id, request, store, after)


@router.get("/sse/logs")
async def stream_logs(
    request: Request,
    level: str = "info",
    strategy: str = "",
    component: str = "",
    event: str = "",
    after: int = 0,
) -> StreamingResponse:
    """Stream new log entries via Server-Sent Events."""
    from printer.dashboard.log_reader import (
        LEVEL_ORDER,
        LogEntry,
        matches_filter,
        read_new_lines,
        render_log_html,
    )

    state = dashboard_state(request.app)
    shutdown, log_path = state.shutdown_event, state.log_path
    min_level = LEVEL_ORDER.get(level, 1)

    async def event_generator() -> AsyncGenerator[str]:
        position = after
        idle_count = 0
        heartbeat_counter = 0.0
        total_idle_seconds = 0.0
        prev: LogEntry | None = None
        while not shutdown.is_set():
            new_entries, position = await asyncio.to_thread(
                read_new_lines, log_path, position, prev
            )
            if new_entries:
                # Carry the record across batches so a traceback split over
                # multiple reads stays part of its header's record.
                prev = new_entries[-1]
                idle_count = 0
                total_idle_seconds = 0.0
                for entry in new_entries:
                    if not matches_filter(entry, min_level, strategy, component, event):
                        continue
                    line_html = render_log_html(entry)
                    sse_data = line_html.replace("\n", "\ndata: ")
                    yield f"event: log\ndata: {sse_data}\n\n"
            else:
                idle_count += 1
            # Adaptive: 1s when active, ramp to 3s when idle
            delay = min(1.0 + (idle_count * 0.5), 3.0)
            await asyncio.sleep(delay)
            # Heartbeat every ~30s to keep connections alive through proxies
            heartbeat_counter += delay
            if heartbeat_counter >= 30:
                yield ":heartbeat\n\n"
                heartbeat_counter = 0
            # Close after 1 hour of continuous idle
            total_idle_seconds += delay if not new_entries else 0
            if total_idle_seconds >= 3600:
                yield "event: done\ndata: timeout\n\n"
                break

    return StreamingResponse(event_generator(), media_type="text/event-stream")
