"""Tests for the EventWriter event sink."""

import asyncio

import pytest

from printer.support.types import AgentRole
from printer.tracking.events import EventWriter
from printer.tracking.models import (
    CompactionEvent,
    CycleEvent,
    ErrorEvent,
    EventBlock,
    EventType,
    SummaryEvent,
    TextEvent,
    ThinkingEvent,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
    split_metadata,
)
from printer.tracking.store import TrackingStore
from tests.helpers import live_output, seed_cycle, seed_session


@pytest.fixture
async def store_and_run(tracking_store: TrackingStore) -> tuple[TrackingStore, str]:
    """Create a session + cycle, return (store, cycle_id)."""
    session_id = await seed_session(tracking_store)
    cycle_id = await seed_cycle(tracking_store, session_id, output="")
    return tracking_store, cycle_id


async def _get_blocks(store: TrackingStore, run_id: str) -> list[EventBlock]:
    blocks, _ = await store.get_event_blocks(run_id)
    return blocks


class TestEventWriterEmit:
    async def test_emit_persists_event(self, store_and_run: tuple[TrackingStore, str]) -> None:
        store, run_id = store_and_run
        writer = EventWriter(store, run_id)
        await writer.emit(TextEvent(content="hello world"))

        blocks = await _get_blocks(store, run_id)
        assert len(blocks) == 1
        assert blocks[0]["content"] == "hello world"
        assert blocks[0]["event_type"] == EventType.TEXT

    async def test_empty_content_dropped(self, store_and_run: tuple[TrackingStore, str]) -> None:
        store, run_id = store_and_run
        writer = EventWriter(store, run_id)
        await writer.emit(TextEvent(content=""))
        blocks = await _get_blocks(store, run_id)
        assert len(blocks) == 0

    async def test_missing_run_id_drops_silently(self, tracking_store: TrackingStore) -> None:
        writer = EventWriter(tracking_store, run_id="")
        await writer.emit(TextEvent(content="ignored"))

        assert await _get_blocks(tracking_store, "") == []


class TestEventWriterSequencing:
    async def test_seq_advances_per_emit(self, store_and_run: tuple[TrackingStore, str]) -> None:
        store, run_id = store_and_run
        writer = EventWriter(store, run_id)
        await writer.emit(TextEvent(content="text1"))
        await writer.emit(ThinkingEvent(content="thinking1"))
        await writer.emit(TextEvent(content="text2"))

        blocks = await _get_blocks(store, run_id)
        assert len(blocks) == 3
        assert [int(b["seq"]) for b in blocks] == [0, 1, 2]
        assert [b["event_type"] for b in blocks] == [
            EventType.TEXT,
            EventType.THINKING,
            EventType.TEXT,
        ]

    async def test_seq_does_not_leak_on_failed_append(
        self,
        store_and_run: tuple[TrackingStore, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If append_event raises, the next emit must reuse the same seq, not skip it.

        Regression for the gap bug: seq used to be incremented before awaiting
        append_event, so a failed/cancelled append left a permanent gap.
        """
        store, run_id = store_and_run
        writer = EventWriter(store, run_id)
        await writer.emit(TextEvent(content="first"))  # seq 0

        original = store.append_event
        calls = {"n": 0}

        async def flaky(*args: object, **kwargs: object) -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("simulated DB failure")
            await original(*args, **kwargs)

        monkeypatch.setattr(store, "append_event", flaky)
        with pytest.raises(RuntimeError):
            await writer.emit(TextEvent(content="lost"))
        monkeypatch.setattr(store, "append_event", original)

        await writer.emit(TextEvent(content="recovered"))  # must be seq 1, not seq 2

        blocks = await _get_blocks(store, run_id)
        assert [int(b["seq"]) for b in blocks] == [0, 1]
        assert [b["content"] for b in blocks] == ["first", "recovered"]

    async def test_concurrent_emits_get_distinct_seqs(
        self, store_and_run: tuple[TrackingStore, str]
    ) -> None:
        """Concurrent emit() calls on one writer must not collide on (run_id, seq).

        Without serialization two tasks read the same
        seq across the append_event await and the second insert dies with
        ``UNIQUE constraint failed: cycle_events.run_id, cycle_events.seq``.
        """
        store, run_id = store_and_run
        writer = EventWriter(store, run_id)
        n = 50
        await asyncio.gather(*(writer.emit(TextEvent(content=f"evt-{i}")) for i in range(n)))

        blocks = await _get_blocks(store, run_id)
        seqs = sorted(int(b["seq"]) for b in blocks)
        assert len(blocks) == n
        assert seqs == list(range(n))  # no duplicates, no gaps


class TestEventWriterToolEvents:
    async def test_tool_call_metadata(self, store_and_run: tuple[TrackingStore, str]) -> None:
        store, run_id = store_and_run
        writer = EventWriter(store, run_id)
        await writer.emit(
            ToolCallEvent(
                tool_name="get_quote",
                tool_call_id="tc_123",
                content="Calling get_quote for AAPL",
            )
        )

        blocks = await _get_blocks(store, run_id)
        tool_blocks = [b for b in blocks if b["event_type"] == EventType.TOOL_CALL]
        assert len(tool_blocks) == 1
        assert tool_blocks[0]["tool_name"] == "get_quote"
        assert tool_blocks[0]["tool_call_id"] == "tc_123"
        assert tool_blocks[0]["content"] == "Calling get_quote for AAPL"

    async def test_tool_call_then_result(self, store_and_run: tuple[TrackingStore, str]) -> None:
        store, run_id = store_and_run
        writer = EventWriter(store, run_id)
        await writer.emit(
            ToolCallEvent(tool_name="get_quote", tool_call_id="tc_1", content="get_quote(AAPL)")
        )
        await writer.emit(
            ToolResultEvent(tool_name="get_quote", tool_call_id="tc_1", content="price=150.00")
        )

        blocks = await _get_blocks(store, run_id)
        assert len(blocks) == 2
        assert blocks[0]["event_type"] == EventType.TOOL_CALL
        assert blocks[1]["event_type"] == EventType.TOOL_RESULT
        assert blocks[1]["tool_name"] == "get_quote"


class TestEventWriterRole:
    async def test_custom_role(self, store_and_run: tuple[TrackingStore, str]) -> None:
        store, run_id = store_and_run
        writer = EventWriter(store, run_id, role=AgentRole.WATCHER)
        await writer.emit(TextEvent(content="watcher output"))

        assert await live_output(store, run_id) == "watcher output"


class TestSplitMetadata:
    """``split_metadata`` extracts (tool_name, tool_call_id, parent_tool_use_id) per variant."""

    @pytest.mark.parametrize(
        ("event", "expected"),
        [
            (
                ToolCallEvent(tool_name="t", tool_call_id="c", content="x", parent_tool_use_id="p"),
                ("t", "c", "p"),
            ),
            (
                ToolResultEvent(tool_name="t", tool_call_id="c", content="x"),
                ("t", "c", None),
            ),
            (
                ToolErrorEvent(tool_name="t", tool_call_id="c", content="x"),
                ("t", "c", None),
            ),
            (TextEvent(content="x", parent_tool_use_id="p"), (None, None, "p")),
            (ThinkingEvent(content="x"), (None, None, None)),
            (ErrorEvent(content="x", parent_tool_use_id="p"), (None, None, "p")),
            (SummaryEvent(content="x"), (None, None, None)),
            (CompactionEvent(content="x"), (None, None, None)),
        ],
    )
    def test_split_metadata(
        self, event: CycleEvent, expected: tuple[str | None, str | None, str | None]
    ) -> None:
        assert split_metadata(event) == expected
