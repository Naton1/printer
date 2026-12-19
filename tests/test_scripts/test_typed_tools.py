"""The generated typed tools' ``try_*`` variants."""

from printer.tracking.models import EventType
from tests.helpers import BlockCaptureSink, FakeScriptMCP, FakeToolResult, script_context


async def test_a_try_variant_returns_none_and_says_why_when_the_tool_fails() -> None:
    mcp = FakeScriptMCP()
    mcp.on("cancel_order", FakeToolResult(text="Order not found", is_error=True))
    sink = BlockCaptureSink()

    result = await script_context(mcp, sink).tools.try_cancel_order(order_id="ord-1")

    assert result is None
    texts = [e.body for e in sink.events if e.event_type == EventType.TEXT]
    assert texts == ["cancel_order(order_id='ord-1') failed: Order not found"]
