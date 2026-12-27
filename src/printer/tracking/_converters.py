"""Row-to-model converter functions for SQLite rows."""

import json
from decimal import Decimal

import aiosqlite

from printer.support.utils import opt_decimal
from printer.tracking._helpers import _parse_dt
from printer.tracking.models import (
    AdjustmentKind,
    AdjustmentSource,
    AgentFeedback,
    AgentNote,
    AgentRunRow,
    Cycle,
    CycleStatus,
    DreamRow,
    DreamScreenRow,
    EventBlock,
    FeeCorrection,
    FillEvent,
    IncomeCredit,
    LifecycleDetails,
    LifecycleEvent,
    NoteHistoryEntry,
    OperatorMessage,
    OperatorOutcome,
    OpsFindingRow,
    OpsRunRow,
    OrderLog,
    PortfolioSnapshot,
    PositionAdjustment,
    PositionRow,
    RunningMemoryEntry,
    Session,
    SessionLifecycleEvent,
    SessionStatus,
    SettlementRecord,
    SettlementSource,
    ToolCallRecord,
    WatcherCheckRow,
    WatcherRowFull,
)
from printer.trading.models import OrderSide
from printer.trading.prediction import MarketResult


def row_to_session(row: aiosqlite.Row) -> Session:
    return Session(
        id=row["id"],
        strategy_name=row["strategy_name"],
        harness=row["harness"],
        model=row["model"],
        market=row["market"],
        started_at=_parse_dt(row["started_at"]),
        ended_at=_parse_dt(row["ended_at"]) if row["ended_at"] else None,
        status=SessionStatus(row["status"]),
        cycle_count=row["cycle_count"],
        next_wake_at=_parse_dt(row["next_wake_at"]) if row["next_wake_at"] else None,
        rate_limited_since=(
            _parse_dt(row["rate_limited_since"]) if row["rate_limited_since"] else None
        ),
        failing_since=_parse_dt(row["failing_since"]) if row["failing_since"] else None,
        failing_reason=row["failing_reason"],
    )


def row_to_cycle(row: aiosqlite.Row) -> Cycle:
    return Cycle(
        id=row["id"],
        session_id=row["session_id"],
        harness=row["harness"],
        model=row["model"],
        agent_role=row["agent_role"],
        strategy_name=row["strategy_name"],
        config_snapshot=json.loads(row["config_snapshot"]),
        started_at=_parse_dt(row["started_at"]),
        ended_at=_parse_dt(row["ended_at"]) if row["ended_at"] else None,
        status=CycleStatus(row["status"]),
        prompt=row["prompt"],
        next_wake_at=_parse_dt(row["next_wake_at"]) if row["next_wake_at"] else None,
        structured_output=row["structured_output"],
        error=row["error"] or "",
        wake_reason=row["wake_reason"] or "",
    )


def row_to_snapshot(row: aiosqlite.Row) -> PortfolioSnapshot:
    return PortfolioSnapshot(
        id=row["id"],
        cycle_id=row["cycle_id"],
        session_id=row["session_id"],
        timestamp=_parse_dt(row["timestamp"]),
        equity=Decimal(row["equity"]),
        buying_power=Decimal(row["buying_power"]),
        cash=Decimal(row["cash"]),
        total_pnl=Decimal(row["total_pnl"]),
        capital_allocation=opt_decimal(row["capital_allocation"]),
        benchmark_symbol=row["benchmark_symbol"],
        benchmark_price=opt_decimal(row["benchmark_price"]),
    )


def row_to_tool_call(row: aiosqlite.Row) -> ToolCallRecord:
    return ToolCallRecord(
        id=row["id"],
        cycle_id=row["cycle_id"],
        timestamp=_parse_dt(row["timestamp"]),
        tool_name=row["tool_name"],
        args_json=row["args_json"],
        duration_ms=row["duration_ms"],
        error=row["error"],
        result_text=row["result_text"],
        role=row["role"],
        run_id=row["run_id"] or "",
        subagent_name=row["subagent_name"] or "",
        refused=bool(row["refused"]),
        benign=bool(row["benign"]),
        from_script=bool(row["from_script"]),
    )


def row_to_order(row: aiosqlite.Row) -> OrderLog:
    return OrderLog(
        order_id=row["order_id"],
        client_order_id=row["client_order_id"],
        session_id=row["session_id"],
        strategy_name=row["strategy_name"],
        cycle_id=row["cycle_id"] or "",
        symbol=row["symbol"],
        side=OrderSide(row["side"]),
        qty=Decimal(row["qty"]),
        filled_qty=Decimal(row["filled_qty"]),
        filled_avg_price=opt_decimal(row["filled_avg_price"]),
        status=row["status"],
        created_at=_parse_dt(row["created_at"]),
        updated_at=_parse_dt(row["updated_at"]) if row["updated_at"] else None,
        total_fees=Decimal(row["total_fees"]),
        order_type=row["order_type"] or "market",
        limit_price=opt_decimal(row["limit_price"]),
        stop_price=opt_decimal(row["stop_price"]),
        trail_percent=opt_decimal(row["trail_percent"]),
        time_in_force=row["time_in_force"],
        expires_at=_parse_dt(row["expires_at"]) if row["expires_at"] else None,
        extended_hours=None if row["extended_hours"] is None else bool(row["extended_hours"]),
        parent_order_id=row["parent_order_id"],
        order_class=row["order_class"] or "simple",
        replacement_fill_checked=row["replacement_fill_checked"],
        spread_group_id=row["spread_group_id"],
        thesis=row["thesis"],
        invalidation=row["invalidation"],
        filled_at=_parse_dt(row["filled_at"]) if row["filled_at"] else None,
        terminal_at=_parse_dt(row["terminal_at"]) if row["terminal_at"] else None,
        replaces_order_id=row["replaces_order_id"],
        risk_price=opt_decimal(row["risk_price"]),
        yes_probability=row["yes_probability"],
        yes_probability_source=row["yes_probability_source"],
    )


def row_to_watcher(row: aiosqlite.Row) -> WatcherRowFull:
    return WatcherRowFull(
        id=row["id"],
        session_id=row["session_id"],
        cycle_id=row["cycle_id"],
        prompt=row["prompt"],
        symbols=json.loads(row["symbols_json"]),
        poll_seconds=row["poll_seconds"],
        status=row["status"],
        created_at=row["created_at"],
        baseline=row["baseline"],
        triggered_at=row["triggered_at"],
        trigger_details=row["trigger_details"],
        expired_at=row["expired_at"],
        triggers_json=row["triggers_json"],
        optimizer_run_id=row["optimizer_run_id"],
    )


def row_to_fill_event(row: aiosqlite.Row) -> FillEvent:
    return FillEvent(
        id=row["id"],
        session_id=row["session_id"],
        order_id=row["order_id"],
        symbol=row["symbol"],
        side=OrderSide(row["side"]),
        fill_qty=Decimal(row["fill_qty"]),
        fill_price=Decimal(row["fill_price"]),
        total_filled_qty=Decimal(row["total_filled_qty"]),
        total_qty=Decimal(row["total_qty"]),
        order_type=row["order_type"],
        limit_price=opt_decimal(row["limit_price"]),
        timestamp=_parse_dt(row["timestamp"]),
        fee=opt_decimal(row["fee"]),
        fee_in_base=opt_decimal(row["fee_in_base"]),
    )


def row_to_fee_correction(row: aiosqlite.Row) -> FeeCorrection:
    return FeeCorrection(
        id=row["id"],
        session_id=row["session_id"],
        order_id=row["order_id"],
        symbol=row["symbol"],
        fees_before=Decimal(row["fees_before"]),
        fees_after=Decimal(row["fees_after"]),
        corrected_at=_parse_dt(row["corrected_at"]),
        fee_in_base_before=opt_decimal(row["fee_in_base_before"]),
        fee_in_base_after=opt_decimal(row["fee_in_base_after"]),
    )


def row_to_income_credit(row: aiosqlite.Row) -> IncomeCredit:
    return IncomeCredit(
        id=row["id"],
        activity_id=row["activity_id"],
        session_id=row["session_id"],
        symbol=row["symbol"],
        qty=Decimal(row["qty"]),
        amount=Decimal(row["amount"]),
        credited_at=_parse_dt(row["credited_at"]),
    )


def row_to_settlement(row: aiosqlite.Row) -> SettlementRecord:
    return SettlementRecord(
        id=row["id"],
        session_id=row["session_id"],
        symbol=row["symbol"],
        qty=Decimal(row["qty"]),
        avg_entry_price=Decimal(row["avg_entry_price"]),
        settlement_price=Decimal(row["settlement_price"]),
        pnl=Decimal(row["pnl"]),
        market_result=MarketResult(row["market_result"]) if row["market_result"] else None,
        settled_at=_parse_dt(row["settled_at"]),
        source=SettlementSource(row["source"]) if row["source"] else None,
        note=row["note"],
    )


def row_to_position_adjustment(row: aiosqlite.Row) -> PositionAdjustment:
    return PositionAdjustment(
        id=row["id"],
        session_id=row["session_id"],
        symbol=row["symbol"],
        kind=AdjustmentKind(row["kind"]),
        old_rate=Decimal(row["old_rate"]),
        new_rate=Decimal(row["new_rate"]),
        qty_before=Decimal(row["qty_before"]),
        qty_after=Decimal(row["qty_after"]),
        avg_entry_before=Decimal(row["avg_entry_before"]),
        avg_entry_after=Decimal(row["avg_entry_after"]),
        source=AdjustmentSource(row["source"]),
        corporate_action_id=row["corporate_action_id"],
        note=row["note"],
        adjusted_at=_parse_dt(row["adjusted_at"]),
    )


def row_to_agent_feedback(row: aiosqlite.Row) -> AgentFeedback:
    return AgentFeedback(
        id=row["id"],
        session_id=row["session_id"],
        cycle_id=row["cycle_id"],
        strategy_name=row["strategy_name"],
        category=row["category"],
        message=row["message"],
        created_at=_parse_dt(row["created_at"]),
        outcome=OperatorOutcome(row["outcome"]) if row["outcome"] else None,
        outcome_note=row["outcome_note"],
        outcome_at=_parse_dt(row["outcome_at"]) if row["outcome_at"] else None,
    )


def row_to_operator_message(row: aiosqlite.Row) -> OperatorMessage:
    return OperatorMessage(
        id=row["id"],
        session_id=row["session_id"],
        message=row["message"],
        created_at=_parse_dt(row["created_at"]),
        acknowledged_cycle_id=row["acknowledged_cycle_id"],
        source=row["source"],
    )


def row_to_session_lifecycle_event(row: aiosqlite.Row) -> SessionLifecycleEvent:
    return SessionLifecycleEvent(
        id=row["id"],
        session_id=row["session_id"],
        event=LifecycleEvent(row["event"]),
        reason=row["reason"],
        cycle_count=row["cycle_count"],
        details=(
            LifecycleDetails.model_validate_json(row["details"])
            if row["details"]
            else LifecycleDetails()
        ),
        created_at=_parse_dt(row["created_at"]),
    )


def row_to_watcher_check(row: aiosqlite.Row) -> WatcherCheckRow:
    return WatcherCheckRow(
        id=row["id"],
        watcher_id=row["watcher_id"],
        check_number=row["check_number"],
        triggered=bool(row["triggered"]),
        summary=row["summary"],
        duration_ms=row["duration_ms"],
        timestamp=row["timestamp"],
        reason=row["reason"],
        error=row["error"],
        status=row["status"],
        prompt=row["prompt"],
    )


def row_to_note_history(row: aiosqlite.Row) -> NoteHistoryEntry:
    return NoteHistoryEntry(
        id=row["id"],
        session_id=row["session_id"],
        key=row["key"],
        content=row["content"],
        updated_at=row["updated_at"],
        superseded_at=row["superseded_at"],
        reason=row["reason"],
    )


def row_to_note(row: aiosqlite.Row) -> AgentNote:
    return AgentNote(
        session_id=row["session_id"],
        key=row["key"],
        content=row["content"],
        updated_at=_parse_dt(row["updated_at"]),
    )


def row_to_position_row(row: aiosqlite.Row) -> PositionRow:
    return PositionRow(
        session_id=row["session_id"],
        symbol=row["symbol"],
        qty=Decimal(row["qty"]),
        avg_entry_price=Decimal(row["avg_entry_price"]),
        realized_pnl=Decimal(row["realized_pnl"]),
        updated_at=row["updated_at"],
        opened_at=_parse_dt(row["opened_at"]) if row["opened_at"] else None,
    )


def row_to_event_block(row: aiosqlite.Row) -> EventBlock:
    return EventBlock(
        seq=row["seq"],
        event_type=row["event_type"],
        timestamp=row["timestamp"],
        content=row["content"],
        tool_name=row["tool_name"],
        tool_call_id=row["tool_call_id"],
        parent_tool_use_id=row["parent_tool_use_id"],
    )


def row_to_dream(row: aiosqlite.Row) -> DreamRow:
    return DreamRow(
        id=row["id"],
        session_id=row["session_id"],
        cycle_id=row["cycle_id"],
        status=row["status"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        duration_ms=row["duration_ms"],
        assessment=row["assessment"],
        learnings_json=row["learnings_json"],
        error=row["error"],
        delivered_at=row["delivered_at"],
        delivered_cycle_id=row["delivered_cycle_id"],
        prompt=row["prompt"],
        reason=row["reason"],
        budget_refusals=row["budget_refusals"],
        budget_exhausted=None if row["budget_exhausted"] is None else bool(row["budget_exhausted"]),
    )


def row_to_dream_screen(row: aiosqlite.Row) -> DreamScreenRow:
    return DreamScreenRow(
        id=row["id"],
        session_id=row["session_id"],
        cycle_id=row["cycle_id"],
        approved=row["approved"],
        reason=row["reason"],
        duration_ms=row["duration_ms"],
        created_at=row["created_at"],
        prompt=row["prompt"],
    )


def row_to_agent_run(row: aiosqlite.Row) -> AgentRunRow:
    return AgentRunRow(
        id=row["id"],
        agent_type=row["agent_type"],
        session_id=row["session_id"],
        cycle_id=row["cycle_id"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        duration_ms=row["duration_ms"],
        status=row["status"],
        prompt=row["prompt"],
        result_json=row["result_json"],
        created_at=row["created_at"],
        input_tokens=row["input_tokens"],
        output_tokens=row["output_tokens"],
        cache_read_input_tokens=row["cache_read_input_tokens"],
        cache_creation_input_tokens=row["cache_creation_input_tokens"],
        peak_context_tokens=row["peak_context_tokens"],
        cost_usd=row["cost_usd"],
        exposed_tools=row["exposed_tools"],
        parent_run_id=row["parent_run_id"],
        error=row["error"],
        budget_calls=row["budget_calls"],
        budget_chars=row["budget_chars"],
        budget_call_limit=row["budget_call_limit"],
        budget_char_limit=row["budget_char_limit"],
        budget_delegate_call_limit=row["budget_delegate_call_limit"],
        budget_delegate_char_limit=row["budget_delegate_char_limit"],
        budget_refusals=row["budget_refusals"],
        budget_exhausted=None if row["budget_exhausted"] is None else bool(row["budget_exhausted"]),
        build_sha=row["build_sha"],
        harness=row["harness"],
        model=row["model"],
        effort=row["effort"],
        billed=bool(row["billed"]),
    )


def row_to_ops_run(row: aiosqlite.Row) -> OpsRunRow:
    return OpsRunRow(
        id=row["id"],
        status=row["status"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        duration_ms=row["duration_ms"],
        assessment=row["assessment"],
        error=row["error"],
        prompt=row["prompt"],
        created_at=row["created_at"],
    )


def row_to_ops_finding(row: aiosqlite.Row) -> OpsFindingRow:
    return OpsFindingRow(
        id=row["id"],
        ops_run_id=row["ops_run_id"],
        severity=row["severity"],
        category=row["category"],
        session_id=row["session_id"],
        strategy_name=row["strategy_name"],
        finding=row["finding"],
        recommendation=row["recommendation"],
        evidence=row["evidence"],
        created_at=row["created_at"],
        outcome=row["outcome"],
        outcome_note=row["outcome_note"],
        outcome_at=row["outcome_at"],
    )


def row_to_running_memory_entry(row: aiosqlite.Row) -> RunningMemoryEntry:
    return RunningMemoryEntry(
        id=row["id"],
        session_id=row["session_id"],
        cycle_id=row["cycle_id"],
        cycle_number=row["cycle_number"],
        content=row["content"],
        duration_ms=row["duration_ms"],
        created_at=row["created_at"],
        prompt=row["prompt"],
    )
