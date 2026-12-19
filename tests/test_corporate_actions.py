"""Corporate-action support: split gating, journaled adjustments, replay, reconcile."""

from datetime import UTC, date, datetime
from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from printer.brokers.alpaca.corporate_actions import (
    CorporateAction,
    parse_corporate_actions,
    plan_split_adjustments,
)
from printer.brokers.alpaca.reconcile import _reconcile_alpaca_drift
from printer.core.ledger_check import verify_session_ledger
from printer.core.virtual_book import AdjustmentPlan, VirtualBook, apply_position_adjustment
from printer.prompts.builder import format_operator_messages
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.types import MarketType
from printer.tracking.models import MessageSource, OperatorMessage, PositionRow
from printer.tracking.store import TrackingStore
from printer.trading.models import BrokerPosition, OrderSide, ReconciliationDrift
from tests.helpers import make_settings, mock_alpaca_client, seed_position

_SID = "sess-ca-1"
_SID2 = "sess-ca-2"


@pytest.fixture
def vbook(tracking_store: TrackingStore) -> VirtualBook:
    return VirtualBook(tracking_store)


def _action(
    *,
    kind: str = "forward_split",
    symbol: str = "ACME",
    new_symbol: str | None = None,
    old_rate: str = "1",
    new_rate: str = "2",
    ex_date: date | None = None,
) -> CorporateAction:
    return CorporateAction(
        id="ca-1",
        kind=kind,
        symbol=symbol,
        new_symbol=new_symbol,
        old_rate=Decimal(old_rate),
        new_rate=Decimal(new_rate),
        ex_date=ex_date or date(2026, 8, 24),
    )


def _drift(
    symbol: str = "ACME",
    broker_qty: str = "6",
    virtual_sum: str = "3",
) -> ReconciliationDrift:
    b, v = Decimal(broker_qty), Decimal(virtual_sum)
    return ReconciliationDrift(
        symbol=symbol,
        broker_qty=b,
        virtual_sum_qty=v,
        drift=b - v,
        session_breakdown={_SID: v},
        session_strategies={},
    )


def _broker_pos(symbol: str = "ACME", qty: str = "6", avg: str = "75.00") -> BrokerPosition:
    q, a = Decimal(qty), Decimal(avg)
    return BrokerPosition(
        symbol=symbol,
        qty=q,
        side=OrderSide.BUY,
        market_value=q * a,
        cost_basis=q * a,
        unrealized_pnl=Decimal("0"),
        current_price=a,
        avg_entry_price=a,
    )


def _row(
    session_id: str = _SID,
    symbol: str = "ACME",
    qty: str = "3",
    avg: str = "150.00",
) -> PositionRow:
    at = datetime(2026, 8, 10, 14, 30, tzinfo=UTC)
    return PositionRow(
        session_id=session_id,
        symbol=symbol,
        qty=Decimal(qty),
        avg_entry_price=Decimal(avg),
        realized_pnl=Decimal("0"),
        updated_at=at.isoformat(),
        opened_at=at,
    )


class TestParseCorporateActions:
    def test_parses_forward_and_reverse(self) -> None:
        payload = {
            "corporate_actions": {
                "forward_splits": [
                    {
                        "id": "5eed2001",
                        "symbol": "ACME",
                        "old_rate": 1,
                        "new_rate": 2,
                        "ex_date": "2026-08-24",
                    }
                ],
                "reverse_splits": [
                    {
                        "id": "f7804279",
                        "symbol": "XYZ",
                        "new_symbol": "XYZ2",
                        "old_rate": 5,
                        "new_rate": 1,
                        "ex_date": "2026-08-26",
                    }
                ],
                # stock_dividends deliberately not in SPLIT_ACTION_TYPES
                "stock_dividends": [{"id": "x", "symbol": "ACSAY", "rate": 1.014}],
            }
        }
        actions = parse_corporate_actions(payload)
        assert [a.kind for a in actions] == ["forward_split", "reverse_split"]
        assert actions[0].new_rate == Decimal("2")
        assert actions[1].new_symbol == "XYZ2"

    def test_empty_payload(self) -> None:
        assert parse_corporate_actions({}) == []


class TestPlanSplitAdjustments:
    def test_clean_two_for_one(self) -> None:
        plans = plan_split_adjustments(_drift(), _action(), _broker_pos(), [_row()], 0)
        assert plans is not None
        assert len(plans) == 1
        p = plans[0]
        assert p.expected_qty == Decimal("3")
        assert p.expected_avg == Decimal("150.00")
        assert p.corporate_action_id == "ca-1"

    def test_reverse_split_exact(self) -> None:
        # 1-for-5: book 5 @ 100 -> broker 1 @ 500
        plans = plan_split_adjustments(
            _drift(broker_qty="1", virtual_sum="5"),
            _action(kind="reverse_split", old_rate="5", new_rate="1"),
            _broker_pos(qty="1", avg="500"),
            [_row(qty="5", avg="100")],
            0,
        )
        assert plans is not None

    def test_four_for_three_exact(self) -> None:
        plans = plan_split_adjustments(
            _drift(broker_qty="4", virtual_sum="3"),
            _action(old_rate="3", new_rate="4"),
            _broker_pos(qty="4", avg="112.50"),
            [_row(qty="3", avg="150.00")],
            0,
        )
        assert plans is not None

    def test_symbol_rename_rejected(self) -> None:
        plans = plan_split_adjustments(
            _drift(), _action(new_symbol="ACME2"), _broker_pos(), [_row()], 0
        )
        assert plans is None

    def test_qty_mismatch_rejected(self) -> None:
        """Unsynced doubling buy: broker 8 vs book 5 is not 2:1."""
        plans = plan_split_adjustments(
            _drift(broker_qty="8", virtual_sum="5"),
            _action(),
            _broker_pos(qty="8"),
            [_row(qty="5")],
            0,
        )
        assert plans is None

    def test_lost_row_coincidence_rejected_by_basis(self) -> None:
        """Session B's 3-share row lost: broker 6 vs book 3 matches 2:1 by qty,
        but the broker basis is UNsplit (150, not 75) — basis gate rejects."""
        plans = plan_split_adjustments(_drift(), _action(), _broker_pos(avg="150.00"), [_row()], 0)
        assert plans is None

    def test_per_session_fractional_rejected(self) -> None:
        """4-for-3 with sessions holding 1+2: symbol total splits exactly but
        session A's 1 share -> 4/3 is fractional."""
        drift = ReconciliationDrift(
            symbol="ACME",
            broker_qty=Decimal("4"),
            virtual_sum_qty=Decimal("3"),
            drift=Decimal("1"),
            session_breakdown={_SID: Decimal("1"), _SID2: Decimal("2")},
            session_strategies={},
        )
        rows = [_row(qty="1"), _row(session_id=_SID2, qty="2")]
        plans = plan_split_adjustments(
            drift, _action(old_rate="3", new_rate="4"), _broker_pos(qty="4", avg="112.50"), rows, 0
        )
        assert plans is None

    def test_post_ex_date_fills_rejected(self) -> None:
        plans = plan_split_adjustments(_drift(), _action(), _broker_pos(), [_row()], 2)
        assert plans is None

    def test_multi_session_plans_all(self) -> None:
        drift = ReconciliationDrift(
            symbol="ACME",
            broker_qty=Decimal("12"),
            virtual_sum_qty=Decimal("6"),
            drift=Decimal("6"),
            session_breakdown={_SID: Decimal("2"), _SID2: Decimal("4")},
            session_strategies={},
        )
        rows = [_row(qty="2", avg="149"), _row(session_id=_SID2, qty="4", avg="150.50")]
        plans = plan_split_adjustments(drift, _action(), _broker_pos(qty="12"), rows, 0)
        assert plans is not None
        assert {p.session_id for p in plans} == {_SID, _SID2}


class TestApplyPositionAdjustment:
    def test_two_for_one(self) -> None:
        qty, avg = apply_position_adjustment(
            Decimal("3"), Decimal("150.00"), Decimal("1"), Decimal("2")
        )
        assert qty == Decimal("6")
        assert avg == Decimal("75.00000000")

    def test_multiply_first_keeps_thirds_exact(self) -> None:
        qty, avg = apply_position_adjustment(
            Decimal("3"), Decimal("150.00"), Decimal("3"), Decimal("4")
        )
        assert qty == Decimal("4")
        # Basis preserved within the 8dp avg quantization
        assert abs(qty * avg - Decimal("450.00")) < Decimal("0.0001")


async def _seed_position(
    vbook: VirtualBook,
    store: TrackingStore,
    session_id: str = _SID,
    qty: str = "3",
    price: str = "150.00",
    symbol: str = "ACME",
) -> None:
    await store.create_session(session_id, "strat", "noop", "m", MarketType.STOCKS)
    await vbook.record_order(
        order_id=f"o-{session_id}-{symbol}",
        client_order_id=f"ptr-{session_id[:8]}-x",
        session_id=session_id,
        strategy_name="strat",
        symbol=symbol,
        side=OrderSide.BUY,
        qty=Decimal(qty),
    )
    await vbook.record_fill(f"o-{session_id}-{symbol}", Decimal(qty), Decimal(price), Decimal("0"))
    # Backdate the entry fill to before the split ex-date (2026-08-24) so the
    # post-ex-date-fills gate sees a clean pre-split position.
    await store._write(
        "UPDATE fill_events SET timestamp = ? WHERE session_id = ? AND symbol = ?",
        ("2026-08-12T15:00:00+00:00", session_id, symbol),
    )


def _plan(
    session_id: str = _SID,
    expected_qty: str = "3",
    expected_avg: str = "150.00000000",
    ca_id: str = "ca-1",
) -> AdjustmentPlan:
    return AdjustmentPlan(
        session_id=session_id,
        symbol="ACME",
        kind="forward_split",
        old_rate=Decimal("1"),
        new_rate=Decimal("2"),
        expected_qty=Decimal(expected_qty),
        expected_avg=Decimal(expected_avg),
        source="alpaca_announcement",
        corporate_action_id=ca_id,
        note=None,
    )


class TestRecordPositionAdjustments:
    async def test_applies_and_journals(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _seed_position(vbook, tracking_store)
        applied = await vbook.record_position_adjustments([_plan()])
        assert len(applied) == 1
        row = await tracking_store.get_session_position(_SID, "ACME")
        assert row is not None
        assert Decimal(row["qty"]) == Decimal("6")
        assert Decimal(row["avg_entry_price"]) == Decimal("75.00000000")
        journal = await tracking_store.get_position_adjustments_for_replay(_SID)
        assert len(journal) == 1
        assert journal[0].corporate_action_id == "ca-1"
        # Basis preserved
        assert Decimal(row["qty"]) * Decimal(row["avg_entry_price"]) == Decimal("450")

    async def test_stale_qty_skipped(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _seed_position(vbook, tracking_store)
        applied = await vbook.record_position_adjustments([_plan(expected_qty="5")])
        assert applied == []
        row = await tracking_store.get_session_position(_SID, "ACME")
        assert row is not None
        assert Decimal(row["qty"]) == Decimal("3")  # untouched

    async def test_already_journaled_skipped(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """Retry after partial application: same corporate_action_id no-ops."""
        await _seed_position(vbook, tracking_store)
        first = await vbook.record_position_adjustments([_plan()])
        assert len(first) == 1
        second = await vbook.record_position_adjustments(
            [_plan(expected_qty="6", expected_avg="75.00000000")]
        )
        assert second == []

    async def test_missing_row_skipped(self, vbook: VirtualBook) -> None:
        applied = await vbook.record_position_adjustments([_plan()])
        assert applied == []

    async def test_multi_session_applied_together(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _seed_position(vbook, tracking_store)
        await _seed_position(vbook, tracking_store, session_id=_SID2, qty="2", price="160.00")
        applied = await vbook.record_position_adjustments(
            [
                _plan(),
                _plan(
                    session_id=_SID2, expected_qty="2", expected_avg="160.00000000", ca_id="ca-1"
                ),
            ]
        )
        assert len(applied) == 2
        for sid, want_qty in ((_SID, "6"), (_SID2, "4")):
            row = await tracking_store.get_session_position(sid, "ACME")
            assert row is not None and Decimal(row["qty"]) == Decimal(want_qty)


class TestLedgerReplayWithAdjustments:
    async def test_buy_adjust_sell_replays_clean(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _seed_position(vbook, tracking_store)
        await vbook.record_position_adjustments([_plan()])
        # Sell the post-split shares
        await vbook.record_order(
            order_id="o-sell",
            client_order_id=f"ptr-{_SID[:8]}-s",
            session_id=_SID,
            strategy_name="strat",
            symbol="ACME",
            side=OrderSide.SELL,
            qty=Decimal("6"),
        )
        await vbook.record_fill("o-sell", Decimal("6"), Decimal("88.50"), Decimal("0"))
        mismatches = await verify_session_ledger(tracking_store, _SID)
        assert mismatches == []

    async def test_adjustment_alone_replays_clean(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _seed_position(vbook, tracking_store)
        await vbook.record_position_adjustments([_plan()])
        mismatches = await verify_session_ledger(tracking_store, _SID)
        assert mismatches == []

    async def test_unjournaled_ledger_edit_flagged(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """The exact DB surgery the adjustment path exists to replace."""
        await _seed_position(vbook, tracking_store)
        await seed_position(tracking_store, _SID, "ACME", "6", "75.00", "0")
        mismatches = await verify_session_ledger(tracking_store, _SID)
        assert any(m.field == "qty" for m in mismatches)


@pytest.mark.usefixtures("drift_clock")
class TestReconcileCorporateActionPass:
    def _broker(self, positions: list[BrokerPosition]) -> MagicMock:
        broker = mock_alpaca_client()
        broker.get_positions.return_value = positions
        broker.get_corporate_actions.return_value = [_action()]
        return broker

    async def test_announced_split_adjusts_and_notifies(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _seed_position(vbook, tracking_store)
        broker = self._broker([_broker_pos()])
        settings = make_settings()
        manager = MagicMock(spec=AlertManager)
        log = MagicMock()

        await _reconcile_alpaca_drift(vbook, broker, settings, log, alert_manager=manager)

        row = await tracking_store.get_session_position(_SID, "ACME")
        assert row is not None
        assert Decimal(row["qty"]) == Decimal("6")
        # Info alert about the adjustment; no drift alert (drift resolved).
        events = [c.args[0] for c in manager.send_nowait.call_args_list]
        assert AlertEvent.POSITION_ADJUSTED in events
        assert AlertEvent.POSITION_DRIFT_DETECTED not in events
        # System notice queued for the agent
        msgs = await tracking_store.get_unacknowledged_messages(_SID)
        assert len(msgs) == 1
        assert msgs[0].source == "system"
        assert "2-for-1" in msgs[0].message
        # Second pass: no residual drift, nothing re-applied, no drift alert.
        await _reconcile_alpaca_drift(vbook, broker, settings, log, alert_manager=manager)
        events = [c.args[0] for c in manager.send_nowait.call_args_list]
        assert events.count(AlertEvent.POSITION_ADJUSTED) == 1
        assert AlertEvent.POSITION_DRIFT_DETECTED not in events

    async def test_no_announcement_falls_through_to_alert(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _seed_position(vbook, tracking_store)
        broker = self._broker([_broker_pos()])
        broker.get_corporate_actions.return_value = []
        settings = make_settings()
        manager = MagicMock(spec=AlertManager)
        log = MagicMock()

        # Two passes: the persistence gate needs two sightings before alerting.
        await _reconcile_alpaca_drift(vbook, broker, settings, log, alert_manager=manager)
        assert manager.send_nowait.call_count == 0
        await _reconcile_alpaca_drift(vbook, broker, settings, log, alert_manager=manager)
        events = [c.args[0] for c in manager.send_nowait.call_args_list]
        assert events == [AlertEvent.POSITION_DRIFT_DETECTED]
        row = await tracking_store.get_session_position(_SID, "ACME")
        assert row is not None
        assert Decimal(row["qty"]) == Decimal("3")  # never mutated
        # Standing drift is evaluated once, not re-queried every pass.
        assert broker.get_corporate_actions.await_count == 1

    async def test_fetch_failure_still_alerts(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _seed_position(vbook, tracking_store)
        broker = self._broker([_broker_pos()])
        broker.get_corporate_actions.side_effect = RuntimeError("api down")
        settings = make_settings()
        manager = MagicMock(spec=AlertManager)
        log = MagicMock()

        await _reconcile_alpaca_drift(vbook, broker, settings, log, alert_manager=manager)
        await _reconcile_alpaca_drift(vbook, broker, settings, log, alert_manager=manager)
        events = [c.args[0] for c in manager.send_nowait.call_args_list]
        assert AlertEvent.POSITION_DRIFT_DETECTED in events
        # Transient fetch failures never enter the evaluated memo — retried each pass.
        assert broker.get_corporate_actions.await_count == 2


class TestSystemNoticePrompt:
    def test_system_notice_renders_under_own_header(self) -> None:
        now = datetime.now(UTC)
        msgs = [
            OperatorMessage(
                id="m1", session_id=_SID, message="Trim tech exposure.", created_at=now
            ),
            OperatorMessage(
                id="m2",
                session_id=_SID,
                message="ACME executed a 2-for-1 forward stock split.",
                created_at=now,
                source=MessageSource.SYSTEM,
            ),
        ]
        text = format_operator_messages(msgs, now=datetime.now(UTC))
        assert "your operator (the human overseeing this session)" in text
        assert "System notices" in text
        # The system notice must appear after the system header, not under the
        # operator header.
        assert text.index("Trim tech exposure.") < text.index("System notices")
        assert text.index("System notices") < text.index("ACME executed")

    def test_system_only_has_no_operator_header(self) -> None:
        msgs = [
            OperatorMessage(
                id="m2",
                session_id=_SID,
                message="ACME executed a split.",
                created_at=datetime.now(UTC),
                source=MessageSource.SYSTEM,
            ),
        ]
        text = format_operator_messages(msgs, now=datetime.now(UTC))
        assert "unread messages from your operator" not in text
        assert "System notices" in text
