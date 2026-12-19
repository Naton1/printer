"""Dividend income: broker payments credited to the sessions that held the shares."""

import sqlite3
from datetime import UTC, date, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest
import structlog

from printer.brokers import BrokerName
from printer.core import income
from printer.core.ledger_check import verify_session_ledger
from printer.core.orchestrator import reconcile_before_cycle
from printer.core.reconciliation import run_reconciliation
from printer.core.virtual_book import AdjustmentPlan
from printer.support.alerts import AlertEvent
from printer.support.utils import ZERO
from printer.tracking.models import IncomeCredit, SessionStatus
from printer.tracking.store import TrackingStore
from printer.trading.models import IncomeActivity
from printer.trading.sessions import ET
from tests.helpers import make_settings, mock_alpaca_client, store_clock

_RECORD = date(2026, 11, 16)
_BEFORE = datetime(2026, 11, 10, 15, tzinfo=UTC)


def _div(
    symbol: str | None = "XYZ",
    net: str = "2.50",
    qty: str | None = "10",
    *,
    activity_id: str = "div-1",
    activity_type: str = "DIV",
    per_share: str | None = "0.25",
) -> IncomeActivity:
    description = "Cash DIV" if qty is None else f"Cash DIV, Pos QTY: {qty}, Rec Date: {_RECORD}"
    return IncomeActivity(
        activity_id=activity_id,
        activity_type=activity_type,
        symbol=symbol,
        pay_date=date(2026, 12, 4),
        net_amount=Decimal(net),
        per_share_amount=Decimal(per_share) if per_share is not None else None,
        account_qty=Decimal(qty) if qty is not None else None,
        record_date=_RECORD if qty is not None else None,
        description=description,
    )


async def _session(store: TrackingStore, sid: str) -> str:
    with store_clock(datetime(2026, 11, 1, tzinfo=UTC)):
        return await store.create_session(sid, "test-strategy", "noop", "m")


async def _fill(
    store: TrackingStore,
    sid: str,
    order_id: str,
    side: str,
    qty: str,
    at: datetime,
    symbol: str = "XYZ",
    price: str = "50",
) -> None:
    with store_clock(at):
        await store.record_session_order(
            order_id=order_id,
            client_order_id=f"ptr-{sid[:8]}-{order_id}",
            session_id=sid,
            strategy_name="test-strategy",
            symbol=symbol,
            side=side,
            qty=Decimal(qty),
            cycle_id=None,
        )
        await store.virtual_book.record_fill(order_id, Decimal(qty), Decimal(price))


async def _pass(
    store: TrackingStore, alpaca: AsyncMock, alerts: MagicMock | None = None, *, full: bool = True
) -> None:
    await run_reconciliation(
        store,
        make_settings(),
        structlog.get_logger(),
        brokers={BrokerName.ALPACA: alpaca},
        full=full,
        alert_manager=alerts or MagicMock(),
    )


def _alpaca(*activities: IncomeActivity) -> AsyncMock:
    alpaca = mock_alpaca_client()
    alpaca.get_income_activities.return_value = list(activities)
    return alpaca


async def _credits(store: TrackingStore, sid: str) -> dict[str, Decimal]:
    return {c.symbol: c.amount for c in await store.get_income_credits_for_replay(sid)}


async def _status(store: TrackingStore, activity_id: str = "div-1") -> str:
    cursor = await store._conn.execute(
        "SELECT status FROM income_activities WHERE activity_id = ?", (activity_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return str(row["status"])


async def _notices(store: TrackingStore, sid: str) -> list[str]:
    return [m.message for m in await store.get_unacknowledged_messages(sid)]


class TestCreditIncome:
    async def test_credited_to_the_holder_at_the_record_date(
        self, tracking_store: TrackingStore
    ) -> None:
        sid = await _session(tracking_store, "sess-a")
        await _fill(tracking_store, sid, "o1", "buy", "10", _BEFORE)

        await _pass(tracking_store, _alpaca(_div()))

        assert await _credits(tracking_store, sid) == {"XYZ": Decimal("2.50000000")}
        assert await tracking_store.get_session_realized_pnl(sid) == Decimal("2.5")
        assert await _status(tracking_store) == "matched"
        assert await verify_session_ledger(tracking_store, sid) == []
        assert await _notices(tracking_store, sid) == [
            (
                "XYZ paid $0.25/share on 2026-12-04 for the 10 shares you held at its "
                "2026-11-16 record date: $2.50 added to your realized P&L."
            )
        ]

    async def test_entitlement_follows_the_trade_date(self, tracking_store: TrackingStore) -> None:
        """The record date's trade date opens at 20:00 ET the evening before:
        a buy from then on isn't entitled, and a sale on the record date is."""
        eve = await _session(tracking_store, "sess-eve")
        overnight = await _session(tracking_store, "sess-night")
        morning = await _session(tracking_store, "sess-morning")
        sold = await _session(tracking_store, "sess-sold")
        await _fill(
            tracking_store, eve, "e", "buy", "1", datetime(2026, 11, 15, 19, 59, 59, tzinfo=ET)
        )
        await _fill(
            tracking_store, overnight, "n", "buy", "1", datetime(2026, 11, 15, 20, tzinfo=ET)
        )
        await _fill(
            tracking_store, morning, "m", "buy", "1", datetime(2026, 11, 16, 9, 35, tzinfo=ET)
        )
        await _fill(tracking_store, sold, "s1", "buy", "1", _BEFORE)
        await _fill(
            tracking_store, sold, "s2", "sell", "1", datetime(2026, 11, 16, 9, 35, tzinfo=ET)
        )

        await _pass(tracking_store, _alpaca(_div(net="0.50", qty="2")))

        assert await _status(tracking_store) == "matched"
        for sid, credited in ((eve, {"XYZ": Decimal("0.25")}), (sold, {"XYZ": Decimal("0.25")})):
            assert await _credits(tracking_store, sid) == credited
        for sid in (overnight, morning):
            assert await _credits(tracking_store, sid) == {}

    async def test_a_split_before_the_cutoff_scales_the_entitlement(
        self, tracking_store: TrackingStore
    ) -> None:
        sid = await _session(tracking_store, "sess-acme")
        await _fill(tracking_store, sid, "o1", "buy", "3", _BEFORE, symbol="ACME", price="120")
        plan = AdjustmentPlan(
            session_id=sid,
            symbol="ACME",
            kind="forward_split",
            old_rate=Decimal("1"),
            new_rate=Decimal("2"),
            expected_qty=Decimal("3"),
            expected_avg=Decimal("120"),
            source="alpaca_announcement",
            corporate_action_id="ca-1",
        )
        with store_clock(datetime(2026, 11, 12, 13, tzinfo=UTC)):
            assert await tracking_store.virtual_book.record_position_adjustments([plan])

        await _pass(tracking_store, _alpaca(_div("ACME", "0.75", "6", per_share="0.125")))

        assert await _status(tracking_store) == "matched"
        assert await _credits(tracking_store, sid) == {"ACME": Decimal("0.75")}

    async def test_two_sessions_split_a_fractional_payment_exactly(
        self, tracking_store: TrackingStore
    ) -> None:
        """1.50 on 3.517246813 shares across two books."""
        a = await _session(tracking_store, "sess-a")
        b = await _session(tracking_store, "sess-b")
        await _fill(tracking_store, a, "a1", "buy", "2.4108", _BEFORE, symbol="ACME")
        await _fill(tracking_store, b, "b1", "buy", "1.106446813", _BEFORE, symbol="ACME")

        await _pass(tracking_store, _alpaca(_div("ACME", "1.50", "3.517246813")))

        assert await _credits(tracking_store, a) == {"ACME": Decimal("1.02813371")}
        assert await _credits(tracking_store, b) == {"ACME": Decimal("0.47186629")}
        for sid in (a, b):
            assert await verify_session_ledger(tracking_store, sid) == []

    async def test_books_short_of_the_account_leave_the_rest_unowned(
        self, tracking_store: TrackingStore
    ) -> None:
        sid = await _session(tracking_store, "sess-a")
        await _fill(tracking_store, sid, "o1", "buy", "2", _BEFORE)
        alpaca, alerts = _alpaca(_div(net="3.00", qty="3")), MagicMock()

        with structlog.testing.capture_logs() as captured:
            await _pass(tracking_store, alpaca, alerts)
            await _pass(tracking_store, alpaca, alerts)

        [logged] = [e for e in captured if e["event"] == "income_unattributed"]
        assert (logged["log_level"], logged["status"], logged["credited"]) == (
            "warning",
            "mismatch",
            "2.00000000",
        )
        assert await _credits(tracking_store, sid) == {"XYZ": Decimal("2.00000000")}
        assert await _status(tracking_store) == "mismatch"
        assert await _notices(tracking_store, sid) == []
        alerts.send_nowait.assert_called_once()
        event, title, body = alerts.send_nowait.call_args.args
        assert event is AlertEvent.INCOME_UNATTRIBUTED
        assert alerts.send_nowait.call_args.kwargs["skip_cooldown"] is True
        assert title == "Dividend income not fully credited (1 payment(s))"
        assert "session books held 2 (sess-a (2)). Credited 2.00 USD" in body
        assert "1.00 USD stays in the account unowned" in body
        assert "Printer was down across 20:00 ET on the ex-date eve" in body

    async def test_a_pre_cycle_pass_alerts_too(self, tracking_store: TrackingStore) -> None:
        """The pass before a cycle may be the one that journals a payment; its
        alert can't wait for a later pass, which never resends it."""
        sid = await _session(tracking_store, "sess-a")
        await _fill(tracking_store, sid, "o1", "buy", "2", _BEFORE)
        alerts = MagicMock()

        await reconcile_before_cycle(
            tracking_store,
            {BrokerName.ALPACA: _alpaca(_div(net="3.00", qty="3"))},
            sid,
            structlog.get_logger(),
            settings=make_settings(),
            alert_manager=alerts,
        )

        assert await _status(tracking_store) == "mismatch"
        alerts.send_nowait.assert_called_once()
        assert alerts.send_nowait.call_args.args[0] is AlertEvent.INCOME_UNATTRIBUTED

    async def test_books_over_the_account_split_only_the_cash_paid(
        self, tracking_store: TrackingStore
    ) -> None:
        a = await _session(tracking_store, "sess-a")
        b = await _session(tracking_store, "sess-b")
        await _fill(tracking_store, a, "a1", "buy", "2", _BEFORE)
        await _fill(tracking_store, b, "b1", "buy", "2", _BEFORE)

        alerts = MagicMock()

        await _pass(tracking_store, _alpaca(_div(net="3.00", qty="3")), alerts)

        assert await _status(tracking_store) == "mismatch"
        assert await _credits(tracking_store, a) == {"XYZ": Decimal("1.50000000")}
        assert await _credits(tracking_store, b) == {"XYZ": Decimal("1.50000000")}
        _event, _title, body = alerts.send_nowait.call_args.args
        assert "session books held 4 (sess-a (2), sess-b (2)). All of it was credited" in body
        assert "unowned" not in body

    async def test_rounded_credits_add_up_to_the_cash_paid(
        self, tracking_store: TrackingStore
    ) -> None:
        sids = [await _session(tracking_store, f"sess-{i}") for i in range(3)]
        for sid in sids:
            await _fill(tracking_store, sid, f"o-{sid}", "buy", "1", _BEFORE)

        await _pass(tracking_store, _alpaca(_div(net="2.00", qty="3")))

        amounts = [(await _credits(tracking_store, sid))["XYZ"] for sid in sids]
        assert sum(amounts) == Decimal("2.00")
        assert sorted(amounts) == [Decimal("0.66666666"), *[Decimal("0.66666667")] * 2]

    @pytest.mark.parametrize("account_qty", ["5", "-5"])
    async def test_a_short_is_debited_under_either_sign_convention(
        self, tracking_store: TrackingStore, account_qty: str
    ) -> None:
        sid = await _session(tracking_store, "sess-a")
        await _fill(tracking_store, sid, "o1", "sell", "5", _BEFORE)

        await _pass(tracking_store, _alpaca(_div(net="-1.25", qty=account_qty)))

        assert await _status(tracking_store) == "matched"
        assert await _credits(tracking_store, sid) == {"XYZ": Decimal("-1.25000000")}
        assert await verify_session_ledger(tracking_store, sid) == []

    async def test_a_withholding_row_debits_a_long(self, tracking_store: TrackingStore) -> None:
        sid = await _session(tracking_store, "sess-a")
        await _fill(tracking_store, sid, "o1", "buy", "10", _BEFORE)

        await _pass(
            tracking_store, _alpaca(_div(net="-0.10", activity_type="DIVNRA", per_share=None))
        )

        assert await _credits(tracking_store, sid) == {"XYZ": Decimal("-0.10000000")}
        assert await _notices(tracking_store, sid) == [
            (
                "XYZ dividend adjustment on 2026-12-04 for the 10 shares you held at its "
                "2026-11-16 record date: $0.10 deducted from your realized P&L."
            )
        ]

    async def test_each_payment_is_credited_once(self, tracking_store: TrackingStore) -> None:
        sid = await _session(tracking_store, "sess-a")
        await _fill(tracking_store, sid, "o1", "buy", "10", _BEFORE)
        alpaca = _alpaca(_div())

        await _pass(tracking_store, alpaca)
        await _pass(tracking_store, alpaca)
        with pytest.raises(sqlite3.IntegrityError):
            await income.credit_income(tracking_store.virtual_book, _div())

        assert alpaca.get_income_activities.await_count == 2
        assert await tracking_store.get_session_realized_pnl(sid) == Decimal("2.5")
        assert len(await _notices(tracking_store, sid)) == 1

    async def test_a_stopped_flat_session_is_credited_without_discovery(
        self, tracking_store: TrackingStore
    ) -> None:
        sid = await _session(tracking_store, "sess-a")
        await _fill(tracking_store, sid, "o1", "buy", "10", _BEFORE)
        await _fill(tracking_store, sid, "o2", "sell", "10", datetime(2026, 11, 20, 15, tzinfo=UTC))
        with store_clock(datetime(2026, 11, 20, 16, tzinfo=UTC)):
            await tracking_store.log_portfolio_snapshot(
                cycle_id=None,
                equity=Decimal("1000"),
                buying_power=Decimal("1000"),
                total_pnl=ZERO,
                session_id=sid,
            )
            await tracking_store.complete_session(sid, SessionStatus.STOPPED)
        assert sid not in await tracking_store.get_sessions_needing_snapshot()

        await _pass(tracking_store, _alpaca(_div()))

        assert await tracking_store.get_session_realized_pnl(sid) == Decimal("2.5")
        assert sid in await tracking_store.get_sessions_needing_snapshot()
        assert len(await _notices(tracking_store, sid)) == 1

    async def test_unowned_and_unattributed_are_journaled_once_and_alerted(
        self, tracking_store: TrackingStore
    ) -> None:
        await _session(tracking_store, "sess-a")
        alerts = MagicMock()
        alpaca = _alpaca(_div(activity_id="unowned"), _div(activity_id="bare", qty=None))

        await _pass(tracking_store, alpaca, alerts)
        await _pass(tracking_store, alpaca, alerts)

        assert await _status(tracking_store, "unowned") == "unowned"
        assert await _status(tracking_store, "bare") == "unattributed"
        alerts.send_nowait.assert_called_once()
        _event, title, body = alerts.send_nowait.call_args.args
        assert "(2 payment(s))" in title
        assert "no session held XYZ at the 2026-11-16 record date" in body
        assert "no share count or record date in 'Cash DIV'" in body
        assert "Printer was down" in body

    async def test_an_unparsed_row_alerts_without_the_downtime_cause(
        self, tracking_store: TrackingStore
    ) -> None:
        await _session(tracking_store, "sess-a")
        alerts = MagicMock()

        await _pass(tracking_store, _alpaca(_div(symbol=None, qty=None)), alerts)

        _event, _title, body = alerts.send_nowait.call_args.args
        assert body.startswith("DIV paid 2026-12-04: 2.50 USD; no share count or record date")
        assert "Printer was down" not in body

    async def test_a_failed_fetch_fails_the_pass(self, tracking_store: TrackingStore) -> None:
        await _session(tracking_store, "sess-a")
        alpaca = mock_alpaca_client()
        alpaca.get_income_activities.side_effect = ConnectionError("activities down")

        with (
            structlog.testing.capture_logs() as captured,
            pytest.raises(RuntimeError, match="alpaca: activities down"),
        ):
            await _pass(tracking_store, alpaca)

        events = {e["event"]: e for e in captured}
        assert events["reconciliation_pass"]["failed"] == 1

    async def test_a_fast_pass_does_not_fetch(self, tracking_store: TrackingStore) -> None:
        sid = await _session(tracking_store, "sess-a")
        await _fill(tracking_store, sid, "o1", "buy", "10", _BEFORE)
        alpaca = _alpaca(_div())

        await _pass(tracking_store, alpaca, full=False)

        alpaca.get_income_activities.assert_not_called()


def _credit(qty: str, amount: str, symbol: str = "SGOV") -> IncomeCredit:
    return IncomeCredit(
        id="c",
        activity_id="a",
        session_id="s",
        symbol=symbol,
        qty=Decimal(qty),
        amount=Decimal(amount),
        credited_at=datetime(2026, 12, 23, tzinfo=UTC),
    )


class TestIncomeNotice:
    def test_one_template_for_every_credit(self) -> None:
        sgov = _div("SGOV", "9.69", "30", per_share="0.323116")
        assert income.format_income_notice(sgov, _credit("30", "9.69")) == (
            "SGOV paid $0.323116/share on 2026-12-04 for the 30 shares you held at its "
            "2026-11-16 record date: $9.69 added to your realized P&L."
        )
        one = _div("SGOV", "0.32", "1", per_share="0.323116")
        assert "for the 1 share you held" in str(
            income.format_income_notice(one, _credit("1", "0.32"))
        )
        short = _div("SGOV", "-0.81", "-2.5", per_share=None)
        assert income.format_income_notice(short, _credit("-2.5", "-0.81")) == (
            "SGOV paid $0.324/share on 2026-12-04 for the 2.5 shares you were short at its "
            "2026-11-16 record date: $0.81 deducted from your realized P&L."
        )

    def test_no_notice_for_a_credit_under_half_a_cent(self) -> None:
        tiny = _div("SGOV", "0.01", "3", per_share="0.00323")
        assert income.format_income_notice(tiny, _credit("0.01", "0.00490000")) is None
