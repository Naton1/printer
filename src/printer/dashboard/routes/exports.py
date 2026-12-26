"""CSV downloads of fills and closed round trips: one session's, or every session's.

Only Printer's ledger knows which session made a trade, so these are the records
a broker statement can't split by strategy. Prices are as quoted (an option's per
share), so value is quantity x price x multiplier (100 for an option, else 1).
Times are when Printer booked the fill, in UTC; money and quantities are written
exactly as the ledger holds them.
"""

import csv
import functools
import io
import re
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from printer.brokers import broker_for_market, classify_symbol
from printer.core.trade_replay import load_trade_journal, replay_trades
from printer.dashboard.deps import dashboard_state, get_store
from printer.support.utils import ONE, dec_str, position_unit_price, share_price
from printer.tracking.models import Session
from printer.tracking.store import TrackingStore

router = APIRouter()

type Cell = str | Decimal | datetime | None
type Rows = Callable[[TrackingStore, Session], AsyncIterator[list[Cell]]]
type Kind = Literal["fills", "trades"]

FILL_COLUMNS = [
    "booked_at_utc",
    "session_id",
    "strategy",
    "broker",
    "market",
    "symbol",
    "side",
    "quantity",
    "price",
    "multiplier",
    "value",
    "fee",
    "fee_in_base_asset",
    "order_id",
]

TRADE_COLUMNS = [
    "entry_booked_at_utc",
    "exit_booked_at_utc",
    "session_id",
    "strategy",
    "broker",
    "market",
    "symbol",
    "direction",
    "quantity",
    "entry_price",
    "exit_price",
    "multiplier",
    "entry_value",
    "exit_value",
    "realized_pnl",
    "closed_by",
    "entry_order_id",
    "exit_order_id",
]

# A spreadsheet reads a text cell starting with one of these as a formula.
_FORMULA_LEADS = ("=", "+", "-", "@", "\t", "\r")
# Rows per streamed chunk.
_CHUNK_ROWS = 500


def _cell(value: Cell) -> str:
    """A CSV cell. Text that could start a formula gets a leading quote; a number
    is digits with at most a point and a leading minus, which reads as a number."""
    match value:
        case None:
            return ""
        case Decimal():
            return dec_str(value)
        case datetime():
            return value.isoformat()
        case str():
            return f"'{value}" if value.startswith(_FORMULA_LEADS) else value
        case _:
            raise ValueError(f"Unexpected CSV cell type: {type(value).__name__}")


@functools.cache
def _venue(symbol: str) -> tuple[str | None, str | None]:
    """(broker, market) of a ledger symbol, or (None, None) if no broker claims it."""
    market = classify_symbol(symbol)
    if market is None:
        return None, None
    return broker_for_market(market).name.value, market.value


async def fill_rows(store: TrackingStore, session: Session) -> AsyncIterator[list[Cell]]:
    """One row per fill, oldest first."""
    for f in await store.get_fill_events_for_replay(session.id):
        broker, market = _venue(f.symbol)
        yield [
            f.timestamp,
            session.id,
            session.strategy_name,
            broker,
            market,
            f.symbol,
            f.side.value,
            f.fill_qty,
            share_price(f.symbol, f.fill_price),
            position_unit_price(f.symbol, ONE),
            f.fill_qty * f.fill_price,
            f.fee,
            f.fee_in_base,
            f.order_id,
        ]


async def trade_rows(store: TrackingStore, session: Session) -> AsyncIterator[list[Cell]]:
    """One row per closed round trip, in the order the replay closed them;
    realized P&L is net of both orders' fees."""
    journal = await load_trade_journal(store, session.id)
    opened: dict[str, datetime] = {}
    for f in journal.fills:
        opened.setdefault(f.order_id, f.timestamp)
    entry_symbol = {o.order_id: o.symbol for o in journal.orders}
    for rt in replay_trades(journal).round_trips:
        # A spread's trip carries a display name; its entry leg names the venue
        # and the price convention.
        leg = entry_symbol[rt.entry_order_id]
        broker, market = _venue(leg)
        yield [
            opened.get(rt.entry_order_id),
            rt.closed_at,
            session.id,
            session.strategy_name,
            broker,
            market,
            rt.symbol,
            rt.direction,
            rt.qty,
            share_price(leg, rt.entry_price),
            share_price(leg, rt.exit_price),
            position_unit_price(leg, ONE),
            rt.qty * rt.entry_price,
            rt.qty * rt.exit_price,
            rt.pnl,
            "settlement" if rt.settled else "order",
            rt.entry_order_id,
            rt.exit_order_id,
        ]


_TABLES: dict[str, tuple[list[str], Rows]] = {
    "fills": (FILL_COLUMNS, fill_rows),
    "trades": (TRADE_COLUMNS, trade_rows),
}


async def _csv_chunks(
    store: TrackingStore, sessions: Sequence[Session], columns: list[str], rows: Rows
) -> AsyncIterator[str]:
    """The CSV text a chunk at a time, reading one session's rows at a time."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(columns)
    written = 0
    for session in sessions:
        async for row in rows(store, session):
            writer.writerow([_cell(v) for v in row])
            written += 1
            if written % _CHUNK_ROWS == 0:
                yield buffer.getvalue()
                buffer.seek(0)
                buffer.truncate()
    if tail := buffer.getvalue():
        yield tail


def _download(
    request: Request, store: TrackingStore, sessions: Sequence[Session], kind: Kind, name: str
) -> StreamingResponse:
    columns, rows = _TABLES[kind]
    # A file of made-up sessions, or of paper trades, says so once it leaves the page.
    state = dashboard_state(request.app)
    source = "demo-" if state.demo else "paper-" if state.settings.is_paper else ""
    filename = f"{name}-{source}{kind}-{datetime.now(UTC):%Y-%m-%d}.csv"
    return StreamingResponse(
        _csv_chunks(store, sessions, columns, rows),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/sessions/{session_id}/{kind}.csv")
async def session_csv(
    request: Request,
    session_id: str,
    kind: Kind,
    store: Annotated[TrackingStore, Depends(get_store)],
) -> StreamingResponse:
    """A session's fills or closed round trips as CSV."""
    session = await store.get_session(session_id)
    if session is None:
        raise HTTPException(404, detail="Session not found")
    strategy = re.sub(r"[^A-Za-z0-9_-]+", "-", session.strategy_name).strip("-")
    return _download(request, store, [session], kind, f"{strategy or 'session'}-{session.id[:8]}")


@router.get("/activity/{kind}.csv")
async def all_sessions_csv(
    request: Request, kind: Kind, store: Annotated[TrackingStore, Depends(get_store)]
) -> StreamingResponse:
    """Every session's fills or closed round trips as CSV, session by session."""
    sessions = sorted(await store.list_sessions(limit=None), key=lambda s: s.started_at)
    return _download(request, store, sessions, kind, "printer")
