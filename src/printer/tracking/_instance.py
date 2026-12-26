"""Instance mixin — what the whole database belongs to."""

from printer.support.types import KalshiVenue, TradingMode
from printer.tracking._base import TrackingStoreBase
from printer.tracking.models import (
    DemoDatabaseError,
    KalshiVenueMismatchError,
    TradingModeMismatchError,
)

# Recorded in place of a trading mode by the demo's seed: its sessions belong to no
# broker account.
DEMO_INSTANCE = "demo"


class InstanceMixin(TrackingStoreBase):
    """The trading mode every session, book and order in the database belongs to."""

    async def claim_trading_mode(self, mode: TradingMode) -> None:
        """Record *mode* as the database's trading mode when none is recorded.

        Raises TradingModeMismatchError when a different mode is recorded, and
        DemoDatabaseError when the demo seeded the database.
        """
        await self._write(
            "INSERT INTO instance_state (id, trading_mode) VALUES (1, ?) "
            "ON CONFLICT(id) DO NOTHING",
            (mode.value,),
        )
        cursor = await self._conn.execute("SELECT trading_mode FROM instance_state")
        (row,) = await cursor.fetchall()
        if row["trading_mode"] == DEMO_INSTANCE:
            raise DemoDatabaseError
        recorded = TradingMode(row["trading_mode"])
        if recorded is not mode:
            raise TradingModeMismatchError(recorded=recorded, requested=mode)

    async def check_kalshi_venue(self, venue: KalshiVenue) -> None:
        """Raise KalshiVenueMismatchError unless a paper database's Kalshi orders were
        placed on *venue*. One that holds none fits either."""
        if await self._exists("SELECT 1 FROM sim_orders LIMIT 1"):
            recorded = KalshiVenue.SIMULATED
        elif await self._exists(
            "SELECT 1 FROM orders WHERE symbol LIKE '%:yes' OR symbol LIKE '%:no' LIMIT 1"
        ):
            recorded = KalshiVenue.DEMO
        else:
            return
        if recorded is not venue:
            raise KalshiVenueMismatchError(recorded)

    async def claim_for_demo(self) -> None:
        """Record the database as the demo's, so no trading mode can claim it.
        Raises IntegrityError when a trading mode already holds it."""
        await self._write(
            "INSERT INTO instance_state (id, trading_mode) VALUES (1, ?)", (DEMO_INSTANCE,)
        )

    async def is_demo(self) -> bool:
        """Whether the demo seeded the database."""
        cursor = await self._conn.execute("SELECT trading_mode FROM instance_state")
        row = await cursor.fetchone()
        return row is not None and row["trading_mode"] == DEMO_INSTANCE
