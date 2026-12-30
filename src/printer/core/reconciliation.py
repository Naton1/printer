"""Unified reconciliation dispatcher.

Thin registry-driven dispatcher: for each configured broker in ``BROKERS``,
call the broker's ``reconcile`` function with a standard kwargs shape.
Each broker owns its phase implementations under ``brokers/<name>/reconcile.py``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING

import structlog

from printer.brokers import BROKERS, BrokerName
from printer.core.ledger_check import run_ledger_check
from printer.support.alerts import NOOP_ALERTS, AlertManager
from printer.support.utils import error_text
from printer.tracking.models import Session
from printer.tracking.store import TrackingStore

if TYPE_CHECKING:
    from printer.brokers.base import Broker
    from printer.config import Settings


class ReconciliationError(RuntimeError):
    """A pass in which *failures*' brokers failed; every other attempted broker ran
    and is in *reconciled*."""

    def __init__(
        self, failures: dict[BrokerName, Exception], attempted: Collection[BrokerName]
    ) -> None:
        self.failures = failures
        self.reconciled = frozenset(attempted) - failures.keys()
        detail = "; ".join(f"{name.value}: {error_text(e)}" for name, e in failures.items())
        super().__init__(f"{len(failures)} of {len(attempted)} brokers failed — {detail}")


async def run_reconciliation(
    store: TrackingStore,
    settings: Settings,
    log: structlog.stdlib.BoundLogger,
    *,
    brokers: Mapping[BrokerName, Broker],
    session_ids: set[str] | None = None,
    full: bool = True,
    alert_manager: AlertManager = NOOP_ALERTS,
) -> frozenset[BrokerName]:
    """Run reconciliation across all configured brokers for the given sessions.

    Args:
        store: Tracking store (DB access + virtual book).
        settings: Application settings.
        log: Structured logger.
        brokers: Map of BrokerName → live Broker adapter.  Only brokers in
            this map are reconciled.
        session_ids: Sessions to reconcile.  None = discover all sessions
            with pending orders or open positions.
        full: When True, runs all phases per broker.  When False, runs only
            fast-fill detection.

    Passes queue: one started while another runs waits for it, and none is
    skipped. Returns the brokers reconciled.
    Raises ``ReconciliationError`` when any broker failed; the others still
    run first.
    """
    vbook = store.virtual_book

    # Serialize reconciliation calls so background and pre-cycle don't race.
    async with vbook.reconcile_lock:
        vbook.begin_pass()
        # Discover sessions if not provided.
        if session_ids is None:
            pending = await store.get_pending_session_orders(session_id=None)
            ids_from_pending = {o.session_id for o in pending}
            ids_from_positions = await store.get_sessions_with_open_positions() if full else set()
            session_ids = ids_from_pending | ids_from_positions

        sessions: dict[str, Session] = {}
        if session_ids:
            for sid in session_ids:
                s = await store.get_session(sid)
                if s is not None:
                    sessions[sid] = s
                else:
                    log.warning("reconcile_unknown_session", session_id=sid)

        attempted: list[BrokerName] = []
        failures: dict[BrokerName, Exception] = {}
        for spec in BROKERS.values():
            broker = brokers.get(spec.name)
            if broker is None or spec.reconcile is None:
                continue
            broker_sessions = {
                sid: s for sid, s in sessions.items() if s.market_types & spec.markets
            }
            # Skip entirely if no broker-relevant sessions AND we're not doing
            # a full pass (full=True still runs drift detection globally).
            if not broker_sessions and not full:
                continue
            attempted.append(spec.name)
            try:
                await spec.reconcile(
                    vbook=vbook,
                    broker=broker,
                    sessions=broker_sessions,
                    settings=settings,
                    log=log,
                    full=full,
                    alert_manager=alert_manager,
                )
            except Exception as e:
                log.error(
                    "broker_reconciliation_failed",
                    broker=spec.name.value,
                    error=error_text(e),
                    exc_info=True,
                )
                failures[spec.name] = e

        # Post-hoc audit over internal DB state only — a broker outage doesn't
        # affect it (an unrecorded broker fill is absent from journal AND
        # ledger equally), and its failure must not mask broker signals.
        if full and sessions:
            try:
                await run_ledger_check(store, sessions, log, alert_manager)
            except Exception:
                log.error("ledger_check_failed", exc_info=True)

        # Fast passes are silent unless something actually changed, so the full
        # pass is where "reconciliation is still running" stays visible.
        if full:
            log.info(
                "reconciliation_pass",
                sessions=len(sessions),
                brokers=len(attempted),
                failed=len(failures),
            )

        # One broker down fails the pass, so the manager's consecutive-failure
        # alarm sees an outage even while the other broker is healthy.
        if failures:
            raise ReconciliationError(failures, attempted)
        return frozenset(attempted)
