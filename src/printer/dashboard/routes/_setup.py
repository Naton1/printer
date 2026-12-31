"""What a first run needs before it can trade, and what each strategy would start with."""

import asyncio
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal

from printer.brokers import BROKERS, BrokerName
from printer.config import Settings, effective_risk_limits, start_warning
from printer.core.manager import StrategyManager
from printer.core.readiness import (
    SIGN_IN_LABELS,
    SignIn,
    keys_refusal,
    model_sign_ins,
    refused_keys_fix,
    sign_in_refusal,
    sign_in_step,
    start_refusal,
    unsigned_roles,
)
from printer.core.strategy import Strategy, StrategyNotFoundError, load_strategy
from printer.dashboard.formatters import fmt_decimal
from printer.dashboard.routes._data import trade_prediction
from printer.support.types import AgentHarnessType
from printer.support.utils import ZERO, dec_str, pluralize
from printer.tracking.models import Session, SessionStatus
from printer.tracking.store import TrackingStore

#: The strategy a first run starts: the loop with no model, no orders.
FIRST_STRATEGY = "noop"


@dataclass(frozen=True, slots=True)
class BrokerSetup:
    """One broker's keys: ``refused``, the refusal and its fix when the broker refused
    them at startup, so they are present but not usable. ``simulated``: it needs none."""

    name: str
    markets: str
    configured: bool
    simulated: bool
    env_keys: tuple[str, ...]
    refused: str | None


@dataclass(frozen=True, slots=True)
class LoginSetup:
    """One harness's model sign-in, as readiness has it: ``sign_in`` is None while it
    surely can't sign in; ``step`` is how to sign it in."""

    label: str
    harness: AgentHarnessType
    sign_in: SignIn | None
    step: str

    @property
    def detail(self) -> str | None:
        """How it signs in, or may, as the operator reads it."""
        return self.sign_in.detail if self.sign_in is not None else None

    @property
    def signed_in(self) -> bool:
        return self.sign_in is not None

    @property
    def confirmed(self) -> bool:
        """Signed in for certain, not only possibly."""
        return self.sign_in is not None and self.sign_in.confirmed


@dataclass(frozen=True, slots=True)
class Setup:
    """What the instance holds to trade with. ``trades_without_keys``: it has sessions on
    a simulated broker. ``alerts_unset``: it trades live with no alert webhook,
    so a stopped session or a tripped breaker goes unannounced."""

    brokers: list[BrokerSetup]
    logins: list[LoginSetup]
    trades_without_keys: bool
    alerts_unset: bool

    @property
    def has_broker(self) -> bool:
        """Some broker's keys are set and not refused; a simulated one has none to set."""
        return any(b.configured and not b.simulated and not b.refused for b in self.brokers)

    @property
    def has_login(self) -> bool:
        return any(login.signed_in for login in self.logins)

    @property
    def has_confirmed_login(self) -> bool:
        return any(login.confirmed for login in self.logins)

    @property
    def signed_in(self) -> frozenset[AgentHarnessType]:
        return frozenset(login.harness for login in self.logins if login.signed_in)

    @property
    def missing(self) -> str | None:
        """What keeps a strategy from running: keys a broker refused or no broker, and
        no model sign-in. None once nothing does."""
        if refused := [b.name for b in self.brokers if b.refused]:
            its = "its" if len(refused) == 1 else "their"
            broker: str | None = f"{' and '.join(refused)} refused {its} keys"
        else:
            has_any = self.has_broker or self.trades_without_keys
            broker = None if has_any else "no broker configured"
        if self.has_login:
            return broker
        if broker == "no broker configured":
            return "no broker or model sign-in"
        return ", and ".join(part for part in (broker, "no model sign-in") if part)


async def build_setup(settings: Settings, manager: StrategyManager, store: TrackingStore) -> Setup:
    """Each broker's keys and each model harness's sign-in, as this process holds them."""
    brokers = [
        BrokerSetup(
            name=spec.name.value.title(),
            markets=", ".join(sorted(m.value for m in spec.markets)),
            configured=spec.creds_ok(settings),
            simulated=spec.simulated(settings),
            env_keys=spec.env_keys,
            refused=(
                refused_keys_fix(answer)
                if (answer := manager.refused_keys.get(spec.name)) is not None
                else None
            ),
        )
        for spec in BROKERS.values()
    ]
    found = await model_sign_ins(
        settings, manager.credentials, manager.openai_auth, manager.claude_code, fresh=False
    )
    webhook = settings.alert_webhook_url
    return Setup(
        brokers=brokers,
        logins=[
            LoginSetup(label, harness, found.get(harness), sign_in_step(settings, harness))
            for harness, label in SIGN_IN_LABELS.items()
        ],
        trades_without_keys=any(b.simulated for b in brokers)
        and trade_prediction(await store.list_sessions(limit=None)),
        alerts_unset=not settings.is_paper and not (webhook and webhook.get_secret_value()),
    )


@dataclass(frozen=True, slots=True)
class StartCard:
    """A strategy as the start dialog offers it. ``facts``: its capital and main
    limits. ``blocked``: why it can't start here, with Start disabled. ``confirm``:
    what Start asks first, in live mode. ``roles``: the roles beside its agent that
    would run on a harness with no sign-in, which doesn't block Start."""

    strategy: Strategy
    facts: str
    warning: str | None
    blocked: str | None
    confirm: str | None
    roles: str | None


def _capped(amount: Decimal | None, pct: Decimal | None, what: str) -> str | None:
    if pct is not None:
        return f"max {dec_str(pct)}% {what}"
    if amount is not None:
        return f"max {fmt_decimal(amount, places=0)} {what}"
    return None


def strategy_facts(settings: Settings, strategy: Strategy) -> str:
    """Its capital and the limits that bound it most, in one line: in dollars when it
    has an allocation, as its first cycle enforces them."""
    limits = effective_risk_limits(settings, strategy)
    allocation = strategy.capital_allocation
    if allocation is not None and allocation > 0:
        limits, _ = limits.resolve_percentages(allocation)
    # With no exposure limit, the cap is the allocation the line already states.
    if limits.max_exposure is not None:
        limits = limits.with_capital_backstop(allocation, ZERO)
    facts = [
        f"{fmt_decimal(allocation, places=0)} allocated"
        if allocation is not None
        else "the whole broker account",
        f"max {pluralize(limits.max_positions, 'position')}"
        if limits.max_positions is not None
        else None,
        _capped(limits.max_position_value, limits.max_position_value_pct, "per position"),
        _capped(limits.max_exposure, limits.max_exposure_pct, "exposure"),
        f"max {dec_str(limits.max_drawdown * 100)}% drawdown"
        if limits.max_drawdown is not None
        else None,
        _capped(limits.max_loss, limits.max_loss_pct, "loss"),
    ]
    return " · ".join(f for f in facts if f)


def _roles_note(unsigned: Mapping[AgentHarnessType, list[str]]) -> str | None:
    if not unsigned:
        return None
    runs_on = "; ".join(f"{', '.join(roles)} on {harness}" for harness, roles in unsigned.items())
    return f"Runs roles on a harness with no sign-in ({runs_on}): they fail until it has one."


def places_orders(strategy: Strategy) -> bool:
    """Whether *strategy*'s agent can place orders: noop runs no agent, and a test
    strategy's agent has no tool that places one."""
    return strategy.harness is not AgentHarnessType.NOOP and not strategy.test


def live_confirm(strategy: Strategy | None) -> str:
    """What every Start and Resume asks first in live mode: the real capital *strategy*
    (resolved for the trading mode) trades with, as far as this page knows it. A
    strategy that couldn't be loaded (None) or places no orders asks too: the click may
    come after its file changed and Printer restarted."""
    if strategy is None:
        return (
            "Its strategy file couldn't be loaded, so its capital isn't shown. "
            "It runs in LIVE mode, and any order it places uses real money."
        )
    if not places_orders(strategy):
        return "It runs in LIVE mode and places no orders."
    if strategy.capital_allocation is None:
        return "It trades in LIVE mode with real money."
    capital = fmt_decimal(strategy.capital_allocation, places=0)
    return f"It trades in LIVE mode with {capital} of real capital."


async def resume_confirms(settings: Settings, sessions: Iterable[Session]) -> dict[str, str]:
    """What each stopped session's Resume asks first in live mode, from its strategy as
    a resume loads it: its allocation may have changed since the session last ran."""
    if settings.is_paper:
        return {}
    stopped = [s for s in sessions if s.status is SessionStatus.STOPPED]
    names = list({s.strategy_name for s in stopped})
    loaded = await asyncio.gather(*(loadable_strategy(name, settings) for name in names))
    confirms = {name: live_confirm(strategy) for name, strategy in zip(names, loaded, strict=True)}
    return {s.id: confirms[s.strategy_name] for s in stopped}


async def loadable_strategy(name: str, settings: Settings) -> Strategy | None:
    """Strategy *name* as a resume would load it, or None when it can't: its file is
    gone or no longer validates, and the resume will refuse with the reason."""
    try:
        return await asyncio.to_thread(load_strategy, name, trading_mode=settings.trading_mode)
    except StrategyNotFoundError, ValueError:
        return None


def start_cards(
    settings: Settings,
    strategies: Iterable[Strategy],
    signed_in: Collection[AgentHarnessType],
    refused_keys: Mapping[BrokerName, str],
) -> list[StartCard]:
    """A card for each of *strategies* (resolved for the trading mode), with
    *signed_in* the model harnesses this instance can sign in and *refused_keys* the
    brokers that refused their keys at startup."""
    cards = []
    for s in strategies:
        blocked = (
            start_refusal(settings, s)
            or keys_refusal(s, refused_keys)
            or sign_in_refusal(settings, s, signed_in)
        )
        confirm = None if settings.is_paper else live_confirm(s)
        cards.append(
            StartCard(
                strategy=s,
                facts=strategy_facts(settings, s),
                # A refusal covers the live warning; the others wait until it lifts.
                warning=None if blocked else start_warning(settings, s),
                blocked=blocked,
                confirm=confirm,
                roles=None if blocked else _roles_note(unsigned_roles(settings, s, signed_in)),
            )
        )
    return cards
