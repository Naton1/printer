"""Score the probabilities an agent put on its prediction buys.

A forecast is one Kalshi event in a session: the first accepted buy on it with a
probability recorded, filled or not, against that order's own price. Counting every
order would count one event several times over and make luck look like skill.

Two questions, each answered as a margin beside a luck figure, the most that luck
alone would usually give:

- Picks: did its side win more often than the prices implied?
- Numbers: were its probabilities closer to what happened than the prices were, by
  Brier score (the mean squared miss, so lower is closer)?

The luck figures come from the prices and probabilities, not from the results: early
on, with few losses yet, the results themselves understate how much luck can do.
"""

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal

from printer.support.utils import ONE, ZERO
from printer.tracking.models import Forecast
from printer.trading.prediction import ContractSide

# Below this many results a sum of them is too lumpy for a standard error to describe.
MIN_RESOLVED = 30
# Standard errors in a luck figure. Two would be passed by luck too often on a page
# that is reread after every result.
LUCK_ERRORS = 3

_BAND_EDGES = tuple(map(Decimal, ("0.2", "0.4", "0.6", "0.8", "0.9")))
_BAND_LABELS = (
    "Under 20%",
    "20\u201339%",
    "40\u201359%",
    "60\u201379%",
    "80\u201389%",
    "90% and up",
)


@dataclass(frozen=True, kw_only=True, slots=True)
class ForecastRow:
    """Some of the counted forecasts: their mean probability and price, and the wins."""

    label: str
    events: int
    stated: Decimal
    price: Decimal
    won: int
    # The 95% range of the win rate.
    low: Decimal
    high: Decimal


@dataclass(frozen=True, kw_only=True, slots=True)
class ForecastMargins:
    """What takes ``MIN_RESOLVED`` events to say."""

    picks_luck: Decimal  # in wins
    brier: Decimal
    price_brier: Decimal
    brier_luck: Decimal


@dataclass(frozen=True, kw_only=True, slots=True)
class ForecastScore:
    """A session's forecasts, scored."""

    counted: tuple[Forecast, ...]  # one per resolved event, oldest first
    open_events: int
    unanswered_markets: int  # ended without a yes or no
    # Every buy given a lower chance than its price, open ones included, oldest first.
    below_price: tuple[Forecast, ...]
    won: int
    implied: Decimal  # the wins the prices implied
    margins: ForecastMargins | None  # None below MIN_RESOLVED events
    # Rows with no events are left out.
    groups: tuple[ForecastRow, ...]  # all, filled, never filled
    bands: tuple[ForecastRow, ...]  # by the stated probability


def score_forecasts(forecasts: Sequence[Forecast]) -> ForecastScore:
    """Score a session's *forecasts*, given oldest first."""
    first: dict[str, Forecast] = {}
    unanswered: set[str] = set()
    for f in forecasts:
        if f.result in (None, ContractSide.YES, ContractSide.NO):
            first.setdefault(f.event, f)
        else:
            unanswered.add(f.market)
    counted = tuple(f for f in first.values() if f.result is not None)
    return ForecastScore(
        counted=counted,
        open_events=len(first) - len(counted),
        unanswered_markets=len(unanswered),
        below_price=tuple(f for f in forecasts if f.stated < f.price),
        won=sum(f.won for f in counted),
        implied=sum((f.price for f in counted), ZERO),
        margins=_margins(counted) if len(counted) >= MIN_RESOLVED else None,
        groups=_rows(
            [
                ("All", counted),
                ("Filled", [f for f in counted if f.filled]),
                ("Never filled", [f for f in counted if not f.filled]),
            ]
        ),
        bands=_rows(
            (label, [f for f in counted if bisect_right(_BAND_EDGES, f.stated) == band])
            for band, label in enumerate(_BAND_LABELS)
        ),
    )


def _margins(counted: Sequence[Forecast]) -> ForecastMargins:
    events = len(counted)
    picks_variance = brier_variance = missed = price_missed = ZERO
    for f in counted:
        outcome = ONE if f.won else ZERO
        missed += (f.stated - outcome) ** 2
        price_missed += (f.price - outcome) ** 2
        # Picks no better than the prices win as often as the prices say.
        picks_variance += f.price * (ONE - f.price)
        # Neither number is closer when the truth is halfway between them.
        halfway = (f.stated + f.price) / 2
        brier_variance += 4 * (f.stated - f.price) ** 2 * halfway * (ONE - halfway)
    return ForecastMargins(
        picks_luck=LUCK_ERRORS * picks_variance.sqrt(),
        brier=missed / events,
        price_brier=price_missed / events,
        brier_luck=LUCK_ERRORS * brier_variance.sqrt() / events,
    )


def _rows(groups: Iterable[tuple[str, Sequence[Forecast]]]) -> tuple[ForecastRow, ...]:
    return tuple(_row(label, members) for label, members in groups if members)


def _row(label: str, members: Sequence[Forecast]) -> ForecastRow:
    events, won = len(members), sum(f.won for f in members)
    low, high = _win_rate_range(won, events)
    return ForecastRow(
        label=label,
        events=events,
        stated=sum((f.stated for f in members), ZERO) / events,
        price=sum((f.price for f in members), ZERO) / events,
        won=won,
        low=low,
        high=high,
    )


def _win_rate_range(won: int, events: int) -> tuple[Decimal, Decimal]:
    """The 95% Wilson range, which stays wide and inside 0 to 1 when all or none won."""
    z = Decimal("1.96")
    middle = won + z**2 / 2
    spread = z * (Decimal(won * (events - won)) / events + z**2 / 4).sqrt()
    total = events + z**2
    return max(ZERO, (middle - spread) / total), min(ONE, (middle + spread) / total)
