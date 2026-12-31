"""Agent-facing one-line order renderings, shared by the cycle prompt and tool responses."""

from datetime import datetime
from decimal import Decimal

from printer.support.types import MarketType
from printer.support.utils import ZERO, format_age, is_crypto_symbol, share_price
from printer.tracking.models import OrderLog
from printer.trading.prediction import PRICE_PRECISION, contract_price_str


def is_prediction_symbol(symbol: str) -> bool:
    """Prediction limits are YES prices, labeled ``yes=`` — fills and positions
    are per contract of the order's own side, so an unlabeled limit would mix units."""
    from printer.brokers import classify_symbol

    return classify_symbol(symbol) is MarketType.PREDICTION


def small_price_text(price: Decimal) -> str:
    """A price between zero and a dollar, to four significant digits ('$0.05093')."""
    return f"${price:.{3 - price.adjusted()}f}"


def dollar_text(symbol: str, price: Decimal) -> str:
    """'$1,234.56'; a coin's price under a dollar, four significant digits ('$0.05093')."""
    if is_crypto_symbol(symbol) and ZERO < price < 1:
        return small_price_text(price)
    return f"${price:,.2f}"


def price_text(symbol: str, price: Decimal) -> str:
    """As ``dollar_text``; a prediction price keeps its sub-cent digits ('$0.845')."""
    if is_prediction_symbol(symbol):
        # Fill averages can carry more digits than Kalshi prices do.
        return f"${contract_price_str(price.quantize(PRICE_PRECISION))}"
    return dollar_text(symbol, price)


def fill_progress(order: OrderLog, *, with_avg: bool) -> str:
    """', filled N/M [@ $avg]' when partially filled (0 < filled < qty), else ''."""
    if not (ZERO < order.filled_qty < order.qty):
        return ""
    progress = f", filled {order.filled_qty}/{order.qty}"
    avg = share_price(order.symbol, order.filled_avg_price)
    if with_avg and avg is not None:
        progress += f" @ {price_text(order.symbol, avg)}"
    return progress


def format_order_line(order: OrderLog, *, suffix: str = "") -> str:
    """Format a single order — OrderLog is per-position-unit, render per-share for prompt parity."""
    price_info = ""
    limit_disp = share_price(order.symbol, order.limit_price)
    stop_disp = share_price(order.symbol, order.stop_price)
    fill_disp = share_price(order.symbol, order.filled_avg_price)
    if limit_disp is not None:
        yes = "yes=" if is_prediction_symbol(order.symbol) else ""
        price_info += f" @{yes}{price_text(order.symbol, limit_disp)}"
    if stop_disp is not None:
        price_info += f" stop={dollar_text(order.symbol, stop_disp)}"
    if order.trail_percent is not None:
        price_info += f" trail={order.trail_percent}%"
    if fill_disp is not None:
        price_info += f" fill@{price_text(order.symbol, fill_disp)}"
    # fill@ already shows the avg; the journal line keeps the fraction terse.
    partial = fill_progress(order, with_avg=False)
    return (
        f"{order.side.upper()} {order.qty} {order.symbol} "
        f"{order.order_type}{price_info} ({order.status}{partial}){suffix}"
    )


def order_journal_line(order: OrderLog, now: datetime) -> str:
    """A bulleted order line with its age, e.g. ``- BUY 10 AAPL limit @$150.00 (new) — 5m ago``."""
    return f"- {format_order_line(order, suffix=f' — {format_age(order.created_at, now)}')}"
