"""The dashboard in a real browser: behaviour that only shows once htmx swaps run.

Serves the app on a loopback port and drives installed Google Chrome through
Playwright; skips where Chrome can't launch.
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from fastapi import FastAPI
from playwright.async_api import Error, Locator, Page, async_playwright

from printer.mcp.serve import serving
from printer.tracking.store import TrackingStore
from printer.trading.models import OrderSide
from tests.conftest import TEST_PASSWORD
from tests.helpers import (
    loopback_socket,
    seed_cycle,
    seed_feedback,
    seed_ops_run,
    seed_session,
    seed_stopped_session,
)

# Two pages at the default size of 20: a full one and a short one.
_ROWS = 23
_LAPTOP = {"width": 1512, "height": 945}
_PHONE = {"width": 390, "height": 844}


@asynccontextmanager
async def _logged_in(app: FastAPI, viewport: dict[str, int]) -> AsyncIterator[tuple[Page, str]]:
    """A Chrome page logged in to *app*, served without its lifespan, at *viewport*;
    yields the page, on home, and the app's base URL."""
    sock, port = loopback_socket()
    base = f"http://127.0.0.1:{port}"
    async with serving(app, sock, lifespan="off"), async_playwright() as pw:
        try:
            browser = await pw.chromium.launch(channel="chrome")
        except Error as exc:
            pytest.skip(f"Chrome can't launch here: {exc.message.splitlines()[0]}")
        try:
            page = await (await browser.new_context(viewport=viewport)).new_page()
            await page.goto(f"{base}/login")
            await page.fill("#password", TEST_PASSWORD)
            await page.click('button[type="submit"]')
            await page.wait_for_url(f"{base}/")
            await _settle(page)
            yield page, base
        finally:
            await browser.close()


async def _settle(page: Page) -> None:
    """Until htmx has no request in flight and no swap settling."""
    await page.wait_for_function(
        "() => !document.querySelector('.htmx-request, .htmx-swapping, .htmx-settling')"
    )


async def _click_and_swap(page: Page, control: Locator) -> None:
    """Press *control* and wait for the partial it fetches to land."""
    async with page.expect_response(lambda r: "/partials/" in r.url):
        await control.click()
    await _settle(page)


@dataclass(frozen=True)
class _Table:
    """A paginated table: the region it lives in (one paginated table, however it
    pages), its pager, its rows, and what to open first to see it."""

    region: str
    pager: str
    row: str
    reveal: str | None = None


async def _page_to_both_ends(page: Page, t: _Table) -> None:
    """Page *t* to its last page and back, pressing the end button once more at each
    end: the table stays one table, its ids unique, its rows the page's."""
    for button, label, rows in (("Next", "2/2", _ROWS - 20), ("Prev", "1/2", 20)):
        control = page.locator(f"{t.pager} button", has_text=button).first
        while await control.is_enabled():
            await _click_and_swap(page, control)
        # The end button is disabled: a press goes nowhere. Nothing to wait on but time.
        await control.click(force=True)
        await page.wait_for_timeout(500)
        await _settle(page)
        assert await page.locator(f"{t.region} .paginated-table").count() == 1, button
        assert label in await page.locator(f"{t.pager} .pagination-controls").first.inner_text()
        assert await page.locator(t.row).count() == rows, button
        assert await control.is_disabled(), button
        duplicated = await page.evaluate(
            """() => {
                const ids = Array.from(document.querySelectorAll('[id]'), e => e.id);
                return ids.filter((id, i) => ids.indexOf(id) !== i);
            }"""
        )
        assert duplicated == [], button


async def _stopped_sessions(store: TrackingStore) -> str:
    for _ in range(_ROWS):
        await seed_stopped_session(store)
    return "/"


async def _session_cycles(store: TrackingStore) -> str:
    sid = await seed_session(store)
    for _ in range(_ROWS):
        await seed_cycle(store, sid)
    return f"/sessions/{sid}"


async def _runs(store: TrackingStore) -> str:
    for n in range(_ROWS):
        await seed_ops_run(store, f"run-{n:02d}", datetime(2026, 12, 17, 0, n, tzinfo=UTC))
    return "/runs"


_TABLES: dict[str, tuple[Callable[[TrackingStore], Awaitable[str]], _Table]] = {
    "home stopped fold": (
        _stopped_sessions,
        _Table(
            region="#sessions",
            pager="#stopped-sessions .pagination",
            row="#stopped-sessions tbody tr[data-status]",
            reveal="#stopped-sessions > summary",
        ),
    ),
    "session tab": (
        _session_cycles,
        _Table(
            region="#panel-cycles",
            pager="#panel-cycles .pagination",
            row="#panel-cycles tbody tr:has(.row-link)",
        ),
    ),
    "page table": (
        _runs,
        _Table(region="main", pager="main .pagination", row="main tbody tr:has(.row-link)"),
    ),
}


@pytest.mark.parametrize("kind", list(_TABLES))
async def test_paging_to_either_end_keeps_one_table(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI], kind: str
):
    seed, table = _TABLES[kind]
    path = await seed(tracking_store)
    async with _logged_in(make_app(), _LAPTOP) as (page, base):
        await page.goto(base + path)
        await _settle(page)
        if table.reveal:
            await page.click(table.reveal)
        await _page_to_both_ends(page, table)


async def test_phone_reaches_the_stopped_sessions_by_a_full_size_target(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
):
    """The Stopped fold is home's only way to a stopped session on a phone."""
    await _stopped_sessions(tracking_store)
    async with _logged_in(make_app(), _PHONE) as (page, _):
        box = await page.locator("#stopped-sessions > summary").bounding_box()
        assert box is not None and box["height"] >= 44


async def _session_with_long_panels(store: TrackingStore) -> str:
    """A session whose Cycles and Orders tabs each hold a full page; returns its id."""
    sid = await seed_session(store)
    for _ in range(_ROWS):
        await seed_cycle(store, sid)
    for n in range(_ROWS):
        await store.virtual_book.record_order(
            order_id=f"order-{n:02d}",
            client_order_id=f"ptr-order-{n:02d}",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="AAPL",
            side=OrderSide.BUY,
            qty=Decimal("1"),
            order_type="market",
        )
    return sid


async def _open_session(page: Page, base: str, sid: str) -> None:
    await page.goto(f"{base}/sessions/{sid}")
    # The lazy tabs prefetch after load, as they would have before a real tap.
    await page.locator("#panel-orders .paginated-table").wait_for(state="attached")
    await _settle(page)


async def _tap(page: Page, selector: str) -> None:
    """A tap where *selector* shows: a locator click would first scroll it to its
    place in the flow, which no finger does."""
    box = await page.locator(selector).bounding_box()
    assert box is not None
    await page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    await _settle(page)


async def test_phone_tab_tapped_on_the_stuck_strip_opens_at_the_top(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
):
    """Tapping a tab while its strip is stuck over a long panel starts the new panel
    under the strip, not wherever focusing the tab's radio scrolled to."""
    sid = await _session_with_long_panels(tracking_store)
    async with _logged_in(make_app(), _PHONE) as (page, base):
        await _open_session(page, base, sid)
        tabs_top = await page.evaluate(
            "() => document.querySelector('.tabs').getBoundingClientRect().top + scrollY"
        )
        await page.evaluate(f"() => window.scrollTo(0, {tabs_top} + 800)")
        await _tap(page, 'label[for="tab-orders"]')
        panel_top = await page.evaluate(
            "() => document.getElementById('panel-orders').getBoundingClientRect().top"
        )
        assert panel_top < 120


# Within a pixel: the page scrolls by whole pixels, the label sits on fractional ones.
_FOCUSED_TAB_IN_VIEW = """() => {
    const radio = document.activeElement;
    if (!radio.matches('.tabs input[type="radio"]')) return null;
    const label = document.querySelector(`label[for="${radio.id}"]`);
    let {top, bottom} = label.getBoundingClientRect();
    // What a person sees: the label as the scrollers around it clip it. The tab bar
    // clips the label's last pixel or so, which scrolling it into view leaves out.
    for (let el = label.parentElement; el !== document.body; el = el.parentElement) {
        if (getComputedStyle(el).overflowY === 'visible') continue;
        const box = el.getBoundingClientRect();
        top = Math.max(top, box.top + el.clientTop);
        bottom = Math.min(bottom, box.top + el.clientTop + el.clientHeight);
    }
    return bottom > top && top >= -1 && bottom <= innerHeight + 1;
}"""


@pytest.mark.parametrize(
    "viewport", [{"width": 1366, "height": 768}, _PHONE], ids=["laptop", "phone"]
)
async def test_a_tab_keeps_in_view_under_the_keyboard_and_still_under_a_tap(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI], viewport: dict[str, int]
):
    """Focus lands on a tab's hidden radio, which never scrolls into view by itself:
    the tab it names comes into view for the keyboard, and a tap moves nothing."""
    sid = await _session_with_long_panels(tracking_store)
    async with _logged_in(make_app(), viewport) as (page, base):
        await _open_session(page, base, sid)
        label_top = await page.evaluate(
            "() => document.querySelector('label[for=\"tab-cycles\"]').getBoundingClientRect().top"
        )
        assert label_top > viewport["height"], "the strip starts in view: nothing to test"
        for _ in range(100):
            await page.keyboard.press("Tab")
            if (in_view := await page.evaluate(_FOCUSED_TAB_IN_VIEW)) is not None:
                break
        else:
            pytest.fail("Tab never reached the tab strip")
        assert in_view
        await page.keyboard.press("ArrowRight")
        await _settle(page)
        assert await page.evaluate(_FOCUSED_TAB_IN_VIEW)

        await page.evaluate("() => window.scrollTo(0, 0)")
        await page.evaluate("() => document.activeElement.blur()")
        scrolled = await page.evaluate(
            "() => document.querySelector('.tabs').getBoundingClientRect().top - innerHeight / 2"
        )
        await page.evaluate(f"() => window.scrollTo(0, {scrolled})")
        before = await page.evaluate("() => scrollY")
        # Back to a panel as long as the one shown, so the page keeps its length.
        await _tap(page, 'label[for="tab-cycles"]')
        assert await page.evaluate("() => document.getElementById('tab-cycles').checked")
        assert await page.evaluate("() => scrollY") == before


@pytest.mark.parametrize("viewport", [_LAPTOP, _PHONE], ids=["laptop", "phone"])
async def test_a_clicked_tab_stays_put_when_the_window_returns_or_the_page_refreshes(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI], viewport: dict[str, int]
):
    """A click leaves focus on the tab's radio, and the window's return focuses it again:
    scrolled away from the strip, the page stays where it was, through a refresh too."""
    sid = await _session_with_long_panels(tracking_store)
    async with _logged_in(make_app(), viewport) as (page, base):
        await _open_session(page, base, sid)
        # A real window switch, which headless Chrome otherwise hides from the page.
        cdp = await page.context.new_cdp_session(page)
        await cdp.send("Emulation.setFocusEmulationEnabled", {"enabled": False})
        strip = await page.evaluate(
            "() => document.querySelector('.tabs').getBoundingClientRect().top + scrollY"
        )
        await page.evaluate(f"() => window.scrollTo(0, {strip} - innerHeight / 2)")
        await _tap(page, 'label[for="tab-orders"]')
        assert await page.evaluate("() => document.activeElement.id") == "tab-orders"
        await page.mouse.wheel(0, -5000)
        await page.wait_for_function("() => scrollY === 0")
        assert await page.evaluate(_FOCUSED_TAB_IN_VIEW) is False, "the strip is in view"

        other = await page.context.new_page()
        await other.bring_to_front()
        await page.bring_to_front()
        await page.wait_for_function("() => document.hasFocus()")
        await other.close()
        await _settle(page)
        assert await page.evaluate("() => scrollY") == 0

        await page.evaluate("() => htmx.trigger(document.body, 'refresh')")
        await _settle(page)
        assert await page.evaluate("() => scrollY") == 0


# The hovered tile's tooltip box: Pico draws it as the tile's ::before.
_TOOLTIP_BOX = """(el) => {
    const box = el.getBoundingClientRect(), tip = getComputedStyle(el, '::before');
    const x = box.left + parseFloat(tip.left) + new DOMMatrixReadOnly(tip.transform).m41;
    return [x, x + parseFloat(tip.width), innerWidth, tip.opacity];
}"""


@pytest.mark.parametrize("viewport", [_LAPTOP, _PHONE], ids=["laptop", "phone"])
async def test_right_hand_tile_tooltips_show_in_full(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI], viewport: dict[str, int]
):
    """Home's Open Positions and Portfolio's Realized tooltips end in the qualifier
    each exists for: the whole box sits inside the window, on a laptop and a phone."""
    await seed_session(tracking_store)
    async with _logged_in(make_app(), viewport) as (page, base):
        for path, label in (("/", "Open Positions"), ("/portfolio", "Realized P&L")):
            await page.goto(base + path)
            await _settle(page)
            tile = page.locator(".summary-bar article", has_text=label).last
            await tile.hover()
            await page.wait_for_timeout(400)  # the slide-in settles
            left, right, width, opacity = await tile.evaluate(_TOOLTIP_BOX)
            assert opacity == "1", (path, opacity)
            assert left >= 0 and right <= width, (path, left, right, width)


async def test_the_first_start_still_toasts_after_the_page_redraws(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
):
    """Starting the first session reloads the page around it; its "Started" toast
    shows on the redrawn page."""
    async with _logged_in(make_app(settings={"anthropic_api_key": "sk"}), _LAPTOP) as (page, _):
        async with page.expect_navigation():
            await page.click("#setup form button")
        await _settle(page)
        toast = page.locator("#toast-area .toast").first
        await toast.wait_for()
        assert "Started" in await toast.inner_text()


@pytest.mark.parametrize("button", ["Resolve", "Dismiss"])
async def test_a_double_click_records_an_outcome_and_sends_its_reply_once(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI], button: str
):
    """Every submit button of a form is disabled while its request is in flight, so a
    double-click on either outcome button posts once and queues one reply."""
    sid = await seed_session(tracking_store)
    fid = await seed_feedback(tracking_store, sid, "issue")
    async with _logged_in(make_app(), _LAPTOP) as (page, base):
        await page.goto(f"{base}/ops")
        await _settle(page)
        posts: list[str] = []
        page.on("request", lambda r: posts.append(r.url) if r.url.endswith("/outcome") else None)
        await page.fill(f"#fb-reply-{fid}", "Fixed.")
        form = page.locator(f"form:has(#fb-reply-{fid})")
        async with page.expect_response(lambda r: r.url.endswith("/outcome")):
            await form.get_by_role("button", name=button).dblclick()
        await _settle(page)
        await page.wait_for_timeout(500)  # a queued second submit would go out by now
        await _settle(page)

    assert posts == [f"{base}/api/feedback/{fid}/outcome"]
    assert len(await tracking_store.get_unacknowledged_messages(sid)) == 1
