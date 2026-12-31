"""The dashboard in a real browser: behaviour that only shows once htmx swaps run.

Serves the app on a loopback port and drives installed Google Chrome through
Playwright; skips where Chrome can't launch.
"""

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from fastapi import FastAPI
from playwright.async_api import Error, Locator, Page, Route, async_playwright, expect

from printer.mcp.serve import serving
from printer.tracking.store import TrackingStore
from printer.trading.models import OrderSide
from tests.conftest import TEST_PASSWORD
from tests.helpers import (
    loopback_socket,
    seed_cycle,
    seed_feedback,
    seed_ops_finding,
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


async def _press(
    page: Page, button: Locator, *, under_dialog: bool = False
) -> Callable[[int, int], Awaitable[None]]:
    """Click *button*. Returns a further click at the same spot, given the milliseconds
    since the first and the click count the browser reports: both are stated, so a slow
    machine can't stretch a double click. *under_dialog*: an open dialog takes the clicks
    meant for *button*, which Playwright would otherwise wait out."""
    await button.hover(force=under_dialog)
    box = await button.bounding_box()
    assert box is not None
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    cdp = await page.context.new_cdp_session(page)
    start = time.time()

    async def click(after_ms: int, count: int) -> None:
        for kind in ("mousePressed", "mouseReleased"):
            event = {"type": kind, "x": x, "y": y, "button": "left", "clickCount": count}
            await cdp.send(
                "Input.dispatchMouseEvent", {**event, "timestamp": start + after_ms / 1000}
            )

    await click(0, 1)
    return click


# When the second click of a double click comes, and its count: a browser counts it,
# or reports each tap as a first click.
_SECOND_CLICKS = pytest.mark.parametrize(
    "second_click", [(450, 2), (150, 1)], ids=["counted", "uncounted"]
)


async def _hold(page: Page, path: str) -> asyncio.Event:
    """Hold requests to *path* back until the event returned is set."""
    released = asyncio.Event()

    async def wait(route: Route) -> None:
        await released.wait()
        await route.continue_()

    await page.route(lambda url: path in url, wait)
    return released


def _posts(page: Page) -> list[str]:
    """The URLs *page* posts to from here on."""
    urls: list[str] = []
    page.on("request", lambda r: urls.append(r.url) if r.method == "POST" else None)
    return urls


async def test_a_failure_toast_stays_to_be_read_and_a_click_dismisses_it(
    make_app: Callable[..., FastAPI],
):
    """A failure can say what to do next, so its toast outlives a success's. It can cover
    a page's buttons meanwhile, so a click clears it."""
    async with _logged_in(make_app(), _LAPTOP) as (page, _):
        await page.evaluate("showToast('Stopped', true); showToast('Check the broker', false)")
        lifetimes = await page.eval_on_selector_all(
            "#toast-area .toast",
            "toasts => toasts.map(t => t.getAnimations()[0].effect.getTiming().duration)",
        )
        assert lifetimes == [5_000, 30_000]

        await page.locator("#toast-area .toast.negative").click()
        assert await page.locator("#toast-area .toast").all_inner_texts() == ["Stopped"]


@_SECOND_CLICKS
async def test_a_double_click_on_a_toast_leaves_the_next_one_to_be_read(
    make_app: Callable[..., FastAPI], second_click: tuple[int, int]
):
    """The next toast takes the dismissed one's place under the pointer."""
    async with _logged_in(make_app(), _LAPTOP) as (page, _):
        await page.evaluate("showToast('Timed out', false); showToast('Check the broker', false)")
        toasts = page.locator("#toast-area .toast")
        click_again = await _press(page, toasts.first)
        await click_again(*second_click)
        assert await toasts.all_inner_texts() == ["Check the broker"]


_DIALOGS = pytest.mark.parametrize(
    ("opener", "field"),
    [("Message", "#msg-dialog textarea"), ("Start Strategy", "#strategy-search")],
)


async def _opener(page: Page, name: str) -> Locator:
    """Home's button *name*, which opens a dialog, brought into view."""
    if name == "Message":
        await page.get_by_role("button", name="More actions for").click()
        return page.get_by_role("menuitem", name=name)
    return page.get_by_role("button", name=name)


@_SECOND_CLICKS
@_DIALOGS
async def test_a_double_click_on_a_toast_leaves_the_dialog_under_it_open(
    tracking_store: TrackingStore,
    make_app: Callable[..., FastAPI],
    opener: str,
    field: str,
    second_click: tuple[int, int],
):
    """A dialog closes on a click outside it, and what was typed in it goes with it."""
    await seed_session(tracking_store)
    async with _logged_in(make_app(), _LAPTOP) as (page, _):
        await (await _opener(page, opener)).press("Enter")  # a key, as a click would count
        await page.fill(field, "Hold.")
        await page.evaluate("showToast('Request timed out', false)")
        toast = page.locator("#toast-area .toast")

        click_again = await _press(page, toast, under_dialog=True)
        await expect(toast).to_have_count(0)
        await click_again(*second_click)
        await expect(page.locator(field)).to_be_visible()
        await expect(page.locator(field)).to_have_value("Hold.")


async def test_a_click_on_a_toast_leaves_the_button_under_it_alone(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
):
    """Under an open dialog a toast takes no clicks: the browser gives this one to Send."""
    await seed_session(tracking_store)
    async with _logged_in(make_app(), _LAPTOP) as (page, _):
        await (await _opener(page, "Message")).press("Enter")  # a key, as a click would count
        await page.fill("#msg-dialog textarea", "Hold.")
        posts = _posts(page)
        await page.evaluate("showToast('Request timed out', false)")
        await page.locator("#toast-area").evaluate(
            "(area, send) => { area.style.top = `${send.y}px`; area.style.left = `${send.x}px`; }",
            await page.get_by_role("button", name="Send").bounding_box(),
        )
        await _tap(page, "#msg-dialog button[type='submit']")
        await expect(page.locator("#toast-area .toast")).to_have_count(0)

    assert posts == []


@_SECOND_CLICKS
@_DIALOGS
async def test_a_double_click_opens_a_dialog_and_a_later_click_outside_closes_it(
    tracking_store: TrackingStore,
    make_app: Callable[..., FastAPI],
    opener: str,
    field: str,
    second_click: tuple[int, int],
):
    """The dialog opens clear of its button: every click after the first lands outside it."""
    await seed_session(tracking_store)
    async with _logged_in(make_app(), _LAPTOP) as (page, _):
        click_again = await _press(page, await _opener(page, opener))
        await expect(page.locator(field)).to_be_visible()
        await click_again(*second_click)
        await expect(page.locator(field)).to_be_visible()
        await click_again(1050, 1)
        await expect(page.locator(field)).to_be_hidden()


async def test_a_click_outside_a_dialog_closes_it_and_one_inside_does_not(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
):
    await seed_session(tracking_store)
    async with _logged_in(make_app(), _LAPTOP) as (page, _):
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(error.message))
        await page.evaluate("() => { GHOST_TAP_MS = 0; }")  # each click here is its own
        for name in ("confirm", "msg", "strategy", "strategy-view"):
            dialog = page.locator(f"#{name}-dialog")
            await dialog.evaluate("(dialog) => dialog.showModal()")
            await dialog.locator("article").click(position={"x": 5, "y": 5})
            await expect(dialog).to_be_visible()
            await page.mouse.click(5, 5)
            await expect(dialog).to_be_hidden()

    assert errors == []


@_DIALOGS
async def test_text_selected_past_a_dialogs_edge_leaves_it_open(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI], opener: str, field: str
):
    """The browser gives the click that ends the drag to the dialog, as one outside it."""
    await seed_session(tracking_store)
    async with _logged_in(make_app(), _LAPTOP) as (page, _):
        await (await _opener(page, opener)).press("Enter")  # a key, as a click would count
        await page.fill(field, "Hold.")
        await page.locator(field).hover()
        await page.mouse.down()
        await page.mouse.move(5, 5)
        await page.mouse.up()
        await expect(page.locator(field)).to_be_visible()
        await expect(page.locator(field)).to_have_value("Hold.")


async def test_a_dialogs_own_fields_take_every_click(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
):
    """A double click selects a word, and a box ticks however soon after another click."""
    await seed_session(tracking_store)
    async with _logged_in(make_app(), _LAPTOP) as (page, _):
        await page.evaluate("() => { GHOST_TAP_MS = 60000; }")  # however slow the machine
        await (await _opener(page, "Start Strategy")).click()
        search = page.locator("#strategy-search")
        await search.fill("momentum")
        await search.dblclick(position={"x": 80, "y": 20})
        assert await page.evaluate("() => getSelection().toString()") == "momentum"
        await page.get_by_label("Show test").check()


@_SECOND_CLICKS
@pytest.mark.parametrize(("button", "outcome"), [("Resolve", "resolved"), ("Dismiss", "dismissed")])
async def test_a_double_click_records_an_outcome_and_sends_its_reply_once(
    tracking_store: TrackingStore,
    make_app: Callable[..., FastAPI],
    button: str,
    outcome: str,
    second_click: tuple[int, int],
):
    """Every submit button of a form is disabled while its request is in flight, and a
    second click that comes later, with the reply still in the old form, does nothing."""
    sid = await seed_session(tracking_store)
    fid = await seed_feedback(tracking_store, sid, "issue")
    async with _logged_in(make_app(), _LAPTOP) as (page, base):
        await page.goto(f"{base}/ops")
        await _settle(page)
        posts = _posts(page)
        answer = await _hold(page, "/outcome")
        refresh = await _hold(page, "/partials/ops/feedback")
        await page.fill(f"#fb-reply-{fid}", "Fixed.")
        form = page.locator(f"form:has(#fb-reply-{fid})")

        click_again = await _press(page, form.get_by_role("button", name=button))
        await expect(form.locator("button:disabled")).to_have_count(2)
        answer.set()
        await expect(form.locator("button:enabled")).to_have_count(2)
        await click_again(*second_click)
        refresh.set()
        await expect(form).to_have_count(0)
        await _settle(page)

    assert posts == [f"{base}/api/feedback/{fid}/outcome"]
    assert len(await tracking_store.get_unacknowledged_messages(sid)) == 1
    item = await tracking_store.get_feedback_by_id(fid)
    assert item is not None and item.outcome == outcome


@_SECOND_CLICKS
@pytest.mark.parametrize("queue", ["feedback", "findings"])
async def test_a_double_click_leaves_the_entry_that_moves_under_it_open(
    tracking_store: TrackingStore,
    make_app: Callable[..., FastAPI],
    queue: str,
    second_click: tuple[int, int],
):
    """A dismissed entry leaves its queue, and another takes its place under the pointer
    before the second click. At the foot of the page the shorter page scrolls too, so
    the button clicked first can still show, now elsewhere and another entry's."""
    sid = await seed_session(tracking_store)
    for n in range(4):
        if queue == "feedback":
            await seed_feedback(tracking_store, sid, "issue", ago=timedelta(minutes=n))
        else:
            await seed_ops_finding(tracking_store, f"finding-{n}")
    async with _logged_in(make_app(), _LAPTOP) as (page, base):
        await page.goto(f"{base}/ops")
        await _settle(page)
        posts = _posts(page)
        await page.evaluate("() => window.scrollTo(0, document.body.scrollHeight)")
        forms = page.locator(f"#{queue} .outcome-form")
        dismissed = await forms.nth(2).get_attribute("hx-post")
        click_again = await _press(page, forms.nth(2).get_by_role("button", name="Dismiss"))
        await expect(forms).to_have_count(3)
        await _settle(page)
        await expect(forms.locator("button:hover")).to_have_text("Dismiss")
        await click_again(*second_click)
        await _settle(page)

    assert posts == [f"{base}{dismissed}"]


@_SECOND_CLICKS
async def test_a_double_click_on_a_button_outside_a_form_posts_once(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI], second_click: tuple[int, int]
):
    sid = await seed_stopped_session(tracking_store)
    async with _logged_in(make_app(), _LAPTOP) as (page, base):
        await page.goto(f"{base}/sessions/{sid}")
        await _settle(page)
        posts = _posts(page)
        resume = page.get_by_role("button", name="Resume")
        async with page.expect_response(lambda r: r.url.endswith("/resume")):
            click_again = await _press(page, resume)
        await _settle(page)
        await expect(page.locator("button:hover:enabled")).to_have_text("Resume")
        await click_again(*second_click)
        await _settle(page)

    assert posts == [f"{base}/api/sessions/{sid}/resume"]


@_SECOND_CLICKS
async def test_a_double_click_asks_before_a_delete_and_deletes_once(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI], second_click: tuple[int, int]
):
    """The second click lands outside the question the first one opened, where a click
    closes it."""
    sid = await seed_stopped_session(tracking_store)
    async with _logged_in(make_app(), _LAPTOP) as (page, base):
        await page.goto(f"{base}/sessions/{sid}")
        await _settle(page)
        deletes: list[str] = []
        page.on("request", lambda r: deletes.append(r.url) if r.method == "DELETE" else None)
        question = page.locator("#confirm-dialog")
        await page.get_by_role("button", name="More actions for").click()
        click_again = await _press(page, page.get_by_role("menuitem", name="Delete"))
        await expect(question).to_be_visible()
        await click_again(*second_click)
        await _settle(page)
        await expect(question).to_be_visible()
        assert deletes == []

        await page.wait_for_timeout(1000)  # past the window, to a click of its own
        async with page.expect_response(lambda r: r.request.method == "DELETE"):
            click_again = await _press(page, question.get_by_role("button", name="Delete"))
        await click_again(*second_click)
        await _settle(page)

    assert deletes == [f"{base}/api/sessions/{sid}"]


async def test_a_double_tap_across_a_button_and_its_question_leaves_it_unanswered(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
):
    """A question can open with its own button under the tap that asked for it."""
    await seed_session(tracking_store)
    async with _logged_in(make_app(), _LAPTOP) as (page, _):
        posts = _posts(page)
        await page.evaluate("() => { GHOST_TAP_MS = 60000; }")  # however slow the machine
        await page.get_by_role("button", name="Stop", exact=True).click()
        question = page.locator("#confirm-dialog")
        await question.get_by_role("button", name="Stop").click()
        await _settle(page)
        await expect(question).to_be_visible()

    assert posts == []


async def test_a_button_acts_again_once_the_taps_pause(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
):
    """An ignored tap counts as the last one: a slow triple tap acts once, and a tap
    after a pause acts."""
    sid = await seed_stopped_session(tracking_store)
    async with _logged_in(make_app(), _LAPTOP) as (page, base):
        await page.goto(f"{base}/sessions/{sid}")
        await _settle(page)
        posts = _posts(page)
        async with page.expect_response(lambda r: r.url.endswith("/resume")):
            click_again = await _press(page, page.get_by_role("button", name="Resume"))
        await _settle(page)
        await click_again(300, 1)
        await click_again(600, 1)
        await _settle(page)
        assert len(posts) == 1
        async with page.expect_response(lambda r: r.url.endswith("/resume")):
            await click_again(1050, 1)

    assert len(posts) == 2


async def test_a_key_or_a_script_acts_right_after_a_click(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
):
    sid = await seed_stopped_session(tracking_store)
    async with _logged_in(make_app(), _LAPTOP) as (page, base):
        await page.goto(f"{base}/sessions/{sid}")
        await _settle(page)
        await page.evaluate("() => { GHOST_TAP_MS = 60000; }")  # however slow the machine
        resume = page.get_by_role("button", name="Resume")
        for act in (
            lambda: _press(page, resume),
            lambda: resume.press("Enter"),
            lambda: resume.press("Space"),
            lambda: resume.evaluate("(button) => button.click()"),
        ):
            async with page.expect_response(lambda r: r.url.endswith("/resume")):
                await act()
            await _settle(page)


async def test_a_double_tap_across_two_buttons_records_the_first_ones_outcome(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
):
    """A tap this soon after another is its double, even on the button beside it."""
    sid = await seed_session(tracking_store)
    fid = await seed_feedback(tracking_store, sid, "issue")
    async with _logged_in(make_app(), _LAPTOP) as (page, base):
        await page.goto(f"{base}/ops")
        await _settle(page)
        posts = _posts(page)
        refresh = await _hold(page, "/partials/ops/feedback")
        await page.evaluate("() => { GHOST_TAP_MS = 60000; }")  # however slow the machine
        form = page.locator(f"form:has(#fb-reply-{fid})")
        async with page.expect_response(lambda r: r.url.endswith("/outcome")):
            await _press(page, form.get_by_role("button", name="Resolve"))
        await expect(form.locator("button:enabled")).to_have_count(2)
        await _press(page, form.get_by_role("button", name="Dismiss"))
        refresh.set()
        await expect(form).to_have_count(0)
        await _settle(page)

    assert posts == [f"{base}/api/feedback/{fid}/outcome"]
    item = await tracking_store.get_feedback_by_id(fid)
    assert item is not None and item.outcome == "resolved"


async def test_enter_held_in_the_reply_sends_it_once(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
):
    """Enter in a field submits its form; the repeats of a held key don't."""
    sid = await seed_session(tracking_store)
    fid = await seed_feedback(tracking_store, sid, "issue")
    async with _logged_in(make_app(), _LAPTOP) as (page, base):
        await page.goto(f"{base}/ops")
        await _settle(page)
        posts = _posts(page)
        refresh = await _hold(page, "/partials/ops/feedback")
        await page.fill(f"#fb-reply-{fid}", "Fixed.")
        form = page.locator(f"form:has(#fb-reply-{fid})")
        async with page.expect_response(lambda r: r.url.endswith("/outcome")):
            await page.keyboard.down("Enter")
        await expect(form.locator("button:enabled")).to_have_count(2)
        await page.keyboard.down("Enter")  # held: the key is already down
        await page.keyboard.up("Enter")
        refresh.set()
        await expect(form).to_have_count(0)
        await _settle(page)

    assert posts == [f"{base}/api/feedback/{fid}/outcome"]
    assert len(await tracking_store.get_unacknowledged_messages(sid)) == 1


async def test_enter_held_in_the_strategy_search_asks_for_one_start(
    tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
):
    """A refused start leaves the search open, its Start enabled again."""
    await seed_session(tracking_store)
    async with _logged_in(make_app(settings={"anthropic_api_key": "sk"}), _LAPTOP) as (page, _):
        posts = _posts(page)
        refusal = '<div class="toast negative">Already running</div>'
        await page.route(
            lambda url: url.endswith("/api/strategies/start"),
            lambda route: route.fulfill(status=409, body=refusal),
        )
        await page.get_by_role("button", name="Start Strategy").click()
        await page.keyboard.press("ArrowDown")
        await page.keyboard.down("Enter")
        await expect(page.locator("#toast-area .toast")).to_have_text("Already running")
        await expect(page.locator("#strategy-dialog [aria-busy]")).to_have_count(0)
        await page.keyboard.down("Enter")  # held: the key is already down
        await page.keyboard.up("Enter")
        await _settle(page)

    assert len(posts) == 1
