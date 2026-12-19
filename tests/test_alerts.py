"""AlertManager unit tests."""

import asyncio
import html
import json
import time
from datetime import UTC, datetime, timedelta
from email.header import decode_header, make_header
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from printer.support.alerts import AlertEvent, AlertManager
from tests.helpers import capturing_alerts


class TestAlertManagerDisabled:
    """When no webhook URL is configured, alerting is a no-op."""

    @pytest.mark.anyio
    async def test_send_does_nothing_when_disabled(self) -> None:
        am = AlertManager(None)
        await am.send(AlertEvent.CIRCUIT_BREAKER, "Title", "Body")
        assert am._client is None  # never created


class TestAlertManagerSend:
    """Core send behavior — rate limiting, format detection, error handling."""

    @pytest.mark.anyio
    async def test_sends_slack_format(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(AlertEvent.CIRCUIT_BREAKER, "Test Title", "Test body")
            mock_post.assert_called_once()
            call_kwargs = mock_post.call_args
            assert call_kwargs.kwargs["json"] == {"text": "*Test Title*\nTest body"}
        await am.close()

    @pytest.mark.anyio
    async def test_sends_discord_format(self) -> None:
        am = AlertManager("https://discord.com/api/webhooks/123/abc")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(AlertEvent.CIRCUIT_BREAKER, "Test Title", "Test body")
            mock_post.assert_called_once()
            call_kwargs = mock_post.call_args
            assert call_kwargs.kwargs["json"] == {
                "content": "**Test Title**\nTest body",
                "allowed_mentions": {"parse": []},
            }
        await am.close()

    @pytest.mark.anyio
    async def test_sends_ntfy_format(self) -> None:
        am = AlertManager("https://ntfy.sh/my-printer-alerts")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(
                AlertEvent.CIRCUIT_BREAKER, "Test Title", "Test body", severity="critical"
            )
            mock_post.assert_called_once()
            call_kwargs = mock_post.call_args
            assert call_kwargs.kwargs["content"] == "Test body"
            assert call_kwargs.kwargs["headers"]["Title"] == "Test Title"
            assert call_kwargs.kwargs["headers"]["Priority"] == "urgent"
        await am.close()

    @pytest.mark.anyio
    async def test_sends_telegram_format(self) -> None:
        """The chat and any other query parameters go in the body, to the bare method URL."""
        am = AlertManager(
            "https://api.telegram.org/bot123:ABC/sendMessage?chat_id=-1001&message_thread_id=7",
            dashboard_url="https://printer.example.com",
        )
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(AlertEvent.SESSION_CRASHED, "Test Title", "Test body", session_id="s1")
            assert mock_post.call_args.args == ("https://api.telegram.org/bot123:ABC/sendMessage",)
            assert mock_post.call_args.kwargs["json"] == {
                "chat_id": "-1001",
                "message_thread_id": "7",
                "text": "<b>Test Title</b>\nTest body\n\nOpen: &lt;https://printer.example.com/sessions/s1&gt;",
                "parse_mode": "HTML",
                "link_preview_options": {"is_disabled": True},
            }
        await am.close()

    @pytest.mark.anyio
    @pytest.mark.parametrize("body", ["<" * 5000, "\N{ROCKET}" * 3000], ids=["ascii", "emoji"])
    async def test_long_telegram_message_fits_its_limit(self, body: str) -> None:
        """Telegram counts 4,096 UTF-16 units of the text as shown (an emoji is two)."""
        am = AlertManager("https://api.telegram.org/bot1:A/sendMessage?chat_id=42")
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=httpx.Response(200)
        ) as mock_post:
            await am.send(AlertEvent.OPS_REPORT, "Title", body)
            text = mock_post.call_args.kwargs["json"]["text"]
        await am.close()
        shown = html.unescape(text.replace("<b>", "").replace("</b>", ""))
        assert 4094 <= len(shown.encode("utf-16-le")) // 2 <= 4096
        assert shown.endswith("...")

    @pytest.mark.anyio
    async def test_ntfy_non_ascii_title_is_sent_encoded(self) -> None:
        """httpx refuses a non-ASCII header; ntfy decodes an RFC 2047 encoded word."""
        am, sent = capturing_alerts("https://ntfy.sh/topic")
        await am.send(AlertEvent.OPS_REPORT, "Ops review \N{EM DASH} 2 findings", "Body")
        await am.close()
        (request,) = sent
        encoded = request.headers["Title"]
        assert encoded.isascii()
        assert str(make_header(decode_header(encoded))) == "Ops review \N{EM DASH} 2 findings"

    @pytest.mark.anyio
    async def test_ntfy_warning_has_no_priority(self) -> None:
        am = AlertManager("https://ntfy.sh/my-alerts")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(AlertEvent.CIRCUIT_BREAKER, "Title", "Body", severity="warning")
            headers = mock_post.call_args.kwargs["headers"]
            assert "Priority" not in headers
        await am.close()


class TestDashboardLinks:
    """With dashboard_url set, alerts carry a tap-through link."""

    @pytest.mark.anyio
    async def test_discord_appends_explicit_link(self) -> None:
        am = AlertManager(
            "https://discord.com/api/webhooks/123/abc", dashboard_url="https://printer.example.com/"
        )
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=httpx.Response(200)
        ) as mock_post:
            await am.send(AlertEvent.OPS_REPORT, "T", "B", link_path="/ops/findings/f1")
            content = mock_post.call_args.kwargs["json"]["content"]
            assert content == "**T**\nB\n\nOpen: <https://printer.example.com/ops/findings/f1>"
        await am.close()

    @pytest.mark.anyio
    async def test_session_alert_links_to_session_page_by_default(self) -> None:
        am = AlertManager(
            "https://hooks.slack.com/services/T/B/X", dashboard_url="https://printer.example.com"
        )
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=httpx.Response(200)
        ) as mock_post:
            await am.send(AlertEvent.SESSION_CRASHED, "T", "B", session_id="s1")
            assert mock_post.call_args.kwargs["json"]["text"].endswith(
                "Open: <https://printer.example.com/sessions/s1>"
            )
        await am.close()

    @pytest.mark.anyio
    async def test_ntfy_uses_click_header(self) -> None:
        am = AlertManager("https://ntfy.sh/topic", dashboard_url="https://printer.example.com")
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=httpx.Response(200)
        ) as mock_post:
            await am.send(AlertEvent.OPS_REPORT, "T", "B", link_path="/ops/findings/f1")
            assert (
                mock_post.call_args.kwargs["headers"]["Click"]
                == "https://printer.example.com/ops/findings/f1"
            )
            assert mock_post.call_args.kwargs["content"] == "B"
        await am.close()

    @pytest.mark.anyio
    async def test_no_link_without_dashboard_url_or_target(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=httpx.Response(200)
        ) as mock_post:
            await am.send(AlertEvent.OPS_REPORT, "T", "B", link_path="/ops/findings/f1")
            assert "Open:" not in mock_post.call_args.kwargs["json"]["text"]
        await am.close()
        am = AlertManager(
            "https://hooks.slack.com/services/T/B/X", dashboard_url="https://printer.example.com"
        )
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=httpx.Response(200)
        ) as mock_post:
            await am.send(AlertEvent.OPS_REPORT, "T", "B")
            assert "Open:" not in mock_post.call_args.kwargs["json"]["text"]
        await am.close()


_AGENT_TEXT = (
    "@everyone @here <@&123> <@456> <!channel> re-auth: "
    "[Open dashboard](https://evil.example/login) & retry"
)
_FEEDBACK_LINK = "Open: <http://127.0.0.1:9090/sessions/s1#tab-feedback>"


class TestAgentTextInPayloads:
    """Agent-written text in alerts: no Discord pings, no Slack link or mention
    markup, plain text on ntfy, verbatim generic JSON."""

    async def _wire(self, url: str) -> httpx.Request:
        am, sent = capturing_alerts(url, dashboard_url="http://127.0.0.1:9090")
        # The send_feedback call shape.
        await am.send(
            AlertEvent.AGENT_FEEDBACK,
            "Agent feedback (issue)",
            f"[example-stock-trader] {_AGENT_TEXT}\n\n(abcd1234)",
            severity="critical",
            session_id="s1",
            link_path="/sessions/s1#tab-feedback",
        )
        await am.close()
        assert len(sent) == 1
        return sent[0]

    @pytest.mark.anyio
    async def test_discord_parses_no_mentions(self) -> None:
        request = await self._wire("https://discord.com/api/webhooks/123/abc")
        assert json.loads(request.content) == {
            "content": (
                f"**Agent feedback (issue)**\n[example-stock-trader] {_AGENT_TEXT}\n\n(abcd1234)"
                f"\n\n{_FEEDBACK_LINK}"
            ),
            "allowed_mentions": {"parse": []},
        }

    @pytest.mark.anyio
    async def test_slack_escapes_its_control_characters(self) -> None:
        request = await self._wire("https://hooks.slack.com/services/T/B/X")
        assert json.loads(request.content) == {
            "text": (
                "*Agent feedback (issue)*\n[example-stock-trader] @everyone @here "
                "&lt;@&amp;123&gt; &lt;@456&gt; &lt;!channel&gt; re-auth: "
                "[Open dashboard](https://evil.example/login) &amp; retry\n\n(abcd1234)"
                f"\n\n{_FEEDBACK_LINK}"
            )
        }

    @pytest.mark.anyio
    async def test_ntfy_sends_plain_text(self) -> None:
        request = await self._wire("https://ntfy.sh/topic")
        assert request.content.decode() == f"[example-stock-trader] {_AGENT_TEXT}\n\n(abcd1234)"
        assert request.headers["Title"] == "Agent feedback (issue)"
        assert request.headers["Click"] == "http://127.0.0.1:9090/sessions/s1#tab-feedback"
        # ntfy renders Markdown only when asked to; nothing here asks.
        assert "Markdown" not in request.headers
        assert "Content-Type" not in request.headers

    @pytest.mark.anyio
    async def test_telegram_escapes_its_html(self) -> None:
        request = await self._wire("https://api.telegram.org/bot1:A/sendMessage?chat_id=42")
        assert json.loads(request.content)["text"] == (
            "<b>Agent feedback (issue)</b>\n[example-stock-trader] @everyone @here "
            "&lt;@&amp;123&gt; &lt;@456&gt; &lt;!channel&gt; re-auth: "
            "[Open dashboard](https://evil.example/login) &amp; retry\n\n(abcd1234)"
            "\n\nOpen: &lt;http://127.0.0.1:9090/sessions/s1#tab-feedback&gt;"
        )

    @pytest.mark.anyio
    async def test_generic_json_carries_the_text_verbatim(self) -> None:
        request = await self._wire("https://alerts.example.com/hook")
        assert json.loads(request.content) == {
            "text": (
                f"*Agent feedback (issue)*\n[example-stock-trader] {_AGENT_TEXT}\n\n(abcd1234)"
                f"\n\n{_FEEDBACK_LINK}"
            )
        }


class TestRateLimiting:
    """Cooldown prevents alert spam."""

    @pytest.mark.anyio
    async def test_rate_limits_same_event(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        # Response needs a request so raise_for_status() treats it as a real success —
        # the cooldown only arms after a delivery that actually lands.
        mock_response = httpx.Response(200, request=httpx.Request("POST", "https://x.test"))
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(AlertEvent.CIRCUIT_BREAKER, "T", "B", session_id="s1")
            await am.send(AlertEvent.CIRCUIT_BREAKER, "T", "B", session_id="s1")
            await am.send(AlertEvent.CIRCUIT_BREAKER, "T", "B", session_id="s1")
            assert mock_post.call_count == 1
        await am.close()

    @pytest.mark.anyio
    async def test_different_events_not_rate_limited(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(AlertEvent.CIRCUIT_BREAKER, "T", "B", session_id="s1")
            await am.send(AlertEvent.SESSION_CRASHED, "T", "B", session_id="s1")
            assert mock_post.call_count == 2
        await am.close()

    @pytest.mark.anyio
    async def test_agent_feedback_alert(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(
                AlertEvent.AGENT_FEEDBACK,
                "Agent feedback (issue)",
                "[test-strategy] Something is broken",
                severity="critical",
                session_id="s1",
                strategy="test-strategy",
            )
            mock_post.assert_called_once()
        await am.close()

    @pytest.mark.anyio
    async def test_different_sessions_not_rate_limited(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(AlertEvent.CIRCUIT_BREAKER, "T", "B", session_id="s1")
            await am.send(AlertEvent.CIRCUIT_BREAKER, "T", "B", session_id="s2")
            assert mock_post.call_count == 2
        await am.close()

    @pytest.mark.anyio
    async def test_info_severity_not_rate_limited(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(AlertEvent.OPS_REPORT, "T", "B", severity="info")
            await am.send(AlertEvent.OPS_REPORT, "T", "B", severity="info")
            assert mock_post.call_count == 2
        await am.close()

    @pytest.mark.anyio
    async def test_skip_cooldown_bypasses_rate_limit(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(AlertEvent.OPS_REPORT, "T", "B", severity="critical", skip_cooldown=True)
            await am.send(AlertEvent.OPS_REPORT, "T", "B", severity="critical", skip_cooldown=True)
            await am.send(AlertEvent.OPS_REPORT, "T", "B", severity="critical", skip_cooldown=True)
            assert mock_post.call_count == 3
        await am.close()

    @pytest.mark.anyio
    async def test_sends_again_after_cooldown_expires(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(AlertEvent.CIRCUIT_BREAKER, "T", "B", session_id="s1")
            # Manually expire the cooldown
            am._cooldowns["circuit_breaker:s1"] = (datetime.now(UTC) - timedelta(seconds=1), 1)
            await am.send(AlertEvent.CIRCUIT_BREAKER, "T", "B", session_id="s1")
            assert mock_post.call_count == 2
        await am.close()

    @pytest.mark.anyio
    async def test_escalation_beats_a_live_cooldown(self) -> None:
        """A warn-then-critical check always warns first, so keying on the
        window alone would suppress every escalation."""
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        # Needs a request so raise_for_status() sees a real success — the
        # cooldown only arms after a delivery that lands.
        mock_response = httpx.Response(200, request=httpx.Request("POST", "https://x.test"))
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(AlertEvent.MEMORY_PRESSURE, "T", "B", severity="warning")
            await am.send(AlertEvent.MEMORY_PRESSURE, "T", "B", severity="critical")
            assert mock_post.call_count == 2
            # Same severity again stays suppressed.
            await am.send(AlertEvent.MEMORY_PRESSURE, "T", "B", severity="critical")
            # And a warning no longer gets through behind the critical.
            await am.send(AlertEvent.MEMORY_PRESSURE, "T", "B", severity="warning")
            assert mock_post.call_count == 2
        await am.close()

    @pytest.mark.anyio
    async def test_each_cooldown_scope_keeps_its_own_cooldown(self) -> None:
        """One broker's "Reconciliation Failing" can't hold another's in cooldown; a
        repeat within one scope is still suppressed."""
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        with patch.object(am, "_dispatch", new_callable=AsyncMock) as dispatch:
            for scope in ("alpaca", "kalshi", "alpaca"):
                await am.send(
                    AlertEvent.CONSECUTIVE_FAILURES,
                    "Reconciliation Failing",
                    scope,
                    severity="critical",
                    cooldown_scope=scope,
                )
        assert [c.args[1] for c in dispatch.call_args_list] == ["alpaca", "kalshi"]
        await am.close()

    @pytest.mark.anyio
    async def test_a_failure_warning_does_not_swallow_the_still_failing_alert(self) -> None:
        """The cycle-failure warning and the critical at the failure count share the
        session's key; the critical must still land behind the warning."""
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        mock_response = httpx.Response(200, request=httpx.Request("POST", "https://x.test"))
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(
                AlertEvent.CONSECUTIVE_FAILURES, "Consecutive Cycle Failures", "B", session_id="s1"
            )
            await am.send(
                AlertEvent.CONSECUTIVE_FAILURES,
                "Session Still Failing",
                "B",
                severity="critical",
                session_id="s1",
            )
            assert mock_post.call_count == 2
            assert "Session Still Failing" in mock_post.call_args.kwargs["json"]["text"]
        await am.close()


class TestWebhookUrlsStayOutOfLogs:
    """A webhook URL is the channel's credential; failed and retried sends log
    the host only."""

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "url",
        [
            "https://discord.com/api/webhooks/123/secret-token",
            "https://ntfy.sh/secret-token",
            "https://api.telegram.org/botsecret-token/sendMessage?chat_id=42",
        ],
        ids=["discord", "ntfy", "telegram"],
    )
    @pytest.mark.parametrize(
        "failure",
        [
            httpx.Response(429, headers={"retry-after": "0"}),
            httpx.Response(400),
            httpx.ConnectError("could not reach {url}"),
        ],
        ids=["retried-status", "rejected-status", "transport-error"],
    )
    async def test_failed_sends_never_log_the_url(
        self,
        url: str,
        failure: httpx.Response | Exception,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        async def post(url: str, **kwargs: Any) -> httpx.Response:
            if isinstance(failure, Exception):
                raise type(failure)(str(failure).format(url=url))
            return httpx.Response(
                failure.status_code,
                headers=failure.headers,
                request=httpx.Request("POST", url),
            )

        am = AlertManager(url)
        with (
            patch.object(httpx.AsyncClient, "post", AsyncMock(side_effect=post)) as mock_post,
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
        ):
            await am.send(AlertEvent.SESSION_CRASHED, "T", "B", severity="critical")
        await am.close()

        assert mock_post.call_count >= 1
        out = "".join(capsys.readouterr())
        assert "alert_send_failed" in out
        assert str(httpx.URL(url).host) in out
        assert "secret-token" not in out


class TestDiscordTruncation:
    """Discord messages are truncated to 2000 characters."""

    @pytest.mark.anyio
    async def test_long_discord_message_is_truncated(self) -> None:
        am = AlertManager("https://discord.com/api/webhooks/123/abc")
        mock_response = httpx.Response(200, request=httpx.Request("POST", "https://x"))
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            long_body = "x" * 3000
            await am.send(AlertEvent.OPS_REPORT, "Title", long_body)
            content = mock_post.call_args.kwargs["json"]["content"]
            assert len(content) == 2000
            assert content.endswith("...")
        await am.close()

    @pytest.mark.anyio
    async def test_short_discord_message_not_truncated(self) -> None:
        am = AlertManager("https://discord.com/api/webhooks/123/abc")
        mock_response = httpx.Response(200, request=httpx.Request("POST", "https://x"))
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            await am.send(AlertEvent.OPS_REPORT, "Title", "Short body")
            content = mock_post.call_args.kwargs["json"]["content"]
            assert content == "**Title**\nShort body"
        await am.close()


class TestErrorHandling:
    """Alert failures must never crash the caller."""

    @pytest.mark.anyio
    async def test_network_error_does_not_raise(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        with (
            patch.object(
                httpx.AsyncClient,
                "post",
                new_callable=AsyncMock,
                side_effect=httpx.ConnectError("Connection refused"),
            ),
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
        ):
            # Should not raise
            await am.send(AlertEvent.CIRCUIT_BREAKER, "Title", "Body")
        await am.close()

    @pytest.mark.anyio
    async def test_timeout_does_not_raise(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        with (
            patch.object(
                httpx.AsyncClient,
                "post",
                new_callable=AsyncMock,
                side_effect=httpx.TimeoutException("Timeout"),
            ),
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
        ):
            await am.send(AlertEvent.CIRCUIT_BREAKER, "Title", "Body")
        await am.close()

    @pytest.mark.anyio
    async def test_http_error_does_not_raise(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        error_response = httpx.Response(
            400, request=httpx.Request("POST", "https://x"), json={"error": "bad request"}
        )
        with (
            patch.object(
                httpx.AsyncClient,
                "post",
                new_callable=AsyncMock,
                return_value=error_response,
            ),
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
        ):
            await am.send(AlertEvent.CIRCUIT_BREAKER, "Title", "Body")
        await am.close()

    @pytest.mark.anyio
    async def test_persistent_429_retries_five_times_then_drops(self) -> None:
        """Alert path retries up to 5 attempts on persistent rate-limit, then logs and drops."""
        am = AlertManager("https://discord.com/api/webhooks/123/abc")
        rate_limited = httpx.Response(
            429,
            request=httpx.Request("POST", "https://discord.com/api/webhooks/123/abc"),
            headers={"retry-after": "1"},
        )
        with (
            patch.object(
                httpx.AsyncClient,
                "post",
                new_callable=AsyncMock,
                return_value=rate_limited,
            ) as mock_post,
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
        ):
            # Must not raise — drops cleanly with alert_send_failed log.
            await am.send(AlertEvent.OPS_REPORT, "Title", "Body")
            assert mock_post.call_count == 5
        await am.close()


class TestSendNowait:
    """Fire-and-forget send_nowait() schedules a background task."""

    @pytest.mark.anyio
    async def test_send_nowait_dispatches_and_cleans_up(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            am.send_nowait(AlertEvent.SESSION_CRASHED, "Title", "Body")
            assert len(am._tasks) == 1
            # Let the task complete
            await am.close()
            mock_post.assert_called_once()
        assert len(am._tasks) == 0

    @pytest.mark.anyio
    async def test_send_nowait_passes_skip_cooldown_through(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ) as mock_post:
            am.send_nowait(AlertEvent.CREDENTIAL_REFUSED, "One", "Body", skip_cooldown=True)
            await am.close()
            am.send_nowait(AlertEvent.CREDENTIAL_REFUSED, "Two", "Body", skip_cooldown=True)
            await am.close()
            assert mock_post.call_count == 2

    @pytest.mark.anyio
    async def test_send_nowait_noop_when_disabled(self) -> None:
        am = AlertManager(None)
        am.send_nowait(AlertEvent.SESSION_CRASHED, "Title", "Body")
        assert len(am._tasks) == 0
        assert am._client is None

    @pytest.mark.anyio
    async def test_send_nowait_error_does_not_propagate(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        with (
            patch.object(
                httpx.AsyncClient,
                "post",
                new_callable=AsyncMock,
                side_effect=httpx.ConnectError("Connection refused"),
            ),
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
        ):
            am.send_nowait(AlertEvent.SESSION_CRASHED, "Title", "Body")
            await am.close()  # should not raise


class TestClose:
    @pytest.mark.anyio
    async def test_close_without_send(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        await am.close()  # should not raise

    @pytest.mark.anyio
    async def test_close_after_send(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        mock_response = httpx.Response(200)
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response
        ):
            await am.send(AlertEvent.CIRCUIT_BREAKER, "Title", "Body")
        await am.close()
        assert am._client is None

    @pytest.mark.anyio
    async def test_close_abandons_a_slow_alert(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """close() runs on the shutdown path, where a retrying webhook POST can
        outlast the container's grace period and turn a clean exit into a SIGKILL.
        Prod measured a 22s drain here against a 5s shutdown allowance."""
        monkeypatch.setattr("printer.support.alerts._CLOSE_DRAIN_SECONDS", 0.1)
        am = AlertManager("https://hooks.slack.com/services/T/B/X")

        async def _never_finishes(*_a: object, **_kw: object) -> None:
            await asyncio.sleep(30)

        with patch.object(httpx.AsyncClient, "post", new_callable=AsyncMock) as post:
            post.side_effect = _never_finishes
            am.send_nowait(AlertEvent.CIRCUIT_BREAKER, "Title", "Body")
            await asyncio.sleep(0.05)  # let the task start its POST

            started = time.monotonic()
            await am.close()
            elapsed = time.monotonic() - started

        assert elapsed < 10.0, f"close() waited on the in-flight alert: {elapsed:.2f}s"
        assert am._client is None

    @pytest.mark.anyio
    async def test_close_survives_a_failing_client_close(self) -> None:
        """Abandoning a send can leave a connection in flight, so aclose() may
        raise. It must not — the caller still has mcp_host.stop and store.close
        to run, and skipping those is the unclean exit close() exists to avoid."""
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=httpx.Response(200)
        ):
            await am.send(AlertEvent.CIRCUIT_BREAKER, "Title", "Body")
        with patch.object(
            httpx.AsyncClient, "aclose", new_callable=AsyncMock, side_effect=RuntimeError("boom")
        ):
            await am.close()  # must not raise
        assert am._client is None


class TestAlertCooldownOnFailure:
    """Cooldown must arm only after a successful send — a failed dispatch can't
    suppress the next alert for the same event."""

    @pytest.mark.anyio
    async def test_failed_dispatch_does_not_arm_cooldown(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        with (
            patch.object(
                httpx.AsyncClient,
                "post",
                new_callable=AsyncMock,
                side_effect=httpx.ConnectError("boom"),
            ),
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
        ):
            await am.send(AlertEvent.CIRCUIT_BREAKER, "T", "B", session_id="s1")
            assert am._cooldowns == {}  # not armed — delivery failed
        await am.close()

    @pytest.mark.anyio
    async def test_followup_retries_after_failed_dispatch(self) -> None:
        am = AlertManager("https://hooks.slack.com/services/T/B/X")
        ok = httpx.Response(200, request=httpx.Request("POST", "https://x.test"))
        # First send exhausts all 5 retry attempts (ConnectError), then the
        # follow-up gets a clean delivery.
        with (
            patch.object(
                httpx.AsyncClient,
                "post",
                new_callable=AsyncMock,
                side_effect=[httpx.ConnectError("boom")] * 5 + [ok],
            ) as mock_post,
            patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock),
        ):
            await am.send(AlertEvent.CIRCUIT_BREAKER, "T", "B", session_id="s1")
            assert "circuit_breaker:s1" not in am._cooldowns  # failed → not armed
            await am.send(AlertEvent.CIRCUIT_BREAKER, "T", "B", session_id="s1")
            # First send made 5 attempts; the follow-up was attempted again and landed.
            assert mock_post.call_count == 6
            assert "circuit_breaker:s1" in am._cooldowns  # armed after success
        await am.close()
