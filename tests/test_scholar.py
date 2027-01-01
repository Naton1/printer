"""Tests for the Semantic Scholar paper search MCP tool."""

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from fastmcp.exceptions import ToolError
from pydantic import SecretStr

from printer.config import Settings
from printer.mcp.tools.research.scholar import (
    Paper,
    ScholarClient,
    _parse_paper,
)
from tests.helpers import mock_response


@pytest.fixture
def settings_with_key() -> Settings:
    return Settings(semantic_scholar_api_key=SecretStr("test-s2-key"))


_SAMPLE_S2_PAPER: dict[str, Any] = {
    "paperId": "abc123",
    "title": "The Volatility Risk Premium Embedded in Currency Options",
    "authors": [{"name": "Pedro Santa-Clara"}, {"name": "Shu Yan"}],
    "year": 2008,
    "abstract": "We document large risk premia in currency options...",
    "citationCount": 482,
    "venue": "Journal of Financial and Quantitative Analysis",
    "externalIds": {"DOI": "10.1017/S0022109000004671", "ArXiv": None},
    "openAccessPdf": {"url": "https://example.com/paper.pdf"},
}


_SAMPLE_S2_RESPONSE: dict[str, Any] = {
    "total": 1,
    "offset": 0,
    "data": [_SAMPLE_S2_PAPER],
}


# ── Parser tests ──────────────────────────────────────────────────────────


class TestParsePaper:
    def test_basic(self) -> None:
        paper = _parse_paper(_SAMPLE_S2_PAPER)
        assert paper.title == "The Volatility Risk Premium Embedded in Currency Options"
        assert paper.authors == ["Pedro Santa-Clara", "Shu Yan"]
        assert paper.year == 2008
        assert paper.citation_count == 482
        assert paper.venue == "Journal of Financial and Quantitative Analysis"
        assert paper.url == "https://example.com/paper.pdf"

    def test_falls_back_to_s2_url_when_no_pdf(self) -> None:
        item = {**_SAMPLE_S2_PAPER, "openAccessPdf": None}
        paper = _parse_paper(item)
        assert paper.url == "https://www.semanticscholar.org/paper/abc123"

    def test_handles_missing_fields(self) -> None:
        paper = _parse_paper({"title": "Sparse paper"})
        assert paper.title == "Sparse paper"
        assert paper.authors == []
        assert paper.year is None
        assert paper.citation_count is None
        assert paper.venue is None

    def test_filters_authors_without_names(self) -> None:
        item = {**_SAMPLE_S2_PAPER, "authors": [{"name": "Real Author"}, {}, {"name": ""}]}
        paper = _parse_paper(item)
        assert paper.authors == ["Real Author"]


# ── Client tests ──────────────────────────────────────────────────────────


class TestScholarClient:
    @pytest.fixture(autouse=True)
    def _no_retry_backoff(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("printer.support.retry.asyncio.sleep", AsyncMock(return_value=None))

    @pytest.fixture
    def http(self) -> AsyncMock:
        return AsyncMock(spec=httpx.AsyncClient)

    @pytest.fixture
    def client(self, settings_with_key: Settings, http: AsyncMock) -> ScholarClient:
        c = ScholarClient(settings_with_key)
        c._http = http  # type: ignore[assignment]
        return c

    async def test_search_returns_papers(self, client: ScholarClient, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, _SAMPLE_S2_RESPONSE)

        papers = await client.search("volatility risk premium", year_min=None, limit=10)

        assert len(papers) == 1
        assert isinstance(papers[0], Paper)
        assert papers[0].citation_count == 482

    async def test_sends_api_key_header(self, client: ScholarClient, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, _SAMPLE_S2_RESPONSE)

        await client.search("test", year_min=None, limit=10)

        call_kwargs = http.get.call_args.kwargs
        assert call_kwargs["headers"]["x-api-key"] == "test-s2-key"

    async def test_year_min_passed_as_open_range(
        self, client: ScholarClient, http: AsyncMock
    ) -> None:
        http.get.return_value = mock_response(200, _SAMPLE_S2_RESPONSE)

        await client.search("test", year_min=2015, limit=10)

        params = http.get.call_args.kwargs["params"]
        assert params["year"] == "2015-"

    async def test_a_year_in_the_future_is_refused_before_any_request(
        self, client: ScholarClient, http: AsyncMock
    ) -> None:
        http.get.return_value = mock_response(200, _SAMPLE_S2_RESPONSE)
        next_year = datetime.now(UTC).year + 1

        await client.search("test", year_min=next_year, limit=10)
        assert http.get.call_args.kwargs["params"]["year"] == f"{next_year}-"

        http.get.reset_mock()
        with pytest.raises(ToolError, match=f"year_min {next_year + 1} is in the future"):
            await client.search("test", year_min=next_year + 1, limit=10)
        http.get.assert_not_called()

    async def test_relevance_uses_search_endpoint_with_user_limit(
        self, client: ScholarClient, http: AsyncMock
    ) -> None:
        http.get.return_value = mock_response(200, _SAMPLE_S2_RESPONSE)

        await client.search("test", year_min=None, limit=10)

        url = http.get.call_args.args[0]
        params = http.get.call_args.kwargs["params"]
        assert url.endswith("/paper/search")
        assert params["limit"] == "10"
        assert params["query"] == "test"

    async def test_citations_overfetches_then_resorts_client_side(
        self, client: ScholarClient, http: AsyncMock
    ) -> None:
        # Build a response in BM25 (not citation) order: low/high/medium.
        papers = [
            {**_SAMPLE_S2_PAPER, "paperId": "low", "citationCount": 5},
            {**_SAMPLE_S2_PAPER, "paperId": "high", "citationCount": 9999},
            {**_SAMPLE_S2_PAPER, "paperId": "mid", "citationCount": 100},
        ]
        http.get.return_value = mock_response(200, {"data": papers})

        results = await client.search("topic", year_min=None, limit=3, sort_by="citations")

        params = http.get.call_args.kwargs["params"]
        # Same endpoint as relevance; just over-fetched and re-sorted.
        assert http.get.call_args.args[0].endswith("/paper/search")
        assert params["limit"] == "100"
        # Client-side resort puts highest citations first.
        assert [p.citation_count for p in results] == [9999, 100, 5]

    async def test_citations_slices_to_user_limit(
        self, client: ScholarClient, http: AsyncMock
    ) -> None:
        papers = [{**_SAMPLE_S2_PAPER, "paperId": f"p{i}", "citationCount": i} for i in range(50)]
        http.get.return_value = mock_response(200, {"data": papers})

        results = await client.search("topic", year_min=None, limit=5, sort_by="citations")

        assert len(results) == 5
        # Sliced top 5 by citation count desc.
        assert [p.citation_count for p in results] == [49, 48, 47, 46, 45]

    async def test_papers_with_null_citations_sort_to_bottom(
        self, client: ScholarClient, http: AsyncMock
    ) -> None:
        papers = [
            {**_SAMPLE_S2_PAPER, "paperId": "null", "citationCount": None},
            {**_SAMPLE_S2_PAPER, "paperId": "low", "citationCount": 1},
        ]
        http.get.return_value = mock_response(200, {"data": papers})

        results = await client.search("topic", year_min=None, limit=2, sort_by="citations")

        assert results[0].citation_count == 1
        assert results[1].citation_count is None

    async def test_no_year_param_when_year_min_none(
        self, client: ScholarClient, http: AsyncMock
    ) -> None:
        http.get.return_value = mock_response(200, _SAMPLE_S2_RESPONSE)

        await client.search("test", year_min=None, limit=10)

        params = http.get.call_args.kwargs["params"]
        assert "year" not in params

    async def test_limit_clamps_to_max(self, client: ScholarClient, http: AsyncMock) -> None:
        http.get.return_value = mock_response(200, _SAMPLE_S2_RESPONSE)

        await client.search("test", year_min=None, limit=999)

        params = http.get.call_args.kwargs["params"]
        assert params["limit"] == "25"

    async def test_429_raises_rate_limit_tool_error(
        self, client: ScholarClient, http: AsyncMock
    ) -> None:
        http.get.return_value = mock_response(429, {"message": "Too Many Requests"})

        with pytest.raises(ToolError, match="rate-limited"):
            await client.search("test", year_min=None, limit=10)

    async def test_500_raises_tool_error(self, client: ScholarClient, http: AsyncMock) -> None:
        http.get.return_value = mock_response(500, {"error": "boom"})

        with pytest.raises(ToolError, match="HTTP 500"):
            await client.search("test", year_min=None, limit=10)

    async def test_skips_results_without_title(
        self, client: ScholarClient, http: AsyncMock
    ) -> None:
        payload = {"data": [{"paperId": "1"}, _SAMPLE_S2_PAPER]}
        http.get.return_value = mock_response(200, payload)

        papers = await client.search("test", year_min=None, limit=10)
        assert len(papers) == 1

    async def test_timeout_raises_tool_error(self, client: ScholarClient, http: AsyncMock) -> None:
        http.get.side_effect = httpx.ReadTimeout("slow")

        with pytest.raises(ToolError, match="Semantic Scholar request failed"):
            await client.search("test", year_min=None, limit=10)

    async def test_network_error_raises_tool_error(
        self, client: ScholarClient, http: AsyncMock
    ) -> None:
        http.get.side_effect = httpx.ConnectError("boom")

        with pytest.raises(ToolError, match="Semantic Scholar request failed"):
            await client.search("test", year_min=None, limit=10)
