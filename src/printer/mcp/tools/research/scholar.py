"""Scholarly paper search via Semantic Scholar."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

import httpx
import structlog
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import BaseModel, Field

from printer.config import RESEARCH_TOOL_TAG, Settings
from printer.mcp.auth import MARKET_READ, tool_spec
from printer.mcp.state import get_lifespan_resources, require_resource
from printer.support.retry import AsyncHttpClient, is_retryable_http_no_timeout, retry_async

logger = structlog.get_logger()

_S2_BASE = "https://api.semanticscholar.org"
_S2_SEARCH_PATH = "/graph/v1/paper/search"
_S2_FIELDS = "title,authors.name,year,abstract,citationCount,venue,externalIds,openAccessPdf"

_HTTPX_TIMEOUT = httpx.Timeout(connect=5.0, read=15.0, write=5.0, pool=5.0)
_MAX_LIMIT = 25
# Over-fetch for citation re-sort. /paper/search caps at 100 — pull the BM25 top
# and re-rank by cites so canonical papers surface within the topic-relevant set.
_OVERFETCH_FOR_CITATIONS = 100

SortBy = Literal["relevance", "citations"]


class Paper(BaseModel):
    title: str
    authors: list[str]
    year: int | None
    abstract: str | None
    citation_count: int | None
    venue: str | None
    url: str


class PaperSearchResults(BaseModel):
    """Papers matching a search, best match first."""

    papers: list[Paper]
    count: int


class ScholarClient(AsyncHttpClient):
    """Searches Semantic Scholar's Academic Graph."""

    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.semantic_scholar_api_key.get_secret_value()
        self._http = httpx.AsyncClient(timeout=_HTTPX_TIMEOUT, follow_redirects=True)
        self._log = logger.bind(component="scholar_client")

    async def search(
        self, query: str, *, year_min: int | None, limit: int, sort_by: SortBy = "relevance"
    ) -> list[Paper]:
        clamped = max(1, min(limit, _MAX_LIMIT))
        # For citations sort, over-fetch the BM25-ranked top-100 and re-rank
        # client-side. The bulk endpoint's keyword AND-default lets famous
        # off-topic papers dominate cite-sorted results, so we stick with the
        # relevance endpoint and resort within the topic-relevant set.
        fetch_limit = _OVERFETCH_FOR_CITATIONS if sort_by == "citations" else clamped
        params: dict[str, str] = {
            "query": query,
            "limit": str(fetch_limit),
            "fields": _S2_FIELDS,
        }
        if year_min is not None:
            # Checked here, not in the schema: a limit there would change with the date.
            if year_min > datetime.now(UTC).year + 1:
                raise ToolError(f"year_min {year_min} is in the future")
            params["year"] = f"{year_min}-"

        headers = {"x-api-key": self._api_key}

        async def _request() -> httpx.Response:
            resp = await self._http.get(
                f"{_S2_BASE}{_S2_SEARCH_PATH}", params=params, headers=headers
            )
            # Fail fast on 429 — retry budget would risk the 60s MCP timeout.
            if resp.status_code == 429:
                raise ToolError("Semantic Scholar rate-limited — try again in a few seconds")
            resp.raise_for_status()
            return resp

        try:
            resp = await retry_async(
                _request,
                is_retryable=is_retryable_http_no_timeout,
                event_name="s2_retry",
            )
        except httpx.HTTPStatusError as e:
            raise ToolError(
                f"Semantic Scholar request failed: HTTP {e.response.status_code}"
            ) from e
        except (httpx.TimeoutException, httpx.NetworkError) as e:
            raise ToolError(f"Semantic Scholar request failed: {e}") from e

        payload = resp.json()
        items = [item for item in payload.get("data", []) if item.get("title")]
        if sort_by == "citations":
            items.sort(key=lambda p: p.get("citationCount") or 0, reverse=True)
        return [_parse_paper(item) for item in items[:clamped]]


def _parse_paper(item: dict[str, Any]) -> Paper:
    authors_raw = item.get("authors") or []
    authors = [a.get("name", "") for a in authors_raw if a.get("name")]
    external_ids = item.get("externalIds") or {}
    paper_id = item.get("paperId") or external_ids.get("DOI") or external_ids.get("ArXiv")
    open_access = item.get("openAccessPdf") or {}
    url = open_access.get("url") or (
        f"https://www.semanticscholar.org/paper/{paper_id}" if paper_id else ""
    )
    return Paper(
        title=item.get("title", ""),
        authors=authors,
        year=item.get("year"),
        abstract=item.get("abstract"),
        citation_count=item.get("citationCount"),
        venue=item.get("venue") or None,
        url=url,
    )


def _get_scholar(ctx: Context) -> ScholarClient:
    return require_resource(get_lifespan_resources(ctx).scholar, "Scholar client")


@tool_spec(MARKET_READ, tags=RESEARCH_TOOL_TAG, requires=lambda s: s.has_semantic_scholar)
async def search_papers(
    query: Annotated[
        str,
        Field(
            description="Search query (free text). E.g. 'volatility risk premium', "
            "'momentum factor crashes', 'binary option mispricing'. Matched against "
            "title and abstract via BM25. Avoid hyphenated terms — write 'out of the "
            "money' not 'out-of-the-money' (Semantic Scholar drops hyphenated tokens). "
            "Multi-word queries narrow results — single common words ('momentum') may "
            "return cross-domain results; add a finance discriminator ('momentum factor')."
        ),
    ],
    ctx: Context,
    year_min: Annotated[
        int | None,
        Field(
            description="Optional earliest publication year (inclusive). E.g. 2015 "
            "to exclude older results. Omit for no year filter.",
            ge=1900,
        ),
    ] = None,
    limit: Annotated[
        int,
        Field(
            description="Max number of papers to return (1-25, default 10).",
            ge=1,
            le=_MAX_LIMIT,
        ),
    ] = 10,
    sort_by: Annotated[
        SortBy,
        Field(
            description="'relevance' (default) ranks by text-match + recency — best for "
            "specific questions. 'citations' ranks by citation count — best for surveying "
            "an established literature where you want canonical foundational papers."
        ),
    ] = "relevance",
) -> PaperSearchResults:
    """Search peer-reviewed and preprint research papers via Semantic Scholar.

    Indexes journals (J. Finance, RFS, JFE, etc.), arXiv preprints, NBER working
    papers, and SSRN-via-DOI. Useful for finding empirical evidence on a strategy,
    market mechanism, or research claim — academic literature beyond what general
    web search surfaces. Returns title, authors, year, abstract, citation count,
    venue, and URL.

    Not useful for breaking news, prices, or anything published in the last
    24 hours — paper indexing lags by 1-7 days.
    """
    client = _get_scholar(ctx)
    papers = await client.search(query, year_min=year_min, limit=limit, sort_by=sort_by)
    return PaperSearchResults(papers=papers, count=len(papers))


SCHOLAR_TOOLS: tuple[Callable[..., Any], ...] = (search_papers,)
