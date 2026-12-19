"""Login / logout routes."""

from pathlib import Path
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from starlette.responses import JSONResponse, Response

from printer.config import Settings
from printer.dashboard.auth import (
    TooManyAttemptsError,
    clear_session_cookie,
    client_address,
    create_session_cookie,
    is_secure_request,
)
from printer.dashboard.deps import dashboard_state, get_settings, get_store
from printer.dashboard.routes._data import get_templates
from printer.tracking.store import TrackingStore

logger = structlog.get_logger()

router = APIRouter()


_FAVICON_PATH = Path(__file__).resolve().parent.parent / "static" / "img" / "favicon.png"


@router.get("/favicon.ico", include_in_schema=False)
async def favicon() -> FileResponse:
    """Site-level icon fallback for browsers that skip the inline SVG favicon
    (Safari) and for surfaces that request /favicon.ico directly."""
    return FileResponse(
        _FAVICON_PATH,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/manifest.webmanifest", include_in_schema=False)
async def manifest(request: Request) -> Response:
    """Web app manifest for a home-screen install. Public: browsers fetch it
    without cookies. Rendered so its icons get the static cache-busting URLs."""
    return get_templates(request).TemplateResponse(
        request,
        "manifest.webmanifest",
        {},
        media_type="application/manifest+json",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/healthz")
async def healthz(
    store: Annotated[TrackingStore, Depends(get_store)],
) -> Response:
    """Liveness + readiness check. Verifies DB connectivity."""
    try:
        await store.ping()
    except Exception:
        return JSONResponse({"status": "unhealthy", "reason": "db"}, status_code=503)
    return JSONResponse({"status": "ok"})


@router.get("/login", response_class=HTMLResponse)
async def login_page(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> Response:
    """Render the login page; with no password configured there is nothing to log into."""
    if not settings.has_password:
        return RedirectResponse("/", status_code=302)
    return get_templates(request).TemplateResponse(request, "login.html", {"error": None})


@router.post("/login", response_class=HTMLResponse)
async def login_submit(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> Response:
    """Validate password and set session cookie."""
    if not settings.has_password:
        return RedirectResponse("/", status_code=302)
    password_hash: str = request.state.auth_password_hash
    form = await request.form()
    password = str(form.get("password", ""))
    remote = client_address(request)

    try:
        limiter = dashboard_state(request.app).login_limiter
        valid = await limiter.verify(remote, password, password_hash)
    except TooManyAttemptsError as e:
        logger.warning("login_rate_limited", remote=remote, wait=f"{e.wait:.0f}s")
        return get_templates(request).TemplateResponse(
            request, "login.html", {"error": str(e)}, status_code=429
        )
    if not valid:
        logger.warning("login_failed", remote=remote)
        return get_templates(request).TemplateResponse(
            request,
            "login.html",
            {"error": "Invalid password"},
            status_code=401,
        )

    response = RedirectResponse("/", status_code=302)
    auth_secret: str = request.state.auth_secret
    is_secure = is_secure_request(request)
    create_session_cookie(response, auth_secret, secure=is_secure)
    logger.info("login_success", remote=remote)
    return response


@router.post("/api/auth/session")
async def create_api_session(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> Response:
    """Exchange Bearer auth for a session cookie (for Playwright/programmatic browser access)."""
    if not settings.has_password:
        return JSONResponse({"status": "ok"})  # no auth configured — no cookie needed
    auth_secret: str = request.state.auth_secret
    is_secure = is_secure_request(request)
    response = JSONResponse({"status": "ok"})
    create_session_cookie(response, auth_secret, secure=is_secure)
    return response


@router.post("/logout")
async def logout() -> Response:
    """Clear session and redirect to login."""
    response = Response(status_code=200)
    response.headers["HX-Redirect"] = "/login"
    clear_session_cookie(response)
    return response
