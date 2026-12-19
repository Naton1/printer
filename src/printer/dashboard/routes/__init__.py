"""Dashboard route package — combines all sub-routers into a single router."""

from fastapi import APIRouter

from printer.dashboard.routes.api import router as api_router
from printer.dashboard.routes.auth_routes import router as auth_router
from printer.dashboard.routes.charts import router as charts_router
from printer.dashboard.routes.control import router as control_router
from printer.dashboard.routes.exports import router as exports_router
from printer.dashboard.routes.pages import router as pages_router
from printer.dashboard.routes.partials import router as partials_router
from printer.dashboard.routes.sse import router as sse_router

router = APIRouter()
router.include_router(auth_router)
router.include_router(api_router)
router.include_router(pages_router)
router.include_router(partials_router)
router.include_router(sse_router)
router.include_router(control_router)
router.include_router(charts_router)
router.include_router(exports_router)
