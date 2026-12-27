"""Run one trial: serve the arm's MCP tools, rebuild the role's input, run the role."""

import asyncio
import functools
import sys
from contextlib import AsyncExitStack
from pathlib import Path

import structlog
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from evals.sandbox import require_checkout
from evals.sandbox.access import child_openai_auth
from evals.sandbox.roles import ROLES, TrialContext
from evals.sandbox.spec import TrialOutput, TrialSpec
from printer.config import Settings, effective_risk_limits
from printer.core.strategy import load_strategy
from printer.harnesses.base import create_harness, load_harness_credentials
from printer.mcp.host import McpHost
from printer.mcp.serve import bind_loopback, serving
from printer.support.documents import DocumentConverter
from printer.support.logging import configure_logging
from printer.tracking.store import TrackingStore

# Broker credentials that authenticate nowhere: the real adapters exist, so tools
# resolve market state exactly as in prod, and no account is reachable. Keeping
# a trial off the network is its executor's job.
_INERT_KEY = "trial-inert"


@functools.cache
def _inert_private_key() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


def trial_settings(spec: TrialSpec) -> Settings:
    """Settings from the process environment only, in the replayed run's trading
    mode, with inert broker credentials. Tools stay as prod configures them: the
    provider's own web search is offered, as prod offers it (a trial that uses it
    reads the web after the situation, which its record counts), and so is a
    review's page fetch, which its executor's network block refuses."""
    return Settings(
        _env_file=None,
        trading_mode=spec.trading_mode,
        alpaca_api_key=_INERT_KEY,
        alpaca_secret_key=_INERT_KEY,
        kalshi_api_key_id=_INERT_KEY,
        kalshi_private_key=_inert_private_key(),
        # The simulated venue takes no keys: it would answer from an account of its own.
        kalshi_paper_venue="demo",
    )


async def run_trial(spec: TrialSpec) -> TrialOutput:
    """Serve *spec*'s MCP tools on its store over loopback and run its role there."""
    log = structlog.get_logger().bind(component="trial", role=spec.role.value)
    settings = trial_settings(spec)
    strategy = load_strategy(
        spec.strategy, trading_mode=settings.trading_mode, strategies_dir=spec.strategies
    )
    async with AsyncExitStack() as stack:
        store = await stack.enter_async_context(
            await TrackingStore.create(db_path=spec.store, build_sha=settings.build_sha)
        )
        credentials = load_harness_credentials(settings)
        openai_auth = child_openai_auth(settings)
        stack.push_async_callback(openai_auth.aclose)
        host = McpHost(
            settings,
            store,
            credentials=credentials,
            openai_auth=openai_auth,
            documents=DocumentConverter(settings),
        )
        sock = bind_loopback()
        mcp_http_url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        await host.start(mcp_http_url=mcp_http_url)
        stack.push_async_callback(host.stop)
        await stack.enter_async_context(serving(host.http_app, sock))
        harness = create_harness(
            spec.model.harness,
            spec.model.model,
            spec.model.effort,
            background_tasks=host.background_tasks,
            credentials=credentials,
            native_web_search=settings.native_web_search,
            claude_api_key=settings.anthropic_api_key,
            openai_auth=openai_auth,
        )
        stack.push_async_callback(harness.aclose)
        output = await ROLES[spec.role](
            TrialContext(
                spec,
                settings,
                strategy,
                effective_risk_limits(settings, strategy),
                store,
                harness,
                host.registry,
                mcp_http_url,
                log,
            )
        )
        signed_in = harness.credentials
        state = signed_in.status().state if signed_in is not None else "available"
        if state == "available":
            return output
        return output.model_copy(update={"sign_in_down": state})


def main(root: Path, spec: Path, output: Path) -> None:
    """Run the trial *spec* describes with the code of the checkout at *root*, and
    write its outcome to *output*."""
    require_checkout(root)
    configure_logging(file=False)
    outcome = asyncio.run(run_trial(TrialSpec.model_validate_json(spec.read_text())))
    output.write_text(outcome.model_dump_json())


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:4]))
