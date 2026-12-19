"""One judge call in a child process: a one-shot completion of a request file's
prompt, its reply written to a response file."""

import asyncio
import json
import sys
from pathlib import Path

from evals.sandbox import require_checkout
from evals.sandbox.access import child_openai_auth
from evals.sandbox.spec import ArmModel
from printer.config import Settings
from printer.harnesses.base import create_harness, load_harness_credentials
from printer.support.sandbox import Spawn


async def complete(request: Path, response: Path) -> None:
    fields = json.loads(request.read_text())
    model = ArmModel.model_validate(fields["model"])
    # The environment the executor hands over; no .env file is read.
    settings = Settings(_env_file=None)
    openai_auth = child_openai_auth(settings)
    harness = create_harness(
        model.harness,
        model.model,
        model.effort,
        credentials=load_harness_credentials(settings),
        native_web_search=False,
        claude_api_key=settings.anthropic_api_key,
        openai_auth=openai_auth,
    )
    try:
        # Evals never run in the container, so nothing here is confined.
        spawn = Spawn(confined=False)
        result = await harness.complete(fields["prompt"], spawn=spawn, timeout=fields["timeout"])
    finally:
        await harness.aclose()
        await openai_auth.aclose()
    response.write_text(result.text)


def main(root: Path, request: Path, response: Path) -> None:
    require_checkout(root)
    asyncio.run(complete(request, response))


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:4]))
