"""The custom harness's auth in a child, from the login its executor hands over."""

import os

from printer.config import Settings
from printer.harnesses.custom.openai_auth import OpenAIAuth, load_openai_auth

# Set beside the key when the key is this machine's ChatGPT plan access token.
PLAN_TOKEN_ENV = "PRINTER_EVAL_PLAN_TOKEN"


def child_openai_auth(settings: Settings) -> OpenAIAuth:
    """The auth the environment selects. A plan's access token signs as an API key
    does, and its requests take the plan route's shape."""
    auth = load_openai_auth(settings)
    if os.environ.get(PLAN_TOKEN_ENV):
        auth.namespaced_tools = True
    return auth
