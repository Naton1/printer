"""Telegram Bot API webhook URLs."""

from urllib.parse import parse_qsl, urlparse


def telegram_params(url: str) -> dict[str, str] | None:
    """The sendMessage parameters a Telegram Bot API webhook URL carries in its
    query, or None for a URL that isn't Telegram's.

    Raises ValueError for a Telegram URL that isn't a ``sendMessage`` call with a
    ``chat_id``. The message never quotes the URL: it holds the bot token.
    """
    parsed = urlparse(url)
    if parsed.hostname != "api.telegram.org":
        return None
    params = dict(parse_qsl(parsed.query))
    # Telegram matches method names case-insensitively.
    if not parsed.path.lower().endswith("/sendmessage") or not params.get("chat_id"):
        raise ValueError(
            "ALERT_WEBHOOK_URL for Telegram is a bot's sendMessage URL with the chat to "
            "post in: https://api.telegram.org/bot<token>/sendMessage?chat_id=<chat id>"
        )
    return params
