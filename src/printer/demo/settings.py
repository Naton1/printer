"""The settings the demo seeds and serves with."""

from typing import Literal

from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from printer.config import Settings
from printer.support.types import KalshiVenue


class DemoSettings(Settings):
    """Settings read from nothing: no .env, no environment, so no key or password,
    and the defaults every fresh install has."""

    # The sources below already drop the file; this keeps it from being opened.
    model_config = SettingsConfigDict(env_file=None)

    # The simulated venue needs no keys, so it would show the demo a configured broker.
    kalshi_paper_venue: Literal[KalshiVenue.DEMO, KalshiVenue.SIMULATED] = KalshiVenue.DEMO

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)
