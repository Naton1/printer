"""Print the database schema at this checkout's migration head.

Dumps every table and view as ``name(col type, ...)`` plus a footer of query
gotchas, so investigations don't have to guess column or table names. Builds it
in an in-memory database, so no real one is migrated or touched; a database
running an older build may be a migration or two behind.

Usage:
    uv run s db_schema
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from printer.support.logging import configure_logging
from printer.tracking.store import TrackingStore


async def main() -> None:
    async with await TrackingStore.create(Path(":memory:")) as store:
        print(await store.get_schema_summary())


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    # Stdout carries only the schema; building it replays every migration.
    configure_logging(stderr=True, file=False)
    logging.getLogger().setLevel(logging.WARNING)
    asyncio.run(main())
