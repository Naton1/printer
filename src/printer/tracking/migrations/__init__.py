"""Database migration registry."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Migration:
    """A single schema migration."""

    version: int
    description: str
    sql: str


def get_migrations() -> Sequence[Migration]:
    """Return all migrations in version order, discovered automatically."""
    import importlib
    import re
    from pathlib import Path

    pattern = re.compile(r"^m(\d{4})_.+\.py$")
    pkg_dir = Path(__file__).parent
    migrations: list[Migration] = []

    for path in pkg_dir.iterdir():
        match = pattern.match(path.name)
        if not match:
            continue

        file_version = int(match.group(1))
        module_name = path.stem
        module = importlib.import_module(f"{__name__}.{module_name}")

        if not hasattr(module, "migration"):
            msg = f"Migration module {module_name} has no 'migration' attribute"
            raise ValueError(msg)

        obj = module.migration
        if not isinstance(obj, Migration):
            msg = f"Migration module {module_name}.migration is {type(obj).__name__}, not Migration"
            raise TypeError(msg)

        if obj.version != file_version:
            msg = (
                f"Migration module {module_name} has version {obj.version} "
                f"but filename implies version {file_version}"
            )
            raise ValueError(msg)

        migrations.append(obj)

    migrations.sort(key=lambda m: m.version)
    return migrations
