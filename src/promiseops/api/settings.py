"""Environment-driven service settings."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from promiseops.contracts import instant
from promiseops.db import normalize_database_url

DEFAULT_RELEASE_DIR = "/opt/promiseops/release"


@dataclass(frozen=True)
class Settings:
    database_url: str | None = field(default=None, repr=False)
    api_key: str | None = field(default=None, repr=False)
    release_dir: Path = Path(DEFAULT_RELEASE_DIR)
    as_of: datetime | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> "Settings":
        url = environ.get("PROMISEOPS_DATABASE_URL") or None
        raw_as_of = environ.get("PROMISEOPS_AS_OF") or None
        as_of = None
        if raw_as_of:
            try:
                as_of = instant(raw_as_of)
            except ValueError as exc:
                raise ValueError(f"PROMISEOPS_AS_OF must be an ISO timestamp with timezone: {exc}") from exc
        return cls(
            database_url=normalize_database_url(url) if url else None,
            api_key=environ.get("PROMISEOPS_API_KEY") or None,
            release_dir=Path(environ.get("PROMISEOPS_RELEASE_DIR") or DEFAULT_RELEASE_DIR),
            as_of=as_of,
        )

    def current_as_of(self) -> datetime:
        return self.as_of or datetime.now(UTC)
