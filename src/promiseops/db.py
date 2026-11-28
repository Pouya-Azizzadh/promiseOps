"""Database URL handling shared by the API and the worker."""

from sqlalchemy.engine import URL, make_url


def normalize_url(url: str | URL) -> URL:
    """Map plain postgres/postgresql URLs to the psycopg 3 driver; other drivers are untouched."""
    parsed = make_url(url)
    if parsed.drivername in ("postgres", "postgresql"):
        parsed = parsed.set(drivername="postgresql+psycopg")
    return parsed


def normalize_database_url(url: str) -> str:
    """String form of normalize_url; the password is kept so the result can be passed to create_engine."""
    return normalize_url(url).render_as_string(hide_password=False)
