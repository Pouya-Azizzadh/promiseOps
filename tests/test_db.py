import pytest

from promiseops.db import normalize_database_url, normalize_url


@pytest.mark.parametrize("scheme", ["postgres", "postgresql"])
def test_plain_postgres_urls_use_psycopg_and_keep_credentials(scheme):
    url = normalize_database_url(f"{scheme}://u:p%40ss@h:5432/db?sslmode=disable")
    assert url == "postgresql+psycopg://u:p%40ss@h:5432/db?sslmode=disable"
    assert normalize_url(url).password == "p@ss"


def test_other_drivers_are_unchanged():
    assert normalize_database_url("postgresql+psycopg://u@h/db") == "postgresql+psycopg://u@h/db"
    assert normalize_database_url("sqlite:///x.db") == "sqlite:///x.db"
