import secrets
from datetime import UTC, datetime
from pathlib import Path

import pytest

from promiseops.api.settings import Settings

BODY = {"order_id": "o-1", "request_id": "r-1"}


def test_missing_key(client):
    r = client.post("/predict", json=BODY)
    assert r.status_code == 401
    assert r.json() == {"detail": "unauthorized"}


def test_wrong_key(client):
    assert client.post("/predict", json=BODY, headers={"X-API-Key": "nope"}).status_code == 401


def test_wrong_key_same_length(client, api_key):
    other = secrets.token_hex(16)
    assert len(other) == len(api_key)
    r = client.post("/predict", json=BODY, headers={"X-API-Key": other})
    assert r.status_code == 401


def test_correct_key(client, api_key):
    r = client.post("/predict", json={"order_id": "o-released"}, headers={"X-API-Key": api_key})
    assert r.status_code != 401
    assert r.status_code == 200
    assert api_key not in r.text


def test_server_key_unset(tmp_path):
    from fastapi.testclient import TestClient

    from promiseops.api import create_app

    app = create_app(Settings(database_url=None, api_key=None, release_dir=tmp_path, as_of=None))
    with TestClient(app) as c:
        assert c.post("/predict", json=BODY, headers={"X-API-Key": secrets.token_hex(16)}).status_code == 401
        assert c.post("/predict", json=BODY, headers={"X-API-Key": ""}).status_code == 401


def test_empty_key(client):
    assert client.post("/predict", json=BODY, headers={"X-API-Key": ""}).status_code == 401


def test_bad_body_auth_first(client, api_key):
    bad = {"order_id": "../x"}
    assert client.post("/predict", json=bad).status_code == 401
    r = client.post("/predict", json=bad, headers={"X-API-Key": api_key})
    assert r.status_code == 422
    assert api_key not in r.text


def test_from_env():
    key = secrets.token_hex(16)
    s = Settings.from_env(
        {
            "PROMISEOPS_DATABASE_URL": "postgres://u:p@h/db",
            "PROMISEOPS_API_KEY": key,
            "PROMISEOPS_AS_OF": "2026-01-02T03:04:05+02:00",
        }
    )
    assert s.database_url == "postgresql+psycopg://u:p@h/db"
    assert s.as_of == datetime(2026, 1, 2, 1, 4, 5, tzinfo=UTC)
    assert s.release_dir == Path("/opt/promiseops/release")
    assert s.current_as_of() == s.as_of
    assert key not in repr(s)
    assert "u:p@h" not in repr(s)


def test_from_env_defaults_and_wall_clock():
    s = Settings.from_env({})
    assert s.database_url is None and s.api_key is None and s.as_of is None
    assert s.current_as_of().tzinfo is not None


def test_from_env_naive_as_of_rejected():
    with pytest.raises(ValueError):
        Settings.from_env({"PROMISEOPS_AS_OF": "2026-01-02T03:04:05"})
