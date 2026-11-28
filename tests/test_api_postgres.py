"""API against a real PostgreSQL schema with the real feature provider; needs PROMISEOPS_TEST_DATABASE_URL."""

import json
import os
import secrets
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from dummy_bundle import write_dummy_bundle
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text

from promiseops.api import create_app, store
from promiseops.api.settings import Settings
from promiseops.contracts import digest
from promiseops.data import ingest_batch

URL = os.getenv("PROMISEOPS_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL integration tests"
)

ROOT = Path(__file__).resolve().parents[1]
AS_OF = datetime(2017, 5, 1, tzinfo=UTC)  # after every fixture approval (the last is 2017-04-10)
FIRST_ORDER, SECOND_ORDER = "o000200", "o000201"


def _statements(path):
    ddl = path.read_text(encoding="utf-8").replace("BEGIN;", "").replace("COMMIT;", "")
    return [s for s in ddl.split(";") if s.strip()]


@pytest.fixture(scope="module")
def pg_engine():
    schema = "test_api_" + uuid.uuid4().hex[:12]
    admin = create_engine(URL)
    with admin.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_engine(
        URL, pool_size=25, max_overflow=0, connect_args={"options": f"-csearch_path={schema}"}
    )
    try:
        with engine.begin() as conn:
            for statement in _statements(ROOT / "sql" / "001_initial_schema.sql"):
                conn.exec_driver_sql(statement)
        for name in ("synthetic-orders.json", "synthetic-outcomes.json"):
            payload = (ROOT / "fixtures" / name).read_text(encoding="utf-8")
            ingest_batch(
                engine,
                payload,
                as_of="2018-01-01T00:00:00+00:00",
                expected_sha256=digest(json.loads(payload)),
            )
        yield engine
    finally:
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        admin.dispose()


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    path = tmp_path_factory.mktemp("release")
    return path, write_dummy_bundle(path, prevalence=0.1)


@pytest.fixture
def api_key():
    return secrets.token_hex(16)


@pytest.fixture(autouse=True)
def clean_predictions(pg_engine):
    store.ensure_schema(pg_engine)
    with pg_engine.begin() as conn:
        conn.execute(text("DELETE FROM predictions"))


def make_client(pg_engine, release, api_key, as_of=AS_OF):
    settings = Settings(database_url=None, api_key=api_key, release_dir=release[0], as_of=as_of)
    return TestClient(create_app(settings, engine=pg_engine))  # real default feature provider


@pytest.fixture
def client(pg_engine, release, api_key):
    with make_client(pg_engine, release, api_key) as c:
        yield c


def post(client, api_key, order_id, request_id):
    return client.post(
        "/predict",
        json={"order_id": order_id, "request_id": request_id},
        headers={"X-API-Key": api_key},
    )


def test_predict_ok_and_row_stored(client, api_key, pg_engine, release):
    r = post(client, api_key, FIRST_ORDER, "pg-1")
    assert r.status_code == 200
    body = r.json()
    assert body["order_id"] == FIRST_ORDER and body["request_id"] == "pg-1"
    assert body["risk_probability"] == pytest.approx(0.1)
    assert body["model_version"] == release[1]["model_version"]
    with pg_engine.connect() as conn:
        row = conn.execute(select(store.predictions)).one()
    assert row.risk_probability == pytest.approx(0.1)
    assert row.as_of == AS_OF
    assert row.source == "api"
    assert row.model_sha256 == release[1]["model_sha256"]
    assert row.model_version == release[1]["model_version"]
    assert row.response_json == r.text


def test_same_request_id_replays_identical_bytes(client, api_key):
    first = post(client, api_key, FIRST_ORDER, "pg-1")
    second = post(client, api_key, FIRST_ORDER, "pg-1")
    assert first.status_code == second.status_code == 200
    assert first.content == second.content


def test_same_request_id_other_order_conflicts(client, api_key):
    assert post(client, api_key, FIRST_ORDER, "pg-1").status_code == 200
    r = post(client, api_key, SECOND_ORDER, "pg-1")
    assert r.status_code == 409


def test_unknown_order_is_404(client, api_key):
    assert post(client, api_key, "no-such-order", "pg-2").status_code == 404


def test_order_approved_after_as_of_is_404(pg_engine, release, api_key):
    with pg_engine.connect() as conn:
        approved = conn.execute(
            text("SELECT approved_at FROM orders WHERE order_id = :o"), {"o": FIRST_ORDER}
        ).scalar_one()
    with make_client(pg_engine, release, api_key, as_of=approved - timedelta(seconds=1)) as early:
        assert post(early, api_key, FIRST_ORDER, "pg-3").status_code == 404
    with make_client(pg_engine, release, api_key, as_of=approved) as boundary:
        assert post(boundary, api_key, FIRST_ORDER, "pg-4").status_code == 200


def test_concurrent_requests_with_one_request_id_store_one_row(client, api_key, pg_engine):
    def call(_):
        return post(client, api_key, FIRST_ORDER, "pg-race")

    with ThreadPoolExecutor(max_workers=20) as pool:
        responses = list(pool.map(call, range(20)))
    assert [r.status_code for r in responses] == [200] * 20
    assert len({r.content for r in responses}) == 1
    with pg_engine.connect() as conn:
        count = conn.execute(text("SELECT count(*) FROM predictions WHERE request_id = 'pg-race'")).scalar()
    assert count == 1


def test_readyz_ok_on_postgres(client):
    # Exercises SET LOCAL statement_timeout, which only PostgreSQL accepts.
    r = client.get("/readyz")
    assert r.status_code == 200
    assert r.json() == {"status": "ready"}


def test_readyz_503_when_postgres_unreachable(release, api_key):
    dead = create_engine("postgresql+psycopg://u:p@127.0.0.1:1/db", connect_args={"connect_timeout": 1})
    settings = Settings(database_url=None, api_key=api_key, release_dir=release[0], as_of=AS_OF)
    try:
        with TestClient(create_app(settings, engine=dead)) as c:
            r = c.get("/readyz")
        assert r.status_code == 503
        assert "127.0.0.1" not in r.text
    finally:
        dead.dispose()
