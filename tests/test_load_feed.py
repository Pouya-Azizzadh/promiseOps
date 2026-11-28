"""scripts/load_feed.py against a feed directory built from the synthetic fixtures (PostgreSQL only)."""

import hashlib
import importlib.util
import json
import os
import shutil
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

from promiseops.contracts import digest

URL = os.environ.get("PROMISEOPS_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL integration tests"
)
ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location("load_feed", ROOT / "scripts" / "load_feed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def engine():
    admin = create_engine(URL)
    schema = "feed_" + uuid.uuid4().hex[:12]
    with admin.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    eng = create_engine(URL, connect_args={"options": f"-csearch_path={schema}"})
    ddl = (ROOT / "sql" / "001_initial_schema.sql").read_text().replace("BEGIN;", "").replace("COMMIT;", "")
    try:
        with eng.begin() as conn:
            for statement in ddl.split(";"):
                if statement.strip():
                    conn.exec_driver_sql(statement)
        yield eng
    finally:
        eng.dispose()
        with admin.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        admin.dispose()


@pytest.fixture
def feed(tmp_path):
    releases = []
    for name in ("synthetic-outcomes.json", "synthetic-orders.json"):  # manifest order must not matter
        raw = (ROOT / "fixtures" / name).read_bytes()
        shutil.copyfile(ROOT / "fixtures" / name, tmp_path / name)
        payload = json.loads(raw)
        releases.append(
            {
                "file": name,
                "kind": payload["kind"],
                "available_at": payload["available_at"],
                "file_sha256": hashlib.sha256(raw).hexdigest(),
                "payload_sha256": digest(payload),
            }
        )
    (tmp_path / "manifest.json").write_text(json.dumps({"releases": releases}))
    return tmp_path


def _orders(engine):
    with engine.connect() as conn:
        return conn.execute(text("SELECT count(*) FROM orders")).scalar_one()


def test_loads_in_publication_order_then_replays(engine, feed):
    load_feed = _load_module()
    first = load_feed.load(engine, feed)
    assert (first["batches"], first["new"], first["replayed"], first["rejected"]) == (2, 2, 0, [])
    assert _orders(engine) == 300
    again = load_feed.load(engine, feed)
    assert (again["new"], again["replayed"]) == (0, 2)
    assert _orders(engine) == 300


def test_tampered_file_is_refused_before_ingestion(engine, feed):
    load_feed = _load_module()
    path = feed / "synthetic-orders.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="file_sha256 mismatch"):
        load_feed.load(engine, feed)
    assert _orders(engine) == 0
