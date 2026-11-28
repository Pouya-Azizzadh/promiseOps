import secrets
from datetime import UTC, datetime

import pandas as pd
import pytest
from dummy_bundle import write_dummy_bundle
from fastapi.testclient import TestClient
from sqlalchemy import insert

from promiseops.api import create_app, store
from promiseops.api.bundle import load_bundle
from promiseops.api.settings import Settings

AS_OF = datetime(2018, 1, 15, tzinfo=UTC)
KNOWN_ORDERS = {"o-released", "o-future", "o-boundary"}


def seed_orders(engine):
    """Orders table (owned by the ingestion schema in prod); naive UTC for SQLite."""
    store.orders.metadata.create_all(engine)
    rows = {
        "o-released": datetime(2018, 1, 10, 12),
        "o-future": datetime(2018, 2, 1),
        "o-boundary": AS_OF.replace(tzinfo=None),
    }
    with engine.begin() as conn:
        for order_id, approved_at in rows.items():
            conn.execute(insert(store.orders).values(order_id=order_id, approved_at=approved_at))


class FakeFeatures:
    def __init__(self, feature_names, known=KNOWN_ORDERS):
        self.feature_names = list(feature_names)
        self.known = set(known)
        self.calls = []

    def __call__(self, conn, order_ids, as_of):
        self.calls.append((list(order_ids), as_of))
        ids = [o for o in order_ids if o in self.known]
        data = {"order_id": ids}
        for name in self.feature_names:
            data[name] = [0] * len(ids)
        return pd.DataFrame(data)


@pytest.fixture
def api_key():
    return secrets.token_hex(16)


@pytest.fixture
def db_url(tmp_path):
    return f"sqlite:///{tmp_path / 'api.db'}"


@pytest.fixture
def engine(db_url):
    eng = store.create_db_engine(db_url)
    seed_orders(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def release_dir(tmp_path):
    path = tmp_path / "release"
    write_dummy_bundle(path, prevalence=0.1)
    return path


@pytest.fixture
def settings(api_key, db_url, release_dir):
    return Settings(database_url=db_url, api_key=api_key, release_dir=release_dir, as_of=AS_OF)


@pytest.fixture
def features(release_dir):
    return FakeFeatures(load_bundle(release_dir).feature_names)


@pytest.fixture
def app(settings, features, engine):
    return create_app(settings, feature_provider=features, engine=engine)


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c
