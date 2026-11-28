import json
import re

import pytest
from dummy_bundle import write_dummy_bundle
from fastapi.testclient import TestClient
from sqlalchemy import select

from promiseops.api import create_app, store
from promiseops.api.bundle import RELEASE_FILE, load_bundle

KEY_FIELDS = {"order_id", "request_id", "risk_probability", "model_version"}


@pytest.fixture
def post(client, api_key):
    def _post(body, **kw):
        return client.post("/predict", json=body, headers={"X-API-Key": api_key}, **kw)

    return _post


def test_ok_shape(post, release_dir):
    r = post({"order_id": "o-released", "request_id": "r-1"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == KEY_FIELDS
    assert body["order_id"] == "o-released" and body["request_id"] == "r-1"
    assert 0 <= body["risk_probability"] <= 1
    assert body["risk_probability"] == pytest.approx(0.1)
    assert body["model_version"] == load_bundle(release_dir).model_version
    assert body["model_version"].startswith("dummy_prior-")


@pytest.mark.parametrize("body", [{"order_id": "o-released"}, {"order_id": "o-released", "request_id": None}])
def test_request_id_generated(post, body):
    rid = post(body).json()["request_id"]
    assert re.fullmatch(r"[0-9a-f]{32}", rid)


def test_replay_identical_and_provider_once(post, features):
    body = {"order_id": "o-released", "request_id": "r-1"}
    r1, r2 = post(body), post(body)
    assert r1.status_code == r2.status_code == 200
    assert r1.content == r2.content
    assert len(features.calls) == 1


def test_replay_after_bundle_change(post, app, tmp_path):
    body = {"order_id": "o-released", "request_id": "r-1"}
    r1 = post(body)
    other = tmp_path / "other"
    other_release = write_dummy_bundle(other, prevalence=0.7)
    app.state.bundle = load_bundle(other)
    r2 = post(body)
    assert r2.content == r1.content
    assert (
        post({"order_id": "o-released", "request_id": "r-2"}).json()["model_version"]
        == other_release["model_version"]
    )
    assert other_release["model_version"] != r1.json()["model_version"]


def test_request_id_other_order_conflict(post):
    assert post({"order_id": "o-released", "request_id": "r-1"}).status_code == 200
    r = post({"order_id": "o-boundary", "request_id": "r-1"})
    assert r.status_code == 409
    assert r.json() == {"detail": "request_id already used for another order"}


def test_unknown_order(post):
    r = post({"order_id": "nope", "request_id": "r-1"})
    assert r.status_code == 404
    assert r.json() == {"detail": "order not found"}


def test_future_order_not_found(post, features):
    r = post({"order_id": "o-future"})
    assert r.status_code == 404
    assert r.json() == {"detail": "order not found"}
    assert features.calls == []


def test_boundary_order_ok(post):
    assert post({"order_id": "o-boundary"}).status_code == 200


def test_order_without_features_not_found(post, features):
    features.known.discard("o-released")
    assert post({"order_id": "o-released"}).status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"order_id": "../../secret"},
        {"order_id": "o-released", "extra": 1},
        {"request_id": "r-1"},
        {"order_id": "o-released", "request_id": "a/b"},
        {"order_id": "o" * 129},
    ],
)
def test_bad_body(post, body):
    assert post(body).status_code == 422


def test_non_json_body(client, api_key):
    r = client.post("/predict", content=b"not json", headers={"X-API-Key": api_key})
    assert r.status_code == 422


def test_replay_survives_missing_model(post, app):
    body = {"order_id": "o-released", "request_id": "r-1"}
    first = post(body)
    app.state.bundle = None
    again = post(body)
    assert again.status_code == 200 and again.content == first.content
    assert post({"order_id": "o-released", "request_id": "r-other"}).status_code == 503
    assert post({"order_id": "o-unknown", "request_id": "r-1"}).status_code == 409


def test_no_bundle(settings, features, engine, tmp_path, api_key):
    s = type(settings)(
        database_url=settings.database_url,
        api_key=api_key,
        release_dir=tmp_path / "empty",
        as_of=settings.as_of,
    )
    with TestClient(create_app(s, feature_provider=features, engine=engine)) as c:
        r = c.post("/predict", json={"order_id": "o-released"}, headers={"X-API-Key": api_key})
    assert r.status_code == 503
    assert r.json() == {"detail": "model unavailable"}


def test_tampered_bundle(settings, features, engine, api_key):
    path = settings.release_dir / RELEASE_FILE
    data = json.loads(path.read_text())
    data["model_sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    with TestClient(create_app(settings, feature_provider=features, engine=engine)) as c:
        r = c.post("/predict", json={"order_id": "o-released"}, headers={"X-API-Key": api_key})
    assert r.status_code == 503
    assert r.json() == {"detail": "model unavailable"}


def test_no_database_configured(settings, features, api_key):
    s = type(settings)(
        database_url=None, api_key=api_key, release_dir=settings.release_dir, as_of=settings.as_of
    )
    with TestClient(create_app(s, feature_provider=features)) as c:
        r = c.post("/predict", json={"order_id": "o-released"}, headers={"X-API-Key": api_key})
    assert r.status_code == 503
    assert r.json() == {"detail": "database unavailable"}


def test_database_down(settings, features, tmp_path, api_key):
    missing = tmp_path / "no-such-dir" / "x.db"
    bad = store.create_db_engine(f"sqlite:///{missing}")
    with TestClient(create_app(settings, feature_provider=features, engine=bad)) as c:
        r = c.post("/predict", json={"order_id": "o-released"}, headers={"X-API-Key": api_key})
    assert r.status_code == 503
    assert r.json() == {"detail": "database unavailable"}
    assert "sql" not in r.text.lower() and "no-such-dir" not in r.text
    bad.dispose()


def test_missing_feature_column_is_500(client, post, features):
    features.feature_names.pop()
    r = post({"order_id": "o-released"})
    assert r.status_code == 500
    assert r.json() == {"detail": "internal error"}


def test_prediction_row_stored(post, engine, release_dir, settings):
    post({"order_id": "o-released", "request_id": "r-1"})
    with engine.connect() as conn:
        row = conn.execute(select(store.predictions)).one()
    assert row.request_id == "r-1" and row.order_id == "o-released"
    bundle = load_bundle(release_dir)
    assert row.model_version == bundle.model_version and row.model_sha256 == bundle.model_sha256
    assert row.risk_probability == pytest.approx(0.1) and row.source == "api"
    assert row.as_of.replace(tzinfo=None) == settings.as_of.replace(tzinfo=None)
    assert json.loads(row.response_json)["request_id"] == "r-1"


def test_wall_clock_releases_old_orders(settings, features, engine, api_key):
    s = type(settings)(
        database_url=settings.database_url, api_key=api_key, release_dir=settings.release_dir, as_of=None
    )
    with TestClient(create_app(s, feature_provider=features, engine=engine)) as c:
        r = c.post("/predict", json={"order_id": "o-future"}, headers={"X-API-Key": api_key})
    assert r.status_code == 200
