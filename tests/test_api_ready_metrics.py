import pytest
from fastapi.testclient import TestClient

from promiseops.api import create_app, store
from promiseops.api.settings import Settings


def metrics_text(client, api_key):
    r = client.get("/metrics", headers={"X-API-Key": api_key})
    assert r.status_code == 200
    return r.text


def make_client(settings, engine=None, **kw):
    return TestClient(create_app(settings, engine=engine, **kw))


def test_readyz_ready(client):
    r = client.get("/readyz")
    assert r.status_code == 200
    assert r.json() == {"status": "ready"}


def test_probes_need_no_key(client):
    assert client.get("/readyz").status_code == 200
    assert client.get("/healthz").status_code == 200


def test_readyz_no_bundle(settings, engine, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    s = Settings(database_url=None, api_key=settings.api_key, release_dir=empty, as_of=settings.as_of)
    with make_client(s, engine) as c:
        r = c.get("/readyz")
    assert r.status_code == 503
    assert r.json() == {"status": "not ready"}


def test_readyz_db_down(settings, tmp_path):
    bad = store.create_db_engine(f"sqlite:///{tmp_path / 'missing' / 'x.db'}")
    with make_client(settings, bad) as c:
        r = c.get("/readyz")
    assert r.status_code == 503
    assert r.text == '{"status":"not ready"}'


def test_readyz_no_engine(settings, tmp_path):
    s = Settings(
        database_url=None, api_key=settings.api_key, release_dir=settings.release_dir, as_of=settings.as_of
    )
    with make_client(s) as c:
        assert c.get("/readyz").status_code == 503


def test_metrics_requires_key(client, api_key):
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"X-API-Key": "wrong"}).status_code == 401


def test_metrics_content(client, app, api_key):
    r = client.get("/metrics", headers={"X-API-Key": api_key})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    client.get("/healthz")
    text = client.get("/metrics", headers={"X-API-Key": api_key}).text
    assert "promiseops_requests_total" in text
    assert "promiseops_request_duration_seconds_bucket" in text
    assert "promiseops_ready" in text
    assert f'promiseops_model_info{{model_version="{app.state.bundle.model_version}"}} 1.0' in text
    assert "promiseops_ready 1.0" in text


def test_predict_labels_are_bounded(client, api_key):
    r = client.post(
        "/predict",
        json={"order_id": "o-released", "request_id": "req-sentinel-123"},
        headers={"X-API-Key": api_key},
    )
    assert r.status_code == 200
    text = metrics_text(client, api_key)
    assert 'route="/predict"' in text and 'status="200"' in text
    for leaked in ("o-released", "req-sentinel-123", api_key):
        assert leaked not in text


def test_unmatched_route_is_collapsed(client, api_key):
    assert client.get("/does/not/exist/o-released").status_code == 404
    text = metrics_text(client, api_key)
    assert 'route="unmatched"' in text and 'status="404"' in text
    assert "o-released" not in text and "/does/not" not in text


def test_500_is_counted(app, api_key):
    @app.get("/boom")
    def boom():
        raise RuntimeError("x")

    with TestClient(app) as c:
        assert c.get("/boom").status_code == 500
        text = metrics_text(c, api_key)
    assert 'promiseops_requests_total{route="/boom",status="500"} 1.0' in text


def test_ready_gauge_follows_readyz(settings, api_key, tmp_path):
    bad = store.create_db_engine(f"sqlite:///{tmp_path / 'missing' / 'x.db'}")
    with make_client(settings, bad) as c:
        assert c.get("/readyz").status_code == 503
        assert "promiseops_ready 0.0" in metrics_text(c, api_key)


def test_two_apps_do_not_collide(settings, engine):
    a = create_app(settings, engine=engine)
    b = create_app(settings, engine=engine)
    assert a.state.metrics.registry is not b.state.metrics.registry


@pytest.mark.parametrize("path", ["/readyz", "/healthz"])
def test_probes_counted_by_template(client, api_key, path):
    client.get(path)
    assert f'route="{path}"' in metrics_text(client, api_key)
