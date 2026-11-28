import json
import logging

from fastapi.testclient import TestClient

from promiseops.api import create_app
from promiseops.api.logs import JsonFormatter
from promiseops.api.settings import Settings


def test_healthz_no_auth(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_healthz_without_server_key(tmp_path):
    app = create_app(Settings(database_url=None, api_key=None, release_dir=tmp_path, as_of=None))
    with TestClient(app) as c:
        assert c.get("/healthz").json() == {"status": "ok"}


def test_validation_error_does_not_echo_input(client, api_key):
    bad = "../../etc/passwd"
    r = client.post(
        "/predict",
        json={"order_id": bad, "surprise": "leaky-value"},
        headers={"X-API-Key": api_key},
    )
    assert r.status_code == 422
    errors = r.json()["detail"]
    assert errors
    for e in errors:
        assert set(e) == {"loc", "msg", "type"}
    assert bad not in r.text
    assert "leaky-value" not in r.text


def test_unhandled_error_is_generic_and_not_logged(app):
    secret = "postgresql://user:secret@host"

    @app.get("/boom")
    def boom():
        raise RuntimeError(secret)

    class Capture(logging.Handler):
        def __init__(self):
            super().__init__()
            self.lines = []
            self.setFormatter(JsonFormatter())

        def emit(self, record):
            self.lines.append(self.format(record))

    with TestClient(app) as c:
        cap = Capture()
        logger = logging.getLogger("promiseops")
        logger.addHandler(cap)
        try:
            r = c.get("/boom")
        finally:
            logger.removeHandler(cap)
    assert r.status_code == 500
    assert r.json() == {"detail": "internal error"}
    assert secret not in r.text and "secret" not in r.text
    events = [json.loads(line) for line in cap.lines]
    errors = [e for e in events if e.get("event") == "unhandled_error"]
    assert errors and errors[0]["route"] == "/boom"
    assert "secret" not in "".join(cap.lines)
    assert "RuntimeError" in errors[0]["msg"]
