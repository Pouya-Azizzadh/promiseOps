"""Replays acceptance/live_api.py's sequence against the in-process app."""

import uuid


def test_live_api_sequence(client, api_key):
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200
    body = {"order_id": "o-released", "request_id": uuid.uuid4().hex}
    assert client.post("/predict", json=body).status_code == 401
    headers = {"X-API-Key": api_key}
    first = client.post("/predict", json=body, headers=headers)
    assert first.status_code == 200, first.status_code
    result = first.json()
    assert 0 <= result["risk_probability"] <= 1 and result["model_version"]
    assert client.post("/predict", json=body, headers=headers).json() == result
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers=headers).status_code == 200
