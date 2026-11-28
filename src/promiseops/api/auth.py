"""API key authentication."""

import hmac

from fastapi import HTTPException, Request

API_KEY_HEADER = "X-API-Key"


def require_api_key(request: Request) -> None:
    expected = request.app.state.settings.api_key
    provided = request.headers.get(API_KEY_HEADER)
    if not expected or not provided or not hmac.compare_digest(provided.encode(), expected.encode()):
        raise HTTPException(401, detail="unauthorized")
