"""Application factory."""

import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from promiseops.api.auth import require_api_key
from promiseops.api.bundle import load_bundle
from promiseops.api.features import FeatureProvider, default_feature_provider, feature_row
from promiseops.api.logs import configure_logging
from promiseops.api.metrics import UNMATCHED, Metrics
from promiseops.api.settings import Settings
from promiseops.api.store import (
    StoredPrediction,
    create_db_engine,
    ensure_schema,
    find_prediction,
    order_is_released,
    save_prediction,
)
from promiseops.contracts import PredictionRequest, PredictionResponse

log = logging.getLogger("promiseops.api")


def _ensure_schema(app: FastAPI) -> None:
    if app.state.schema_ready:
        return
    with app.state.schema_lock:
        if not app.state.schema_ready:
            ensure_schema(app.state.engine)
            app.state.schema_ready = True


def _error(status: int, detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status)


def _replay(stored: StoredPrediction, order_id: str) -> Response:
    if stored.order_id != order_id:
        return _error(409, "request_id already used for another order")
    return Response(stored.response_json, media_type="application/json")


def check_ready(app: FastAPI) -> bool:
    ok = False
    engine = app.state.engine
    if app.state.bundle is not None and engine is not None:
        try:
            with engine.connect() as conn, conn.begin():
                if engine.dialect.name == "postgresql":
                    conn.execute(text("SET LOCAL statement_timeout = 2000"))
                conn.execute(text("SELECT 1"))
            ok = True
        except SQLAlchemyError:
            log.warning("database not reachable", extra={"event": "readiness_db_failed"})
    app.state.metrics.set_ready(ok)
    return ok


def create_app(
    settings: Settings | None = None,
    *,
    feature_provider: FeatureProvider | None = None,
    engine: Engine | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        clock = f"fixed as_of {settings.as_of.isoformat()}" if settings.as_of else "wall clock"
        log.info(f"startup: {clock}", extra={"event": "startup"})
        if not settings.api_key:
            log.warning("api key not configured", extra={"event": "api_key_missing"})
        app.state.bundle = load_bundle(settings.release_dir)
        owned = None
        if app.state.engine is None and settings.database_url:
            owned = app.state.engine = create_db_engine(settings.database_url)
        if app.state.engine is None:
            log.warning("database not configured", extra={"event": "database_unconfigured"})
        else:
            try:
                _ensure_schema(app)
            except SQLAlchemyError:
                log.warning("schema setup deferred", extra={"event": "schema_deferred"})
        metrics = app.state.metrics
        metrics.set_model(app.state.bundle.model_version if app.state.bundle else None)
        check_ready(app)
        try:
            yield
        finally:
            if owned is not None:
                owned.dispose()

    app = FastAPI(title="promiseops", lifespan=lifespan)
    app.state.settings = settings
    app.state.bundle = None
    app.state.engine = engine
    app.state.feature_provider = feature_provider or default_feature_provider
    app.state.schema_ready = False
    app.state.schema_lock = threading.Lock()
    app.state.metrics = Metrics()

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        if check_ready(app):
            return JSONResponse({"status": "ready"})
        return JSONResponse({"status": "not ready"}, status_code=503)

    protected = APIRouter(dependencies=[Depends(require_api_key)])

    @protected.get("/metrics")
    def metrics_endpoint() -> Response:
        content, media_type = app.state.metrics.render()
        return Response(content, media_type=media_type)

    @protected.post("/predict")
    def predict(body: PredictionRequest) -> Response:
        bundle, db = app.state.bundle, app.state.engine
        if db is None:
            return _error(503, "database unavailable")
        request_id = body.request_id or uuid.uuid4().hex
        as_of = settings.current_as_of()
        try:
            _ensure_schema(app)
            with db.begin() as conn:
                stored = find_prediction(conn, request_id)
                if stored:
                    # A stored answer is the contract result even if this pod has no valid model.
                    return _replay(stored, body.order_id)
                if bundle is None:
                    return _error(503, "model unavailable")
                if not order_is_released(conn, body.order_id, as_of):
                    return _error(404, "order not found")
                frame = app.state.feature_provider(conn, [body.order_id], as_of)
                row = feature_row(frame, body.order_id)
                if row is None:
                    return _error(404, "order not found")
                risk = bundle.predict_risk(row)
                payload = PredictionResponse(
                    order_id=body.order_id,
                    request_id=request_id,
                    risk_probability=risk,
                    model_version=bundle.model_version,
                ).model_dump_json()
                stored = save_prediction(
                    conn,
                    request_id=request_id,
                    order_id=body.order_id,
                    response_json=payload,
                    model_version=bundle.model_version,
                    model_sha256=bundle.model_sha256,
                    risk_probability=risk,
                    as_of=as_of,
                    source="api",
                )
        except SQLAlchemyError:
            log.error("database error", extra={"event": "database_error", "request_id": request_id})
            return _error(503, "database unavailable")
        response = _replay(stored, body.order_id)
        if response.status_code == 200:
            log.info(
                "prediction",
                extra={
                    "event": "prediction",
                    "request_id": request_id,
                    "model_version": bundle.model_version,
                },
            )
        return response

    app.include_router(protected)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)

    # Caught here rather than via an Exception handler: Starlette re-raises after such handlers,
    # and the server would then log the traceback including the exception message.
    @app.middleware("http")
    async def unhandled(request: Request, call_next):
        try:
            return await call_next(request)
        except Exception as exc:  # noqa: BLE001 - last-resort boundary
            route = getattr(request.scope.get("route"), "path", None)
            log.error(
                f"unhandled {type(exc).__name__}",
                extra={"event": "unhandled_error", "route": route},
            )
            return JSONResponse({"detail": "internal error"}, status_code=500)

    # Registered after `unhandled`, hence outermost: it sees the 500 that `unhandled` returns.
    @app.middleware("http")
    async def record_metrics(request: Request, call_next):
        start = time.perf_counter()
        status = "500"
        try:
            response = await call_next(request)
            status = str(response.status_code)
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", None) or UNMATCHED
            app.state.metrics.observe(route, status, time.perf_counter() - start)

    return app
