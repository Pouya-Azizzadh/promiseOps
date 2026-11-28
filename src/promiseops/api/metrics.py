"""Prometheus metrics with bounded labels: route templates, status codes, release model version."""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

UNMATCHED = "unmatched"
BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "promiseops_requests_total", "HTTP requests", ["route", "status"], registry=self.registry
        )
        self.duration = Histogram(
            "promiseops_request_duration_seconds",
            "HTTP request duration",
            ["route"],
            buckets=BUCKETS,
            registry=self.registry,
        )
        self.ready = Gauge("promiseops_ready", "1 when model and database are usable", registry=self.registry)
        self.model_info = Gauge(
            "promiseops_model_info", "Loaded model version", ["model_version"], registry=self.registry
        )

    def observe(self, route: str, status: str, seconds: float) -> None:
        self.requests.labels(route=route, status=status).inc()
        self.duration.labels(route=route).observe(seconds)

    def set_ready(self, ready: bool) -> None:
        self.ready.set(1 if ready else 0)

    def set_model(self, model_version: str | None) -> None:
        self.model_info.clear()
        if model_version:
            self.model_info.labels(model_version=model_version).set(1)

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
