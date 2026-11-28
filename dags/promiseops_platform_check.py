"""Manual diagnostic of the team Airflow wiring (code mount, modules, env names, gateway, database, MLflow); no training."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from airflow.sdk import dag, task

DAG_DIR = Path(__file__).resolve().parent
ZIP_NAME = "promiseops.zip"
BUILD_FILE = "promiseops_build.json"
MODULES = (
    "sqlalchemy",
    "psycopg",
    "psycopg2",
    "pandas",
    "pydantic",
    "sklearn",
    "joblib",
    "mlflow",
    "requests",
)
ENV_NAMES = ("COMPANY_GATEWAY_URL", "COMPANY_FEED_KEY", "PROMISEOPS_DATABASE_URL", "MLFLOW_TRACKING_URI")
URL_NAMES = ("COMPANY_GATEWAY_URL", "PROMISEOPS_DATABASE_URL", "MLFLOW_TRACKING_URI")


def _find_team_zip() -> Path | None:
    """promiseops.zip in a sys.path entry or next to the DAG directory (team-code mount)."""
    roots = [Path(entry) for entry in sys.path if entry] + [DAG_DIR]
    try:
        roots += [child for child in DAG_DIR.parent.iterdir() if child.is_dir()]
    except OSError as exc:
        print("cannot list siblings of the DAG directory:", type(exc).__name__)
    return next((root / ZIP_NAME for root in roots if (root / ZIP_NAME).is_file()), None)


def _use_team_code() -> str | None:
    zip_path = _find_team_zip()
    if zip_path and str(zip_path) not in sys.path:
        sys.path.insert(0, str(zip_path))
    return str(zip_path) if zip_path else None


def _endpoint(url: str) -> str:
    """scheme://host:port only; user, password, path and query are dropped."""
    parts = urlsplit(url)
    if not parts.scheme or not parts.netloc:
        return "(not URL-shaped)"
    return f"{parts.scheme}://{parts.netloc.rsplit('@', 1)[-1]}"


def _http_status(url: str, headers: dict[str, str] | None = None) -> int | str:
    try:
        with urlopen(Request(url, headers=headers or {}), timeout=15) as response:
            return response.status
    except HTTPError as exc:
        return exc.code
    except Exception as exc:  # noqa: BLE001 - diagnostic: report the class name only
        return type(exc).__name__


@dag(
    dag_id="promiseops_platform_check",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["promiseops", "check"],
)
def promiseops_platform_check():
    @task
    def locate() -> dict[str, object]:
        zip_path = _find_team_zip()
        has_build = (DAG_DIR / BUILD_FILE).is_file()
        print("DAG file:", __file__)
        print("DAG directory:", DAG_DIR)
        print("sys.path:", sys.path)
        print("team code zip:", zip_path)
        for mount in sorted({Path(e) for e in sys.path if e.endswith("team-code")}):
            try:
                print("listing", mount, sorted(child.name for child in mount.iterdir()))
            except OSError as exc:
                print("cannot list", mount, type(exc).__name__)
        print("build file next to DAG:", has_build)
        return {"team_zip": str(zip_path) if zip_path else None, "build_file": has_build}

    @task
    def modules() -> dict[str, str]:
        report: dict[str, str] = {}
        for name in MODULES:
            try:
                module = importlib.import_module(name)
                report[name] = f"yes {getattr(module, '__version__', 'version unknown')}"
            except Exception as exc:  # noqa: BLE001
                report[name] = f"no ({type(exc).__name__})"
            print(name, report[name])
        print("team code zip used:", _use_team_code())
        try:
            importlib.import_module("promiseops.data")
            report["promiseops.data"] = "ok"
        except Exception as exc:  # noqa: BLE001
            report["promiseops.data"] = type(exc).__name__
        print("promiseops.data:", report["promiseops.data"])
        return report

    @task
    def env_names() -> dict[str, bool]:
        report: dict[str, bool] = {}
        for name in ENV_NAMES:
            value = os.environ.get(name, "")
            report[name] = bool(value)
            shown = _endpoint(value) if name in URL_NAMES and value else ""
            print(name, "set:", bool(value), shown)
        return report

    @task
    def gateway_feed() -> str:
        url = os.environ.get("COMPANY_GATEWAY_URL", "")
        key = os.environ.get("COMPANY_FEED_KEY", "")
        if not url or not key or urlsplit(url).scheme not in ("http", "https"):
            print("gateway: skipped, COMPANY_GATEWAY_URL or COMPANY_FEED_KEY missing or not http(s)")
            return "skipped"
        status = _http_status(f"{url.rstrip('/')}/feed", {"Authorization": f"Bearer {key}"})
        print("gateway GET /feed status:", status)
        return str(status)

    @task
    def database() -> str:
        url = os.environ.get("PROMISEOPS_DATABASE_URL", "")
        if not url:
            print("database: skipped, PROMISEOPS_DATABASE_URL not set")
            return "skipped"
        try:
            from sqlalchemy import create_engine, inspect, text

            if url.startswith(("postgres://", "postgresql://")) and importlib.util.find_spec("psycopg"):
                url = "postgresql+psycopg://" + url.split("://", 1)[1]
            engine = create_engine(url)
            try:
                with engine.connect() as connection:
                    connection.execute(text("SELECT 1"))
                    print("database SELECT 1: ok")
                    if not inspect(connection).has_table("orders"):
                        print("orders table missing")
                        return "orders table missing"
                    orders = connection.execute(text("SELECT count(*) FROM orders")).scalar_one()
                    print("orders rows:", orders)
                    return f"orders={orders}"
            finally:
                engine.dispose()
        except Exception as exc:  # noqa: BLE001
            print("database error:", type(exc).__name__)
            return "error"

    @task
    def mlflow_health() -> str:
        uri = os.environ.get("MLFLOW_TRACKING_URI", "")
        parts = urlsplit(uri)
        if parts.scheme not in ("http", "https"):
            print("mlflow: skipped, MLFLOW_TRACKING_URI not set or not http(s)")
            return "skipped"
        status = _http_status(f"{parts.scheme}://{parts.netloc}/health")
        print("mlflow GET /health status:", status)
        return str(status)

    @task
    def build_info() -> list[str]:
        path = DAG_DIR / BUILD_FILE
        if not path.is_file():
            print("build info: no promiseops_build.json next to the DAG file")
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print("build info error:", type(exc).__name__)
            return []
        print("build info:", json.dumps(data, sort_keys=True))
        return sorted(data) if isinstance(data, dict) else []

    located = locate()
    checked = modules()
    names = env_names()
    located >> checked >> names >> [gateway_feed(), database(), mlflow_health(), build_info()]


promiseops_platform_check()
