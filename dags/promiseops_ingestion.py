from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

from airflow.sdk import dag, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException

# ============================================================
# Configuration
# ============================================================

DAG_DIR = Path(__file__).resolve().parent
ZIP_NAME = "promiseops.zip"

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


# ============================================================
# Helper 1: Locate project code
# ============================================================


def _use_team_code() -> Path | None:
    """
    Find promiseops.zip and add it to Python's import path.
    """

    roots = (
        [Path(p) for p in sys.path if p]
        + [DAG_DIR]
        + [directory for directory in DAG_DIR.parent.iterdir() if directory.is_dir()]
    )

    found = next(
        (root / ZIP_NAME for root in roots if (root / ZIP_NAME).is_file()),
        None,
    )

    if found and str(found) not in sys.path:
        sys.path.insert(0, str(found))

    return found


# ============================================================
# Helper 2: Apply database schema
# ============================================================


def _apply_schema(engine, zip_path: Path) -> int:
    """
    Execute SQL files inside promiseops.zip.

    SQL files are executed in alphabetical order
    inside one database transaction.
    """

    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(name for name in zf.namelist() if name.startswith("sql/") and name.endswith(".sql"))

        ddl = "\n".join(zf.read(name).decode("utf-8") for name in names)

    if not names:
        raise RuntimeError(f"No sql/*.sql files found in {zip_path.name}")

    statements = [
        statement.strip()
        for statement in (ddl.replace("BEGIN;", "").replace("COMMIT;", "").split(";"))
        if statement.strip()
    ]

    with engine.begin() as connection:
        for statement in statements:
            connection.exec_driver_sql(statement)

    return len(statements)


# ============================================================
# Helper 3: Gateway communication
# ============================================================


def _gateway(
    path: str,
) -> tuple[int, bytes]:
    """
    Send an authenticated GET request to Company Gateway.
    """

    gateway_url = os.environ.get("COMPANY_GATEWAY_URL", "").rstrip("/")

    feed_key = os.environ.get("COMPANY_FEED_KEY", "")

    if not gateway_url or not feed_key:
        raise RuntimeError("COMPANY_GATEWAY_URL or COMPANY_FEED_KEY is missing")

    parsed = urlsplit(gateway_url)

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Invalid COMPANY_GATEWAY_URL")

    request = Request(
        gateway_url + path,
        headers={
            "Authorization": f"Bearer {feed_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
        method="GET",
    )

    try:
        with urlopen(request, timeout=120) as response:
            return response.status, response.read()
    except HTTPError as exc:
        if 400 <= exc.code < 500 and exc.code != 429:
            raise AirflowFailException(
                f"Gateway {path.split('?')[0]} rejected the request with HTTP {exc.code}"
            ) from exc
        raise


# ============================================================
# Helper 4: Feed path
# ============================================================


def _feed_path(as_of: str) -> str:
    """
    Build the Feed URL.

    Empty as_of means retrieve the complete Feed.
    """

    if as_of:
        return "/feed?" + urlencode({"as_of": as_of})

    return "/feed"


# ============================================================
# Helper 5: Extract Feed entries
# ============================================================


def _feed_entries(document) -> list[dict]:
    """
    Return the list of Feed entries from a /feed response.

    Accepts a bare list, or an object whose first list-valued key among
    "entries", "releases", "files" or "batches" holds the entries.
    Any other shape raises TypeError (not an object or list) or ValueError (no such key).
    """

    if isinstance(document, list):
        return document

    if not isinstance(document, dict):
        raise TypeError("Unexpected /feed response: expected object or list")

    for key in (
        "entries",
        "releases",
        "files",
        "batches",
    ):
        value = document.get(key)

        if isinstance(value, list):
            return value

    raise ValueError(f"Unexpected /feed shape, keys: {sorted(document)}")


# ============================================================
# DAG Definition
# ============================================================


@dag(
    dag_id="promiseops_ingestion",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=[
        "promiseops",
        "ingestion",
    ],
    params={
        "feed_as_of": "",
    },
)
def promiseops_ingestion():

    # ========================================================
    # TASK 1: Fetch Feed Manifest
    # ========================================================

    @task(retries=2)
    def fetch_feed_manifest() -> dict:
        """
        Download the Feed Manifest from Gateway.
        """

        params = get_current_context()["params"]

        feed_as_of = params.get("feed_as_of") or ""

        path = _feed_path(feed_as_of)

        status, raw_response = _gateway(path)

        if status != 200:
            raise RuntimeError(f"Gateway returned HTTP {status}")

        try:
            manifest = json.loads(raw_response.decode("utf-8"))

        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Gateway returned invalid JSON Manifest") from exc

        if not isinstance(manifest, (dict, list)):
            raise TypeError("Manifest must be a JSON object or list")

        print(f"Feed Manifest fetched successfully: {path}")

        return manifest

    # ========================================================
    # TASK 2: Validate and Sort Manifest
    # ========================================================

    @task
    def validate_feed_manifest(manifest: dict) -> dict:
        """
        Validate Manifest structure and sort Batch entries.

        Actual Batch validation is performed by ingest_batch.
        """

        # Import project validation functions.
        zip_path = _use_team_code()

        if zip_path is None:
            raise RuntimeError(f"{ZIP_NAME} not found next to the DAG or on Python sys.path")

        from promiseops.data import validate

        feed_as_of = manifest.get("as_of") if isinstance(manifest, dict) else None

        if feed_as_of is not None:
            if not isinstance(feed_as_of, str):
                raise ValueError("Manifest as_of must be a string")

            validate.parse_as_of(feed_as_of)

        entries = _feed_entries(manifest)

        seen_files = set()

        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise TypeError(f"Manifest entry {index} must be an object")

            required_fields = (
                "file",
                "kind",
                "available_at",
                "payload_sha256",
            )

            for field in required_fields:
                if field not in entry:
                    raise ValueError(f"Manifest entry {index} is missing '{field}'")

            filename = entry["file"]

            if (
                not isinstance(filename, str)
                or not filename
                or filename in (".", "..")
                or "/" in filename
                or "\\" in filename
            ):
                raise ValueError(f"Invalid batch filename: {filename}")

            if filename in seen_files:
                raise ValueError(f"Duplicate batch filename: {filename}")

            seen_files.add(filename)

            if not isinstance(entry["kind"], str):
                raise TypeError(f"Invalid kind for {filename}")

            if not isinstance(entry["available_at"], str):
                raise TypeError(f"Invalid available_at for {filename}")

            validate.parse_as_of(entry["available_at"])

            payload_sha = entry["payload_sha256"]

            if not isinstance(payload_sha, str) or not SHA256_PATTERN.fullmatch(payload_sha):
                raise ValueError(f"Invalid payload_sha256 for {filename}")

            # file_sha256 is optional.
            file_sha = entry.get("file_sha256")

            if file_sha is not None and (
                not isinstance(file_sha, str) or not SHA256_PATTERN.fullmatch(file_sha)
            ):
                raise ValueError(f"Invalid file_sha256 for {filename}")

        # Keep the same ordering as the existing E2E DAG:
        # available_at first, then orders before outcomes,
        # then filename.
        entries = sorted(
            entries,
            key=lambda entry: (
                entry["available_at"],
                entry["kind"] != "orders",
                entry["file"],
            ),
        )

        result = {
            "as_of": feed_as_of,
            "entries": entries,
        }

        print(f"Manifest validated: {len(entries)} batches")

        return result

    # ========================================================
    # TASK 3: Prepare Database, Apply Schema and Ingest
    # ========================================================

    @task(retries=2)
    def ingest_feed_batches(
        validated_manifest: dict,
    ) -> dict:
        """
        Prepare the database and ingest all Feed batches.

        Each Batch is downloaded and passed to ingest_batch.
        """

        # Find the project ZIP.
        zip_path = _use_team_code()

        if zip_path is None:
            raise RuntimeError(f"{ZIP_NAME} not found next to the DAG or on Python sys.path")

        # Import project modules after locating project code.
        from sqlalchemy import create_engine

        from promiseops.data import (
            BatchRejected,
            ingest_batch,
        )
        from promiseops.db import normalize_database_url

        database_url = os.environ.get("PROMISEOPS_DATABASE_URL")

        if not database_url:
            raise RuntimeError("PROMISEOPS_DATABASE_URL is missing")

        engine = create_engine(
            normalize_database_url(database_url),
            pool_pre_ping=True,
        )

        feed_as_of = validated_manifest["as_of"]

        entries = validated_manifest["entries"]

        summary = {
            "feed_as_of": feed_as_of,
            "total_batches": len(entries),
            "ingested_batches": 0,
            "schema_statements": 0,
            "files": [],
        }

        try:
            # --------------------------------------------
            # Apply database schema
            # --------------------------------------------

            summary["schema_statements"] = _apply_schema(
                engine,
                zip_path,
            )

            print(
                "Database schema applied:",
                summary["schema_statements"],
                "statements",
            )

            # --------------------------------------------
            # Process batches sequentially
            # --------------------------------------------

            for entry in entries:
                filename = entry["file"]

                print(f"Downloading batch: {filename}")

                # Download raw batch bytes.
                batch_path = "/feed/" + quote(filename, safe="")

                status, raw_payload = _gateway(batch_path)

                if status != 200:
                    raise RuntimeError(f"Gateway returned HTTP {status} for {filename}")

                # ----------------------------------------
                # Optional file-level SHA256
                # ----------------------------------------

                expected_file_sha = entry.get("file_sha256")

                if expected_file_sha is not None:
                    actual_file_sha = hashlib.sha256(raw_payload).hexdigest()

                    if actual_file_sha != expected_file_sha:
                        raise ValueError(f"file_sha256 mismatch: {filename}")

                # ----------------------------------------
                # Atomic Batch ingestion
                # ----------------------------------------

                batch_as_of = feed_as_of or entry["available_at"]

                try:
                    ingest_batch(
                        engine,
                        raw_payload,
                        as_of=batch_as_of,
                        expected_sha256=entry["payload_sha256"],
                    )

                except BatchRejected as exc:
                    # Invalid data should not be retried.
                    raise AirflowFailException(f"Batch rejected: {filename}: {exc.reason}") from None

                # ----------------------------------------
                # Save a compact result for XCom
                # ----------------------------------------

                summary["ingested_batches"] += 1

                summary["files"].append(
                    {
                        "file": filename,
                        "kind": entry["kind"],
                        "status": "ingested",
                    }
                )

                print(f"Batch successfully ingested: {filename}")

        finally:
            engine.dispose()

        print(
            "Ingestion summary:",
            json.dumps(summary),
        )

        return summary

    # ========================================================
    # TASK 4: Verify Ingestion Summary
    # ========================================================

    @task
    def verify_ingestion(summary: dict) -> dict:
        """
        Verify that all Manifest entries were processed.
        """

        expected = summary["total_batches"]

        actual = summary["ingested_batches"]

        if expected != actual:
            raise AirflowFailException(f"Ingestion incomplete: expected {expected}, got {actual}")

        if len(summary["files"]) != expected:
            raise AirflowFailException("Ingestion file count does not match Manifest")

        result = {
            "status": "success",
            "total_batches": actual,
            "schema_statements": summary["schema_statements"],
            "feed_as_of": summary["feed_as_of"],
        }

        print(
            "Ingestion completed:",
            json.dumps(result),
        )

        return result

    # ========================================================
    # TASK DEPENDENCIES
    # ========================================================

    manifest = fetch_feed_manifest()

    validated_manifest = validate_feed_manifest(manifest)

    ingestion_result = ingest_feed_batches(validated_manifest)

    verify_ingestion(ingestion_result)


# ============================================================
# Instantiate DAG
# ============================================================

promiseops_ingestion()
