"""Load a downloaded course feed directory into PostgreSQL in publication order.

Usage: python scripts/load_feed.py data/student-company-feed [--as-of 2018-03-01T00:00:00Z]
Reads PROMISEOPS_DATABASE_URL. Checks file_sha256 and payload_sha256 from manifest.json before
calling promiseops.data.ingest_batch; already ingested batches are no-ops. Prints a JSON summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from sqlalchemy import create_engine, text

from promiseops.contracts import digest, instant
from promiseops.data import BatchRejected, ingest_batch
from promiseops.db import normalize_database_url


def releases(feed_dir: Path, as_of=None) -> list[dict]:
    """Manifest entries at or before as_of, orders before outcomes at an equal timestamp."""
    entries = json.loads((feed_dir / "manifest.json").read_text())["releases"]
    if as_of is not None:
        entries = [e for e in entries if instant(e["available_at"]) <= as_of]
    return sorted(entries, key=lambda e: (instant(e["available_at"]), e["kind"] != "orders", e["file"]))


def read_batch(feed_dir: Path, entry: dict) -> dict:
    if Path(entry["file"]).name != entry["file"]:
        raise ValueError(f"unsafe feed path: {entry['file']}")
    raw = (feed_dir / entry["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["file_sha256"]:
        raise ValueError(f"file_sha256 mismatch: {entry['file']}")
    payload = json.loads(raw)
    if digest(payload) != entry["payload_sha256"]:
        raise ValueError(f"payload_sha256 mismatch: {entry['file']}")
    return payload


def load(engine, feed_dir: Path, *, as_of=None) -> dict:
    summary = {
        "feed": str(feed_dir),
        "as_of": as_of.isoformat() if as_of else None,
        "batches": 0,
        "new": 0,
        "replayed": 0,
        "rejected": [],
    }
    started = time.monotonic()
    for entry in releases(feed_dir, as_of):
        payload = read_batch(feed_dir, entry)
        with engine.connect() as conn:
            known = (
                conn.execute(
                    text("SELECT 1 FROM ingestion_receipts WHERE batch_id = :id"), {"id": payload["batch_id"]}
                ).first()
                is not None
            )
        try:
            receipt = ingest_batch(
                engine, payload, as_of=as_of or entry["available_at"], expected_sha256=entry["payload_sha256"]
            )
        except BatchRejected as exc:
            summary["rejected"].append({"file": entry["file"], "reason": exc.reason})
            break  # later batches may depend on this one; stop in publication order
        summary["batches"] += 1
        summary["replayed" if known else "new"] += 1
        summary["last_batch_id"] = receipt["batch_id"]
    summary["seconds"] = round(time.monotonic() - started, 1)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("feed_dir", type=Path)
    parser.add_argument("--as-of", help="replay cutoff with offset; default loads every batch")
    args = parser.parse_args(argv)
    engine = create_engine(normalize_database_url(os.environ["PROMISEOPS_DATABASE_URL"]))
    try:
        summary = load(engine, args.feed_dir, as_of=instant(args.as_of) if args.as_of else None)
    finally:
        engine.dispose()
    print(json.dumps(summary, indent=2))
    return 1 if summary["rejected"] else 0


if __name__ == "__main__":
    sys.exit(main())
