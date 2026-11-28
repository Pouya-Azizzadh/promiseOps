"""Command line entry point: `promiseops <command>`."""

import argparse
import json
import logging
import math
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_NO_BUNDLE = 0, 1, 2, 3
DEFAULT_RELEASE_DIR = "/opt/promiseops/release"
DATA_CLOCK = "data"  # --as-of value: the clock is the newest orders batch released, not the wall clock

_log = logging.getLogger("promiseops.cli")


def _parse_as_of(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        raise ValueError("as-of needs a timezone offset")
    return value.astimezone(UTC)


def _positive_hours(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("window must be positive")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="promiseops")
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="score newly released orders and print the top 10% priority list")
    score.add_argument(
        "--as-of",
        help="company clock, ISO 8601 with offset, or 'data' for the newest orders batch released "
        "(default: $PROMISEOPS_AS_OF, else now)",
    )
    score.add_argument("--window-hours", type=float, default=24, help="cohort window in hours (default 24)")
    score.add_argument("--release-dir", type=Path, help="bundle directory (default: $PROMISEOPS_RELEASE_DIR)")
    score.add_argument("--output", type=Path, help="also write the result JSON to this file")
    return parser


def _score(args: argparse.Namespace) -> int:
    raw_url = os.environ.get("PROMISEOPS_DATABASE_URL", "")
    if not raw_url:
        _log.error("PROMISEOPS_DATABASE_URL is not set", extra={"event": "bad_arguments"})
        return EXIT_USAGE
    try:
        raw_as_of = args.as_of or os.environ.get("PROMISEOPS_AS_OF") or None
        use_data_clock = raw_as_of == DATA_CLOCK
        as_of = _parse_as_of(raw_as_of) if raw_as_of and not use_data_clock else datetime.now(UTC)
        window = _positive_hours(str(args.window_hours))
    except ValueError:
        _log.error("invalid as-of or window", extra={"event": "bad_arguments"})
        return EXIT_USAGE

    from promiseops.api.bundle import load_bundle
    from promiseops.api.store import create_db_engine
    from promiseops.db import normalize_database_url
    from promiseops.scoring import data_clock, score_batch

    release_dir = args.release_dir or Path(os.environ.get("PROMISEOPS_RELEASE_DIR") or DEFAULT_RELEASE_DIR)
    bundle = load_bundle(release_dir)
    if bundle is None:
        _log.error("no valid model bundle", extra={"event": "bundle_invalid"})
        return EXIT_NO_BUNDLE

    try:
        engine = create_db_engine(normalize_database_url(raw_url))
    except Exception:  # noqa: BLE001 - never echo the URL
        _log.error("invalid database url", extra={"event": "bad_arguments"})
        return EXIT_USAGE
    try:
        if use_data_clock:
            with engine.connect() as conn:
                as_of = data_clock(conn)
            if as_of is None:
                _log.error(
                    "no orders receipts: the data clock is undefined", extra={"event": "bad_arguments"}
                )
                return EXIT_USAGE
        result = score_batch(engine, bundle, as_of=as_of, window_hours=window)
    except Exception as exc:  # noqa: BLE001 - class name only; messages may carry SQL or hosts
        _log.error("scoring failed: " + type(exc).__name__, extra={"event": "score_failed"})
        return EXIT_FAILED
    finally:
        engine.dispose()
    line = json.dumps(result, separators=(",", ":"))
    if args.output:
        args.output.write_text(line + "\n", encoding="utf-8")
    print(line)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    from promiseops.api.logs import configure_logging

    configure_logging()
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:  # argparse exits 2 on bad arguments
        return int(exc.code or 0)
    if args.command == "score":
        return _score(args)
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
