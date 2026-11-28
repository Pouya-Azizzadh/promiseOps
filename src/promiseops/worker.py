"""Required entry point invoked by the staff's bounded Job dispatcher.

python -m promiseops.worker --mode train --train-end ... --validation-end ... --as-of ...

Environment (set by the dispatcher):
  PROMISEOPS_DATABASE_URL  own-team PostgreSQL
  MLFLOW_TRACKING_URI      own-team MLflow
  CI_COMMIT_SHA            source commit of this image
  PROMISEOPS_ARTIFACTS     writable directory (default /tmp/artifacts)
  PROMISEOPS_RELEASE       worker summary path (default $PROMISEOPS_ARTIFACTS/release.json)
  PROMISEOPS_INCUMBENT     incumbent bundle shipped in the image (default /opt/promiseops/release)

Exit codes: 0 done, 2 invalid environment, 3 insufficient cohort (train, or a recommended retraining).
Any other failure writes a summary with status "failed" and the exception class name, then re-raises.

Neither mode deploys production or changes any model alias.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine

from . import bundle, model, monitor, tracking
from .db import normalize_url as normalize_database_url  # re-export: returns a URL object

log = logging.getLogger("promiseops.worker")

DEFAULT_ARTIFACTS = "/tmp/artifacts"
DEFAULT_INCUMBENT = "/opt/promiseops/release"

EXIT_OK = 0
EXIT_INVALID_ENVIRONMENT = 2
EXIT_INSUFFICIENT_COHORT = 3

COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="promiseops.worker")
    parser.add_argument("--mode", choices=["train", "monitor-train"], default="train")
    for name in ("train-end", "validation-end", "as-of"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument(
        "--skip-mlflow",
        action="store_true",
        help="Local dry run only: do not log to MLflow. The dispatcher never passes this.",
    )
    return parser.parse_args(argv)


def _paths(env):
    artifacts = Path(env.get("PROMISEOPS_ARTIFACTS") or DEFAULT_ARTIFACTS)
    summary = Path(env.get("PROMISEOPS_RELEASE") or artifacts / "release.json")
    incumbent = Path(env.get("PROMISEOPS_INCUMBENT") or DEFAULT_INCUMBENT)
    return artifacts, summary, incumbent


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    os.replace(tmp, path)


def load_incumbent(incumbent_dir, artifacts):
    """Copy the trusted image bundle into writable artifacts, verify and load it.

    Returns (model, release) or (None, None) when the image carries no bundle yet.
    A bundle that exists but fails verification is an error, never a silent fallback.
    """
    incumbent_dir = Path(incumbent_dir)
    if not (incumbent_dir / bundle.RELEASE_FILE).exists():
        return None, None
    copy = Path(artifacts) / "incumbent"
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(incumbent_dir, copy)
    return bundle.load_bundle(copy)


def run_train(args, *, engine, env):
    artifacts, summary_path, incumbent_dir = _paths(env)
    artifacts.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat()
    commit = env.get("CI_COMMIT_SHA") or ""
    base = {
        "mode": "train",
        "started_at": started,
        "train_end": args.train_end,
        "validation_end": args.validation_end,
        "as_of": args.as_of,
        "source_commit": commit or "unknown",
    }
    if not args.skip_mlflow and not COMMIT_SHA.fullmatch(commit):
        # The release record must name the exact image source; "unknown" is for local dry runs only.
        summary = {
            **base,
            "status": "invalid_environment",
            "reason": "CI_COMMIT_SHA must be a 40-character lowercase hex commit",
        }
        _write_json(summary_path, summary)
        log.error(summary["reason"])
        return EXIT_INVALID_ENVIRONMENT, summary

    incumbent_model, incumbent_release = load_incumbent(incumbent_dir, artifacts)

    try:
        result = model.train_candidate(
            engine,
            train_end=args.train_end,
            validation_end=args.validation_end,
            as_of=args.as_of,
        )
    except model.InsufficientCohort as exc:
        summary = {**base, "status": "insufficient_cohort", "reason": str(exc)}
        _write_json(summary_path, summary)
        log.error("insufficient cohort: %s", exc)
        return EXIT_INSUFFICIENT_COHORT, summary

    if incumbent_model is not None:
        champion, champion_version = incumbent_model, incumbent_release["model_version"]
    else:
        champion, champion_version = result["baseline"], "baseline"

    decision = model.compare_candidate(result["model"], champion, result["validation_cohort"])
    dataset = bundle.load_dataset_identity(engine, as_of=args.as_of)
    release = bundle.build_release(
        result,
        decision,
        source_commit=base["source_commit"],
        dataset=dataset,
        champion_version=champion_version,
    )
    saved = bundle.save_bundle(artifacts / "candidate", result["model"], release)

    mlflow_info = None
    if not args.skip_mlflow:
        mlflow_info = tracking.log_candidate(
            artifacts / "candidate",
            register=decision["decision"] == "accept",
        )

    summary = {
        **base,
        "status": "completed",
        "finished_at": datetime.now(UTC).isoformat(),
        "model_version": saved["model_version"],
        "model_sha256": saved["model_sha256"],
        "approach": saved["approach"],
        "decision": decision["decision"],
        "gates": decision["gates"],
        "champion_version": champion_version,
        "validation": saved["validation"],
        "candidate_metrics": decision["candidate"],
        "champion_metrics": decision["champion"],
        "bundle_dir": str(artifacts / "candidate"),
        "mlflow": mlflow_info,
    }
    _write_json(summary_path, summary)
    log.info("candidate %s: %s vs %s", saved["model_version"], decision["decision"], champion_version)
    return EXIT_OK, summary


def run_monitor_train(args, *, engine, env):
    """Persist a monitoring report, then fit a candidate only if retraining is recommended.

    Neither the report nor the candidate promotes or deploys anything.
    """
    artifacts, summary_path, incumbent_dir = _paths(env)
    artifacts.mkdir(parents=True, exist_ok=True)
    commit = env.get("CI_COMMIT_SHA") or ""
    base = {
        "mode": "monitor-train",
        "started_at": datetime.now(UTC).isoformat(),
        "train_end": args.train_end,
        "validation_end": args.validation_end,
        "as_of": args.as_of,
        "source_commit": commit or "unknown",
    }
    if not args.skip_mlflow and not COMMIT_SHA.fullmatch(commit):
        summary = {
            **base,
            "status": "invalid_environment",
            "reason": "CI_COMMIT_SHA must be a 40-character lowercase hex commit",
        }
        _write_json(summary_path, summary)
        log.error(summary["reason"])
        return EXIT_INVALID_ENVIRONMENT, summary

    _, release = load_incumbent(incumbent_dir, artifacts)
    if release is None:
        report = monitor.build_report(None, None, None, as_of=args.as_of)
    else:
        inputs = monitor.collect_inputs(engine, as_of=args.as_of, reference_release=release)
        report = monitor.build_report(**inputs, as_of=args.as_of)
    report_path = artifacts / "report.json"
    _write_json(report_path, report)
    log.info(
        "monitoring report: retrain_recommended=%s reasons=%s",
        report["retrain_recommended"],
        report["reasons"],
    )

    recommended = report["retrain_recommended"]
    mlflow_info = None
    if not args.skip_mlflow:
        mlflow_info = tracking.log_monitoring_report(
            report_path,
            report,
            source_commit=base["source_commit"],
            retrain_status="pending" if recommended else "not_recommended",
        )

    def tag(status, **extra):
        if mlflow_info:
            tracking.set_run_tags(mlflow_info["run_id"], {"retrain_status": status, **extra})

    summary = {
        **base,
        "report_path": str(report_path),
        "report_status": report["status"],
        "retrain_recommended": recommended,
        "reasons": report["reasons"],
        "notes": report["notes"],
        "mlflow": mlflow_info,
    }
    if not recommended:
        summary = {**summary, "status": "no_retrain", "finished_at": datetime.now(UTC).isoformat()}
        _write_json(summary_path, summary)
        return EXIT_OK, summary

    try:
        code, trained = run_train(args, engine=engine, env=env)
    except Exception:
        tag("failed")
        raise
    # run_train wrote its own summary; the monitor summary replaces it and embeds the training one.
    summary = {
        **summary,
        "status": "retrained" if code == EXIT_OK else trained["status"],
        "finished_at": datetime.now(UTC).isoformat(),
        "training": trained,
        "model_version": trained.get("model_version"),
        "decision": trained.get("decision"),
    }
    train_run = (trained.get("mlflow") or {}).get("run_id")
    tag(summary["status"], **({"training_run_id": train_run} if train_run else {}))
    _write_json(summary_path, summary)
    return code, summary


def _write_failure(args, env, exc):
    """Leave a summary for a crashed run: the exception class only, since messages can hold SQL or credentials."""
    try:
        _, summary_path, _ = _paths(env)
        _write_json(
            summary_path,
            {
                "mode": args.mode,
                "status": "failed",
                "error": type(exc).__name__,
                "as_of": args.as_of,
            },
        )
    except OSError:
        log.exception("could not write the failure summary")


def main(argv=None, *, engine=None, env=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    args = parse_args(argv)
    env = dict(os.environ if env is None else env)
    url = env.get("PROMISEOPS_DATABASE_URL")
    if engine is None and not url:
        raise SystemExit("PROMISEOPS_DATABASE_URL is not set")

    runner = run_train if args.mode == "train" else run_monitor_train
    try:
        if engine is None:
            engine = create_engine(normalize_database_url(url))
        code, summary = runner(args, engine=engine, env=env)
    except Exception as exc:
        _write_failure(args, env, exc)
        raise
    print(json.dumps({key: summary.get(key) for key in ("mode", "status", "model_version", "decision")}))
    return code


if __name__ == "__main__":
    sys.exit(main())
