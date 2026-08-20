"""
Structured (JSON-lines) logging for Phase 7.

Every log line is a single JSON object so it's grep/jq-able and ready to ship
to a log aggregator without a separate parsing step. This does NOT replace
Python's logging module — it's a Formatter + a couple of thin helpers that
attach structured fields (job_id, thread_id, node, duration_ms, model_used)
via the standard `extra=` kwarg, which is the supported way to add fields to
a LogRecord without subclassing Logger everywhere.

Usage:
    from api.logging_utils import setup_logging, log_node_event
    setup_logging()  # call once, at process startup (see api/main.py)

    log_node_event(logger, node="planner", job_id=job_id, thread_id=thread_id,
                    duration_ms=123.4, model_used="gpt-4o")
"""
import json
import logging
import sys
import time
from typing import Any


class JsonFormatter(logging.Formatter):
    # Reserved LogRecord attributes we don't want echoed back out as
    # "extra" fields (these are already surfaced via the named JSON keys
    # below or are internal to logging itself).
    _RESERVED = frozenset(logging.LogRecord(
        "", 0, "", 0, "", (), None
    ).__dict__.keys()) | {"message", "asctime"}

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)

        # Anything passed via logger.info(..., extra={...}) lands as plain
        # attributes on the record — pull those in as structured fields.
        for key, value in record.__dict__.items():
            if key not in self._RESERVED and not key.startswith("_"):
                payload[key] = value

        return json.dumps(payload, default=str)


def setup_logging(level: int = logging.INFO) -> None:
    """Call once at process startup. Replaces any handlers already attached
    to the root logger (safe to call after logging.basicConfig() elsewhere —
    e.g. smoke_test.py / run_review.py call basicConfig with the plain
    default formatter; this overrides that for the API process only)."""
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)


def log_node_event(
    logger: logging.Logger,
    *,
    event: str = "node_complete",
    node: str,
    job_id: str,
    thread_id: str,
    duration_ms: float | None = None,
    model_used: str | None = None,
    fallback_triggered: bool | None = None,
    **extra: Any,
) -> None:
    """One structured log line per graph step. duration_ms is measured
    between consecutive stream chunks in api/routes.py's astream loop — with
    LangGraph's stream_mode="updates" this is the wall-clock time for
    whichever superstep just completed, which for the planner's fan-out
    (web_researcher + knowledge_retriever running concurrently) is the max
    of the two, not a true per-node duration. Flagging this as an
    approximation rather than presenting it as exact per-node timing."""
    logger.info(
        event,
        extra={
            "event": event,
            "node": node,
            "job_id": job_id,
            "thread_id": thread_id,
            "duration_ms": round(duration_ms, 1) if duration_ms is not None else None,
            "model_used": model_used,
            "fallback_triggered": fallback_triggered,
            **extra,
        },
    )


class StepTimer:
    """Tiny helper: t = StepTimer(); ... ; t.elapsed_ms()"""

    def __init__(self) -> None:
        self._start = time.monotonic()

    def elapsed_ms(self) -> float:
        now = time.monotonic()
        elapsed = (now - self._start) * 1000
        self._start = now
        return elapsed