# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Local, best-effort diagnostics for observed GGUF generation."""

import json
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

_LOG = logging.getLogger(__name__)
_ROUTES = ("run", "chat")
_PHASES = ("verification", "count", "generation", "response", "cleanup")
_OUTCOMES = ("failure", "accepted", "tolerated", "rejected", "interrupted", "completed")
_REASONS = (
    "count_timeout", "generation_timeout", "runtime_http_error", "runtime_disconnected",
    "response_decode_error", "response_shape_invalid", "visible_text_missing",
    "token_count_missing", "token_count_invalid", "token_count_over_budget", "runtime_exited",
    "verification_failed", "cleanup_failed", "internal_error",
    "context_exceeded", "cancelled",
)
_FINISH_REASONS = ("stop", "length")


@dataclass
class _Attempt:
    identifier: str
    route: str
    thread: threading.Thread
    started: float
    failed: bool = False
    exit_seen: bool = False
    context_rejected: bool = False


_CURRENT: ContextVar[_Attempt | None] = ContextVar("observed_generation", default=None)


@contextmanager
def attempt(route: str | None):
    current = None
    try:
        if type(route) is str and route in _ROUTES:
            current = _Attempt(uuid.uuid4().hex, route, threading.current_thread(), time.monotonic())
    except Exception:
        pass
    token = None
    try:
        token = _CURRENT.set(current)
    except Exception:
        pass
    try:
        yield
    finally:
        if token is not None:
            _CURRENT.reset(token)


def _current() -> _Attempt | None:
    current = _CURRENT.get()
    # A context copied into a new thread must never inherit this attempt.
    if current is not None and current.thread is threading.current_thread():
        return current
    return None


def active() -> bool:
    return _current() is not None


def event(phase: str, outcome: str, reason: str | None = None, **fields: object) -> None:
    try:
        current = _current()
        if current is None or type(phase) is not str or type(outcome) is not str:
            return
        if phase not in _PHASES or outcome not in _OUTCOMES:
            return
        if reason is not None and (type(reason) is not str or reason not in _REASONS):
            return
        record = {
            "attempt_id": current.identifier, "route": current.route, "phase": phase,
            "outcome": outcome, "elapsed_ms": round((time.monotonic() - current.started) * 1000, 3),
        }
        if reason is not None:
            record["reason"] = reason
        for key, low, high in (
            ("http_status", 100, 599),
            ("max_tokens", 1, (1 << 31) - 1),
            ("token_count", 1, (1 << 31) - 1),
            ("exit_code", -(1 << 31), (1 << 31) - 1),
        ):
            value = fields.get(key)
            if type(value) is int and low <= value <= high:
                record[key] = value
        timeout = fields.get("timeout_seconds")
        if type(timeout) in (int, float) and 0 < timeout <= (1 << 31) - 1:
            record["timeout_seconds"] = timeout
        for key in ("visible_text_present", "reasoning_present"):
            value = fields.get(key)
            if type(value) is bool:
                record[key] = value
        finish = fields.get("finish_reason")
        if type(finish) is str and finish in _FINISH_REASONS:
            record["finish_reason"] = finish
        cleanup = fields.get("cleanup_result")
        if type(cleanup) is str and cleanup in ("succeeded", "failed"):
            record["cleanup_result"] = cleanup
        level = logging.WARNING if outcome == "failure" else logging.INFO
        _LOG.log(level, "observed_generation %s", json.dumps(record, allow_nan=False, sort_keys=True))
    except Exception:
        # A formatter, logging handler or diagnostic clock must never affect execution.
        pass


def failure(phase: str, reason: str, **fields: object) -> None:
    """Keep the first failure and any independently evidenced process exit."""
    try:
        current = _current()
        if current is None:
            return
        if reason == "runtime_exited":
            if current.exit_seen or type(fields.get("exit_code")) is not int:
                return
            current.exit_seen = True
        elif current.failed or current.context_rejected:
            return
        current.failed = True
        event(phase, "failure", reason, **fields)
    except Exception:
        pass


def reject_context(phase: str = "count", **fields: object) -> None:
    try:
        current = _current()
        if current is not None and not current.context_rejected:
            current.context_rejected = True
            event(phase, "rejected", "context_exceeded", **fields)
    except Exception:
        pass


def cleanup(*, succeeded: bool) -> None:
    try:
        current = _current()
        if current is None:
            return
        if succeeded:
            event("cleanup", "completed", cleanup_result="succeeded")
        else:
            current.failed = True
            event("cleanup", "failure", "cleanup_failed", cleanup_result="failed")
    except Exception:
        pass
