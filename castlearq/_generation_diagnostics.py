# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Local, best-effort diagnostics for generation and request restrictions."""

import json
import logging
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum

_LOG = logging.getLogger(__name__)
_ROUTES = ("run", "chat", "chat_openvino", "chat_create", "chat_restore", "http")
_PHASES = ("validation", "preparation", "verification", "count", "generation", "renewal", "response", "cleanup")
_OUTCOMES = ("failure", "accepted", "tolerated", "rejected", "interrupted", "completed")
_REASONS = (
    "count_timeout", "generation_timeout", "runtime_http_error", "runtime_disconnected",
    "response_decode_error", "response_shape_invalid", "visible_text_missing",
    "token_count_missing", "token_count_invalid", "token_count_over_budget", "runtime_exited",
    "verification_failed", "cleanup_failed", "internal_error",
    "context_exceeded", "cancelled",
    "operation_timeout", "operation_revoked", "authorization_expired", "renewal_failed",
    "client_disconnected", "cleanup_unconfirmed", "workers_quarantined", "finish_not_stop", "finish_unknown",
)
_FINISH_REASONS = ("stop", "length")
_COUNT_FAILURES = (
    "count_timeout", "runtime_http_error", "runtime_disconnected", "response_decode_error",
    "response_shape_invalid", "token_count_missing", "token_count_invalid",
)


class Restriction(str, Enum):
    REQUEST_BODY_BYTES = "request_body_bytes_exceeded"
    MESSAGE_BYTES = "message_bytes_exceeded"
    MESSAGE_CHARACTERS = "message_characters_exceeded"
    TURN_LIMIT = "turn_limit_exceeded"
    OPERATION_LIMIT = "operation_limit_exceeded"
    HISTORY_INVALID = "history_invalid"
    HISTORY_TURNS = "history_turn_limit_exceeded"
    HISTORY_MESSAGE_BYTES = "history_message_bytes_exceeded"
    HISTORY_CHARACTERS = "history_character_limit_exceeded"
    GENERATION_BUDGET = "generation_budget_invalid"
    CONTEXT_INPUT = "context_input_tokens_exceeded"
    CONTEXT_RESERVE = "context_generation_reserve_insufficient"
    RUNTIME_CONTEXT = "runtime_context_rejected"
    TOKEN_COUNT_UNAVAILABLE = "token_count_unavailable"


@dataclass
class _Attempt:
    identifier: str
    route: str
    thread: threading.Thread
    started: float
    failed: bool = False
    exit_seen: bool = False
    context_rejected: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


_CURRENT: ContextVar[_Attempt | None] = ContextVar("observed_generation", default=None)
_BOUND: ContextVar[tuple[_Attempt, threading.Thread] | None] = ContextVar("observed_worker", default=None)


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
    bound = _BOUND.get()
    if bound is not None and bound[1] is threading.current_thread():
        return bound[0]
    return None


def capture_attempt() -> _Attempt | None:
    return _current()


@contextmanager
def use_attempt(current: _Attempt | None):
    """Explicit association for workers owned by a single pilot turn."""
    token = _BOUND.set((current, threading.current_thread()) if current is not None else None)
    try:
        yield
    finally:
        _BOUND.reset(token)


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
        restriction = fields.get("restriction")
        if phase == "count" and outcome == "failure" and reason in _COUNT_FAILURES:
            restriction = Restriction.TOKEN_COUNT_UNAVAILABLE
        if type(restriction) is Restriction:
            record["restriction"] = restriction.value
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
        span = fields.get("phase_ms")
        if type(span) in (int, float) and 0 <= span <= (1 << 31) - 1:
            record["phase_ms"] = round(span, 3)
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


def claim_failure(reason: str, **fields: object) -> bool:
    """Keep the first failure and any independently evidenced process exit."""
    try:
        current = _current()
        if current is None:
            return False
        with current.lock:
            if reason == "runtime_exited":
                if current.exit_seen or type(fields.get("exit_code")) is not int:
                    return False
                current.exit_seen = True
            elif current.failed or current.context_rejected:
                return False
            current.failed = True
        return True
    except Exception:
        return False


def failure(phase: str, reason: str, **fields: object) -> None:
    if claim_failure(reason, **fields):
        event(phase, "failure", reason, **fields)


def reject_validation(route: str, restriction: Restriction, http_status: int) -> None:
    with nullcontext() if active() else attempt(route):
        event("validation", "rejected", restriction=restriction, http_status=http_status)


def reject_context(phase: str = "count", **fields: object) -> None:
    try:
        current = _current()
        if current is None:
            return
        with current.lock:
            if current.context_rejected:
                return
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
            with current.lock:
                current.failed = True
            event("cleanup", "failure", "cleanup_failed", cleanup_result="failed")
    except Exception:
        pass
