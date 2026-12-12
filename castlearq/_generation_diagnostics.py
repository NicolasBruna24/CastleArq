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
_PHASES = ("validation", "preparation", "verification", "count", "generation", "renewal", "response", "cleanup", "stream")
_OUTCOMES = ("failure", "accepted", "tolerated", "rejected", "interrupted", "completed")
_REASONS = (
    "count_timeout", "generation_timeout", "runtime_http_error", "runtime_disconnected",
    "response_decode_error", "response_shape_invalid", "visible_text_missing",
    "token_count_missing", "token_count_invalid", "token_count_over_budget", "runtime_exited",
    "verification_failed", "cleanup_failed", "internal_error",
    "context_exceeded", "cancelled",
    "operation_timeout", "operation_revoked", "authorization_expired", "renewal_failed",
    "client_disconnected", "cleanup_unconfirmed", "workers_quarantined", "finish_not_stop", "finish_unknown",
    "stream_backpressure", "stream_runtime_error", "stream_failed", "tool_call_invalid",
)
_FINISH_REASONS = ("stop", "length", "tool_calls")
_TOOL_CHOICE_MODES = ("text", "auto", "none")
_VALIDATION_OUTCOMES = ("valid", "rejected")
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
    TOOLS_DISABLED = "tools_not_enabled"
    TOOL_DEFINITION_INVALID = "tool_definition_invalid"
    TOOL_SCHEMA_UNSUPPORTED = "tool_schema_unsupported"
    TOOL_CHOICE_INVALID = "tool_choice_invalid"
    TOOL_HISTORY_INVALID = "tool_history_invalid"
    TOOL_LIMIT_EXCEEDED = "tool_limit_exceeded"


class SSECode(str, Enum):
    """Private rejection codes for the observed runtime wire format."""

    HTTP_HEADERS = "http_headers"
    HTTP_CHUNK_SIZE = "http_chunk_size"
    HTTP_FINAL_CHUNK = "http_final_chunk"
    HTTP_BODY_LIMIT = "http_body_limit"
    HTTP_CHUNK_TRUNCATED = "http_chunk_truncated"
    HTTP_CHUNK_DELIMITER = "http_chunk_delimiter"
    SSE_LINE_LIMIT = "sse_line_limit"
    SSE_LINE_TRUNCATED = "sse_line_truncated"
    SSE_EVENT_LIMIT = "sse_event_limit"
    SSE_UTF8 = "sse_utf8"
    SSE_FIELD = "sse_field"
    SSE_RECORD_LIMIT = "sse_record_limit"
    SSE_DONE_MISSING = "sse_done_missing"
    JSON_DUPLICATE_KEY = "json_duplicate_key"
    JSON_NONFINITE = "json_nonfinite"
    JSON_INVALID = "json_invalid"
    JSON_ROOT = "json_root"
    USAGE_SHAPE = "usage_shape"
    USAGE_COMPLETION_TYPE = "usage_completion_type"
    USAGE_UNCACHED_MISMATCH = "usage_uncached_mismatch"
    CHUNK_ID = "chunk_id"
    CHUNK_ID_CHANGED = "chunk_id_changed"
    CHUNK_OBJECT = "chunk_object"
    CHUNK_AFTER_USAGE = "chunk_after_usage"
    USAGE_BEFORE_FINISH = "usage_before_finish"
    USAGE_COMPLETION_COUNT = "usage_completion_count"
    USAGE_INPUT_MISMATCH = "usage_input_mismatch"
    CHUNK_CHOICES = "chunk_choices"
    CHOICE_INDEX = "choice_index"
    TERMINAL_FINISH = "terminal_finish"
    DELTA_SHAPE = "delta_shape"
    DELTA_ROLE = "delta_role"
    DELTA_LEGACY_CALL = "delta_legacy_call"
    DELTA_FIELD = "delta_field"
    TOOL_NOT_ALLOWED = "tool_not_allowed"
    DELTA_CONTENT_TYPE = "delta_content_type"
    DELTA_REASONING = "delta_reasoning"
    TERMINAL_WITH_DELTA = "terminal_with_delta"
    TOOL_WITH_TEXT = "tool_with_text"
    TOOL_CARDINALITY = "tool_cardinality"
    TOOL_INDEX = "tool_index"
    TOOL_FRAGMENT_LIMIT = "tool_fragment_limit"
    TOOL_RETENTION_LIMIT = "tool_retention_limit"  # Historical diagnostic, no longer raised.
    TOOL_FUNCTION_SHAPE = "tool_function_shape"
    TOOL_INITIAL_ID = "tool_initial_id"
    TOOL_ID_CHANGED = "tool_id_changed"
    TOOL_TYPE_CHANGED = "tool_type_changed"
    TOOL_NAME_CHANGED = "tool_name_changed"
    TOOL_ARGUMENT_TYPE = "tool_argument_type"
    TOOL_ARGUMENT_UTF8 = "tool_argument_utf8"
    TOOL_ARGUMENT_LIMIT = "tool_argument_limit"
    TEXT_AFTER_TOOL = "text_after_tool"
    TEXT_UTF8 = "text_utf8"
    TEXT_LIMIT = "text_limit"
    TERMINAL_TOOL_MISSING = "terminal_tool_missing"
    TERMINAL_TEXT_SHAPE = "terminal_text_shape"
    TERMINAL_FINISH_MISSING = "terminal_finish_missing"
    TERMINAL_USAGE_MISSING = "terminal_usage_missing"
    SSE_AFTER_DONE = "sse_after_done"
    CHOICE_SHAPE = "choice_shape"
    TOOL_SHAPE = "tool_shape"
    TOOL_INITIAL_NAME = "tool_initial_name"
    TOOL_INITIAL_TYPE = "tool_initial_type"


@dataclass
class SSEProgress:
    """Only structural counters, never payloads or identifiers."""

    events_seen: int = 0
    events_accepted: int = 0
    event_bytes: int = 0
    choices: int | None = None
    calls: int | None = None
    tool_fragments: int = 0
    tool_event_bytes: int = 0
    argument_bytes: int = 0
    finish_accepted: bool = False
    usage_accepted: bool = False
    done_seen: bool = False
    eof_accepted: bool = False


def _sse_metadata(fields: dict[str, object]) -> dict[str, object]:
    code = fields.get("sse_code")
    if type(code) is not SSECode:
        return {}
    metadata: dict[str, object] = {"sse_code": code.value}
    progress = fields.get("sse_progress")
    if type(progress) is SSEProgress:
        for key, high in (
            ("events_seen", 8192), ("events_accepted", 8192), ("event_bytes", 65536),
            ("choices", 65536), ("calls", 65536), ("tool_fragments", 257),
            ("tool_event_bytes", 8 * 1024 * 1024), ("argument_bytes", 8192 + 65536),
        ):
            value = getattr(progress, key)
            if type(value) is int and 0 <= value <= high:
                metadata[key] = value
        if "tool_event_bytes" in metadata:
            metadata["retained_bytes"] = metadata["tool_event_bytes"]  # Transitional diagnostic alias.
        for key in ("finish_accepted", "usage_accepted", "done_seen", "eof_accepted"):
            value = getattr(progress, key)
            if type(value) is bool:
                metadata[key] = value
    return metadata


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
        if phase == "generation" and outcome == "failure" and reason == "response_shape_invalid":
            metadata = _sse_metadata(fields)
            if metadata:
                record["native_sse"] = metadata
        restriction = fields.get("restriction")
        if phase == "count" and outcome == "failure" and reason in _COUNT_FAILURES:
            restriction = Restriction.TOKEN_COUNT_UNAVAILABLE
        if type(restriction) is Restriction:
            record["restriction"] = restriction.value
        for key, low, high in (
            ("http_status", 100, 599),
            ("max_tokens", 1, (1 << 31) - 1),
            ("token_count", 1, (1 << 31) - 1),
            ("input_tokens", 1, (1 << 31) - 1),
            ("exit_code", -(1 << 31), (1 << 31) - 1),
            ("tool_count", 0, 8),
            ("tool_call_count", 0, 8),
            ("tool_definitions_bytes", 0, (1 << 31) - 1),
            ("tool_arguments_bytes", 0, (1 << 31) - 1),
            ("tool_event_bytes", 0, 8 * 1024 * 1024),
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
        for key in ("visible_text_present", "reasoning_present", "tool_call_present", "sanitized"):
            value = fields.get(key)
            if type(value) is bool:
                record[key] = value
        finish = fields.get("finish_reason")
        if type(finish) is str and finish in _FINISH_REASONS:
            record["finish_reason"] = finish
        choice_mode = fields.get("tool_choice_mode")
        if type(choice_mode) is str and choice_mode in _TOOL_CHOICE_MODES:
            record["tool_choice_mode"] = choice_mode
        validation = fields.get("validation_outcome")
        if type(validation) is str and validation in _VALIDATION_OUTCOMES:
            record["validation_outcome"] = validation
        cleanup = fields.get("cleanup_result")
        if type(cleanup) is str and cleanup in ("succeeded", "failed"):
            record["cleanup_result"] = cleanup
        if phase == "stream":
            for key in (
                "headers_ms", "start_ms", "first_delta_received_ms", "first_delta_sent_ms",
                "commit_ms", "stream_total_ms",
            ):
                value = fields.get(key)
                if type(value) in (int, float) and 0 <= value <= (1 << 31) - 1:
                    record[key] = round(value, 3)
            for key in ("stream_events", "stream_bytes"):
                value = fields.get(key)
                if type(value) is int and 0 <= value <= (1 << 31) - 1:
                    record[key] = value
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
