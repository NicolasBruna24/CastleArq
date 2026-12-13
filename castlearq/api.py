
# Copyright 2026 Nicolas Bruna
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local HTTP API (Fase 6.1, bloques 1-3.4).

Transport: ``http.server.ThreadingHTTPServer`` + ``BaseHTTPRequestHandler``
(stdlib only; no third-party dependencies).

Architecture: HTTP is a thin transport over the existing application/core
layer. This module never calls the CLI and never executes shell commands.
It reuses the catalog (``castlearq.model_catalog``), the identity mapping
(``castlearq.model_identity``) and the local artifact store (``castlearq.model_store``)
directly, and maps their results into explicit API DTOs.

Block 1 endpoints (read-only):

- ``GET /health``      -> liveness + project version.
- ``GET /v1/models``   -> catalog models with safe, API-appropriate fields.
- ``GET /v1/artifacts``-> locally stored artifacts, deterministic order.

Block 2 endpoint:

- ``POST /v1/run``     -> one-shot execution through the SAME use case as the
  CLI ``execute`` command (``castlearq.execute_model.execute_model``), preceded by
  the strict compatibility evaluation and its admission gate
  (``evaluate_model_compatibility`` -> ``to_admission``), exactly as ratified
  in ``docs/B9.51-http-admission-contract-decision.md`` (B9.52). One global
  execution lock, taken after validation and before evaluation and released in
  ``finally``: a second concurrent request gets HTTP 409, and there is no
  queue. Status mapping: 400 malformed, 404 unknown model, 409 lock busy,
  403 admission denied, 422 preparation failure, 500 evaluation ERROR (which
  is not a denial), 503 runtime/runner failure, 200 success. Rejection bodies
  expose only ``admission.status``/``admission.verdict`` -- never checks,
  evidence, paths or exception details.

Block 3.1 endpoints (chat session lifecycle):

- ``POST /v1/chat/sessions``          -> open a session through the shared
  chat pipeline (``castlearq.run_service.open_chat_session``); HTTP 201. Opening a
  session starts a model, so B9.52 applies the same admission contract and
  takes the same ``run_lock`` (released as soon as the launch completes, never
  held for the session's lifetime).
- ``GET /v1/chat/sessions/{id}``      -> session metadata (no history yet).
- ``DELETE /v1/chat/sessions/{id}``   -> ``session.close()`` + unregister;
  204 when the session exists and is idle, 409 while it is processing a turn
  (full contract in the handler docstring).

Block 3.2 endpoint (turns, per-session concurrency):

- ``POST /v1/chat/sessions/{id}/turns`` -> one prompt on a live session,
  submitted through the session's own ``send()`` (the existing state machine
  in ``castlearq.chat`` decides what a session accepts); HTTP 200 with
  ``session_id``, ``response`` and ``turn_count``.

  Exclusion is strictly per session: every registered session owns one turn
  slot (``_ChatSessionEntry.turn_lock``) claimed non-blockingly for the whole
  generation, so a second concurrent turn for the same session is rejected
  immediately with HTTP 409 while different sessions run independently (there
  is no server-wide turn lock, and no queue, scheduling or retry). A turn is
  counted only after a successful generation, and ``turn_count`` is read from
  the session's own completed-turn log rather than a parallel API counter.
  ``DELETE`` uses the same slot, so a session whose turn is generating is
  reported as busy (409) instead of being closed underneath it. Sessions live
  only in memory, are capped by ``MAX_CHAT_SESSIONS`` and are closed in an
  orderly fashion when the server shuts down. Streaming/SSE, OpenAI
  compatibility, downloads via API, auth/TLS, persistence, job queues and
  Ollama integration are NOT part of this block.

Block 3.3 (lifecycle hardening, shutdown gate):

- ``_ChatSessionRegistry.close_all()`` flips a shutdown gate in the same
  critical section that drains the map, and ``register()`` checks that gate
  under the same lock. A create request racing shutdown therefore has exactly
  two deterministic outcomes: its already-registered session is closed by
  ``close_all()``, or its registration is rejected and the create handler
  closes the just-launched session immediately (503). No session or runtime
  can outlive the shutdown as an orphan, and once the gate is set no new
  session can ever be registered (create answers 503 "server is shutting
  down"). Shutdown signals chat sessions before joining in-flight handlers.

Block 3.4 (contract & reliability hardening):

- ``Content-Length: 0`` (or a missing Content-Length) on any POST that shares
  ``_read_json_body`` (``/v1/run``, session create, turns) now answers a
  deterministic 400 ``"request body is required"`` instead of silently closing
  the connection. Invalid/oversized/read-error bodies keep their own answers
  and never get a second response.
- Error messages match the session's observable state: a FAILED session
  answers 409 ``"chat session has failed"`` (GET reports ``status: failed``);
  a CLOSED session keeps answering 409 ``"chat session is closed"``. No new
  states, codes or exception hierarchy.
- Infrastructure error paths are traced in the log (module logger
  ``castlearq.api``): failed session closes in ``close_all``/``server_close``,
  a released-unheld turn slot, and expected client disconnects mid-turn.
  Prompts and client payloads are never logged.

Safety rules enforced here:

- The server only binds loopback interfaces (default ``127.0.0.1``);
  non-loopback hosts are rejected explicitly at construction time.
- DTOs never expose local paths, argv, environment or internal objects.
- Errors are reported as JSON without stack traces.
"""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import logging
import re
import select
import signal
import sys
import threading
import time
import uuid
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from ._verity import ProtectedGGUF
from . import _generation_diagnostics as generation_diagnostics
from ._generation_diagnostics import Restriction
from ._observed_chat_stream import StreamOutput, StreamProtocolError
from ._prolonged_chat import (
    EGRESS, EXPERIMENTAL_TARGET, OPERATION_SECONDS, ProlongedChatPolicy, ProlongedTurn, ProlongedTurnError,
)
from ._resident_context import ResidentContextEstimateError
from .chat import (
    DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES,
    ChatContextLimitError, ChatResponseMissingError, ChatSessionClosedError, ChatSessionConfigError, ChatSessionError,
    ChatTokenLimitError, ChatTurn, ChatTurnInterrupted, ObservedLlamaServerChatSession,
    OpenVINOChatTurnCancelled,
    OpenVINOChatAuthorizationError, OpenVINOChatSession, observed_chat_messages,
    validate_observed_chat_max_message_bytes,
)
from .evaluate_compatibility import evaluate_model_compatibility, to_admission
from .evaluation_admission import apply_policy_to_admission
from .application_wiring import compose_execute_model_dependencies
from .admission import EvaluationAdmission
from .execute_model import (
    ExecuteAdmissionDeniedError,
    ExecuteModelDependencies,
    ExecutePreparationError,
    ExecutionDestinationError,
    ExecutionDestinationErrorCode,
    _check_admission,
    _validate_prepared_evaluation,
    execute_model,
    validate_execution_backend,
)
from .execution_flow import prepare_execute_evaluation
from .execution import (
    ExecutionDiagnostics,
    ExecutionResult,
    RuntimeMetrics, RuntimeMetricSource,
    validate_max_tokens,
)
from .offload_evidence import GpuOffloadEvidence
from .runtime_artifact_evidence import RuntimeArtifactEvidence
from .runtime_devices import RuntimeDevice
from .model_catalog import get_catalog
from .model_identity import downloadable_locator
from .model_hub_http import ModelHubHTTP, PREFIX as MODEL_HUB_PREFIX
from .model_store import ModelStore, StoredArtifact, UnsafePathError
from .version import get_version
from .models import ArtifactState, ModelSpec
from .runtimes import RuntimeAvailability
from .gguf_reader import GGUFReadError, has_chat_template
from .runtime_artifact_observer import (
    _GenerationHTTPDeadline,
    OBSERVED_CHAT_DEFAULT_CONTEXT, OBSERVED_CHAT_DEFAULT_TOKENS, OBSERVED_CHAT_MAX_TOKENS,
    ObservedChatContextPolicy, observed_chat_max_tokens,
    GGUFLoadTarget, LlamaServerLoadObserver, RuntimeContextLimitError, RuntimeContextMismatchError,
    RuntimeContextProfileError, RuntimeContextVerificationError,
    RuntimeObservationError, RuntimeResourceError, VerifiedGGUFLoad,
)
from .run_service import (
    ChatDependencies,
    ChatLaunchFailedError,
    ChatSessionOpened,
    ModelNotFoundError,
    RunPreparationFailedError,
    open_chat_session,
)
from .resolver import ModelArtifactResolutionError, ModelArtifactResolver, ResolvedModelArtifact
from .openvino_resolution import (
    resolve_openvino_artifact,
    OpenVINOResolutionError,
    OpenVINOArtifactIdentity,
)
from .openvino_compatibility import _detect_openvino_runtime, evaluate_openvino_compatibility
from .openvino_admission import apply_openvino_policy_to_admission, decide_openvino
from .openvino_preparation import prepare_openvino_execution, OpenVINOPreparationError
from .openvino_inference import (
    OpenVINOInferenceService,
    OpenVINOInferenceError,
    MissingDependencyError,
    PipelineInitError,
    GenerationError,
    InvalidArtifactError,
    AdmissionError,
)
from .openvino_admission_linkage import require_openvino_admission
from .execution_preparation import AdmissionDeniedError, validate_admission_content_binding

# Module-level logger for infrastructure paths that run outside a request
# handler (registry bookkeeping, shutdown) and therefore cannot use the
# handler's ``log_error``. Only failure details are logged, never prompts or
# client payloads.
_LOG = logging.getLogger("castlearq.api")

__all__ = [
    "APIConfigurationError",
    "ArtifactDTO",
    "MAX_CHAT_SESSIONS",
    "MAX_REQUEST_BODY_BYTES",
    "DRAIN_CAP_BYTES",
    "ChatSessionRequestDTO",
    "ChatSessionResponseDTO",
    "ChatTurnRequestDTO",
    "ChatTurnResponseDTO",
    "ModelDTO",
    "RunRequestDTO",
    "RunResponseDTO",
    "build_server",
    "get_version",
    "list_artifact_dtos",
    "list_model_dtos",
    "parse_chat_session_request",
    "parse_chat_turn_request",
    "run_response_from_execution",
    "serve",
]

# Requests are GET-only in this block; a generous limit guards against
# oversized (or future) request bodies even though GET carries no body.
MAX_REQUEST_BODY_BYTES = 1024 * 1024

# After an early 413 the announced body is drained (discarded, never kept)
# so the client can finish sending and reliably read the response instead
# of hitting a TCP RST mid-upload (BrokenPipeError). ``DRAIN_CAP_BYTES``
# bounds how much we are ever willing to consume: a body slightly over the
# limit is drained; a Content-Length beyond the cap is refused with the
# 413 and an immediate connection close — draining it would reward abuse.
# The cap is comfortably above the request limit (never a memory copy: the
# bytes are discarded chunk by chunk).
DRAIN_CAP_BYTES = 8 * 1024 * 1024
_DRAIN_CHUNK_BYTES = 64 * 1024

# Stable, machine-readable error codes for CastleArq Core HTTP responses.
# These are additive to the human-readable ``error`` message: callers can
# rely on ``error_code`` for programmatic handling while ``error`` may evolve
# freely. Codes are stable across versions.
ERROR_CODE_REQUEST_INVALID = "REQUEST_INVALID"
ERROR_CODE_MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
ERROR_CODE_ROUTE_NOT_FOUND = "ROUTE_NOT_FOUND"
ERROR_CODE_CHAT_SESSION_NOT_FOUND = "CHAT_SESSION_NOT_FOUND"
ERROR_CODE_LOCK_BUSY = "LOCK_BUSY"
ERROR_CODE_RUNTIME_NOT_FOUND = "RUNTIME_NOT_FOUND"
ERROR_CODE_RUNTIME_UNUSABLE = "RUNTIME_UNUSABLE"
ERROR_CODE_MODEL_INCOMPATIBLE = "MODEL_INCOMPATIBLE"
ERROR_CODE_ADMISSION_INSUFFICIENT_EVIDENCE = "ADMISSION_INSUFFICIENT_EVIDENCE"
ERROR_CODE_ADMISSION_NOT_EVALUATED = "ADMISSION_NOT_EVALUATED"
ERROR_CODE_EXECUTION_DESTINATION_UNAVAILABLE = "EXECUTION_DESTINATION_UNAVAILABLE"
ERROR_CODE_EXECUTION_PREPARATION_FAILED = "EXECUTION_PREPARATION_FAILED"
ERROR_CODE_EVALUATION_ERROR = "EVALUATION_ERROR"
ERROR_CODE_INTERNAL_ERROR = "INTERNAL_ERROR"
ERROR_CODE_EXECUTION_FAILED = "EXECUTION_FAILED"


#: Keys that callers must never be able to overwrite through ``**extra``.
_RESERVED_ERROR_KEYS = frozenset({"error", "error_code"})


def _error_body(code: str, message: str, **extra: object) -> dict[str, object]:
    """Build a JSON error body with a stable ``error_code``.

    ``error_code`` identifies the cause of the error in a stable,
    machine-readable way. ``error`` remains a human-readable message that
    may evolve freely. Additional keyword arguments are folded into the
    body verbatim (e.g. ``admission``). Reserved keys ``error`` and
    ``error_code`` are never overwritten by extra fields.
    """
    body: dict[str, object] = {"error": message, "error_code": code}
    for key, value in extra.items():
        if key not in _RESERVED_ERROR_KEYS:
            body[key] = value
    return body


def _drain_request_body(rfile, length: int) -> None:
    """Discard an announced request body after an early rejection.

    Reads at most ``min(length, DRAIN_CAP_BYTES)`` bytes in small chunks and
    drops them immediately (nothing is accumulated in memory), so a client
    that is still uploading can finish sending and reliably read the 413
    instead of receiving a TCP reset mid-send. A Content-Length beyond
    ``DRAIN_CAP_BYTES`` is never drained at all: the connection is simply
    closed, since consuming unbounded input would reward abuse. Read errors
    are swallowed — the 413 was already sent; the connection closes anyway.
    """
    if length > DRAIN_CAP_BYTES:
        return
    remaining = length
    try:
        while remaining > 0:
            chunk = rfile.read(min(remaining, _DRAIN_CHUNK_BYTES))
            if not chunk:
                break
            remaining -= len(chunk)
            del chunk  # discarded immediately; never accumulated
    except OSError:
        pass

# Block 3.1: hard cap on concurrent in-memory chat sessions. Small on
# purpose (each session holds a loaded model process); no dynamic config yet.
MAX_CHAT_SESSIONS = 4

_LOOPBACK_HOSTNAMES = frozenset({"localhost"})


class APIConfigurationError(Exception):
    """Raised when the API server would be configured unsafely."""


# ---------------------------------------------------------------------------
# Version
# ---------------------------------------------------------------------------


# Version resolution is implemented in castlearq.version and shared with the CLI.


# ---------------------------------------------------------------------------
# DTOs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelDTO:
    """API-safe projection of one catalog :class:`ModelSpec`.

    Contains only static catalog metadata and the downloadability predicate
    from ``castlearq.model_identity``. No paths, argv, environment or runtime
    objects are exposed.
    """

    model_id: str
    name: str
    provider: str
    family: str
    task: str
    architecture: str
    parameter_count_b: float | None
    context_length: int | None
    supported_runtimes: tuple[str, ...]
    supported_backends: tuple[str, ...]
    quantizations: tuple[str, ...]
    downloadable: bool
    download_source: str | None
    download_repository: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "provider": self.provider,
            "family": self.family,
            "task": self.task,
            "architecture": self.architecture,
            "parameter_count_b": self.parameter_count_b,
            "context_length": self.context_length,
            "supported_runtimes": list(self.supported_runtimes),
            "supported_backends": list(self.supported_backends),
            "quantizations": list(self.quantizations),
            "downloadable": self.downloadable,
            "download_source": self.download_source,
            "download_repository": self.download_repository,
        }


@dataclass(frozen=True)
class ArtifactDTO:
    """API-safe projection of one locally stored artifact.

    ``model_id``/``filename``/... are ``None`` for entries whose manifest
    could not be inspected. ``message`` only ever carries the store's own
    short, path-free inspection notes; entries with an unparseable manifest
    are collapsed to the generic ``"invalid manifest"`` note because their
    raw error text may embed absolute paths.
    """

    model_id: str | None
    filename: str | None
    quantization: str | None
    backend: str | None
    format: str | None
    size_bytes: int | None
    state: str
    artifact_id: str | None
    content_id: str | None
    message: str | None
    split: dict[str, object] | None = None
    single_gguf: bool = field(default=False, repr=False, compare=False)
    manifest_path: Path | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "filename": self.filename,
            "quantization": self.quantization,
            "backend": self.backend,
            "format": self.format,
            "size_bytes": self.size_bytes,
            "state": self.state,
            "artifact_id": self.artifact_id,
            "content_id": self.content_id,
            "message": self.message,
            **({"split": self.split} if self.split is not None else {}),
        }


_RUN_REQUEST_FIELDS = frozenset(
    {
        "model_id",
        "prompt",
        "quantization",
        "filename",
        "timeout",
        "max_tokens",
        "backend",
        "artifact_id",
        "content_id",
    }
)


@dataclass(frozen=True)
class RunRequestDTO:
    """Validated ``POST /v1/run`` input. Only process-safe selection fields."""

    model_id: str
    prompt: str
    quantization: str | None = None
    filename: str | None = None
    timeout: float | None = None
    max_tokens: int | None = None
    backend: str | None = None
    artifact_id: str | None = None
    content_id: str | None = None


@dataclass(frozen=True)
class RunResponseDTO:
    """API-safe projection of a successful run (never argv/env/paths).

    Observability v1 (ratified): ``execution`` and ``runtime_metrics``
    are allow-list projections of ``ExecutionDiagnostics`` and
    ``RuntimeMetrics`` (object or ``None``); absent values stay ``None``
    (JSON ``null``), never invented zeros.
    """

    model_id: str
    output: str
    exit_code: int | None
    warnings: tuple[str, ...]
    execution: dict[str, object] | None = None
    runtime_metrics: dict[str, object] | None = None
    execution_evidence: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "output": self.output,
            "exit_code": self.exit_code,
            "warnings": list(self.warnings),
            "execution": self.execution,
            "runtime_metrics": self.runtime_metrics,
            "execution_evidence": self.execution_evidence,
        }


def parse_run_request(payload: object) -> RunRequestDTO:
    """Validate raw JSON into a :class:`RunRequestDTO` or raise ``ValueError``."""
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    unknown = sorted(set(payload) - _RUN_REQUEST_FIELDS)
    if unknown:
        raise ValueError(f"unknown field: {unknown[0]}")
    for required in ("model_id", "prompt"):
        if required not in payload:
            raise ValueError(f"missing required field: {required}")
    model_id = payload["model_id"]
    prompt = payload["prompt"]
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    quantization = payload.get("quantization")
    if quantization is not None and (
        not isinstance(quantization, str) or not quantization.strip()
    ):
        raise ValueError("quantization must be a non-empty string")
    filename = payload.get("filename")
    if filename is not None and (
        not isinstance(filename, str) or not filename.strip()
    ):
        raise ValueError("filename must be a non-empty string")
    timeout = payload.get("timeout")
    if timeout is not None:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or timeout != timeout  # NaN
            or timeout in (float("inf"), float("-inf"))
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive number")
        timeout = float(timeout)
    try:
        backend = validate_execution_backend(payload.get("backend"))
    except ValueError as error:
        raise ValueError(str(error)) from error
    artifact_id = payload.get("artifact_id")
    if artifact_id is not None and (
        not isinstance(artifact_id, str) or not artifact_id.strip()
    ):
        raise ValueError("artifact_id must be a non-empty string")
    content_id = payload.get("content_id")
    if content_id is not None and (
        not isinstance(content_id, str) or not content_id.strip()
    ):
        raise ValueError("content_id must be a non-empty string")
    try:
        if "max_tokens" in payload and payload["max_tokens"] is None:
            raise ValueError("max_tokens must be a positive integer")
        max_tokens = (
            validate_max_tokens(payload["max_tokens"])
            if "max_tokens" in payload
            else None
        )
    except ValueError as error:
        raise ValueError(str(error)) from error
    return RunRequestDTO(
        model_id=model_id,
        prompt=prompt,
        quantization=quantization,
        filename=filename,
        timeout=timeout,
        max_tokens=max_tokens,
        backend=backend,
        artifact_id=artifact_id,
        content_id=content_id,
    )


@dataclass(frozen=True)
class ChatSessionRequestDTO:
    """Validated ``POST /v1/chat/sessions`` payload (logical selectors only).

    ``artifact_id`` and ``content_id`` are optional selectors that let the
    caller pick one concrete executable artifact when several share the same
    ``model_id``. They are optional so existing clients that do not send them
    keep working with the previous resolution behavior.
    """

    model_id: str
    quantization: str | None = None
    filename: str | None = None
    device: str = "CPU"
    artifact_id: str | None = None
    content_id: str | None = None
    mode: str | None = None
    initial_turns: tuple[ChatTurn, ...] | None = None
    device_fingerprint: str | None = None

    context_size: int | None = None


@dataclass(frozen=True)
class ChatSessionResponseDTO:
    """Safe session metadata; never carries paths, argv, env or processes."""

    session_id: str
    model_id: str
    status: str
    turn_count: int = 0
    mode: str | None = None
    device: str | None = None
    generation_limits: dict[str, int | str] | None = None
    restored_turn_count: int | None = None
    device_fingerprint: str | None = None

    execution_evidence: dict[str, object] | None = None
    context_size: int | None = None
    openvino_identity: OpenVINOArtifactIdentity | None = None
    openvino_cancel_supported: bool = False

    def to_create_json(self) -> dict:
        return {
            "session_id": self.session_id,
            "model_id": self.model_id,
            "status": self.status,
            **({"mode": self.mode, "cancel_supported": (
                self.mode == _OBSERVED_CHAT_MODE or self.openvino_cancel_supported
            )} if self.mode else {}),
            **({"device": self.device} if self.device is not None else {}),
            **({"runtime_metrics_supported": self.device == "CPU"} if self.mode == _OPENVINO_CHAT_MODE else {}),
            **({"generation_limits": self.generation_limits} if self.generation_limits is not None else {}),
            **({"restored_turn_count": self.restored_turn_count} if self.restored_turn_count is not None else {}),
            **({"device_fingerprint": self.device_fingerprint} if self.device_fingerprint is not None else {}),
            **({"execution_evidence": self.execution_evidence} if self.execution_evidence is not None else {}),
            **({"context_size": self.context_size} if self.context_size is not None else {}),
            **({
                "backend": self.openvino_identity.backend,
                "artifact_id": self.openvino_identity.artifact_id,
                "content_id": self.openvino_identity.content_id,
            } if self.openvino_identity is not None else {}),
        }

    def to_json(self) -> dict:
        return {**self.to_create_json(), "turn_count": self.turn_count}


@dataclass(frozen=True)
class ChatTurnRequestDTO:
    """Validated ``POST /v1/chat/sessions/{id}/turns`` payload.

    Sessions that support cancellation may include an operation identity.
    """

    prompt: str
    operation_id: str | None = None
    max_tokens: int | None = None


@dataclass(frozen=True)
class ChatTurnResponseDTO:
    """API-safe projection of one completed turn (never paths or processes)."""

    session_id: str
    response: str
    turn_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "session_id": self.session_id,
            "response": self.response,
            "turn_count": self.turn_count,
        }


_OBSERVED_CHAT_MODE = "observed_gguf"
_OPENVINO_CHAT_MODE = "openvino"
_OPENVINO_RESTORED_USER_MAX_MESSAGE_BYTES = 4096

_CHAT_SESSION_ALLOWED_FIELDS = frozenset(
    {"model_id", "quantization", "filename", "device", "artifact_id", "content_id", "mode",
     "initial_history", "device_fingerprint", "context_size"}
)


class _InitialHistoryError(ValueError):
    """A restoration payload cannot seed complete, ordered turns."""

    def __init__(self, message: str, restriction: Restriction = Restriction.HISTORY_INVALID) -> None:
        super().__init__(message)
        self.restriction = restriction


def _parse_initial_history(
    raw: object, *, openvino: bool, max_user_message_bytes: int,
) -> tuple[ChatTurn, ...]:
    max_messages = 2 * (
        OpenVINOChatSession.max_history_turns if openvino else ObservedLlamaServerChatSession.max_turns - 1
    )
    history_shape_error = "initial_history must contain ordered, complete turns with room for a new turn"
    if not isinstance(raw, list) or len(raw) % 2:
        raise _InitialHistoryError(history_shape_error)
    if len(raw) > max_messages:
        raise _InitialHistoryError(history_shape_error, Restriction.HISTORY_TURNS)

    messages = []
    for index, message in enumerate(raw):
        expected_role = "user" if index % 2 == 0 else "assistant"
        if not isinstance(message, dict) or set(message) != {"role", "content"} or message["role"] != expected_role:
            raise _InitialHistoryError("initial_history must alternate user and assistant messages")
        content = message["content"]
        if not isinstance(content, str) or not content.strip():
            raise _InitialHistoryError("initial_history content must be a non-empty string")
        try:
            size = len(content.encode("utf-8"))
        except UnicodeEncodeError:
            raise _InitialHistoryError("initial_history content must be valid UTF-8") from None
        if expected_role == "user" and size > max_user_message_bytes:
            raise _InitialHistoryError(
                "initial_history message exceeds the byte limit", Restriction.HISTORY_MESSAGE_BYTES,
            )
        messages.append(content)
    if openvino and sum(map(len, messages)) >= OpenVINOChatSession.max_history_chars:
        raise _InitialHistoryError(
            "initial_history exceeds the OpenVINO history limit with room for a new prompt",
            Restriction.HISTORY_CHARACTERS,
        )
    return tuple(ChatTurn(user, assistant) for user, assistant in zip(messages[::2], messages[1::2]))


def parse_chat_session_request(
    payload: object, *, observed_chat_max_message_bytes: int = DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES,
) -> ChatSessionRequestDTO:
    """Validate a chat-session creation payload with run-style strictness."""
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    unknown = sorted(set(payload) - _CHAT_SESSION_ALLOWED_FIELDS)
    if unknown:
        raise ValueError(f"unknown field: {unknown[0]}")
    model_id = payload.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    quantization = payload.get("quantization")
    if quantization is not None and (
        not isinstance(quantization, str) or not quantization.strip()
    ):
        raise ValueError("quantization must be a non-empty string when provided")
    filename = payload.get("filename")
    if filename is not None and (
        not isinstance(filename, str) or not filename.strip()
    ):
        raise ValueError("filename must be a non-empty string when provided")
    device = payload.get("device", "CPU")
    artifact_id = payload.get("artifact_id")
    if artifact_id is not None and (
        not isinstance(artifact_id, str) or not artifact_id.strip()
    ):
        raise ValueError("artifact_id must be a non-empty string when provided")
    content_id = payload.get("content_id")
    if content_id is not None and (
        not isinstance(content_id, str) or not content_id.strip()
    ):
        raise ValueError("content_id must be a non-empty string when provided")
    mode = payload.get("mode")
    if "mode" in payload and mode not in (_OBSERVED_CHAT_MODE, _OPENVINO_CHAT_MODE):
        raise ValueError("unsupported chat session mode")
    if mode == _OBSERVED_CHAT_MODE:
        if (
            "device" not in payload or content_id is None
            or not isinstance(device, str) or (device != "CPU" and not re.fullmatch(r"Vulkan[0-9]+", device))
        ):
            raise ValueError("observed GGUF chat requires an explicit CPU or Vulkan device and content_id")
    elif device not in ("CPU", "GPU"):
        raise ValueError("device must be CPU or GPU")
    initial_turns = None
    if "initial_history" in payload:
        if mode == _OPENVINO_CHAT_MODE:
            if not artifact_id or not content_id or "device" not in payload:
                raise _InitialHistoryError("OpenVINO restoration requires artifact_id, content_id and explicit device")
        elif mode != _OBSERVED_CHAT_MODE or not artifact_id:
            raise _InitialHistoryError("initial_history requires observed GGUF chat and artifact_id")
        initial_turns = _parse_initial_history(
            payload["initial_history"],
            openvino=mode == _OPENVINO_CHAT_MODE,
            max_user_message_bytes=(observed_chat_max_message_bytes if mode == _OBSERVED_CHAT_MODE
                                    else _OPENVINO_RESTORED_USER_MAX_MESSAGE_BYTES),
        )
    fingerprint = payload.get("device_fingerprint")
    if "device_fingerprint" in payload and (
        mode != _OBSERVED_CHAT_MODE or device == "CPU" or not isinstance(fingerprint, str)
        or not re.fullmatch(r"[0-9a-f]{64}", fingerprint)
    ):
        raise ValueError("device_fingerprint requires an observed Vulkan device and a SHA-256 fingerprint")
    if mode == _OBSERVED_CHAT_MODE and initial_turns is not None and device != "CPU" and fingerprint is None:
        raise ValueError("Vulkan history restoration requires device_fingerprint")
    context_size = payload.get("context_size")
    if "context_size" in payload and (
        mode != _OBSERVED_CHAT_MODE or type(context_size) is not int or context_size <= 0
    ):
        raise ValueError("context_size requires observed GGUF chat and a positive integer")
    return ChatSessionRequestDTO(
        model_id=model_id.strip(),
        quantization=quantization.strip() if quantization is not None else None,
        filename=filename.strip() if filename is not None else None,
        device=device,
        artifact_id=artifact_id.strip() if artifact_id is not None else None,
        content_id=content_id.strip() if content_id is not None else None,
        mode=mode,
        initial_turns=initial_turns,
        device_fingerprint=fingerprint,
        context_size=context_size,
    )


_CHAT_TURN_ALLOWED_FIELDS = frozenset({"prompt", "operation_id", "max_tokens"})


class _ChatTurnBudgetError(ValueError):
    """The HTTP turn payload exceeds the supported generation budget range."""


def parse_chat_turn_request(
    payload: object, *, max_allowed_tokens: int = OBSERVED_CHAT_MAX_TOKENS,
) -> ChatTurnRequestDTO:
    """Validate a chat-turn payload with the same run-style strictness.

    A non-empty string prompt is required. The handler validates which
    controls are supported by the session.
    """
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    unknown = sorted(set(payload) - _CHAT_TURN_ALLOWED_FIELDS)
    if unknown:
        raise ValueError(f"unknown field: {unknown[0]}")
    if "prompt" not in payload:
        raise ValueError("missing required field: prompt")
    prompt = payload["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    operation_id = _parse_chat_operation(payload["operation_id"]) if "operation_id" in payload else None
    max_tokens = payload.get("max_tokens")
    if "max_tokens" in payload and (type(max_tokens) is not int or not 1 <= max_tokens <= max_allowed_tokens):
        raise _ChatTurnBudgetError(f"max_tokens must be an integer between 1 and {max_allowed_tokens}")
    return ChatTurnRequestDTO(prompt=prompt, operation_id=operation_id, max_tokens=max_tokens)


def _parse_chat_operation(raw: object) -> str:
    try:
        if not isinstance(raw, str):
            raise ValueError
        operation = uuid.UUID(raw)
        if operation.version != 4 or str(operation) != raw:
            raise ValueError
        return str(operation)
    except ValueError:
        raise ValueError("operation_id must be a canonical UUID v4") from None


def parse_session_id(raw: str) -> str:
    """Validate a ``{session_id}`` path segment as a server-issued UUID."""
    candidate = (raw or "").strip()
    if not candidate:
        raise ValueError("session_id must be a non-empty string")
    try:
        return str(uuid.UUID(candidate, version=4))
    except (ValueError, AttributeError, TypeError) as error:
        raise ValueError(f"invalid session_id: {raw!r}") from error


def _public_chat_status(session: Any) -> str:
    """Map the internal session state to the public lifecycle vocabulary."""
    state = getattr(session, "state", None)
    value = getattr(state, "value", state)
    text = str(value) if value is not None else ""
    mapping = {
        "starting": "starting",
        "ready": "ready",
        "generating": "generating",
        "cancelling": "canceling",
        "canceling": "canceling",
        "closed": "closed",
        "failed": "failed",
    }
    return mapping.get(text.strip().lower(), "ready")


def _session_turn_count(session: Any) -> int:
    if isinstance(session, OpenVINOChatSession):
        return session.turn_count
    turns = getattr(session, "turns", ())
    try:
        return int(len(turns))
    except TypeError:
        return 0


def _chat_generation_limits(session: Any) -> dict[str, int | str] | None:
    if isinstance(session, OpenVINOChatSession):
        return {
            "min_tokens": 1,
            "default_max_tokens": session.max_tokens,
            "max_tokens": session.max_generation_tokens,
            "scope": "legacy_contract",
        }
    if not isinstance(session, ObservedLlamaServerChatSession):
        return None
    context = session.context_tokens
    return {
        "min_tokens": 1,
        "default_max_tokens": session.max_tokens,
        "max_tokens": session.max_generation_tokens,
        "scope": "session_context_ceiling" if context is not None else "legacy_contract",
        **({"context_tokens": context} if context is not None else {}),
    }


@dataclass
class _ChatSessionEntry:
    """One live session plus its per-session turn slot (Block 3.2).

    ``turn_lock`` provides the per-session mutual exclusion: at most one turn
    may generate on a session at a time. It is only acquired/released through
    the registry, never held across the registry lock, and it is independent
    per session (there is no server-wide turn lock).
    """

    session: Any
    model_id: str
    turn_lock: threading.Lock = field(default_factory=threading.Lock)

    mode: str | None = None
    device: str | None = None
    execution_evidence: dict[str, object] | None = None

    @property
    def openvino_cancel_supported(self) -> bool:
        return (self.mode == _OPENVINO_CHAT_MODE and self.device == "CPU"
                and getattr(self.session, "cancel_supported", False))


class _ChatSessionLimitReached(Exception):
    """Internal signal: the registry is at MAX_CHAT_SESSIONS."""


class _ChatSessionNotFound(Exception):
    """Internal signal: no live session is registered under that id."""


class _ChatSessionBusy(Exception):
    """Internal signal: the session is already processing a turn."""


class _ChatRegistryClosing(Exception):
    """Internal signal: shutdown started; no new session may be registered."""


class _ChatSessionRegistry:
    """Thread-safe in-memory store of live chat sessions (no persistence)."""

    def __init__(self, max_sessions: int = MAX_CHAT_SESSIONS) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, _ChatSessionEntry] = {}
        self._max_sessions = max_sessions
        # Block 3.3 shutdown gate: flipped under ``self._lock`` by
        # ``close_all()`` and checked under the same lock by ``register()``,
        # so the gate and the drain are atomic with respect to registration.
        self._closing = False

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def has_observed_chat(self) -> bool:
        with self._lock:
            return any(entry.mode == _OBSERVED_CHAT_MODE for entry in self._sessions.values())

    def is_full(self) -> bool:
        with self._lock:
            return len(self._sessions) >= self._max_sessions

    def is_closing(self) -> bool:
        """``True`` once shutdown has started (no new registrations accepted)."""
        with self._lock:
            return self._closing

    def register(self, session_id: str, entry: _ChatSessionEntry) -> None:
        """Register a freshly launched session, or raise.

        Raises :class:`_ChatRegistryClosing` once shutdown started (Block 3.3
        invariant 1) and :class:`_ChatSessionLimitReached` at capacity. In the
        shutdown case the caller must close the launched session immediately
        (see :meth:`close_all` for why no session can be orphaned either way).
        """
        with self._lock:
            if self._closing:
                raise _ChatRegistryClosing
            if len(self._sessions) >= self._max_sessions:
                raise _ChatSessionLimitReached
            self._sessions[session_id] = entry

    def get(self, session_id: str) -> _ChatSessionEntry | None:
        with self._lock:
            return self._sessions.get(session_id)

    def begin_turn(self, session_id: str) -> _ChatSessionEntry:
        """Claim the session's turn slot for one generation, or raise.

        The registry lock is held only for the non-blocking claim, so no
        thread ever waits on it while a generation runs and different sessions
        never influence each other. Raises :class:`_ChatSessionNotFound` for an
        unknown id and :class:`_ChatSessionBusy` when a turn is already in
        progress (the caller answers 409 immediately; there is no queue).

        The caller must always release the slot with :meth:`end_turn`.
        """
        with self._lock:
            entry = self._sessions.get(session_id)
            if entry is None:
                raise _ChatSessionNotFound(session_id)
            if self._closing:
                raise _ChatRegistryClosing()
            if not entry.turn_lock.acquire(blocking=False):
                raise _ChatSessionBusy(session_id)
            return entry

    def end_turn(self, entry: _ChatSessionEntry) -> None:
        """Release a claimed turn slot; never raises (safe on double release)."""
        try:
            entry.turn_lock.release()
        except RuntimeError as error:
            # Already released: never propagate, but leave a trace — a real
            # double release would be a bookkeeping bug worth noticing.
            _LOG.warning("end_turn released an unheld turn slot: %s", error)

    def finish_observed_removal(self, session_id: str, entry: _ChatSessionEntry) -> None:
        with self._lock:
            if self._sessions.get(session_id) is entry:
                del self._sessions[session_id]

    def claim_for_removal(self, session_id: str) -> _ChatSessionEntry:
        """Claim an idle session for close.

        Keep an observed entry until the caller confirms teardown so a failed
        close can be retried. The existing turn slot excludes new turns.

        Uses the same per-session claim as :meth:`begin_turn`, so a session
        generating a turn is never removed/closed underneath it (the caller
        answers 409 for a busy session). Raises :class:`_ChatSessionNotFound`
        for an unknown id. The caller must call :meth:`end_turn` once the
        session has been closed.

        Close invariant (shared with :meth:`close_all`): the entry is deleted
        from the registry *before* ``session.close()`` runs, so
        ``session.close()`` is only ever invoked on sessions that are already
        unreachable by :meth:`begin_turn`. Preserve this order: closing a
        session that is still registered would race the session's own state
        machine in ``castlearq.chat`` (``send()`` may set ``READY`` after
        ``close()`` set ``CLOSED``), so a future ``cancel``/force-delete must
        unregister first and close afterwards.
        """
        with self._lock:
            entry = self._sessions.get(session_id)
            if self._closing or entry is None:
                raise _ChatSessionNotFound(session_id)
            if not entry.turn_lock.acquire(blocking=False):
                raise _ChatSessionBusy(session_id)
            # Unregister before returning: the caller closes the session only
            # after this point (see the close invariant above).
            # Keep custody of an observed runtime until teardown is confirmed.
            if entry.mode != _OBSERVED_CHAT_MODE:
                del self._sessions[session_id]
            return entry

    def begin_shutdown(self) -> None:
        """Release turns that need a shutdown signal before handlers can finish."""
        with self._lock:
            self._closing = True
            legacy_ids = [sid for sid, entry in self._sessions.items() if entry.mode is None]
            legacy = [self._sessions.pop(sid) for sid in legacy_ids]
            retained = list(self._sessions.values())

        # Legacy GGUF has no cooperative operation. Detach it before closing.
        # Keep the other entries until after the join, including observed
        # runtimes whose process exit still needs to be confirmed.
        for entry in (*legacy, *retained):
            try:
                if entry.mode == _OPENVINO_CHAT_MODE:
                    entry.session.begin_shutdown()
                else:
                    entry.session.close()
            except Exception:
                _LOG.exception("Chat session shutdown could not be initiated")

    def close_all(self) -> None:
        """Close every registered session; one bad session never blocks others.

        Ordering invariant shared with :meth:`claim_for_removal`: the map is
        cleared *before* any ``entry.session.close()`` is called, so every
        closed session has already been unregistered (``begin_turn`` can no
        longer reach it) and no close happens on a session that is still
        registered. Shutdown deliberately does not take the per-session turn
        slots: an in-flight turn is expected to fail on its own when its
        runtime disappears, and the API must not wait for it.

        Shutdown gate (Block 3.3): ``_closing`` is flipped inside the *same*
        critical section that drains the map. Because :meth:`register` checks
        the flag under that same lock, exactly one of two orderings is possible
        for a registration racing the drain:

        - the register wins: the entry is already in the map before the clear,
          so ``close_all`` closes it;
        - the drain wins: ``register`` sees ``_closing`` and raises
          :class:`_ChatRegistryClosing`, so the create handler closes the
          launched session immediately.

        Either way a session launched by a losing create request is closed
        exactly once and nothing can be registered after this method returns
        (invariants 1, 3, 12 and 13 of Block 3.3).
        """
        with self._lock:
            self._closing = True
            entries = list(self._sessions.items())
            self._sessions.clear()
        failures = []
        for session_id, entry in entries:
            try:
                entry.session.close()
            except Exception as error:
                # One bad session never blocks the others, but a close
                # failure may leave a runtime process alive: log it.
                _LOG.warning(
                    "close_all: closing chat session %s failed: %r",
                    session_id, error)
                if entry.mode == _OBSERVED_CHAT_MODE:
                    failures.append(session_id)
        if failures:
            raise RuntimeObservationError("Observed GGUF runtime shutdown was not confirmed")


def _execution_projection(
    diagnostics: ExecutionDiagnostics | None,
) -> dict[str, object] | None:
    """Allow-list projection of ``ExecutionDiagnostics`` (observability v1).

    Exactly ``elapsed_seconds``, ``stdout_bytes``, ``stderr_bytes``,
    ``timed_out`` and ``terminated_normally``. ``None`` stays ``None``;
    ``started_at``/``finished_at`` and every other internal attribute are
    never exposed.
    """
    if diagnostics is None:
        return None
    return {
        "elapsed_seconds": diagnostics.elapsed_seconds,
        "stdout_bytes": diagnostics.stdout_bytes,
        "stderr_bytes": diagnostics.stderr_bytes,
        "timed_out": diagnostics.timed_out,
        "terminated_normally": diagnostics.terminated_normally,
    }


def _runtime_metrics_projection(
    metrics: RuntimeMetrics | None, *, openvino_device: str = "CPU", openvino_scope: str = "turn",
) -> dict[str, object] | None:
    """Allow-list projection of ``RuntimeMetrics`` (observability v1).

    Unreported fields stay ``None`` (JSON ``null``); ``source`` is the
    enum's public string value. No zeros are invented and nothing is
    inferred.
    """
    if metrics is None:
        return None
    return {
        "prompt_tokens": metrics.prompt_tokens,
        "generated_tokens": metrics.generated_tokens,
        "prompt_tokens_per_second": metrics.prompt_tokens_per_second,
        "generation_tokens_per_second": metrics.generation_tokens_per_second,
        "load_time_seconds": metrics.load_time_seconds,
        "total_time_seconds": metrics.total_time_seconds,
        "source": metrics.source.value,
        **({"generation_time_seconds": metrics.generation_time_seconds}
           if metrics.generation_time_seconds is not None else {}),
        **({
            "input_tokens": metrics.input_tokens,
            "generation_time_seconds": metrics.generation_time_seconds,
            "ttft_seconds": metrics.ttft_seconds,
            "tpot_seconds": metrics.tpot_seconds,
            "inference_time_seconds": metrics.inference_time_seconds,
            "request_time_seconds": metrics.request_time_seconds,
            "requested_device": openvino_device,
            "scope": openvino_scope,
        } if metrics.source is RuntimeMetricSource.OPENVINO_GENAI else {}),
    }


def _device_projection(device: RuntimeDevice | None) -> dict[str, object] | None:
    """Allow-list process-reported device facts; never infer a device."""
    if device is None:
        return None
    return {"identifier": device.identifier, "name": device.name}


def _chat_device_fingerprint(device: RuntimeDevice | None) -> str | None:
    identity = device.physical_identity if device is not None else None
    if identity is None or not identity.verified:
        return None
    # The ordinal and the display name can change across runtime invocations.
    binding = (identity.pci_bdf, identity.vendor_id, identity.device_id)
    return hashlib.sha256(_json_bytes({"pci": binding})).hexdigest()


def _physical_identity_projection(
    device: RuntimeDevice | None,
) -> dict[str, object] | None:
    """Project PCI identity independently from the runtime device reference."""
    if device is None:
        return None
    identity = device.physical_identity
    return {
        "status": identity.status.value if identity is not None else "unknown",
        "pci_bdf": identity.pci_bdf if identity is not None else None,
        "vendor_id": (
            identity.vendor_id.removeprefix("0x").lower()
            if identity is not None and identity.vendor_id is not None else None
        ),
        "device_id": (
            identity.device_id.removeprefix("0x").lower()
            if identity is not None and identity.device_id is not None else None
        ),
    }


def _offload_projection(
    evidence: GpuOffloadEvidence | None,
) -> dict[str, object]:
    """Project classified layer-placement evidence without re-parsing logs."""
    placement = (
        {"complete": "full"}.get(evidence.placement.value, evidence.placement.value)
        if evidence is not None else "unknown"
    )
    return {
        "status": placement,
        "layers_offloaded": evidence.offloaded_layers if evidence is not None else None,
        "layers_total": evidence.total_layers if evidence is not None else None,
        "reason": evidence.evidence_category if evidence is not None else "no_evidence",
    }


def _chat_execution_evidence(
    requested_device: str, evidence: RuntimeArtifactEvidence,
) -> dict[str, object]:
    """Project display facts from the load already authorized for this session."""
    observed = evidence.selected_device
    return {
        "engine": "llama.cpp",
        "requested_device": requested_device,
        "acceleration": "CPU" if requested_device == "CPU" else "Vulkan",
        # The observed CPU path requires positive CPU load logs.
        "device": {"identifier": "CPU", "name": "CPU"} if requested_device == "CPU" else _device_projection(observed),
        "physical_identity": _physical_identity_projection(observed),
        "offload": _offload_projection(evidence.offload_evidence),
        "source": "runtime_load_observation",
    }


def _chat_context_capabilities(
    observer: LlamaServerLoadObserver, resolver: ModelArtifactResolver, artifact: ArtifactDTO,
) -> dict[str, object] | None:
    devices = ["CPU"]
    if observer.vulkan_device is not None:
        devices.append(observer.vulkan_device.identifier)
    if not artifact.model_id or not artifact.artifact_id:
        return None
    try:
        resolved = resolver.resolve(artifact.model_id, artifact_id=artifact.artifact_id, content_id=artifact.content_id)
    except ModelArtifactResolutionError:
        return None
    policy = observer.chat_context_policy(resolved.path)
    if policy is None:
        return None
    return _chat_context_projection(policy, devices)


def _chat_context_projection(policy: ObservedChatContextPolicy, devices: list[str]) -> dict[str, object]:
    return {
        "default_tokens": OBSERVED_CHAT_DEFAULT_CONTEXT,
        "profiles": {device: policy.validated_profiles() for device in devices},
        "pending": {device: [4096] if policy.max_tokens >= 4096 else [] for device in devices},
        "flexible": {device: policy.capabilities() for device in devices},
    }


_DAILY_GGUF_OUTPUT_TOKENS = 768


def _daily_gguf_profile(observer: LlamaServerLoadObserver, content_id: str | None, device: str | None, context: int | None) -> bool:
    return (content_id == EXPERIMENTAL_TARGET.content_id and device == EXPERIMENTAL_TARGET.device and context == EXPERIMENTAL_TARGET.slot
            and observer.supports_prolonged_chat(content_id))


def _execution_evidence_projection(
    result: ExecutionResult,
) -> dict[str, object]:
    """Public, bounded projection of final-run backend/device/offload facts."""
    evidence = getattr(result, "offload_evidence", None)
    device = evidence.runtime_device if evidence is not None else None
    diagnostics = result.diagnostics
    backend = (evidence.backend if evidence is not None else None)
    if backend is None and diagnostics is not None:
        backend = diagnostics.requested_backend
    if isinstance(backend, str):
        backend = backend.lower()
        backend = "Vulkan" if backend == "vulkan" else backend.upper()
    return {
        "backend": backend,
        "device": _device_projection(device),
        "physical_identity": _physical_identity_projection(device),
        "offload": _offload_projection(evidence),
    }


def run_response_from_execution(
    model_id: str, result: ExecutionResult
) -> RunResponseDTO:
    """Project a successful :class:`ExecutionResult` into its API-safe DTO.

    B9.52: ``/v1/run`` now executes through ``execute_model`` (the same use
    case as CLI ``execute``), so the DTO is built from an
    :class:`ExecutionResult` instead of a legacy ``RunOutcome``.
    Observability v1 (ratified): the wire shape keeps ``model_id``,
    ``output``, ``exit_code``, ``warnings`` unchanged and adds the
    allow-list projections ``execution`` and ``runtime_metrics``
    (object or ``None``). Only the success path is projected; every
    failure has its own status/body.
    """
    return RunResponseDTO(
        model_id=model_id,
        output=result.stdout,
        exit_code=result.exit_code,
        warnings=tuple(result.warnings),
        execution=_execution_projection(result.diagnostics),
        runtime_metrics=_runtime_metrics_projection(result.runtime_metrics),
        execution_evidence=_execution_evidence_projection(result),
    )


def _admission_body(admission: EvaluationAdmission) -> dict[str, object]:
    """B9.51 section 5.3: project ONLY what ``EvaluationAdmission`` carries.

    ``status`` and ``verdict`` are the complete public summary of the gate, so
    the HTTP body cannot disagree with the decision that was actually taken.
    Checks, diagnostics, expected/observed, evidence, conditions, artifact and
    capability internals are deliberately NOT exposed: they are unbounded, they
    name local filesystem paths, and they already have a sanctioned transport
    (``castlearq compatibility <model-id>``). Nothing here can leak a prompt, a
    path or an exception message.
    """
    return {
        "status": admission.status,
        "verdict": admission.verdict,
    }


def _admission_denied_body(
    admission: EvaluationAdmission,
    *,
    error_code: str | None = None,
) -> dict[str, object]:
    """B9.51 section 5.3: the 403 body for a completed-but-denied evaluation.

    When ``error_code`` is not given, it is inferred from
    ``admission.status``/``admission.verdict``:
    ``verdict="blocked"`` -> ``MODEL_INCOMPATIBLE``,
    ``verdict="insufficient_evidence"`` -> ``ADMISSION_INSUFFICIENT_EVIDENCE``,
    otherwise (``verdict is None``) -> ``ADMISSION_NOT_EVALUATED``.
    Callers that know the precise reason (e.g. runtime unavailable) may pass
    a more specific code explicitly.
    """
    if error_code is None:
        verdict = admission.verdict
        if verdict == "blocked":
            error_code = ERROR_CODE_MODEL_INCOMPATIBLE
        elif verdict == "insufficient_evidence":
            error_code = ERROR_CODE_ADMISSION_INSUFFICIENT_EVIDENCE
        else:
            error_code = ERROR_CODE_ADMISSION_NOT_EVALUATED
    return _error_body(
        error_code,
        "execution refused by compatibility admission",
        admission=_admission_body(admission),
    )


#: B9.51 section 5.2 keeps ``404`` for "model id not in the local catalog",
#: and section 6 requires it to stay unchanged. After the gate, an unknown
#: model reaches us as a *blocked evaluation* whose ``blocking_outcome`` is the
#: resolver's own message -- it is not an admission decision, it is the
#: resource not existing, so it must be answered before the gate is consulted.
#: This is the same marker ``castlearq.run_service`` already matches on, reused here
#: rather than a second notion of "not found".
_MODEL_NOT_FOUND_PREFIX = "Model not found in the local catalog:"


def _evaluation_failed_body() -> dict[str, object]:
    """B9.51 section 5.3: the 500 body when the evaluation RAISED.

    B9.48 (P0-2) established that an evaluation which raised is not an
    evaluation which denied. This body therefore never claims a verdict: the
    admission is reported truthfully as ``blocked`` because no admission was
    ever minted, so nothing was authorized. The cause stays in the server log
    -- no exception type, message, traceback or path reaches the client.
    """
    return _error_body(
        ERROR_CODE_EVALUATION_ERROR,
        "compatibility evaluation failed",
        admission={"status": "blocked", "verdict": None},
    )


def _model_dto(spec: ModelSpec) -> ModelDTO:
    locator = downloadable_locator(spec.model_id)
    downloadable = locator is not None
    source, repository = locator if locator else (None, None)
    return ModelDTO(
        model_id=spec.model_id,
        name=spec.name,
        provider=spec.provider,
        family=spec.family,
        task=spec.task,
        architecture=spec.architecture,
        parameter_count_b=spec.parameter_count_b,
        context_length=spec.context_length,
        supported_runtimes=tuple(spec.supported_runtimes),
        supported_backends=tuple(spec.supported_backends),
        quantizations=tuple(q.name for q in spec.quantizations),
        downloadable=downloadable,
        download_source=source,
        download_repository=repository,
    )


def _artifact_dto(entry: StoredArtifact) -> ArtifactDTO:
    artifact = entry.artifact
    if artifact is None:
        return ArtifactDTO(
            model_id=None,
            filename=None,
            quantization=None,
            backend=None,
            format=None,
            size_bytes=None,
            state=entry.state.value,
            artifact_id=None,
            content_id=None,
            message="invalid manifest" if entry.message else None,
        )
    return ArtifactDTO(
        model_id=artifact.model_id,
        filename=artifact.filename,
        quantization=artifact.quantization,
        backend=artifact.backend,
        format=artifact.format,
        size_bytes=artifact.size_bytes,
        state=entry.state.value,
        artifact_id=artifact.artifact_id,
        content_id=artifact.content_id,
        message=entry.message,
        manifest_path=entry.manifest_path,
        single_gguf=(
            artifact.backend == "gguf" and (artifact.format or "").strip().lower() == "gguf"
            and not artifact.is_split_gguf and not artifact.is_bundle
        ),
        split=({
            "entrypoint": artifact.filename,
            "package_content_id": artifact.package_content_id,
            "size_bytes": sum(part.size_bytes for part in artifact.gguf_parts),
            "files": [
                {
                    "filename": part.filename, "size_bytes": part.size_bytes,
                    "declared_sha256": part.declared_sha256, "content_id": part.content_id,
                }
                for part in artifact.gguf_parts
            ],
            "execution_available": False,
        } if artifact.gguf_parts else None),
    )


def list_model_dtos(catalog: tuple[ModelSpec, ...] | None = None) -> list[ModelDTO]:
    """Map the (static, offline) catalog into API DTOs."""
    specs = catalog if catalog is not None else get_catalog()
    return [_model_dto(spec) for spec in specs]


def list_artifact_dtos(store: ModelStore, *, verify_openvino: bool = False) -> list[ArtifactDTO]:
    """Map the local artifact store into deterministic API DTOs.

    Valid artifacts are sorted by ``(model_id, filename, artifact_id)``;
    invalid manifests are listed last, ordered by their (unexposed) manifest
    path so the result is fully deterministic.
    """
    entries = store.list_artifacts()
    if verify_openvino:
        entries = [
            store.inspect_manifest(entry.manifest_path, verify=True)
            if entry.artifact is not None and entry.artifact.backend == "openvino"
            else entry
            for entry in entries
        ]
    valid = sorted(
        (entry for entry in entries if entry.artifact is not None),
        key=lambda e: (e.artifact.model_id, e.artifact.filename, e.artifact.artifact_id),
    )
    invalid = sorted(
        (entry for entry in entries if entry.artifact is None),
        key=lambda e: str(e.manifest_path),
    )
    return [_artifact_dto(entry) for entry in (*valid, *invalid)]


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

_JSON_CONTENT_TYPE = "application/json; charset=utf-8"


def _json_bytes(payload: dict[str, object]) -> bytes:
    return (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")


@dataclass(frozen=True)
class _ObservedOpening:
    session: ObservedLlamaServerChatSession
    model_id: str
    execution_evidence: dict[str, object] | None
    observed_at: float
    verify_offer: Callable[[], None] | None
    new_resident_session: Callable[..., ObservedLlamaServerChatSession] | None = None
    sanitize: Callable[[Callable[[], None], float], None] | None = None
    reoffer: Callable[[Callable[[], None], float], float] | None = None
    admission: EvaluationAdmission | None = None


class _ObservedOpenError(Exception):
    def __init__(self, status: int, body: dict[str, object]) -> None:
        super().__init__("Observed chat could not be opened")
        self.status = status
        self.body = body


def _gguf_chat_error(error: _ObservedOpenError) -> dict[str, object]:
    """Public diagnostic for per-request GGUF chat, without runtime exception text."""
    code = error.body["error_code"]
    phase, action = {
        "CHAT_GGUF_SELECTION_REQUIRED": ("selection", "select_registered_artifact"),
        "CHAT_GGUF_ARTIFACT_INVALID": ("evaluation", "validate_registered_artifact"),
        "CHAT_GGUF_FORMAT_UNSUPPORTED": ("evaluation", "select_single_gguf_with_chat_template"),
        ERROR_CODE_MODEL_NOT_FOUND: ("selection", "refresh_artifact_inventory"),
        "CHAT_VULKAN_UNAVAILABLE": ("selection", "select_offered_vulkan_device"),
        "CHAT_VULKAN_IDENTITY_MISMATCH": ("selection", "refresh_device_offer"),
        "CHAT_CONTEXT_NOT_SUPPORTED": ("preparation", "choose_supported_context"),
        "CHAT_CONTEXT_EXCEEDED": ("preparation", "reduce_history_or_adjust_context"),
        "CHAT_CONTEXT_RESOURCES_UNAVAILABLE": ("preparation", "free_memory_or_reduce_context"),
        ERROR_CODE_LOCK_BUSY: ("preparation", "close_active_session_or_wait"),
        ERROR_CODE_ADMISSION_NOT_EVALUATED: ("evaluation", "validate_registered_artifact"),
        ERROR_CODE_ADMISSION_INSUFFICIENT_EVIDENCE: ("admission", "inspect_compatibility_evidence"),
        ERROR_CODE_MODEL_INCOMPATIBLE: ("admission", "inspect_compatibility_evidence"),
    }.get(code, ("preparation", "inspect_runtime_diagnostics"))
    return _error_body(
        code, f"GGUF chat rejected during {phase}",
        status="rejected", phase=phase, recommended_action=action,
        **{key: error.body[key] for key in ("admission", "requested_context_size", "effective_context_size")
           if key in error.body},
    )


def _matches_gguf_selection(artifact, request: ChatSessionRequestDTO) -> bool:
    return (
        artifact.model_id == request.model_id and artifact.artifact_id == request.artifact_id
        and artifact.content_id == request.content_id
        and (request.filename is None or artifact.filename == request.filename)
        and (request.quantization is None or artifact.quantization == request.quantization)
    )


def _read_bounded_body(connection, source, length: int, deadline: float) -> bytes:
    body = bytearray()
    previous = connection.gettimeout()
    try:
        while len(body) < length:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError()
            connection.settimeout(remaining)
            block = source.read1(min(8192, length - len(body)))
            if not block:
                raise OSError("truncated request body")
            body.extend(block)
        if time.monotonic() >= deadline:
            raise TimeoutError()
    finally:
        connection.settimeout(previous)
    return bytes(body)


def _pilot_socket_disconnected(connection) -> bool:
    probe = select.poll()
    disconnected = select.POLLERR | select.POLLHUP | select.POLLNVAL | getattr(select, "POLLRDHUP", 0)
    try:
        probe.register(connection, disconnected)
        return any(events & disconnected for _, events in probe.poll(0))
    except (OSError, ValueError):
        return True


def _make_handler(
    catalog: tuple[ModelSpec, ...],
    store: ModelStore,
    version: str,
    run_lock: threading.Lock,
    chat_dependencies: ChatDependencies | None = None,
    chat_registry: _ChatSessionRegistry | None = None,
    server_load_observer: LlamaServerLoadObserver | None = None,
    observed_content_id: str | None = None,
    *,
    observed_vulkan_chat: bool = False,
    observed_chat_max_message_bytes: int = DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES,
    pilot_policy: ProlongedChatPolicy | None = None,
    model_hub: ModelHubHTTP | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Build a handler class with the injected core dependencies."""
    from urllib.parse import urlsplit

    sessions = chat_registry if chat_registry is not None else _ChatSessionRegistry()

    class APIRequestHandler(BaseHTTPRequestHandler):
        server_version = "CastleArq/" + version
        sys_version = ""

        def _send_json(
            self, status: int, payload: dict[str, object], *, allow: str | None = None
        ) -> None:
            end = getattr(self, "_pilot_response_end", None)
            if end is None:
                self._write_json(status, payload, allow=allow)
                return
            self.close_connection = True
            response_window = _GenerationHTTPDeadline(EGRESS, ends_at=min(end, time.monotonic() + EGRESS))
            try:
                self.connection.settimeout(response_window.remaining())
                response_window.arm(self.connection)
                self._write_json(status, payload, allow=allow)
                response_window.finish()
            except OSError:
                pass
            finally:
                response_window.close()

        def _write_json(
            self, status: int, payload: dict[str, object], *, allow: str | None = None
        ) -> None:
            body = _json_bytes(payload)
            self.send_response(status)
            self.send_header("Content-Type", _JSON_CONTENT_TYPE)
            self.send_header("Content-Length", str(len(body)))
            if allow is not None:
                self.send_header("Allow", allow)
            self.end_headers()
            self.wfile.write(body)

        def _reject_body(self) -> bool:
            """GET carries no body in this block; enforce the request limit."""
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                return False
            try:
                length = int(raw_length)
            except ValueError:
                length = -1
            if length > MAX_REQUEST_BODY_BYTES:
                generation_diagnostics.reject_validation("http", Restriction.REQUEST_BODY_BYTES, 413)
                self._send_json(
                    413,
                    _error_body(ERROR_CODE_REQUEST_INVALID, "request body too large"),
                )
                return True
            if length > 0:
                self._send_json(
                    400,
                    _error_body(ERROR_CODE_REQUEST_INVALID, "GET requests must not include a body"),
                )
                return True
            return False

        def log_request(self, code="-", size="-") -> None:
            if getattr(self, "_model_hub_request", False) or self.path.startswith(MODEL_HUB_PREFIX + "/"):
                self.log_message("Model Hub request HTTP %s", code)
                return
            super().log_request(code, size)

        def _dispatch_model_hub(self, method: str) -> bool:
            target = urlsplit(self.path)
            if model_hub is None or not target.path.startswith(MODEL_HUB_PREFIX + "/"):
                return False
            self._model_hub_request = True
            self.close_connection = True
            if target.netloc or target.scheme or target.fragment:
                self._send_json(400, _error_body(ERROR_CODE_REQUEST_INVALID, "Invalid request target"))
            elif not _local_stream_client(self.server.server_address, self.client_address, self.headers):
                self._send_json(403, _error_body("MODEL_HUB_FORBIDDEN", "Model Hub requires a local client"))
            elif method == "GET" and (
                self.headers.get_all("Transfer-Encoding")
                or self.headers.get_all("Content-Length", []) not in ([], ["0"])
            ):
                self._send_json(400, _error_body(ERROR_CODE_REQUEST_INVALID, "GET requests must not include a body"))
            else:
                model_hub.dispatch(self, method, target.path, target.query)
            return True

        def _dispatch_get(self) -> None:
            path = urlsplit(self.path).path
            if path == "/health":
                self._send_json(200, {"status": "ok", "version": version})
            elif path == "/v1/models":
                payload = {"models": [dto.to_dict() for dto in list_model_dtos(catalog)]}
                self._send_json(200, payload)
            elif path == "/v1/artifacts":
                entries = []
                vulkan = server_load_observer.vulkan_device if server_load_observer is not None else None
                openvino_devices = None
                for dto in list_artifact_dtos(store, verify_openvino=True):
                    item = dto.to_dict()
                    if (
                        dto.backend == "openvino" and dto.state == "verified"
                        and (dto.format or "").strip().lower() == "openvino ir"
                        and dto.artifact_id and dto.content_id
                    ):
                        if openvino_devices is None:
                            openvino_devices = []
                            try:
                                runtime = _detect_openvino_runtime()
                            except (ImportError, OSError, RuntimeError) as error:
                                self.log_error("OpenVINO device discovery failed: %r", error)
                            else:
                                if runtime.available and runtime.genai_available:
                                    openvino_devices = [
                                        device for device in ("CPU", "GPU")
                                        if device in runtime.supported_devices
                                    ]
                        if openvino_devices:
                            item["openvino_chat_devices"] = openvino_devices
                            item["chat_restore_supported"] = True
                    if (
                        observed_vulkan_chat and vulkan is not None
                        and dto.single_gguf
                        and dto.model_id and dto.artifact_id and dto.content_id
                        and dto.state in ("downloaded", "verified")
                    ):
                        policy = None
                        if dto.manifest_path is not None and dto.filename and isinstance(store, ModelStore):
                            try:
                                path = store._safe_child(dto.manifest_path.parent, dto.filename)
                                safe = store._safe_existing_path(path)
                                if safe.is_file():
                                    policy = server_load_observer.chat_context_policy(safe)
                            except (UnsafePathError, OSError, ValueError):
                                pass
                        context = OBSERVED_CHAT_DEFAULT_CONTEXT
                        tokens = OBSERVED_CHAT_DEFAULT_TOKENS
                        if policy is not None:
                            item["chat_context"] = _chat_context_projection(policy, [vulkan.identifier])
                            slot = EXPERIMENTAL_TARGET.slot
                            if policy.max_tokens >= slot and _daily_gguf_profile(
                                server_load_observer, dto.content_id, vulkan.identifier, slot,
                            ):
                                context, tokens = slot, _DAILY_GGUF_OUTPUT_TOKENS
                        item["gguf_chat"] = {
                            "mode": _OBSERVED_CHAT_MODE, "status": "evaluation_pending",
                            "runtime": {"family": "llama.cpp", "version": server_load_observer.capability.version},
                            "backend": "Vulkan",
                            "device": {**_device_projection(vulkan),
                                       "device_fingerprint": _chat_device_fingerprint(vulkan)},
                            "default_context_tokens": context,
                            "default_max_tokens": tokens,
                            "max_tokens": observed_chat_max_tokens(context),
                        }
                    if (
                        server_load_observer is not None and observed_content_id is not None
                        and dto.content_id == observed_content_id
                        and (dto.format or "").strip().lower() == "gguf"
                        and dto.split is None
                        and dto.state in ("downloaded", "verified")
                    ):
                        item["chat_restore_supported"] = True
                        context = _chat_context_capabilities(
                            server_load_observer, ModelArtifactResolver(store, models=catalog), dto,
                        )
                        if context is not None:
                            item["chat_context"] = context
                        if vulkan is not None:
                            item["chat_vulkan"] = {
                                **_device_projection(vulkan),
                                "device_fingerprint": _chat_device_fingerprint(vulkan),
                            }
                    entries.append(item)
                payload = {"artifacts": entries}
                self._send_json(200, payload)
            elif path.startswith("/v1/chat/sessions/"):
                remainder = path[len("/v1/chat/sessions/"):]
                if not remainder or "/" in remainder:
                    self._send_json(
                        404, _error_body(ERROR_CODE_ROUTE_NOT_FOUND, "not found")
                    )
                    return
                try:
                    session_id = parse_session_id(remainder)
                except ValueError as error:
                    self._send_json(
                        400, _error_body(ERROR_CODE_REQUEST_INVALID, str(error))
                    )
                    return
                entry = sessions.get(session_id)
                if entry is None:
                    self._send_json(
                        404,
                        _error_body(ERROR_CODE_CHAT_SESSION_NOT_FOUND, "chat session not found"),
                    )
                    return
                status = _public_chat_status(entry.session)
                dto = ChatSessionResponseDTO(
                    session_id=session_id,
                    model_id=entry.model_id,
                    status=status,
                    turn_count=_session_turn_count(entry.session),
                    mode=entry.mode,
                    device=entry.device,
                    generation_limits=_chat_generation_limits(entry.session),
                    context_size=entry.session.context_size if entry.mode == _OBSERVED_CHAT_MODE else None,
                    openvino_identity=entry.session.identity if entry.mode == _OPENVINO_CHAT_MODE else None,
                    openvino_cancel_supported=entry.openvino_cancel_supported,
                    execution_evidence=entry.execution_evidence if status in ("ready", "generating") else None,
                )
                self._send_json(200, dto.to_json())
            else:
                self._send_json(
                    404, _error_body(ERROR_CODE_ROUTE_NOT_FOUND, "not found")
                )

        def do_GET(self) -> None:  # noqa: N802 (http.server naming)
            try:
                if self._dispatch_model_hub("GET") or self._reject_body():
                    return
                self._dispatch_get()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:  # never leak details to the client
                self.log_error("internal error handling %s: %r", self.path, error)
                try:
                    self._send_json(
                        500, _error_body(ERROR_CODE_INTERNAL_ERROR, "internal server error")
                    )
                except OSError:
                    pass

        def _read_body(self, *, deadline: float | None = None) -> bytes | None:
            """Read the request body, enforcing the 1 MiB limit.

            Returns ``None`` when there is no body or when an error
            response was already sent (invalid/oversized Content-Length).
            In the latter case ``self._body_error_sent`` is set so
            ``_read_json_body`` does not send a second response.
            """
            raw_length = self.headers.get("Content-Length")
            if deadline is not None and (
                len(self.headers.get_all("Content-Length", [])) > 1
                or self.headers.get_all("Transfer-Encoding")
            ):
                self._body_error_sent = True
                self._send_json(400, _error_body(ERROR_CODE_REQUEST_INVALID, "invalid request framing"))
                return None
            if raw_length is None:
                return None
            try:
                if deadline is not None and not re.fullmatch(r"[0-9]+", raw_length):
                    raise ValueError()
                length = int(raw_length)
            except ValueError:
                self._body_error_sent = True
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, "invalid Content-Length")
                )
                return None
            if length < 0:
                self._body_error_sent = True
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, "invalid Content-Length")
                )
                return None
            if length > MAX_REQUEST_BODY_BYTES:
                self._body_error_sent = True
                generation_diagnostics.reject_validation("http", Restriction.REQUEST_BODY_BYTES, 413)
                self._send_json(
                    413, _error_body(ERROR_CODE_REQUEST_INVALID, "request body too large")
                )
                # Let the client finish its upload and read the 413 instead
                # of closing on its in-flight bytes (TCP RST → client-side
                # BrokenPipeError). Bounded; oversized beyond the cap closes
                # immediately without consuming abusive input.
                if deadline is None:
                    _drain_request_body(self.rfile, length)
                return None
            if length == 0:
                return None
            try:
                if deadline is None:
                    return self.rfile.read(length)
                return _read_bounded_body(self.connection, self.rfile, length, deadline)
            except OSError:
                self._body_error_sent = True
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, "could not read request body")
                )
                return None

        def _read_json_body(self, *, deadline: float | None = None) -> object | None:
            raw = self._read_body() if deadline is None else self._read_body(deadline=deadline)
            if raw is None:
                # Deterministic answer for a request without a body: a missing
                # Content-Length and a ``Content-Length: 0`` are both an empty
                # body (Block 3.4), and the client always gets a 400 instead of
                # a silently closed connection. Nothing extra is sent when
                # ``_read_body`` already answered (invalid length / 413 / read
                # error).
                if not getattr(self, "_body_error_sent", False):
                    self._send_json(
                        400, _error_body(ERROR_CODE_REQUEST_INVALID, "request body is required")
                    )
                return None
            if not raw.strip():
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, "request body is required")
                )
                return None
            try:
                return json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, "invalid JSON")
                )
                return None

        def _admit_or_respond(
            self, model_id: str, request: Any
        ) -> EvaluationAdmission | None:
            """Run the ratified B9.51 gate for one execution request.

            Implements B9.51 sections 5.1/5.2 for the two outcomes decided
            BEFORE ``execute_model`` is reached, and returns the minted
            admission so the caller can continue:

            * the evaluation RAISED -> 500 with the evaluation-failure body
              (B9.48 P0-2: an error is not a denial; cause stays in the log);
            * the evaluation completed but admission DENIES -> 403 with the
              admission body, and ``execute_model`` is never called, so no
              subprocess can be launched for a refused model.

            Returns ``None`` when the request has already been answered and the
            handler must stop. A returned admission is passed to
            ``execute_model`` unchanged: this method never invents, relaxes or
            re-decides the verdict, it only projects the existing one.
            """
            try:
                evaluation = evaluate_model_compatibility(
                    model_id,
                    quantization=request.quantization,
                    filename=request.filename,
                )
            except Exception as error:  # any raise during evaluation is a 500
                # Deliberately broad: the contract says ANY unexpected
                # exception during evaluation is a 500, not a denial. The
                # message/type never reach the client; only the module log
                # keeps them. Execution stays fail-closed: we answer and
                # return, so nothing is launched.
                self.log_error(
                    "compatibility evaluation failed for %s: %r", model_id, error
                )
                self._send_json(500, _evaluation_failed_body())
                return None
            admission = apply_policy_to_admission(evaluation).admission
            # 404 is answered BEFORE the gate (see _MODEL_NOT_FOUND_PREFIX):
            # a model that does not exist is not "incompatible", it is absent.
            blocking_outcome = str(getattr(evaluation, "blocking_outcome", "") or "")
            if (
                getattr(evaluation, "status", "") == "blocked"
                and blocking_outcome.startswith(_MODEL_NOT_FOUND_PREFIX)
            ):
                self._send_json(
                    404,
                    _error_body(ERROR_CODE_MODEL_NOT_FOUND, evaluation.blocking_outcome),
                )
                return None
            # Runtime unavailable: distinguish not-found from unusable using
            # the availability captured in the evaluation's capability by
            # evaluate_model_compatibility. Never infer from status/verdict
            # alone; the real runtime result is the source of truth.
            capability = getattr(evaluation, "capability", None)
            if (
                getattr(evaluation, "status", "") == "blocked"
                and blocking_outcome.startswith("Runtime is not available:")
                and capability is not None
            ):
                if capability.availability is RuntimeAvailability.NOT_FOUND:
                    err_code = ERROR_CODE_RUNTIME_NOT_FOUND
                elif capability.availability is RuntimeAvailability.FOUND_UNUSABLE:
                    err_code = ERROR_CODE_RUNTIME_UNUSABLE
                else:
                    # Fallback for unexpected availability states: unusable.
                    err_code = ERROR_CODE_RUNTIME_UNUSABLE
                self._send_json(
                    403,
                    _admission_denied_body(admission, error_code=err_code),
                )
                return None
            try:
                # Reuse the Application gate itself, not a second copy of the
                # admitting-verdict rule: this is the very function
                # ``execute_model`` applies, so HTTP and CLI can never disagree
                # about what admits execution.
                _check_admission(admission)
            except ExecuteAdmissionDeniedError:
                self._send_json(403, _admission_denied_body(admission))
                return None
            return admission

        def _prepare_run_or_respond(self, request: RunRequestDTO, scope: ExitStack | None = None):
            """Resolve the run target before strict evaluation and admission."""
            observer = (
                server_load_observer
                if not observed_vulkan_chat and (observed_content_id is None or request.content_id == observed_content_id)
                else None
            )
            if (
                observer is None and server_load_observer is not None and not observed_vulkan_chat
                and server_load_observer.vulkan_device is not None and request.backend == "Vulkan"
            ):
                self._send_json(422, _error_body(
                    ERROR_CODE_EXECUTION_PREPARATION_FAILED, "Observed Vulkan requires the configured GGUF content_id",
                ))
                return None
            observed_kwargs = {}
            if observer is not None and sessions.has_observed_chat():
                self._send_json(
                    409, _error_body(ERROR_CODE_LOCK_BUSY, "The observed llama-server is reserved by a chat session")
                )
                return None
            if observer is None:
                dependencies = compose_execute_model_dependencies(model_store=store)
            else:
                vulkan = observer.vulkan_device if request.backend == "Vulkan" else None
                if scope is None or (request.backend != "CPU" and vulkan is None) or request.max_tokens is None:
                    self._send_json(
                        422, _error_body(
                            ERROR_CODE_EXECUTION_PREPARATION_FAILED,
                            "Observed llama-server requires an explicit CPU or configured Vulkan backend and max_tokens",
                        )
                    )
                    return None
                dependencies = ExecuteModelDependencies(
                    model_store=store, models=catalog,
                    capability_provider=lambda: observer.capability,
                )

                def observe(target):
                    diagnostics = {"report": lambda message: self.log_message("%s", message)} if vulkan else {}
                    try:
                        receipt, details = scope.enter_context(observer.observe(target, **diagnostics))
                    except (RuntimeObservationError, OSError):
                        generation_diagnostics.failure("verification", "verification_failed")
                        raise
                    self.log_message(
                        "Observed llama-server pid=%d ready=%.3fs health=%s content_id=%s",
                        details.pid, details.ready_seconds, details.health, target.content_id,
                    )
                    return receipt

                observed_kwargs["observed_load_producer"] = observe
                if vulkan is not None:
                    observed_kwargs["requested_device_id"] = vulkan.identifier
                    observed_kwargs["requested_physical_identity"] = vulkan.physical_identity

            # Pre-resolve by explicit artifact identity when provided, so
            # evaluation, admission and execution are all bound to the same
            # artefact. When neither artifact_id nor content_id is given,
            # resolution falls back to the existing quantization/filename
            # selectors inside prepare_execute_evaluation.
            resolved_model_artifact = None
            if request.artifact_id is not None or request.content_id is not None:
                try:
                    resolver = ModelArtifactResolver(store)
                    resolved_model_artifact = resolver.resolve(
                        request.model_id,
                        artifact_id=request.artifact_id,
                        content_id=request.content_id,
                    )
                except ModelArtifactResolutionError as error:
                    message = str(error)
                    if (
                        "No local artifact is installed" in message
                        or "not found" in message.lower()
                    ):
                        self._send_json(
                            404,
                            _error_body(ERROR_CODE_MODEL_NOT_FOUND, message),
                        )
                    elif "Ambiguous" in message:
                        self._send_json(
                            409,
                            _error_body(
                                ERROR_CODE_EXECUTION_DESTINATION_UNAVAILABLE,
                                message,
                            ),
                        )
                    else:
                        self._send_json(
                            422,
                            _error_body(
                                ERROR_CODE_EXECUTION_PREPARATION_FAILED, message
                            ),
                        )
                    return None

            if observer is not None and observed_content_id is not None and (
                resolved_model_artifact is None
                or (resolved_model_artifact.artifact.format or "").strip().lower() != "gguf"
            ):
                self._send_json(
                    422, _error_body(
                        ERROR_CODE_EXECUTION_PREPARATION_FAILED,
                        "Observed llama-server requires the configured GGUF artifact",
                    )
                )
                return None

            try:
                prepared = prepare_execute_evaluation(
                    request.model_id,
                    quantization=request.quantization,
                    filename=request.filename,
                    backend_preference=request.backend,
                    dependencies=dependencies,
                    resolved_model_artifact=resolved_model_artifact,
                    **observed_kwargs,
                )
            except ExecutionDestinationError as error:
                # A requested backend is never replaced with another target.
                status = (
                    404
                    if error.code == ExecutionDestinationErrorCode.MODEL_NOT_FOUND.value
                    else 422
                )
                if error.code == ExecutionDestinationErrorCode.MODEL_NOT_FOUND.value:
                    err_code = ERROR_CODE_MODEL_NOT_FOUND
                else:
                    err_code = ERROR_CODE_EXECUTION_DESTINATION_UNAVAILABLE
                self._send_json(
                    status, _error_body(err_code, error.message)
                )
                return None
            except ExecuteAdmissionDeniedError as error:
                # Structured classification of the admission denial using the
                # capability carried by the exception. ``prepared`` does not
                # exist yet because ``prepare_execute_evaluation`` raised before
                # returning. Only NOT_FOUND and FOUND_UNUSABLE are mapped to
                # the specific 403 codes; UNKNOWN/PROBE_ERROR/None/AVAILABLE
                # fall through to the generic 422 preparation failure.
                capability = getattr(error, "capability", None)
                availability = (
                    getattr(capability, "availability", None)
                    if capability is not None
                    else None
                )
                if availability is RuntimeAvailability.NOT_FOUND:
                    err_code = ERROR_CODE_RUNTIME_NOT_FOUND
                    admission = getattr(error, "admission", None)
                    self._send_json(
                        403, _admission_denied_body(admission, error_code=err_code)
                    )
                    return None
                if availability is RuntimeAvailability.FOUND_UNUSABLE:
                    err_code = ERROR_CODE_RUNTIME_UNUSABLE
                    admission = getattr(error, "admission", None)
                    self._send_json(
                        403, _admission_denied_body(admission, error_code=err_code)
                    )
                    return None
                self._send_json(
                    422,
                    _error_body(ERROR_CODE_EXECUTION_PREPARATION_FAILED, error.message),
                )
                return None
            except ExecutePreparationError as error:
                self._send_json(
                    422,
                    _error_body(ERROR_CODE_EXECUTION_PREPARATION_FAILED, error.message),
                )
                return None
            except Exception as error:
                if observer is not None:
                    generation_diagnostics.failure("verification", "internal_error")
                else:
                    self.log_error("compatibility evaluation failed for %s: %r", request.model_id, error)
                self._send_json(500, _evaluation_failed_body())
                return None

            evaluation = prepared.evaluation
            if (
                getattr(evaluation, "status", "") == "blocked"
                and str(getattr(evaluation, "blocking_outcome", "") or "").startswith(
                    _MODEL_NOT_FOUND_PREFIX
                )
            ):
                self._send_json(
                    404,
                    _error_body(ERROR_CODE_MODEL_NOT_FOUND, evaluation.blocking_outcome),
                )
                return None
            try:
                _check_admission(prepared.admission)
            except ExecuteAdmissionDeniedError as error:
                # Classify using the evaluation's capability when available,
                # matching the same classification used for exceptions raised
                # from prepare_execute_evaluation. UNKNOWN/PROBE_ERROR/None
                # fall through to the generic admission-denied body.
                capability = getattr(prepared.evaluation, "capability", None)
                availability = (
                    getattr(capability, "availability", None)
                    if capability is not None
                    else None
                )
                if availability is RuntimeAvailability.NOT_FOUND:
                    err_code = ERROR_CODE_RUNTIME_NOT_FOUND
                    self._send_json(
                        403, _admission_denied_body(prepared.admission, error_code=err_code)
                    )
                    return None
                if availability is RuntimeAvailability.FOUND_UNUSABLE:
                    err_code = ERROR_CODE_RUNTIME_UNUSABLE
                    self._send_json(
                        403, _admission_denied_body(prepared.admission, error_code=err_code)
                    )
                    return None
                self._send_json(
                    403, _admission_denied_body(prepared.admission)
                )
                return None
            if observer is not None:
                self.log_message(
                    "Observed run admitted: verdict=%s content_id=%s checks=%s",
                    prepared.admission.verdict, prepared.admission.content_id,
                    {c.name: c.status.value for c in prepared.evaluation.evaluation.result.checks},
                )
            return prepared

        def _handle_run(self) -> None:
            """Validate ``POST /v1/run`` and execute it under the global lock.

            B9.52 implements the ratified B9.51 contract:

                validation (400) -> run_lock (409) -> evaluation -> admission
                (403) -> execute_model (422/503) -> 200

            The lock is taken AFTER validation and BEFORE evaluation and is
            released in ``finally`` on every path, so at most one of
            {evaluate, admit, execute} runs at a time, and a refusal, an
            evaluation error, a preparation failure or a runtime failure all
            leave the server immediately usable.
            """
            content_type = self.headers.get("Content-Type", "")
            media_type = content_type.split(";")[0].strip().lower()
            if media_type != "application/json":
                self._send_json(
                    400,
                    _error_body(ERROR_CODE_REQUEST_INVALID, "Content-Type must be application/json"),
                )
                return
            payload = self._read_json_body()
            if payload is None:
                return
            try:
                request = parse_run_request(payload)
            except ValueError as error:
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, str(error))
                )
                return
            if not run_lock.acquire(blocking=False):
                self._send_json(
                    409,
                    _error_body(ERROR_CODE_LOCK_BUSY, "another execution is already running"),
                )
                return
            observed = server_load_observer is not None and not observed_vulkan_chat and (
                observed_content_id is None or request.content_id == observed_content_id
            )
            try:
                with generation_diagnostics.attempt("run" if observed else None), ExitStack() as scope:
                    prepared = (
                        self._prepare_run_or_respond(request, scope)
                        if server_load_observer is not None
                        else self._prepare_run_or_respond(request)
                    )
                    if prepared is None:
                        return
                    try:
                        result = execute_model(
                            model_id=request.model_id,
                            prompt=request.prompt,
                            quantization=request.quantization,
                            filename=request.filename,
                            timeout_seconds=request.timeout,
                            max_tokens=request.max_tokens,
                            backend_preference=request.backend,
                            prepared_evaluation=prepared,
                            dependencies=prepared.dependencies,
                        )
                    except ExecuteAdmissionDeniedError as error:
                        # Defence in depth: the gate inside ``execute_model``
                        # refused (B9.51 section 5.2 maps this to 403). Unreachable
                        # while the pre-check above runs, and kept deliberately: a
                        # rejection must never be reported as anything else.
                        if not observed:
                            self.log_error("admission denied at execution: %r", error)
                        self._send_json(403, _admission_denied_body(prepared.admission))
                        return
                    except ExecutePreparationError as error:
                        # 422 keeps its ratified meaning and its ``{"error"}``
                        # shape; the optional ``warnings`` are additive.
                        if isinstance(error.__cause__, (RuntimeObservationError, OSError)):
                            generation_diagnostics.failure("verification", "verification_failed")
                        body: dict[str, object] = {
                            "error": error.message,
                            "error_code": ERROR_CODE_EXECUTION_PREPARATION_FAILED,
                        }
                        if error.warnings:
                            body["warnings"] = list(error.warnings)
                        self._send_json(422, body)
                        return
                    except Exception:
                        generation_diagnostics.failure("generation", "internal_error")
                        raise
                    if not result.success:
                        generation_diagnostics.failure("generation", "internal_error")
                        # The use case reports a failed run as a result, not an
                        # exception; the legacy 503 for "the runtime could not
                        # complete this run" is preserved verbatim.
                        detail = (
                            result.error.message
                            if result.error is not None
                            else "execution failed"
                        )
                        self._send_json(
                            503, _error_body(ERROR_CODE_EXECUTION_FAILED, detail)
                        )
                        return
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as error:  # never leak details to the client
                if not observed:
                    self.log_error("internal error handling %s: %r", self.path, error)
                try:
                    self._send_json(
                        500, _error_body(ERROR_CODE_INTERNAL_ERROR, "internal server error")
                    )
                except OSError:
                    pass
                return
            finally:
                run_lock.release()
            self._send_json(
                200, run_response_from_execution(request.model_id, result).to_dict()
            )

        @staticmethod
        def _prepare_observed_chat(
            request: ChatSessionRequestDTO, *,
            log_message: Callable[..., None] | None = None,
            log_error: Callable[..., None] | None = None,
            opening_check: Callable[[], None] | None = None,
            resident: bool = False,
            tools: bool = False,
        ) -> _ObservedOpening:
            observer = server_load_observer
            content_id = request.content_id if observed_vulkan_chat else observed_content_id
            if observer is None or content_id is None or request.content_id != content_id:
                raise _ObservedOpenError(422, _error_body(
                    "CHAT_OBSERVED_UNAVAILABLE", "Observed GGUF chat is not configured for this content"
                ))
            if observed_vulkan_chat:
                if not all(re.fullmatch(r"[0-9a-f]{64}", value or "")
                           for value in (request.artifact_id, request.content_id)):
                    raise _ObservedOpenError(400, _error_body(
                        "CHAT_GGUF_SELECTION_REQUIRED", "Exact artifact_id and content_id are required",
                    ))
                if request.device == "CPU":
                    raise _ObservedOpenError(422, _error_body("CHAT_VULKAN_UNAVAILABLE", "Select Vulkan"))
                if request.device_fingerprint is None:
                    raise _ObservedOpenError(422, _error_body(
                        "CHAT_VULKAN_IDENTITY_MISMATCH", "A current device fingerprint is required",
                    ))
                if request.context_size is None:
                    request = replace(request, context_size=OBSERVED_CHAT_DEFAULT_CONTEXT)
            vulkan = observer.vulkan_device if request.device != "CPU" else None
            if request.device != "CPU" and (vulkan is None or vulkan.identifier != request.device):
                raise _ObservedOpenError(422, _error_body(
                    "CHAT_VULKAN_UNAVAILABLE", "Requested Vulkan device is not configured for observed GGUF chat",
                ))
            if request.device_fingerprint is not None and request.device_fingerprint != _chat_device_fingerprint(vulkan):
                raise _ObservedOpenError(422, _error_body(
                    "CHAT_VULKAN_IDENTITY_MISMATCH", "The requested Vulkan device has a different PCI identity",
                ))
            target_selection = {
                "backend_preference": "Vulkan", "requested_device_id": vulkan.identifier,
                "requested_physical_identity": vulkan.physical_identity,
            } if vulkan is not None else {"backend_preference": "CPU"}
            candidate_policy = (
                pilot_policy if request.device == EXPERIMENTAL_TARGET.device
                and pilot_policy is not None and request.context_size == pilot_policy.context_size else None
            )
            direct_policy = (
                pilot_policy if pilot_policy is not None and pilot_policy.reasoning_mode == "direct" else None
            )
            if direct_policy is not None and (
                candidate_policy is None or request.model_id != EXPERIMENTAL_TARGET.model_id
            ):
                raise _ObservedOpenError(422, _error_body(
                    "CHAT_OBSERVED_UNAVAILABLE", "Direct GGUF chat requires its configured model, device and slot",
                ))
            if sessions.has_observed_chat():
                raise _ObservedOpenError(409, _error_body(ERROR_CODE_LOCK_BUSY, "An observed GGUF session already exists"))

            resolver = ModelArtifactResolver(store, models=catalog)
            dependencies = ExecuteModelDependencies(
                model_store=store, models=catalog, capability_provider=lambda: observer.capability,
            )
            receipt: VerifiedGGUFLoad | None = None
            pid: int | None = None
            context_tokens: int | None = None
            execution_evidence = None
            admission = None
            stop_owned = None
            verify_offer = None
            resident_controls = None
            scope = ExitStack()

            def authorize(
                resolved: ResolvedModelArtifact | None = None, *, operation: ProlongedTurn | None = None,
                recheck: tuple[Callable[[], None], float] | None = None,
            ) -> VerifiedGGUFLoad:
                nonlocal receipt, pid, execution_evidence, admission
                if operation is not None and operation.single_use:
                    operation.check(client=True)
                if recheck is not None:
                    recheck[0]()
                if resolved is None:
                    resolved = resolver.resolve(
                        request.model_id, quantization=request.quantization, filename=request.filename,
                        artifact_id=request.artifact_id, content_id=request.content_id,
                    )
                if recheck is not None:
                    recheck[0]()
                artifact = resolved.artifact
                if (artifact.format or "").strip().lower() != "gguf" or artifact.content_id != content_id:
                    raise ExecutePreparationError("Persistent chat requires the configured GGUF content")
                observation_error: RuntimeObservationError | OSError | None = None

                def observe(target: GGUFLoadTarget) -> VerifiedGGUFLoad:
                    nonlocal receipt, pid, context_tokens, stop_owned, verify_offer, observation_error
                    nonlocal resident_controls
                    try:
                        if receipt is None:
                            diagnostics = {"report": lambda message: log_message("%s", message)} if vulkan and log_message else {}
                            if opening_check is not None:
                                diagnostics["opening_check"] = opening_check
                            if candidate_policy is not None:
                                diagnostics["prolonged_chat"] = True
                            if direct_policy is not None:
                                diagnostics["direct_policy"] = direct_policy
                            if resident:
                                diagnostics["resident"] = True
                            if tools:
                                diagnostics["tools"] = True
                            receipt, details = scope.enter_context(observer.observe(
                                target, persistent_chat=True,
                                **({"context_size": request.context_size} if request.context_size is not None else {}),
                                **diagnostics,
                            ))
                            pid = details.pid
                            context_tokens = details.context_tokens
                            stop_owned = details.stop_owned
                            verify_offer = details.verify_offer if opening_check is not None else None
                            if resident:
                                resident_controls = details.resident
                            if log_message is not None:
                                log_message(
                                    "Observed GGUF chat load pid=%d content_id=%s health=%s",
                                    pid, target.content_id, details.health,
                                )
                        elif recheck is not None:
                            assert resident_controls is not None
                            receipt = resident_controls.refresh(target, *recheck)
                        else:
                            receipt = receipt.chat_receipt_for(target, operation) if operation else receipt.chat_receipt_for(target)
                        if direct_policy is not None and receipt.direct_policy != direct_policy:
                            raise RuntimeObservationError("Observed GGUF load has a different rendering policy")
                        return receipt
                    except (RuntimeObservationError, OSError) as error:
                        observation_error = error
                        raise

                try:
                    prepared = prepare_execute_evaluation(
                        request.model_id, quantization=request.quantization, filename=request.filename,
                        dependencies=dependencies,
                        resolved_model_artifact=resolved, observed_load_producer=observe,
                        **target_selection,
                    )
                except ExecuteAdmissionDeniedError:
                    if observation_error is not None:
                        raise observation_error
                    raise
                _check_admission(prepared.admission)
                _validate_prepared_evaluation(prepared)
                validate_admission_content_binding(prepared.admission, prepared.destination.artifact)
                admission = prepared.admission
                if receipt is None or prepared.evaluation.verified_load is not receipt:
                    raise ExecutePreparationError("Persistent chat has no valid evidence for the prepared destination")
                evidence = receipt.evidence_for(receipt.target)
                if evidence is not prepared.evaluation.runtime_artifact_evidence:
                    raise ExecutePreparationError("Persistent chat has no valid evidence for the prepared destination")
                if execution_evidence is None:
                    execution_evidence = _chat_execution_evidence(request.device, evidence)
                if recheck is not None:
                    recheck[0]()
                if log_message is not None:
                    log_message(
                        "Observed GGUF chat authorized pid=%d content_id=%s verdict=%s device=%s",
                        pid, artifact.content_id, prepared.admission.verdict, request.device,
                    )
                return receipt

            try:
                # Give unsupported formats a clear error before launching a process.
                resolved = resolver.resolve(
                    request.model_id, quantization=request.quantization, filename=request.filename,
                    artifact_id=request.artifact_id, content_id=request.content_id,
                )
                if observed_vulkan_chat and (
                    resolved.artifact.backend != "gguf" or resolved.artifact.is_split_gguf
                    or resolved.artifact.is_bundle
                    or not _matches_gguf_selection(resolved.artifact, request)
                ):
                    raise _ObservedOpenError(422, _error_body(
                        "CHAT_GGUF_FORMAT_UNSUPPORTED", "A matching registered single GGUF is required",
                    ))
                has_template = False
                if (resolved.artifact.format or "").strip().lower() == "gguf" and resolved.path is not None:
                    try:
                        has_template = getattr(store, "protected_gguf", None) is not None or has_chat_template(resolved.path)
                    except GGUFReadError:
                        if not observed_vulkan_chat:
                            raise
                if not has_template:
                    if observed_vulkan_chat:
                        raise _ObservedOpenError(422, _error_body(
                            "CHAT_GGUF_FORMAT_UNSUPPORTED", "A readable GGUF with a local chat template is required",
                        ))
                    raise ExecutePreparationError("Persistent GGUF chat requires a model chat template")
                if observed_vulkan_chat:
                    policy = observer.chat_context_policy(resolved.path)
                    if policy is None:
                        raise RuntimeContextProfileError("GGUF context could not be established")
                    policy.validate(request.context_size)
                if opening_check is not None:
                    opening_check()
                authorized_load = authorize(resolved)
                if request.context_size is not None:
                    if context_tokens is None:
                        raise RuntimeContextVerificationError("llama-server did not report a verified slot context")
                    if context_tokens != request.context_size:
                        raise RuntimeContextMismatchError(request.context_size, context_tokens)
                if pid is None or stop_owned is None:
                    raise ExecutePreparationError("Persistent chat has no observed process")
                if request.context_size is not None and request.initial_turns:
                    with generation_diagnostics.attempt("chat_restore"):
                        try:
                            authorized_load.verify_chat_history_fits(
                                observed_chat_messages(request.initial_turns),
                                **({"direct_policy": direct_policy} if direct_policy is not None else {}),
                            )
                        except RuntimeContextLimitError:
                            scope.close()
                            raise _ObservedOpenError(422, _error_body(
                                "CHAT_CONTEXT_EXCEEDED", "The saved history exceeds the requested context",
                            ))
                        except ValueError:
                            # Preserve the preparation-error response for a malformed reply.
                            raise
                        except (RuntimeObservationError, OSError):
                            generation_diagnostics.failure("verification", "verification_failed")
                            scope.close()
                            code = "CHAT_VULKAN_LOAD_FAILED" if vulkan is not None else ERROR_CODE_EXECUTION_FAILED
                            raise _ObservedOpenError(503, _error_body(code, "Observed GGUF chat failed to start"))
                        except Exception:
                            generation_diagnostics.failure("count", "internal_error")
                            scope.close()
                            raise _ObservedOpenError(500, _error_body(ERROR_CODE_INTERNAL_ERROR, "internal server error"))
                release_server = stop_owned
                # Failure cleanup and owner shutdown can converge on this
                # scope. Opening/sanitizing workers never own a successor.
                release_lock = threading.Lock()
                release_failed = False

                def release() -> None:
                    nonlocal release_failed
                    with release_lock:
                        if release_failed:
                            raise RuntimeObservationError("Resident runtime retirement remains unconfirmed")
                        try:
                            if candidate_policy is None:
                                release_server()
                            scope.close()
                        except BaseException:
                            release_failed = resident
                            raise

                def new_session(sanitize=None) -> ObservedLlamaServerChatSession:
                    return ObservedLlamaServerChatSession(
                        authorize, release, pid, context_tokens=context_tokens,
                        initial_turns=request.initial_turns or (),
                        context_size=context_tokens if request.context_size is not None else None,
                        generation_timeout_seconds=observer.chat_generation_timeout_seconds,
                        max_message_bytes=observed_chat_max_message_bytes,
                        pilot_policy=candidate_policy,
                        quarantine=observer.quarantine_prolonged_chat if candidate_policy is not None else None,
                        client_managed=opening_check is not None, sanitize=sanitize,
                        require_visible_text=observed_vulkan_chat and candidate_policy is None,
                        default_max_tokens=_DAILY_GGUF_OUTPUT_TOKENS if (
                            observed_vulkan_chat and candidate_policy is None and
                            _daily_gguf_profile(observer, content_id, request.device, context_tokens)
                        ) else OBSERVED_CHAT_DEFAULT_TOKENS,
                    )

                if resident and resident_controls is None:
                    raise RuntimeObservationError("Resident runtime has no verified native controls")
                session = new_session()
            except ModelArtifactResolutionError as error:
                scope.close()
                if observed_vulkan_chat:
                    for entry in store.list_artifacts():
                        if entry.artifact is None or not _matches_gguf_selection(entry.artifact, request):
                            continue
                        checked = store.inspect_manifest(entry.manifest_path, verify=True)
                        if checked.state is ArtifactState.FAILED:
                            raise _ObservedOpenError(422, _error_body(
                                "CHAT_GGUF_ARTIFACT_INVALID", "Registered files failed integrity or safety checks",
                            )) from None
                    raise _ObservedOpenError(404, _error_body(
                        ERROR_CODE_MODEL_NOT_FOUND, "No executable registered artifact matches the selection",
                    )) from None
                raise _ObservedOpenError(404, _error_body(ERROR_CODE_MODEL_NOT_FOUND, str(error)))
            except ExecuteAdmissionDeniedError as error:
                scope.close()
                if error.admission is None:
                    raise _ObservedOpenError(403, _error_body(ERROR_CODE_ADMISSION_NOT_EVALUATED, "execution denied"))
                else:
                    raise _ObservedOpenError(403, _admission_denied_body(error.admission))
            except RuntimeContextProfileError as error:
                scope.close()
                raise _ObservedOpenError(422, _error_body("CHAT_CONTEXT_NOT_SUPPORTED", str(error)))
            except RuntimeContextMismatchError as error:
                scope.close()
                raise _ObservedOpenError(422, {
                    **_error_body("CHAT_CONTEXT_MISMATCH", str(error)),
                    "requested_context_size": error.requested, "effective_context_size": error.effective,
                })
            except RuntimeContextVerificationError as error:
                scope.close()
                raise _ObservedOpenError(422, _error_body("CHAT_CONTEXT_UNVERIFIED", str(error)))
            except RuntimeResourceError as error:
                scope.close()
                raise _ObservedOpenError(503, _error_body("CHAT_CONTEXT_RESOURCES_UNAVAILABLE", str(error)))
            except (ExecutePreparationError, ValueError) as error:
                scope.close()
                raise _ObservedOpenError(422, _error_body(ERROR_CODE_EXECUTION_PREPARATION_FAILED, str(error)))
            except (RuntimeObservationError, OSError) as error:
                scope.close()
                if candidate_policy is None and log_error is not None:
                    log_error("Observed GGUF chat startup failed: %r", error)
                code = "CHAT_VULKAN_LOAD_FAILED" if vulkan is not None else ERROR_CODE_EXECUTION_FAILED
                raise _ObservedOpenError(503, _error_body(code, "Observed GGUF chat failed to start"))
            except BaseException:
                scope.close()
                raise
            if not resident:
                return _ObservedOpening(session, resolved.model.model_id, execution_evidence,
                                        authorized_load.observed_at, verify_offer, admission=admission)
            assert resident_controls is not None

            def reoffer(check: Callable[[], None], end: float) -> float:
                return authorize(recheck=(check, end)).observed_at

            return _ObservedOpening(session, resolved.model.model_id, execution_evidence,
                                    authorized_load.observed_at, verify_offer,
                                    new_session, resident_controls.sanitize, reoffer)

        def _open_observed_chat(self, request: ChatSessionRequestDTO) -> None:
            self._pilot_negotiation = (
                pilot_policy is not None and request.device == EXPERIMENTAL_TARGET.device
                and request.context_size == EXPERIMENTAL_TARGET.slot
            )
            try:
                opened = self._prepare_observed_chat(
                    request, log_message=self.log_message, log_error=self.log_error,
                )
            except _ObservedOpenError as error:
                self._send_json(error.status, _gguf_chat_error(error) if observed_vulkan_chat else error.body)
                return
            self._register_chat_session(
                ChatSessionOpened(opened.session, opened.model_id), mode=_OBSERVED_CHAT_MODE,
                device=request.device if request.device != "CPU" or request.initial_turns is not None else None,
                restored_turn_count=len(request.initial_turns) if request.initial_turns is not None else None,
                device_fingerprint=request.device_fingerprint, execution_evidence=opened.execution_evidence,
                admission=opened.admission if observed_vulkan_chat else None,
            )

        def _open_openvino_chat(self, request: ChatSessionRequestDTO) -> None:
            compatibility = evaluate_openvino_compatibility(
                request.model_id,
                device=request.device,
                model_store=store,
                artifact_id=request.artifact_id,
                content_id=request.content_id,
            )
            identity = compatibility.identity
            if not identity.artifact_id:
                detail = compatibility.blocking_outcome or "OpenVINO artifact unavailable"
                not_found = detail.startswith(_MODEL_NOT_FOUND_PREFIX)
                code = ERROR_CODE_MODEL_NOT_FOUND if not_found else ERROR_CODE_EXECUTION_DESTINATION_UNAVAILABLE
                self._send_json(404 if not_found else 422, _error_body(code, detail))
                return
            if request.quantization is not None and request.quantization != compatibility.artifact.quantization:
                self._send_json(422, _error_body(
                    ERROR_CODE_EXECUTION_DESTINATION_UNAVAILABLE,
                    "OpenVINO artifact does not match the requested quantization",
                ))
                return
            decision = decide_openvino(compatibility)
            if decision.verdict != "allow":
                self._send_json(403, _error_body(
                    ERROR_CODE_ADMISSION_INSUFFICIENT_EVIDENCE,
                    "OpenVINO chat denied by admission policy",
                    admission=decision.verdict,
                ))
                return
            admission = apply_openvino_policy_to_admission(compatibility)
            try:
                opened = open_chat_session(
                    request.model_id,
                    filename=request.filename,
                    artifact_id=request.artifact_id,
                    content_id=request.content_id,
                    device=request.device,
                    dependencies=ChatDependencies(model_store=store),
                    openvino_identity=identity,
                    openvino_admission=admission,
                    openvino_initial_turns=request.initial_turns or (),
                )
            except ExecuteAdmissionDeniedError as error:
                self.log_error("OpenVINO chat admission failed: %r", error)
                self._send_json(403, _error_body(
                    ERROR_CODE_ADMISSION_INSUFFICIENT_EVIDENCE, "OpenVINO chat denied",
                ))
                return
            except RunPreparationFailedError as error:
                self.log_error("OpenVINO chat preparation failed: %r", error)
                self._send_json(422, _error_body(
                    ERROR_CODE_EXECUTION_PREPARATION_FAILED, "OpenVINO chat preparation failed",
                ))
                return
            except ChatLaunchFailedError as error:
                self.log_error("OpenVINO chat launch failed: %r", error)
                self._send_json(503, _error_body(
                    ERROR_CODE_EXECUTION_FAILED, "chat runtime failed to start",
                ))
                return
            self._register_chat_session(
                opened, mode=_OPENVINO_CHAT_MODE, device=request.device,
                restored_turn_count=len(request.initial_turns) if request.initial_turns is not None else None,
            )

        def _handle_chat_create(self) -> None:
            """Validate ``POST /v1/chat/sessions`` and open one session.

            B9.52: opening a session STARTS A MODEL, so this route is an
            execution surface and is subject to the same ratified contract as
            ``/v1/run`` -- validation -> ``run_lock`` -> evaluation ->
            admission -> session launch, with 403 on denial and 500 when the
            evaluation raises. Nothing else about chat changes: the session
            registry, ``turn_lock`` semantics (409 while a turn is generating)
            and the launch/registration lifecycle are untouched.
            """
            content_type = self.headers.get("Content-Type", "")
            media_type = content_type.split(";")[0].strip().lower()
            if media_type != "application/json":
                self._send_json(
                    400,
                    _error_body(ERROR_CODE_REQUEST_INVALID, "Content-Type must be application/json"),
                )
                return
            payload = self._read_json_body()
            if payload is None:
                return
            try:
                request = parse_chat_session_request(
                    payload, observed_chat_max_message_bytes=observed_chat_max_message_bytes,
                )
            except _InitialHistoryError as error:
                generation_diagnostics.reject_validation("chat_create", error.restriction, 400)
                self._send_json(400, _error_body("CHAT_INVALID_HISTORY", str(error)))
                return
            except ValueError as error:
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, str(error))
                )
                return
            if sessions.is_closing():
                # Block 3.3: a create request that arrives after shutdown has
                # started is answered deterministically instead of launching a
                # session that would race the registry drain.
                self._send_json(
                    503, _error_body(ERROR_CODE_EXECUTION_FAILED, "server is shutting down")
                )
                return
            if sessions.is_full():
                self._send_json(
                    409,
                    _error_body(ERROR_CODE_LOCK_BUSY, "maximum chat sessions reached"),
                )
                return
            # B9.51 section 5.4: session open takes the SAME lock as /v1/run,
            # because it launches a runtime against the same single GPU. It is
            # released as soon as the launch finishes -- it must NOT be held
            # for the session's lifetime, or a live session would block every
            # other execution. Per-session turn contention keeps its own
            # separate turn_lock.
            if not run_lock.acquire(blocking=False):
                self._send_json(
                    409,
                    _error_body(ERROR_CODE_LOCK_BUSY, "another execution is already running"),
                )
                return
            try:
                if request.mode == _OBSERVED_CHAT_MODE:
                    self._open_observed_chat(request)
                    return
                if request.mode == _OPENVINO_CHAT_MODE:
                    self._open_openvino_chat(request)
                    return
                try:
                    resolved = ModelArtifactResolver(
                        store, models=catalog
                    ).resolve(
                        request.model_id,
                        quantization=request.quantization,
                        filename=request.filename,
                        artifact_id=request.artifact_id,
                        content_id=request.content_id,
                    )
                except ModelArtifactResolutionError as error:
                    message = str(error)
                    status = (
                        404
                        if message.startswith("Model not found in the local catalog:")
                        else 422
                    )
                    if message.startswith("Model not found in the local catalog:"):
                        err_code = ERROR_CODE_MODEL_NOT_FOUND
                    else:
                        err_code = ERROR_CODE_EXECUTION_DESTINATION_UNAVAILABLE
                    self._send_json(
                        status, _error_body(err_code, message)
                    )
                    return

                artifact_format = (resolved.artifact.format or "").strip().lower()
                artifact_backend = getattr(resolved.artifact, "backend", None)
                is_gguf = artifact_backend == "gguf" or (
                    artifact_backend is None and artifact_format == "gguf"
                )
                prepared = None
                if is_gguf:
                    dependencies = compose_execute_model_dependencies(
                        model_store=store
                    )
                    if chat_dependencies is not None:
                        overrides: dict[str, Any] = {}
                        if chat_dependencies.models is not None:
                            overrides["models"] = chat_dependencies.models
                        if chat_dependencies.capability is not None:
                            capability = chat_dependencies.capability
                            overrides["capability_provider"] = lambda: capability
                        dependencies = replace(dependencies, **overrides)
                    try:
                        prepared = prepare_execute_evaluation(
                            request.model_id,
                            quantization=request.quantization,
                            filename=request.filename,
                            backend_preference=(
                                "CPU" if request.device == "CPU" else None
                            ),
                            dependencies=dependencies,
                            resolved_model_artifact=resolved,
                        )
                    except ExecutionDestinationError as error:
                        status = (
                            404
                            if error.code
                            == ExecutionDestinationErrorCode.MODEL_NOT_FOUND.value
                            else 422
                        )
                        if error.code == ExecutionDestinationErrorCode.MODEL_NOT_FOUND.value:
                            err_code = ERROR_CODE_MODEL_NOT_FOUND
                        else:
                            err_code = ERROR_CODE_EXECUTION_DESTINATION_UNAVAILABLE
                        self._send_json(
                            status, _error_body(err_code, error.message)
                        )
                        return
                    except ExecuteAdmissionDeniedError as error:
                        # Structured classification of the admission denial
                        # using the capability carried by the exception.
                        capability = getattr(error, "capability", None)
                        availability = (
                            getattr(capability, "availability", None)
                            if capability is not None
                            else None
                        )
                        if availability is RuntimeAvailability.NOT_FOUND:
                            err_code = ERROR_CODE_RUNTIME_NOT_FOUND
                            admission = getattr(error, "admission", None)
                            self._send_json(
                                403, _admission_denied_body(admission, error_code=err_code)
                            )
                            return None
                        if availability is RuntimeAvailability.FOUND_UNUSABLE:
                            err_code = ERROR_CODE_RUNTIME_UNUSABLE
                            admission = getattr(error, "admission", None)
                            self._send_json(
                                403, _admission_denied_body(admission, error_code=err_code)
                            )
                            return None
                        self._send_json(
                            422,
                            _error_body(ERROR_CODE_EXECUTION_PREPARATION_FAILED, error.message),
                        )
                        return None
                    except ExecutePreparationError as error:
                        self._send_json(
                            422,
                            _error_body(ERROR_CODE_EXECUTION_PREPARATION_FAILED, error.message),
                        )
                        return
                    except Exception as error:
                        self.log_error(
                            "chat compatibility evaluation failed for %s: %r",
                            request.model_id,
                            error,
                        )
                        self._send_json(500, _evaluation_failed_body())
                        return
                    evaluation = prepared.evaluation
                    if (
                        getattr(evaluation, "status", "") == "blocked"
                        and str(
                            getattr(evaluation, "blocking_outcome", "") or ""
                        ).startswith(_MODEL_NOT_FOUND_PREFIX)
                    ):
                        self._send_json(
                            404,
                            _error_body(ERROR_CODE_MODEL_NOT_FOUND, evaluation.blocking_outcome),
                        )
                        return
                    try:
                        _check_admission(prepared.admission)
                    except ExecuteAdmissionDeniedError as error:
                        # Classify using the evaluation's capability when
                        # available, matching the same classification used for
                        # exceptions raised from prepare_execute_evaluation.
                        capability = getattr(prepared.evaluation, "capability", None)
                        availability = (
                            getattr(capability, "availability", None)
                            if capability is not None
                            else None
                        )
                        if availability is RuntimeAvailability.NOT_FOUND:
                            err_code = ERROR_CODE_RUNTIME_NOT_FOUND
                            self._send_json(
                                403, _admission_denied_body(prepared.admission, error_code=err_code)
                            )
                            return None
                        if availability is RuntimeAvailability.FOUND_UNUSABLE:
                            err_code = ERROR_CODE_RUNTIME_UNUSABLE
                            self._send_json(
                                403, _admission_denied_body(prepared.admission, error_code=err_code)
                            )
                            return None
                        self._send_json(
                            403, _admission_denied_body(prepared.admission)
                        )
                        return None
                else:
                    admission = self._admit_or_respond(request.model_id, request)
                    if admission is None:
                        return
                try:
                    opened = open_chat_session(
                        request.model_id,
                        quantization=request.quantization,
                        filename=request.filename,
                        artifact_id=request.artifact_id,
                        content_id=request.content_id,
                        dependencies=chat_dependencies,
                        admission=(None if prepared is not None else admission),
                        device=request.device,
                        prepared_evaluation=prepared,
                        resolved_model_artifact=(resolved if prepared is None else None),
                    )
                except ModelNotFoundError as error:
                    self._send_json(
                        404, _error_body(ERROR_CODE_MODEL_NOT_FOUND, str(error))
                    )
                    return
                except ExecuteAdmissionDeniedError:
                    if prepared is not None:
                        self._send_json(
                            403, _admission_denied_body(prepared.admission)
                        )
                    else:
                        self._send_json(
                            403,
                            _error_body(ERROR_CODE_ADMISSION_NOT_EVALUATED, "execution denied"),
                        )
                    return
                except RunPreparationFailedError as error:
                    self._send_json(
                        422,
                        _error_body(ERROR_CODE_EXECUTION_PREPARATION_FAILED, str(error)),
                    )
                    return
                except ChatLaunchFailedError as error:
                    self.log_error("chat session launch failed: %r", error)
                    self._send_json(
                        503, _error_body(ERROR_CODE_EXECUTION_FAILED, "chat runtime failed to start")
                    )
                    return
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as error:  # never leak details to the client
                    self.log_error(
                        "internal error handling %s: %r", self.path, error
                    )
                    try:
                        self._send_json(
                            500, _error_body(ERROR_CODE_INTERNAL_ERROR, "internal server error")
                        )
                    except OSError:
                        pass
                    return
            finally:
                run_lock.release()
            self._register_chat_session(opened)

        def _register_chat_session(
            self, opened: ChatSessionOpened, *, mode: str | None = None, device: str | None = None,
            restored_turn_count: int | None = None, device_fingerprint: str | None = None,
            execution_evidence: dict[str, object] | None = None,
            admission: EvaluationAdmission | None = None,
        ) -> None:
            # Register only after a successful launch; never a partial entry.
            session_id = str(uuid.uuid4())
            try:
                sessions.register(
                    session_id,
                    _ChatSessionEntry(
                        session=opened.session, model_id=opened.model_id, mode=mode, device=device,
                        execution_evidence=execution_evidence,
                    ),
                )
            except _ChatSessionLimitReached:
                try:
                    opened.session.close()
                except Exception:
                    pass
                self._send_json(
                    409,
                    _error_body(ERROR_CODE_LOCK_BUSY, "maximum chat sessions reached"),
                )
                return
            except _ChatRegistryClosing:
                # Block 3.3: shutdown drained the registry between the launch
                # and this registration. Close the launched session right here
                # (it exists only in this handler frame) so it cannot outlive
                # the shutdown as an orphan; the answer is deterministic 503.
                try:
                    opened.session.close()
                except Exception:
                    pass
                self.log_error(
                    "chat session creation raced shutdown; session discarded")
                self._send_json(
                    503, _error_body(ERROR_CODE_EXECUTION_FAILED, "server is shutting down")
                )
                return
            dto = ChatSessionResponseDTO(
                session_id=session_id,
                model_id=opened.model_id,
                status=_public_chat_status(opened.session), mode=mode, device=device,
                generation_limits=_chat_generation_limits(opened.session),
                context_size=opened.session.context_size if mode == _OBSERVED_CHAT_MODE else None,
                openvino_identity=opened.session.identity if mode == _OPENVINO_CHAT_MODE else None,
                openvino_cancel_supported=(
                    mode == _OPENVINO_CHAT_MODE and device == "CPU"
                    and getattr(opened.session, "cancel_supported", False)
                ),
                restored_turn_count=restored_turn_count, device_fingerprint=device_fingerprint,
                execution_evidence=execution_evidence,
            )
            try:
                payload = dto.to_create_json()
                if admission is not None:
                    payload["admission"] = _admission_body(admission)
                self._send_json(201, payload)
            except (BrokenPipeError, ConnectionResetError):
                if mode in (_OBSERVED_CHAT_MODE, _OPENVINO_CHAT_MODE):
                    try:
                        entry = sessions.claim_for_removal(session_id)
                    except (_ChatSessionNotFound, _ChatSessionBusy):
                        return
                    try:
                        entry.session.close()
                        if mode == _OBSERVED_CHAT_MODE:
                            sessions.finish_observed_removal(session_id, entry)
                    finally:
                        sessions.end_turn(entry)
                raise

        def _handle_chat_delete(self, raw_id: str) -> None:
            """``DELETE /v1/chat/sessions/{id}`` contract (Blocks 3.1 + 3.2).

            - ``204``: the session exists and is idle. ``claim_for_removal``
              unregisters it and ``session.close()`` runs exactly once.
            - ``409``: the session is processing a turn, i.e. another request
              holds its per-session turn slot while the session is still
              registered. The session stays registered and usable, and the
              busy message is the same one the turn endpoint uses.
            - ``404``: no session is registered under that id.
            - ``400``: the ``session_id`` is not a valid session id.

            Two concurrent DELETEs cannot produce a 409: the winner
            unregisters the entry inside the same registry-lock section in
            which it claims the turn slot, so the loser sees the session
            already gone (404) and never closes it. Only an in-flight turn
            (which keeps the entry registered while holding the slot) can
            yield the 409 above.

            The session's turn slot is claimed first (same per-session
            exclusion as a turn), so a session that is generating is reported
            as busy instead of being closed underneath an in-flight turn. The
            session is always unregistered before it is closed (see the close
            invariant in :meth:`_ChatSessionRegistry.claim_for_removal`).
            """
            try:
                session_id = parse_session_id(raw_id)
            except ValueError as error:
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, str(error))
                )
                return
            try:
                entry = sessions.claim_for_removal(session_id)
            except _ChatSessionNotFound:
                self._send_json(
                    404,
                    _error_body(ERROR_CODE_CHAT_SESSION_NOT_FOUND, "chat session not found"),
                )
                return
            except _ChatSessionBusy:
                self._send_json(
                    409,
                    _error_body(ERROR_CODE_LOCK_BUSY, "chat session is already processing a turn"),
                )
                return
            try:
                try:
                    entry.session.close()
                    if entry.mode == _OBSERVED_CHAT_MODE:
                        sessions.finish_observed_removal(session_id, entry)
                except Exception as error:
                    if not isinstance(entry.session, ObservedLlamaServerChatSession) or entry.session.pilot_policy is None:
                        self.log_error("chat session close failed: %r", error)
                    if entry.mode == _OBSERVED_CHAT_MODE:
                        self._send_json(503, _error_body("CHAT_CANCEL_UNCONFIRMED", "Owned runtime shutdown was not confirmed"))
                    else:
                        self._send_json(500, _error_body(ERROR_CODE_INTERNAL_ERROR, "internal server error"))
                    return
            finally:
                # Always release the slot: no lock may survive the request.
                sessions.end_turn(entry)
            self.send_response(204)
            self.end_headers()

        def _handle_chat_cancel(self, raw_id: str) -> None:
            try:
                session_id = parse_session_id(raw_id)
            except ValueError as error:
                self._send_json(400, _error_body(ERROR_CODE_REQUEST_INVALID, str(error)))
                return
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                self._send_json(400, _error_body(ERROR_CODE_REQUEST_INVALID, "Content-Type must be application/json"))
                return
            body = self._read_json_body()
            if body is None:
                return
            try:
                if not isinstance(body, dict) or body.keys() != {"operation_id"}:
                    raise ValueError("cancellation requires only operation_id")
                operation_id = _parse_chat_operation(body["operation_id"])
            except ValueError as error:
                self._send_json(400, _error_body(ERROR_CODE_REQUEST_INVALID, str(error)))
                return
            entry = sessions.get(session_id)
            if entry is None:
                self._send_json(404, _error_body(ERROR_CODE_CHAT_SESSION_NOT_FOUND, "chat session not found"))
                return
            openvino = entry.openvino_cancel_supported
            if entry.mode != _OBSERVED_CHAT_MODE and not openvino:
                self._send_json(422, _error_body("CHAT_CANCEL_UNSUPPORTED", "This session does not support cancellation"))
                return
            try:
                result = entry.session.request_cancel(operation_id)
            except (ChatSessionError, RuntimeObservationError, OSError) as error:
                if not isinstance(entry.session, ObservedLlamaServerChatSession) or entry.session.pilot_policy is None:
                    self.log_error("Chat cancellation unconfirmed operation=%s: %r", operation_id, error)
                self._send_json(503, _error_body(
                    "CHAT_CANCEL_UNCONFIRMED", "Cancellation was not confirmed" if openvino
                    else "Owned runtime shutdown was not confirmed",
                    session_status=_public_chat_status(entry.session),
                ))
                return
            if result in ("not_active", "not_started"):
                self._send_json(409, _error_body(
                    "CHAT_OPERATION_NOT_ACTIVE", "The indicated operation is not active", operation_status=result,
                ))
                return
            if not isinstance(entry.session, ObservedLlamaServerChatSession) or entry.session.pilot_policy is None:
                self.log_message("Chat cancel operation=%s mode=%s status=%s", operation_id, entry.mode, result)
            self._send_json(200 if result == "cancelled" else 202, {
                "operation_id": operation_id,
                "status": result,
                "session_status": ("ready" if openvino else "closed") if result == "cancelled" else "canceling",
            })

        def _handle_chat_turn(self, raw_id: str, *, streaming: bool = False) -> None:
            """Validate ``POST /v1/chat/sessions/{id}/turns`` and run one turn.

            The session's own ``send()`` owns the state machine (ready /
            generating / closed / failed); this handler only maps its outcome
            to HTTP. At most one turn per session may generate at a time: the
            turn slot is claimed non-blockingly, so a second concurrent turn
            for the same session is rejected immediately with 409 while other
            sessions keep running.
            """
            started = time.monotonic()
            if streaming:
                self.close_connection = True
                if not _local_stream_client(self.server.server_address, self.client_address, self.headers):
                    self._send_json(403, _error_body("CHAT_STREAM_LOCAL_ONLY", "Streaming requires local HTTP"))
                    return
                if not _accepts_stream(self.headers.get_all("Accept", [])):
                    self._send_json(406, _error_body("CHAT_STREAM_NOT_ACCEPTABLE", "Streaming requires SSE"))
                    return
            try:
                session_id = parse_session_id(raw_id)
            except ValueError as error:
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, "invalid session id" if streaming else str(error))
                )
                return
            content_type = self.headers.get("Content-Type", "")
            media_type = content_type.split(";")[0].strip().lower()
            if media_type != "application/json":
                self._send_json(
                    400,
                    _error_body(ERROR_CODE_REQUEST_INVALID, "Content-Type must be application/json"),
                )
                return
            payload = (
                self._read_json_body(deadline=time.monotonic() + 5)
                if streaming else self._read_json_body()
            )
            if payload is None:
                return
            candidate = sessions.get(session_id) if pilot_policy is not None or streaming else None
            opted = (
                candidate.session.pilot_policy
                if candidate is not None and isinstance(candidate.session, ObservedLlamaServerChatSession)
                else None
            )
            if streaming:
                if candidate is None:
                    self._send_json(404, _error_body(ERROR_CODE_CHAT_SESSION_NOT_FOUND, "chat session not found"))
                    return
                if candidate.mode != _OBSERVED_CHAT_MODE or opted is None or pilot_policy is None:
                    self._send_json(422, _error_body("CHAT_STREAM_UNSUPPORTED", "Streaming requires the observed GGUF pilot"))
                    return
            try:
                if opted is None:
                    request = parse_chat_turn_request(payload)
                else:
                    request = parse_chat_turn_request(payload, max_allowed_tokens=opted.max_tokens)
                    if request.operation_id is None:
                        raise ValueError("Observed GGUF pilot requires a canonical UUID v4 operation_id")
            except ValueError as error:
                if isinstance(error, _ChatTurnBudgetError):
                    generation_diagnostics.reject_validation("chat", Restriction.GENERATION_BUDGET, 400)
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, "invalid streaming turn" if streaming else str(error))
                )
                return
            pilot_started = time.monotonic() if opted is not None else None
            try:
                entry = sessions.begin_turn(session_id)
            except _ChatRegistryClosing:
                self._send_json(503, _error_body(ERROR_CODE_EXECUTION_FAILED, "server is shutting down"))
                return
            except _ChatSessionNotFound:
                self._send_json(
                    404,
                    _error_body(ERROR_CODE_CHAT_SESSION_NOT_FOUND, "chat session not found"),
                )
                return
            except _ChatSessionBusy:
                self._send_json(
                    409,
                    _error_body(ERROR_CODE_LOCK_BUSY, "chat session is already processing a turn"),
                )
                return
            observed = entry.mode == _OBSERVED_CHAT_MODE
            output: StreamOutput | None = None
            terminal_reason = None

            def respond(status: int, body: dict[str, object], *, reason: str | None = None) -> None:
                nonlocal terminal_reason
                terminal_reason = reason or ("stream_failed" if streaming else None)
                if output is not None and output.started_response:
                    code = body.get("error_code")
                    if code not in (
                        "CHAT_TURN_INTERRUPTED", "CHAT_OBSERVED_AUTHORIZATION_FAILED",
                        "CHAT_STREAM_INVALID", "CHAT_STREAM_BACKPRESSURE", "EXECUTION_FAILED",
                    ):
                        code = ERROR_CODE_EXECUTION_FAILED
                    output.terminal(min(self._pilot_response_end, time.monotonic() + EGRESS), error_code=code)
                else:
                    self._send_json(status, body)
            with generation_diagnostics.attempt("chat" if observed else None):
                try:
                    if streaming and (entry is not candidate or entry.session.pilot_policy is not opted):
                        respond(400, _error_body(ERROR_CODE_REQUEST_INVALID, "Observed chat policy changed"))
                        return
                    if entry.mode == _OBSERVED_CHAT_MODE:
                        actual_pilot = (
                            entry.session.pilot_policy
                            if isinstance(entry.session, ObservedLlamaServerChatSession) else None
                        )
                        if actual_pilot is not None and (entry is not candidate or opted is not actual_pilot):
                            respond(400, _error_body(ERROR_CODE_REQUEST_INVALID, "Observed chat policy changed"))
                            return
                        if opted is not None and entry is candidate and entry.session.pilot_policy is opted:
                            self._pilot_response_end = pilot_started + OPERATION_SECONDS
                            stream_args = {}
                            if streaming:
                                assert request.operation_id is not None
                                self.connection.setblocking(False)
                                output = self._stream_output = StreamOutput(
                                    self.connection, request.operation_id, pilot_started,
                                )
                                stream_args["_stream"] = output
                            turn = entry.session.send(
                                request.prompt, operation_id=request.operation_id, max_tokens=request.max_tokens,
                                started=pilot_started, disconnected=self._pilot_client_disconnected, **stream_args,
                            )
                            if output is not None:
                                if not output.terminal(min(self._pilot_response_end, time.monotonic() + EGRESS)):
                                    terminal_reason = "client_disconnected"
                                return
                        else:
                            turn = entry.session.send(
                                request.prompt, operation_id=request.operation_id, max_tokens=request.max_tokens,
                            )
                    elif entry.mode == _OPENVINO_CHAT_MODE:
                        if request.operation_id is not None and not entry.openvino_cancel_supported:
                            respond(400, _error_body(
                                ERROR_CODE_REQUEST_INVALID, "This session does not support operation_id",
                            ))
                            return
                        turn = entry.session.send(
                            request.prompt, max_tokens=request.max_tokens,
                            **({"operation_id": request.operation_id} if request.operation_id is not None else {}),
                        )
                    else:
                        if request.operation_id is not None or request.max_tokens is not None:
                            respond(400, _error_body(ERROR_CODE_REQUEST_INVALID, "Turn controls require an observed GGUF session"))
                            return
                        turn = entry.session.send(request.prompt)
                    # Count only completed generations, read from the
                    # session's own turn log (no parallel API counter).
                    turn_count = _session_turn_count(entry.session)
                except OpenVINOChatTurnCancelled:
                    respond(409, _error_body(
                        "CHAT_TURN_INTERRUPTED", "OpenVINO generation cancelled", operation_id=request.operation_id,
                        session_id=session_id, session_status="ready", turn_count=_session_turn_count(entry.session),
                    ))
                    return
                except ChatTurnInterrupted as error:
                    generation_diagnostics.event("generation", "interrupted", "cancelled")
                    respond(409, _error_body("CHAT_TURN_INTERRUPTED", str(error)), reason="cancelled")
                    return
                except ChatTokenLimitError as error:
                    route = "chat_openvino" if entry.mode == _OPENVINO_CHAT_MODE else "chat"
                    generation_diagnostics.reject_validation(route, Restriction.GENERATION_BUDGET, 400)
                    respond(400, _error_body("CHAT_INVALID_TOKEN_LIMIT", str(error)))
                    return
                except ChatSessionConfigError as error:
                    respond(409, _error_body("CHAT_OPERATION_NOT_ACTIVE", str(error)))
                    return
                except ChatSessionClosedError:
                    # Block 3.4: the message must match the session's
                    # observable state (GET reports ``status``), without
                    # inventing new states or codes. ``castlearq.chat`` raises this
                    # exception for both CLOSED and FAILED sessions; the
                    # exception text itself is never echoed to the client.
                    if getattr(entry.session.state, "value", None) == "failed":
                        respond(
                            409, _error_body(ERROR_CODE_LOCK_BUSY, "chat session has failed")
                        )
                    else:
                        respond(
                            409, _error_body(ERROR_CODE_LOCK_BUSY, "chat session is closed")
                        )
                    return
                except ChatResponseMissingError as error:
                    code = "CHAT_OUTPUT_LIMIT" if error.output_limit else "CHAT_NO_VISIBLE_RESPONSE"
                    respond(422, _error_body(code, str(error)))
                    return
                except ChatContextLimitError as error:
                    if error.restriction is None:
                        generation_diagnostics.reject_context()
                    else:
                        route = "chat_openvino" if entry.mode == _OPENVINO_CHAT_MODE else "chat"
                        generation_diagnostics.reject_validation(route, error.restriction, 422)
                    respond(422, _error_body("CHAT_CONTEXT_EXCEEDED", str(error)))
                    return
                except ExecuteAdmissionDeniedError as error:
                    if streaming:
                        respond(403, _error_body("CHAT_OBSERVED_AUTHORIZATION_FAILED", "Observed GGUF turn is no longer authorized"),
                                reason="verification_failed")
                    elif error.admission is None:
                        respond(403, _error_body(ERROR_CODE_ADMISSION_NOT_EVALUATED, "execution denied"))
                    else:
                        respond(403, _admission_denied_body(error.admission))
                    return
                except OpenVINOChatAuthorizationError as error:
                    self.log_error("OpenVINO chat turn authorization failed: %r", error)
                    respond(403, _error_body(
                        ERROR_CODE_ADMISSION_INSUFFICIENT_EVIDENCE, "OpenVINO chat turn is no longer authorized",
                    ))
                    return
                except (ExecutePreparationError, AdmissionDeniedError, ModelArtifactResolutionError) as error:
                    if not observed:
                        self.log_error("Observed GGUF turn authorization failed: %r", error)
                    respond(403, _error_body("CHAT_OBSERVED_AUTHORIZATION_FAILED", "Observed GGUF turn is no longer authorized"))
                    return
                except StreamProtocolError:
                    respond(503, _error_body("CHAT_STREAM_INVALID", "Invalid observed runtime stream"),
                            reason="response_shape_invalid")
                    return
                except ProlongedTurnError as error:
                    terminal_reason = error.reason
                    if error.reason == "client_disconnected":
                        return
                    if error.reason == "stream_backpressure":
                        respond(503, _error_body("CHAT_STREAM_BACKPRESSURE", "Streaming client stopped reading"),
                                reason=error.reason)
                    elif error.phase in ("verification", "renewal") and error.reason in (
                        "verification_failed", "authorization_expired", "renewal_failed",
                    ):
                        respond(403, _error_body("CHAT_OBSERVED_AUTHORIZATION_FAILED", "Observed GGUF turn is no longer authorized"),
                                reason=error.reason)
                    else:
                        respond(503, _error_body(ERROR_CODE_EXECUTION_FAILED, "chat runtime failed to generate a response"),
                                reason=error.reason)
                    return
                except (ChatSessionError, RuntimeObservationError, OSError, ValueError, http.client.HTTPException) as error:
                    if not observed:
                        self.log_error("chat turn failed: %r", error)
                    respond(
                        503,
                        _error_body(ERROR_CODE_EXECUTION_FAILED, "chat runtime failed to generate a response"),
                        reason="stream_runtime_error" if streaming else None,
                    )
                    return
                except (BrokenPipeError, ConnectionResetError):
                    # Expected client disconnect mid-generation: one log line
                    # for traceability (the generation result is lost), no
                    # prompt data, no second response attempt.
                    _LOG.info(
                        "client disconnected during chat turn %s", session_id)
                    return
                except Exception as error:  # never leak details to the client
                    if observed:
                        generation_diagnostics.failure("generation", "internal_error")
                    else:
                        self.log_error("internal error handling %s: %r", self.path, error)
                    try:
                        respond(
                            500, _error_body(ERROR_CODE_INTERNAL_ERROR, "internal server error")
                        )
                    except OSError:
                        pass
                    return
                finally:
                    try:
                        if output is not None:
                            fields = output.measurements()
                            if output.committed is not None:
                                fields["token_count"] = output.committed[1]
                            generation_diagnostics.event(
                                "stream", "completed" if output.committed and not terminal_reason else "interrupted",
                                terminal_reason, **fields,
                            )
                    finally:
                        sessions.end_turn(entry)
            dto = ChatTurnResponseDTO(
                session_id=session_id,
                response=turn.assistant,
                turn_count=turn_count,
            )
            response = dto.to_dict()
            if request.operation_id:
                response["operation_id"] = request.operation_id
            if turn.finish_reason in ("stop", "length"):
                response["finish_reason"] = turn.finish_reason
            if entry.mode == _OBSERVED_CHAT_MODE and turn.metrics is not None:
                response["runtime_metrics"] = _runtime_metrics_projection(turn.metrics)
                if entry.device is not None:
                    # Keep the original field for Vulkan and restored sessions.
                    response["generated_tokens"] = turn.metrics.generated_tokens
            elif entry.mode == _OPENVINO_CHAT_MODE and entry.device == "CPU" and turn.metrics is not None:
                response["runtime_metrics"] = _runtime_metrics_projection(
                    replace(turn.metrics, request_time_seconds=time.monotonic() - started)
                )
            self._send_json(200, response)

        def _pilot_client_disconnected(self) -> bool:
            connection = getattr(self, "connection", None)
            if connection is None:
                return False
            return _pilot_socket_disconnected(connection)

        def do_POST(self) -> None:  # noqa: N802 (http.server naming)
            try:
                if self._dispatch_model_hub("POST"):
                    return
                path = urlsplit(self.path).path
                if path == "/v1/run":
                    self._handle_run()
                    return
                if path == "/v1/chat/sessions":
                    self._handle_chat_create()
                    return
                if path.startswith("/v1/chat/sessions/"):
                    remainder = path[len("/v1/chat/sessions/"):]
                    parts = remainder.split("/")
                    if len(parts) == 2 and parts[1] == "turns":
                        self._handle_chat_turn(parts[0])
                        return
                    if len(parts) == 3 and parts[1:] == ["turns", "stream"]:
                        self._stream_request = True
                        self._handle_chat_turn(parts[0], streaming=True)
                        return
                    if len(parts) == 2 and parts[1] == "cancel":
                        self._handle_chat_cancel(parts[0])
                        return
                # POST is only defined for /v1/run, chat session creation and
                if path == "/v1/openvino/infer":
                    self._handle_openvino_infer()
                    return

                # chat turns; everything else keeps Block 1 behaviour (405).
                self._method_not_allowed()
                return
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:  # never leak details to the client
                if getattr(self, "_stream_request", False):
                    output = getattr(self, "_stream_output", None)
                    if output is not None and output.started_response:
                        return
                    self.log_error("Observed GGUF streaming request failed")
                elif getattr(self, "_pilot_negotiation", False) or getattr(self, "_pilot_response_end", None) is not None:
                    self.log_error("Observed GGUF pilot request failed")
                else:
                    self.log_error("internal error handling %s: %r", self.path, error)
                try:
                    self._send_json(
                        500, _error_body(ERROR_CODE_INTERNAL_ERROR, "internal server error")
                    )
                except OSError:
                    pass

        def _handle_openvino_infer(self) -> None:
            from pathlib import Path
            body = self._read_json_body()
            if body is None:
                return
            if not isinstance(body, dict):
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, "request body must be an object")
                )
                return
            model_id = body.get("model_id")
            prompt = body.get("prompt")
            device = body.get("device", "CPU")
            max_tokens = body.get("max_tokens", 512)
            artifact_id = body.get("artifact_id")
            content_id = body.get("content_id")
            if artifact_id is not None and (
                not isinstance(artifact_id, str) or not artifact_id.strip()
            ):
                self._send_json(
                    400,
                    _error_body(
                        ERROR_CODE_REQUEST_INVALID,
                        "artifact_id must be a non-empty string",
                    ),
                )
                return
            if content_id is not None and (
                not isinstance(content_id, str) or not content_id.strip()
            ):
                self._send_json(
                    400,
                    _error_body(
                        ERROR_CODE_REQUEST_INVALID,
                        "content_id must be a non-empty string",
                    ),
                )
                return
            if not isinstance(model_id, str) or not model_id.strip():
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, "model_id is required")
                )
                return
            if not isinstance(prompt, str) or not prompt.strip():
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, "prompt is required")
                )
                return
            if device not in ("CPU", "GPU"):
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, "device must be CPU or GPU")
                )
                return
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0 or max_tokens > 2048:
                self._send_json(
                    400, _error_body(ERROR_CODE_REQUEST_INVALID, "max_tokens must be a positive integer <= 2048")
                )
                return
            manifest_path = None
            root = getattr(store, "root", None)
            if root is not None:
                for mp in sorted(Path(root).glob("*/ */manifest.json".replace(" ", ""))):
                    try:
                        stored = store.inspect_manifest(mp)
                    except Exception:
                        continue
                    art = getattr(stored, "artifact", stored)
                    if getattr(art, "model_id", None) != model_id:
                        continue
                    if artifact_id is not None and getattr(art, "artifact_id", None) != artifact_id:
                        continue
                    if content_id is not None and getattr(art, "content_id", None) != content_id:
                        continue
                    manifest_path = mp
                    break
            if manifest_path is None:
                self._send_json(
                    404, _error_body(ERROR_CODE_MODEL_NOT_FOUND, "model not found")
                )
                return

            # Concurrency: serialize OpenVINO inference with other executions,
            # reusing the same run_lock as ``/v1/run``.
            if not run_lock.acquire(blocking=False):
                self._send_json(
                    409, _error_body(ERROR_CODE_LOCK_BUSY, "another execution is already running")
                )
                return

            try:
                # 4. Resolve the OpenVINO artifact from the ModelStore.
                try:
                    identity, artifact, resolved_manifest_path = (
                        resolve_openvino_artifact(
                            model_id, store,
                            artifact_id=artifact_id,
                            content_id=content_id,
                        )
                    )
                except OpenVINOResolutionError as error:
                    status = 404 if "not found" in str(error).lower() else 503
                    self._send_json(
                        status,
                        _error_body(ERROR_CODE_EXECUTION_FAILED, str(error)),
                    )
                    return

                # 5. Evaluate OpenVINO compatibility.
                compatibility_result = evaluate_openvino_compatibility(
                    model_id,
                    device=device,
                    model_store=store,
                    artifact_id=artifact_id,
                    content_id=content_id,
                )

                # Decide before issuing a seal.
                decision = decide_openvino(compatibility_result)

                # 7. Reject deny or escalate verdicts (fail-closed).
                if decision.verdict != "allow":
                    if decision.verdict == "deny":
                        self._send_json(
                            403,
                            _error_body(
                                ERROR_CODE_ADMISSION_INSUFFICIENT_EVIDENCE,
                                "OpenVINO inference denied by admission policy",
                                admission=decision.verdict,
                            ),
                        )
                    else:  # escalate
                        self._send_json(
                            503,
                            _error_body(
                                ERROR_CODE_ADMISSION_INSUFFICIENT_EVIDENCE,
                                "OpenVINO inference escalated by admission policy",
                                admission=decision.verdict,
                            ),
                        )
                    return

                admission = apply_openvino_policy_to_admission(compatibility_result)

                # 8. Prepare execution (re-validates identity; TOCTOU mitigation).
                try:
                    preparation = prepare_openvino_execution(
                        admission,
                        identity,
                        device,
                        store,
                    )
                except AdmissionDeniedError:
                    self._send_json(403, _error_body(
                        ERROR_CODE_ADMISSION_INSUFFICIENT_EVIDENCE, "OpenVINO execution denied",
                    ))
                    return
                except OpenVINOPreparationError as error:
                    self._send_json(
                        422,
                        _error_body(
                            ERROR_CODE_EXECUTION_PREPARATION_FAILED,
                            str(error),
                        ),
                    )
                    return

                # 9. Obtain the shared OpenVINO inference service (lazy init).
                server = self.server
                with server._openvino_lock:
                    service = server._openvino_service
                    if service is None:
                        service = OpenVINOInferenceService(store)
                        server._openvino_service = service

                # 10. Invoke the inference service.
                try:
                    generation_result = service.generate(
                        admission,
                        preparation.identity,
                        preparation.manifest_path,
                        prompt,
                        device=device,
                        max_new_tokens=max_tokens,
                        model_store=store,
                    )
                except AdmissionDeniedError as error:
                    self._send_json(
                        403,
                        _error_body(
                            ERROR_CODE_ADMISSION_INSUFFICIENT_EVIDENCE,
                            str(error),
                        ),
                    )
                    return
                except (
                    MissingDependencyError,
                    PipelineInitError,
                ) as error:
                    self._send_json(
                        503,
                        _error_body(ERROR_CODE_EXECUTION_FAILED, str(error)),
                    )
                    return
                except GenerationError as error:
                    self._send_json(
                        500,
                        _error_body(ERROR_CODE_EXECUTION_FAILED, str(error)),
                    )
                    return
                except InvalidArtifactError as error:
                    self._send_json(
                        422,
                        _error_body(
                            ERROR_CODE_EXECUTION_PREPARATION_FAILED,
                            str(error),
                        ),
                    )
                    return
                except OpenVINOInferenceError as error:
                    self._send_json(
                        500,
                        _error_body(ERROR_CODE_EXECUTION_FAILED, str(error)),
                    )
                    return

                # 11. Build the HTTP response.
                metrics = getattr(generation_result, "metrics", None)
                self._send_json(
                    200,
                    {
                        "error_code": "OK",
                        "model_id": model_id,
                        "text": generation_result.text,
                        "device": generation_result.device,
                        "requested_device": generation_result.requested_device,
                        "effective_device": generation_result.effective_device,
                        "available_devices": list(
                            generation_result.available_devices
                        )
                        if generation_result.available_devices
                        else None,
                        "initialization_status": generation_result.initialization_status,
                        "finish_reason": generation_result.finish_reason,
                        **({"runtime_metrics": _runtime_metrics_projection(
                            metrics, openvino_device=device, openvino_scope="point_inference",
                        )} if metrics is not None else {}),
                    },
                )
            finally:
                run_lock.release()


        def _method_not_allowed(self) -> None:
            self._send_json(
                405,
                _error_body(ERROR_CODE_REQUEST_INVALID, "method not allowed"),
                allow="GET, POST",
            )

        def do_DELETE(self) -> None:  # noqa: N802 (http.server naming)
            try:
                path = urlsplit(self.path).path
                if path.startswith("/v1/chat/sessions/"):
                    remainder = path[len("/v1/chat/sessions/"):]
                    if not remainder or "/" in remainder:
                        self._send_json(
                            404, _error_body(ERROR_CODE_ROUTE_NOT_FOUND, "not found")
                        )
                        return
                    self._handle_chat_delete(remainder)
                    return
                self._method_not_allowed()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:  # never leak details to the client
                self.log_error("internal error handling %s: %r", self.path, error)
                try:
                    self._send_json(
                        500, _error_body(ERROR_CODE_INTERNAL_ERROR, "internal server error")
                    )
                except OSError:
                    pass

        do_PUT = _method_not_allowed  # noqa: N802
        do_PATCH = _method_not_allowed  # noqa: N802
        do_HEAD = _method_not_allowed  # noqa: N802
        do_OPTIONS = _method_not_allowed  # noqa: N802

    return APIRequestHandler


# ---------------------------------------------------------------------------
# Server construction
# ---------------------------------------------------------------------------


class _APIServer(ThreadingHTTPServer):
    daemon_threads = False
    allow_reuse_address = True
    _model_hub: ModelHubHTTP | None = None

    def __init__(
        self,
        *args: Any,
        chat_registry: _ChatSessionRegistry | None = None,
        model_hub: ModelHubHTTP | None = None,
        **kwargs: Any,
    ) -> None:
        # TCPServer calls server_close if socket binding or activation fails.
        self._chat_registry: _ChatSessionRegistry | None = None
        self._model_hub = model_hub
        #: Shared OpenVINO inference service, created lazily on first request.
        #: Reusing a single instance allows the LLMPipeline cache to survive
        #: across HTTP requests, avoiding repeated (~5s) model initializations.
        self._openvino_service: Any = None
        super().__init__(*args, **kwargs)
        self._openvino_lock = threading.Lock()
        self._chat_registry = chat_registry

    def server_close(self) -> None:
        # Stop accepting chat work and release blocked turns before the
        # socketserver join. Keep shared services and retained sessions alive
        # until handlers can finish writing their terminal responses.
        registry = self._chat_registry
        if registry is not None:
            registry.begin_shutdown()
        super().server_close()
        if self._model_hub is not None:
            self._model_hub.close()
        service = self._openvino_service
        if service is not None:
            try:
                service.close()
            except Exception as error:  # noqa: BLE001
                _LOG.warning(
                    "server_close: OpenVINO service cleanup failed: %r", error)
        if registry is not None:
            try:
                registry.close_all()
            except RuntimeObservationError:
                raise
            except Exception as error:  # noqa: BLE001
                _LOG.warning(
                    "server_close: chat registry cleanup failed: %r", error)


def _local_authority(value: str) -> tuple[str, int] | None:
    match = re.fullmatch(r"(\[[0-9a-f:.]+\]|[a-z0-9.]+)(?::([0-9]+))?", value, re.ASCII | re.IGNORECASE)
    if match is None:
        return None
    host, port = match.groups()
    if host.startswith("[") and ":" not in host:
        return None
    host = host.lower().strip("[]")
    try:
        number = 80 if port is None else int(port)
        if not 1 <= number <= 65535:
            return None
        if host != "localhost":
            address = ipaddress.ip_address(host)
            if not address.is_loopback:
                return None
            host = str(address)
        return host, number
    except ValueError:
        return None


def _local_stream_client(bind: tuple, peer: tuple, headers) -> bool:
    host_values = headers.get_all("Host", [])
    origin = headers.get_all("Origin", [])
    if len(host_values) != 1 or len(origin) > 1:
        return False
    authority = _local_authority(host_values[0])
    try:
        return bool(
            authority is not None and authority[1] == bind[1]
            and ipaddress.ip_address(bind[0]).is_loopback
            and ipaddress.ip_address(peer[0]).is_loopback
            and (not origin or (origin[0].startswith("http://") and _local_authority(origin[0][7:]) == authority))
        )
    except ValueError:
        return False


def _accepts_stream(values: list[str]) -> bool:
    if not values:
        return True
    media = {"*/*": 0, "text/*": 1, "text/event-stream": 2}
    best = (-1, 0.0)
    for entry in ",".join(values).split(","):
        kind, *parameters = entry.lower().split(";")
        specificity = media.get(kind.strip())
        if specificity is None:
            continue
        quality = 1.0
        for parameter in parameters:
            key, _, value = parameter.strip().partition("=")
            if key == "q":
                try:
                    quality = float(value)
                except ValueError:
                    quality = 0.0
        if not 0 <= quality <= 1:
            quality = 0.0
        best = max(best, (specificity, quality))
    return best[1] > 0


def _validate_loopback_host(host: str) -> str:
    candidate = (host or "").strip()
    if not candidate:
        raise APIConfigurationError("host must not be empty")
    if candidate.lower() in _LOOPBACK_HOSTNAMES:
        return candidate
    try:
        address = ipaddress.ip_address(candidate)
    except ValueError as error:
        raise APIConfigurationError(
            f"host must be a loopback interface, got: {candidate!r}"
        ) from error
    if not address.is_loopback:
        raise APIConfigurationError(
            f"host must be a loopback interface, got: {candidate!r}"
        )
    return candidate


def build_server(
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    catalog: tuple[ModelSpec, ...] | None = None,
    model_store: ModelStore | None = None,
    chat_dependencies: ChatDependencies | None = None,
    chat_registry: _ChatSessionRegistry | None = None,
    server_load_observer: LlamaServerLoadObserver | None = None,
    observed_content_id: str | None = None,
    observed_vulkan_chat: bool = False,
    observed_chat_max_message_bytes: int = DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES,
    pilot_policy: ProlongedChatPolicy | None = None,
    openai_compatible: bool = False,
    openai_key: str | None = None,
    openai_resident: bool = False,
    openai_tools: bool = False,
    openai_default_max_tokens: int | None = None,
    protected_gguf: ProtectedGGUF | None = None,
) -> ThreadingHTTPServer:
    """Build the API server (not yet serving).

    ``port=0`` binds an ephemeral loopback port, which is what tests use.
    Non-loopback hosts are rejected explicitly so the API cannot be exposed
    on a public interface accidentally in this block.

    B9.52: the ``run_dependencies`` parameter is GONE. ``/v1/run`` no longer
    calls the legacy ``run_service.run_once``; it composes its own execution
    dependencies per request through ``compose_execute_model_dependencies``,
    exactly as CLI ``execute`` does (B9.22: one composition per invocation,
    never cached). Keeping an injection point for a pipeline this route no
    longer uses would be a misleading second way to configure execution.
    """
    if observed_vulkan_chat:
        device = server_load_observer.vulkan_device if server_load_observer is not None else None
        if (
            sys.platform != "linux" or device is None or device.backend != "Vulkan"
            or _chat_device_fingerprint(device) is None
            or observed_content_id is not None or pilot_policy is not None or openai_compatible
        ):
            raise APIConfigurationError(
                "General observed GGUF chat requires Linux and a configured, verified Vulkan observer without a pinned model or pilot"
            )
    if openai_resident and (not openai_compatible or pilot_policy is None or pilot_policy.reasoning_mode != "direct"):
        raise APIConfigurationError("Resident OpenAI mode requires the Direct observed GGUF adapter")
    if protected_gguf is not None and (not openai_resident or not isinstance(protected_gguf, ProtectedGGUF)):
        raise APIConfigurationError("fs-verity requires the Direct resident OpenAI adapter")
    if openai_tools and (not openai_compatible or pilot_policy is None or pilot_policy.reasoning_mode != "direct"):
        raise APIConfigurationError("OpenAI tool calling requires the Direct observed GGUF adapter")
    if openai_default_max_tokens is not None and not openai_compatible:
        raise APIConfigurationError("OpenAI default generation budget requires OpenAI-compatible mode")
    if observed_content_id is not None and server_load_observer is None:
        raise APIConfigurationError("Observed content_id requires a llama-server observer")
    if pilot_policy is not None and (
        not isinstance(pilot_policy, ProlongedChatPolicy) or server_load_observer is None
        or not server_load_observer.supports_prolonged_chat(observed_content_id)
    ):
        raise APIConfigurationError("Observed GGUF pilot requires its pinned runtime, model and physical device")
    if pilot_policy is not None and pilot_policy.resident_context_size is not None and not openai_resident:
        raise APIConfigurationError("Explicit resident context requires the Direct resident OpenAI adapter")
    try:
        validate_observed_chat_max_message_bytes(observed_chat_max_message_bytes)
    except ValueError as error:
        raise APIConfigurationError(str(error)) from error
    if observed_chat_max_message_bytes != DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES and (
        server_load_observer is None or (observed_content_id is None and not observed_vulkan_chat)
    ):
        raise APIConfigurationError("An expanded message limit requires configured observed GGUF chat")
    if server_load_observer is not None and port == server_load_observer.capability.server_port:
        raise APIConfigurationError("Core and the observed llama-server require different ports")
    resolved_host = _validate_loopback_host(host)
    specs = tuple(catalog) if catalog is not None else get_catalog()
    store = model_store if model_store is not None else ModelStore()
    if protected_gguf is not None:
        store = ModelStore(store.root, protected_gguf=protected_gguf)
    if openai_compatible:
        from ._openai_compat import (
            OpenAIServer, _RuntimeSlot, credential_digest, validate_openai_default_max_tokens,
        )

        key_digest = credential_digest(openai_key)
        if pilot_policy is None or server_load_observer is None:
            raise APIConfigurationError("OpenAI-compatible mode requires the observed GGUF pilot")
        if openai_default_max_tokens is not None:
            try:
                validate_openai_default_max_tokens(openai_default_max_tokens, ceiling=pilot_policy.max_tokens)
            except ValueError as error:
                raise APIConfigurationError(str(error)) from error
    context_estimate = None
    if openai_resident or openai_tools or (
        not openai_compatible and pilot_policy is not None and pilot_policy.reasoning_mode == "direct"
    ):
        assert server_load_observer is not None
        pinned = EXPERIMENTAL_TARGET
        try:
            resolved = ModelArtifactResolver(store, models=specs).resolve(
                pinned.model_id, content_id=pinned.content_id,
            )
            if resolved.path is None or resolved.model.model_id != pinned.model_id:
                raise RuntimeObservationError("Direct GGUF chat requires the pinned local artifact")
            with ExitStack() as scope:
                artifact_path, fd = resolved.path, None
                if protected_gguf is None:
                    server_load_observer.verify_direct_chat(artifact_path)
                else:
                    server_load_observer.verify_direct_chat(artifact_path, protected=protected_gguf)
                    fd, _ = scope.enter_context(protected_gguf.open(artifact_path, pinned.content_id))
                    artifact_path = Path(f"/proc/self/fd/{fd}")
                if openai_resident:
                    assert pilot_policy is not None
                    if pilot_policy.resident_context_size == "auto":
                        context_estimate = server_load_observer.estimate_resident_context(artifact_path, artifact_fd=fd)
                        pilot_policy = replace(pilot_policy, resident_context_size=context_estimate.recommended_tokens)
                    server_load_observer.verify_resident_profile(artifact_path, context_size=pilot_policy.resident_context_size)
                if openai_tools:
                    server_load_observer.verify_tool_calling_profile(artifact_path)
        except ResidentContextEstimateError as error:
            raise APIConfigurationError(f"Automatic resident context unavailable: {error}") from error
        except (ModelArtifactResolutionError, RuntimeObservationError, OSError, ValueError) as error:
            raise APIConfigurationError("Direct GGUF chat requires its verified local model and runtime") from error
    if chat_registry is None:
        chat_registry = _ChatSessionRegistry()
    model_hub = None if openai_compatible else ModelHubHTTP(store)
    handler = _make_handler(
        specs, store, get_version(), threading.Lock(),
        chat_dependencies, chat_registry, server_load_observer, observed_content_id,
        observed_vulkan_chat=observed_vulkan_chat,
        observed_chat_max_message_bytes=observed_chat_max_message_bytes,
        pilot_policy=pilot_policy,
        model_hub=model_hub,
    )
    if openai_compatible:
        pinned = EXPERIMENTAL_TARGET
        request = ChatSessionRequestDTO(
            pinned.model_id, device=pinned.device, content_id=pinned.content_id,
            mode=_OBSERVED_CHAT_MODE, context_size=pilot_policy.context_size,
            device_fingerprint=_chat_device_fingerprint(server_load_observer.vulkan_device),
        )
        if request.device_fingerprint is None:
            raise APIConfigurationError("OpenAI-compatible mode requires verified physical device identity")
        slot = _RuntimeSlot(
            lambda check: handler._prepare_observed_chat(
                request, opening_check=check,
                **({"resident": True} if openai_resident else {}),
                **({"tools": True} if openai_tools else {}),
            ),
            server_load_observer.prolonged_chat_quarantined, server_load_observer.quarantine_prolonged_chat,
            resident=openai_resident,
            **({"integrity_check": protected_gguf.check_authorized} if protected_gguf is not None else {}),
        )
        return OpenAIServer(
            (resolved_host, port), slot=slot, key_digest=key_digest, model=pinned.model_id,
            max_tokens=pilot_policy.max_tokens, message_bytes=observed_chat_max_message_bytes,
            **({"context_estimate": context_estimate} if context_estimate is not None else {}),
            **({"allow_compaction": True} if openai_resident else {}),
            **({"allow_tools": True} if openai_tools else {}),
            **({"default_max_tokens": openai_default_max_tokens} if openai_default_max_tokens is not None else {}),
        )
    return _APIServer(
        (resolved_host, port), handler, chat_registry=chat_registry, model_hub=model_hub,
    )


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    catalog: tuple[ModelSpec, ...] | None = None,
    model_store: ModelStore | None = None,
    chat_dependencies: ChatDependencies | None = None,
    server_load_observer: LlamaServerLoadObserver | None = None,
    observed_content_id: str | None = None,
    observed_vulkan_chat: bool = False,
    observed_chat_max_message_bytes: int = DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES,
    pilot_policy: ProlongedChatPolicy | None = None,
    openai_compatible: bool = False,
    openai_key: str | None = None,
    openai_resident: bool = False,
    openai_tools: bool = False,
    openai_default_max_tokens: int | None = None,
    protected_gguf: ProtectedGGUF | None = None,
) -> int:
    """Run the API server until interrupted. Returns a process exit code."""
    server = build_server(
        host, port, catalog=catalog, model_store=model_store,
        chat_dependencies=chat_dependencies,
        server_load_observer=server_load_observer, observed_content_id=observed_content_id,
        observed_vulkan_chat=observed_vulkan_chat,
        observed_chat_max_message_bytes=observed_chat_max_message_bytes,
        pilot_policy=pilot_policy,
        **({"openai_compatible": True, "openai_key": openai_key} if openai_compatible else {}),
        **({"openai_resident": True} if openai_resident else {}),
        **({"openai_tools": True} if openai_tools else {}),
        **({"openai_default_max_tokens": openai_default_max_tokens} if openai_default_max_tokens is not None else {}),
        **({"protected_gguf": protected_gguf} if protected_gguf is not None else {}),
    )
    bound_host, bound_port = server.server_address[:2]
    estimate = getattr(server, "context_estimate", None)
    if estimate is not None:
        print(
            f"Direct resident context: native={estimate.native_tokens}, recommended={estimate.recommended_tokens}, "
            f"requested={estimate.recommended_tokens}; effective pending runtime verification; "
            f"estimated VRAM={estimate.memory.vram.total_mib} MiB, host={estimate.memory.host.total_mib} MiB"
        )
    print(f"CastleArq API listening on http://{bound_host}:{bound_port}")
    previous = None
    shutting_down = False

    def stop_on_sigterm(signum, frame):
        nonlocal shutting_down
        if not shutting_down:
            shutting_down = True
            raise KeyboardInterrupt

    if server_load_observer is not None and threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGTERM, stop_on_sigterm)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutting_down = True
        try:
            server.server_close()
        finally:
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)
    return 0
