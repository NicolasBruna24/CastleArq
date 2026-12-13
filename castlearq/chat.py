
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

"""Interactive one-session chat primitive (Fase 5, Bloque 1).

A single persistent ``llama cli`` process serves an entire conversation. The
model is loaded once per session; prompts are fed over stdin and the response
is read incrementally from stdout. The Fase 4 security guarantees are kept:
``shell=False``, a fixed structured ``argv``, the executable coming only from
``RuntimeCapability`` and the model path only from ``ExecutableArtifact``, a
controlled environment, and no auto-download or ModelStore mutation.

This module is strictly additive and does not touch the Fase 4 ``run`` path.
"""

from __future__ import annotations

import os
import re
import signal
import stat
import subprocess
import threading
from pathlib import Path
import time
from uuid import UUID
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from . import _generation_diagnostics as generation_diagnostics
from ._generation_diagnostics import Restriction
from ._observed_chat_stream import StreamOutput, StreamProtocolError, _TOOL_ID_RE, _TOOL_NAME_RE
from ._context_compaction import ContextCompaction
from ._prolonged_chat import ProlongedChatPolicy, ProlongedTurn, ProlongedTurnError
from .execute_model import ExecuteAdmissionDeniedError, ExecutePreparationError
from .execution import ExecutableArtifact, ExecutionTarget, RuntimeMetrics, RuntimeMetricSource
from .execution_preparation import AdmissionDeniedError
from .openvino_admission_linkage import OpenVINOAdmission
from .openvino_inference import (
    OpenVINOGenerationCancelled, OpenVINOInferenceError, OpenVINOInferenceService,
)
from .openvino_preparation import OpenVINOPreparationError
from .openvino_resolution import OpenVINOArtifactIdentity
from .resolver import ModelArtifactResolutionError
from .runtime_artifact_observer import (
    ChatMessages, OBSERVED_CHAT_DEFAULT_TOKENS, OBSERVED_CHAT_GENERATION_TIMEOUT_SECONDS,
    RuntimeContextLimitError, RuntimeObservationError, StructuredChatPayload, VerifiedGGUFLoad,
    _observed_chat_choice, _record_observed_output,
    observed_chat_generation_timing, observed_chat_max_tokens, observed_chat_output,
    validate_observed_chat_generation_timeout,
)
from .runtime_metrics import parse_llama_human_output
from .runtimes import RuntimeCapability


class ChatSessionState(str, Enum):
    STARTING = "starting"
    READY = "ready"
    GENERATING = "generating"
    CANCELING = "cancelling"
    CLOSED = "closed"
    FAILED = "failed"


class ChatSessionError(Exception):
    """Base error for interactive chat session failures."""


class ChatSessionClosedError(ChatSessionError):
    """Raised when an operation requires an open, usable session."""


class ChatLaunchError(ChatSessionError):
    """Raised when the runtime subprocess cannot be started or become ready."""


class ChatProcessError(ChatSessionError):
    """Raised when the runtime process dies or a pipe fails mid-turn."""


class ChatSessionConfigError(ChatSessionError):
    """Raised when a session is configured or used outside its limits."""


@dataclass(frozen=True)
class ChatTurn:
    """One completed user/assistant exchange of an interactive session."""

    user: str
    assistant: str
    chunks: tuple[str, ...] = ()
    metrics: RuntimeMetrics | None = None
    context_compaction: ContextCompaction | None = None
    finish_reason: str | None = None


@dataclass(frozen=True)
class ValidatedToolCall:
    """One validated structured function call produced by the observed runtime."""

    id: str
    name: str
    arguments: str
    type: str = "function"

    def __post_init__(self) -> None:
        if (
            self.type != "function"
            or not isinstance(self.id, str) or not _TOOL_ID_RE.fullmatch(self.id)
            or not isinstance(self.name, str) or not _TOOL_NAME_RE.fullmatch(self.name)
            or not isinstance(self.arguments, str)
        ):
            raise ValueError("Invalid validated tool call")


@dataclass(frozen=True)
class StructuredChatTurn:
    """Terminal result of one client-managed structured OpenAI turn."""

    assistant: str | None
    tool_calls: tuple[ValidatedToolCall, ...]
    finish_reason: str
    metrics: RuntimeMetrics
    context_compaction: ContextCompaction | None = None

    def __post_init__(self) -> None:
        if (
            self.metrics is None or self.metrics.input_tokens is None
            or self.metrics.generated_tokens is None
        ):
            raise ValueError("Structured turn requires native token metrics")
        if self.finish_reason == "tool_calls":
            if self.assistant is not None or len(self.tool_calls) != 1 or not isinstance(self.tool_calls[0], ValidatedToolCall):
                raise ValueError("Invalid tool_calls structured turn")
        elif self.finish_reason == "stop":
            if not isinstance(self.assistant, str) or not self.assistant.strip() or self.tool_calls:
                raise ValueError("Invalid stop structured turn")
        else:
            raise ValueError("Unsupported structured finish_reason")


ChunkCallback = Callable[[str], None]
PopenFactory = Callable[..., subprocess.Popen]


class ChatSession(ABC):
    """Minimal abstraction for a single interactive runtime session."""

    @abstractmethod
    def send(self, prompt: str) -> ChatTurn:
        """Submit one prompt and return the completed turn."""

    @abstractmethod
    def cancel(self) -> None:
        """Stop the in-progress generation, if any."""

    @abstractmethod
    def close(self) -> None:
        """Shut down the session, safe and idempotent."""



class ChatContextLimitError(ChatSessionError):
    """The message or its conversation exceeds the context limit."""

    def __init__(self, message: str, *, restriction: Restriction | None = None) -> None:
        super().__init__(message)
        self.restriction = restriction


class ChatTurnInterrupted(ChatSessionError):
    """The turn lost the race to a cancellation or shutdown."""


class OpenVINOChatTurnCancelled(ChatTurnInterrupted):
    """The runtime acknowledged cancellation; the confirmed history is intact."""


class ChatResponseMissingError(ChatSessionError):
    """A completed runtime response contained no publishable assistant text."""

    def __init__(self, *, output_limit: bool) -> None:
        super().__init__("Generation ended without visible assistant text")
        self.output_limit = output_limit


class ChatTokenLimitError(ChatSessionConfigError):
    """The requested generation budget exceeds the session's contract."""


def observed_chat_messages(turns: tuple[ChatTurn, ...]) -> ChatMessages:
    return tuple(
        {"role": role, "content": text}
        for turn in turns
        for role, text in (("user", turn.user), ("assistant", turn.assistant))
    )


DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES = 4096
OBSERVED_CHAT_MESSAGE_BYTES_CEILING = 65536


def validate_observed_chat_max_message_bytes(value: int) -> int:
    if type(value) is not int or not (
        DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES <= value <= OBSERVED_CHAT_MESSAGE_BYTES_CEILING
    ):
        raise ValueError(
            "Observed GGUF chat message limit must be an integer from "
            f"{DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES} to {OBSERVED_CHAT_MESSAGE_BYTES_CEILING} bytes"
        )
    return value


class ObservedLlamaServerChatSession(ChatSession):
    """A bounded conversation on one owned and continuously verified server."""

    max_tokens = OBSERVED_CHAT_DEFAULT_TOKENS
    max_turns = 32
    max_attempts = 256

    def __init__(
        self, authorize: Callable[..., VerifiedGGUFLoad], release: Callable[[], None], pid: int,
        *, context_tokens: int | None = None, initial_turns: tuple[ChatTurn, ...] = (),
        context_size: int | None = None,
        generation_timeout_seconds: int = OBSERVED_CHAT_GENERATION_TIMEOUT_SECONDS,
        max_message_bytes: int = DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES,
        pilot_policy: ProlongedChatPolicy | None = None,
        quarantine: Callable[[], None] | None = None,
        client_managed: bool = False,
        sanitize: Callable[[Callable[[], None], float], None] | None = None,
        default_max_tokens: int = OBSERVED_CHAT_DEFAULT_TOKENS,
        require_visible_text: bool = False,
    ) -> None:
        self._generation_timeout_seconds = validate_observed_chat_generation_timeout(
            generation_timeout_seconds,
        )
        self._max_message_bytes = validate_observed_chat_max_message_bytes(max_message_bytes)
        self._authorize = authorize
        self._release = release
        self.pid = pid
        self.context_tokens = context_tokens
        self.context_size = context_size
        self.max_generation_tokens = observed_chat_max_tokens(context_tokens)
        self.max_tokens = default_max_tokens
        self._require_visible_text = require_visible_text
        if pilot_policy is not None and (
            context_size != pilot_policy.context_size or context_tokens != context_size or quarantine is None
            or (pilot_policy.resident_context_size is not None and not client_managed)
            or generation_timeout_seconds != OBSERVED_CHAT_GENERATION_TIMEOUT_SECONDS
        ):
            raise ValueError("Observed GGUF pilot requires its verified slot and cleanup policy")
        self._pilot_policy = pilot_policy
        self._quarantine = quarantine
        self._pilot_operation: ProlongedTurn | None = None
        self._pilot_cleanup_unconfirmed = False
        if client_managed and (pilot_policy is None or initial_turns):
            raise ValueError("A client-managed turn needs an empty pilot session")
        self._client_managed = client_managed
        if sanitize is not None and not client_managed:
            raise ValueError("Resident sanitation requires a private client-managed turn")
        self._sanitize = sanitize
        self._retired = False
        self._sanitized = False
        if pilot_policy is not None:
            self.max_generation_tokens = pilot_policy.max_tokens
        self._turns = list(initial_turns)
        self._lock = threading.Lock()
        self._release_lock = threading.Lock()
        self._active_operation: str | None = None
        self._cancelled_operation: str | None = None
        self._used_operations: set[str] = set()
        self.state = ChatSessionState.READY

    @property
    def max_message_bytes(self) -> int:
        return self._max_message_bytes

    @property
    def pilot_policy(self) -> ProlongedChatPolicy | None:
        return self._pilot_policy

    @property
    def turns(self) -> tuple[ChatTurn, ...]:
        with self._lock:
            return tuple(self._turns)

    def send(
        self, prompt: str, *, operation_id: str | None = None, max_tokens: int | None = None,
        started: float | None = None, disconnected: Callable[[], bool] | None = None,
        _stream: StreamOutput | None = None,
        _messages: ChatMessages | None = None,
        _discardable_turns: tuple[int, ...] = (),
        _closing: Callable[[], bool] | None = None,
        _measure: Callable[[str, float], None] | None = None,
    ) -> ChatTurn:
        if self._client_managed != (_messages is not None):
            raise ChatSessionConfigError("The request does not own this session's history")
        if _discardable_turns and self._sanitize is None:
            raise ChatSessionConfigError("Context compaction requires a resident session")
        limit = self.max_tokens if max_tokens is None else max_tokens
        if type(limit) is not int or not 1 <= limit <= self.max_generation_tokens:
            raise ChatTokenLimitError(
                f"max_tokens must be an integer between 1 and {self.max_generation_tokens} for this session"
            )
        pilot = None
        if _stream is not None and (self._pilot_policy is None or _stream.operation_id != operation_id):
            raise ChatSessionConfigError("Streaming requires this operation's observed GGUF pilot")
        if self._pilot_policy is not None:
            try:
                parsed_id = UUID(operation_id) if isinstance(operation_id, str) else None
                if parsed_id is None or parsed_id.version != 4 or str(parsed_id) != operation_id:
                    raise ValueError
            except (AttributeError, TypeError, ValueError):
                raise ChatSessionConfigError("Observed GGUF pilot requires a canonical UUID v4 operation_id") from None
            assert self._quarantine is not None
            pilot = ProlongedTurn(
                time.monotonic() if started is None else started,
                self._release_runtime, self._quarantine, disconnected or (lambda: False),
                direct_policy=self._pilot_policy if self._pilot_policy.reasoning_mode == "direct" else None,
                stream=_stream,
                single_use=self._client_managed, closing=_closing, sanitize=self._sanitize,
                discardable_turns=_discardable_turns,
            )
        with self._lock:
            if self.state is not ChatSessionState.READY:
                raise ChatSessionClosedError("Observed GGUF session is not ready")
            if self._client_managed and self._used_operations:
                raise ChatSessionClosedError("The private session has already been leased")
            if operation_id is not None:
                if operation_id in self._used_operations:
                    raise ChatSessionConfigError("The operation has already been used")
                if len(self._used_operations) >= self.max_attempts:
                    raise ChatContextLimitError(
                        "The session reached its operation limit", restriction=Restriction.OPERATION_LIMIT,
                    )
                self._used_operations.add(operation_id)
            restriction = None
            if len(self._turns) >= self.max_turns:
                restriction = Restriction.TURN_LIMIT
            elif len(prompt.encode("utf-8")) > self.max_message_bytes:
                restriction = Restriction.MESSAGE_BYTES
            if restriction is not None:
                raise ChatContextLimitError(
                    "The conversation or message exceeds the context limit", restriction=restriction,
                )
            self._active_operation = operation_id
            self._pilot_operation = pilot
            if pilot is not None:
                snapshot = tuple(self._turns)
                if _stream is not None:
                    _stream.turn_count_before = len(snapshot)
            self.state = ChatSessionState.GENERATING
        if pilot is not None:
            return self._send_prolonged(
                pilot, snapshot, prompt, limit, stream=_stream, messages=_messages, measure=_measure,
            )
        authorizing = True
        try:
            receipt = self._authorize()
            authorizing = False
            messages = observed_chat_messages(self.turns) + ({"role": "user", "content": prompt},)
            payload = receipt.complete_chat_on_observed_server(messages, limit, self._generation_timeout_seconds)
            output, count = observed_chat_output(payload)
            choice = _observed_chat_choice(payload)
            finish = choice.get("finish_reason")
            if self._require_visible_text and isinstance(choice.get("message"), dict) and (
                count is None or (type(count) is int and 0 <= count <= limit)
            ):
                if isinstance(output, str):
                    # Unclosed reasoning after <think> is provisional text.
                    visible = re.sub(r"<think>.*?(?:</think>|$)", "", output, flags=re.DOTALL).strip()
                else:
                    visible = ""
                if not visible and (isinstance(output, str) or (output is None and finish in ("stop", "length"))):
                    _record_observed_output(payload, "", count, limit, use_chat=True, accepted=False)
                    raise ChatResponseMissingError(output_limit=finish == "length")
                if isinstance(output, str) and "<think>" in output:
                    output = visible
            if not isinstance(output, str) or not output.strip() or (type(count) is int and count > limit):
                _record_observed_output(payload, output, count, limit, use_chat=True, accepted=False)
                raise RuntimeObservationError("Observed llama-server returned an invalid chat response")
            metrics = None
            if type(count) is int and count > 0:
                seconds, rate = observed_chat_generation_timing(payload, count, receipt.target.runtime_version)
                metrics = RuntimeMetrics(
                    generated_tokens=count, generation_time_seconds=seconds,
                    generation_tokens_per_second=rate,
                    source=RuntimeMetricSource.LLAMA_SERVER_JSON,
                )
            turn = ChatTurn(
                prompt, output, metrics=metrics,
                finish_reason=finish if self._require_visible_text and finish in ("stop", "length") else None,
            )
            extended = self._generation_timeout_seconds > OBSERVED_CHAT_GENERATION_TIMEOUT_SECONDS
            with self._lock:
                committed = self.state is ChatSessionState.GENERATING
                if committed:
                    if extended:
                        receipt._require_fresh()
                    self._turns.append(turn)
                    self._active_operation = None
                    self.state = ChatSessionState.READY
        except BaseException as error:
            with self._lock:
                if self.state is not ChatSessionState.GENERATING:
                    raise ChatTurnInterrupted("The turn was interrupted") from error
                self._active_operation = None
                if isinstance(error, RuntimeContextLimitError):
                    self.state = ChatSessionState.READY
                    raise ChatContextLimitError(str(error)) from error
                if isinstance(error, ChatResponseMissingError):
                    # The next ordinary request reconstructs messages from confirmed turns.
                    self.state = ChatSessionState.READY
                    raise
                self.state = ChatSessionState.FAILED
            if authorizing:
                if not isinstance(error, (AdmissionDeniedError, ExecuteAdmissionDeniedError)):
                    expected = isinstance(error, (
                        ExecutePreparationError, ModelArtifactResolutionError, RuntimeObservationError, OSError,
                    ))
                    reason = "verification_failed" if expected else "internal_error"
                    generation_diagnostics.failure("verification", reason, max_tokens=limit)
            elif isinstance(error, RuntimeObservationError):
                generation_diagnostics.failure("verification", "verification_failed", max_tokens=limit)
            else:
                generation_diagnostics.failure("generation", "internal_error", max_tokens=limit)
            self._release_runtime()
            raise
        if not committed:
            raise ChatTurnInterrupted("The turn was interrupted")
        _record_observed_output(
            payload, output, count, limit, use_chat=True, accepted=True,
            timeout_seconds=self._generation_timeout_seconds if extended else None,
        )
        return turn

    def _send_prolonged(
        self, pilot: ProlongedTurn, snapshot: tuple[ChatTurn, ...], prompt: str, limit: int,
        *, stream: StreamOutput | None = None, messages: ChatMessages | None = None,
        measure: Callable[[str, float], None] | None = None,
    ) -> ChatTurn:
        result: ChatTurn | None = None
        completed_payload: dict[str, object] | None = None

        def check_snapshot() -> None:
            if (self.state is not ChatSessionState.GENERATING or self._pilot_operation is not pilot
                or tuple(self._turns) != snapshot):
                raise ChatTurnInterrupted("The turn was interrupted")

        def ready(turn: ChatTurn | None) -> None:
            with self._lock:
                pilot.check(client=True)
                check_snapshot()
                if turn is not None:
                    if stream is not None:
                        assert turn.metrics is not None
                    self._turns.append(turn)
                    if stream is not None:
                        stream.committed = (len(self._turns), turn.metrics.generated_tokens)
                        stream.mark("commit_ms", time.monotonic())
                    if measure is not None:
                        measure("commit_ms", time.monotonic())
                self._active_operation = None
                self._pilot_operation = None
                self.state = ChatSessionState.READY

        def work() -> None:
            nonlocal result, completed_payload
            try:
                initial = self._authorize(operation=pilot)
                if self._sanitize is not None and measure is not None:
                    measure("authorized_ms", time.monotonic())
                revision = messages if messages is not None else (
                    observed_chat_messages(snapshot) + ({"role": "user", "content": prompt},)
                )
                payload, final = initial.complete_prolonged_chat(revision, limit, pilot)
            except RuntimeContextLimitError as error:
                pilot.reject_context(ChatContextLimitError(str(error)), lambda: ready(None))
                return
            output, count = observed_chat_output(payload)
            if (
                not isinstance(output, str) or not output.strip() or type(count) is not int
                or not 1 <= count <= limit or _observed_chat_choice(payload).get("finish_reason") != "stop"
                or (self._client_managed and pilot.input_tokens is None)
            ):
                _record_observed_output(
                    payload, output, count, limit, use_chat=True, accepted=False, require_stop=True,
                    stream_reasoning=stream is not None and payload.get("_stream_reasoning_present") is True,
                )
                if stream is not None or self._client_managed:
                    raise StreamProtocolError()
                raise ChatProcessError("Observed GGUF pilot returned an invalid or incomplete response")
            seconds, rate = observed_chat_generation_timing(payload, count, final.target.runtime_version)
            result = ChatTurn(prompt, output, metrics=RuntimeMetrics(
                generated_tokens=count, generation_time_seconds=seconds,
                generation_tokens_per_second=rate, source=RuntimeMetricSource.LLAMA_SERVER_JSON,
                input_tokens=pilot.input_tokens,
            ), context_compaction=pilot.context_compaction)
            completed_payload = payload
            pilot.publish(final, lambda: ready(result))

        try:
            pilot.run(work)
        except BaseException as error:
            if self._client_managed:
                self._retire_private_turn(pilot, measure)
            else:
                self._finish_pilot_abort(pilot)
            if isinstance(error, ProlongedTurnError):
                if error.reason == "cancelled":
                    raise ChatTurnInterrupted("The turn was interrupted") from None
                if stream is not None or self._client_managed:
                    raise
                raise ChatProcessError("Observed GGUF pilot turn did not complete") from None
            raise
        if self._client_managed:
            self._retire_private_turn(pilot, measure)
            if self._sanitize is not None and not self.sanitized:
                raise ProlongedTurnError("cleanup", "cleanup_unconfirmed")
        assert result is not None and completed_payload is not None and result.metrics is not None
        _record_observed_output(
            completed_payload, result.assistant, result.metrics.generated_tokens, limit,
            use_chat=True, accepted=True, require_stop=True,
            stream_reasoning=stream is not None and completed_payload.get("_stream_reasoning_present") is True,
        )
        return result

    def send_structured(
        self, structured: StructuredChatPayload, *, operation_id: str, max_tokens: int | None = None,
        started: float | None = None, disconnected: Callable[[], bool] | None = None,
        _stream: StreamOutput | None = None,
        _discardable_turns: tuple[int, ...] = (),
        _closing: Callable[[], bool] | None = None,
        _measure: Callable[[str, float], None] | None = None,
    ) -> StructuredChatTurn:
        if (
            not self._client_managed or self._pilot_policy is None
            or self._pilot_policy.reasoning_mode != "direct"
            or not isinstance(structured, StructuredChatPayload)
            or (_discardable_turns and self._sanitize is None)
        ):
            raise ChatSessionConfigError("Structured tool calling requires a Direct client-managed pilot session")
        limit = self.max_tokens if max_tokens is None else max_tokens
        if type(limit) is not int or not 1 <= limit <= self.max_generation_tokens:
            raise ChatTokenLimitError(
                f"max_tokens must be an integer between 1 and {self.max_generation_tokens} for this session"
            )
        if _stream is not None and _stream.operation_id != operation_id:
            raise ChatSessionConfigError("Streaming requires this operation's observed GGUF pilot")
        try:
            parsed_id = UUID(operation_id) if isinstance(operation_id, str) else None
            if parsed_id is None or parsed_id.version != 4 or str(parsed_id) != operation_id:
                raise ValueError
        except (AttributeError, TypeError, ValueError):
            raise ChatSessionConfigError("Observed GGUF pilot requires a canonical UUID v4 operation_id") from None
        assert self._quarantine is not None
        pilot = ProlongedTurn(
            time.monotonic() if started is None else started,
            self._release_runtime, self._quarantine, disconnected or (lambda: False),
            direct_policy=self._pilot_policy,
            stream=_stream,
            single_use=True,
            closing=_closing,
            sanitize=self._sanitize,
            tools_required=True,
            discardable_turns=_discardable_turns,
        )
        with self._lock:
            if self.state is not ChatSessionState.READY:
                raise ChatSessionClosedError("Observed GGUF session is not ready")
            if self._used_operations:
                raise ChatSessionClosedError("The private session has already been leased")
            if len(self._used_operations) >= self.max_attempts:
                raise ChatContextLimitError(
                    "The session reached its operation limit", restriction=Restriction.OPERATION_LIMIT,
                )
            self._used_operations.add(operation_id)
            restriction = None
            if not 1 <= len(structured.messages) <= 2 * self.max_turns:
                restriction = Restriction.TURN_LIMIT
            else:
                last_content = structured.messages[-1].get("content")
                if not isinstance(last_content, str) or len(last_content.encode("utf-8")) > self.max_message_bytes:
                    restriction = Restriction.MESSAGE_BYTES
            if restriction is not None:
                raise ChatContextLimitError(
                    "The conversation or message exceeds the context limit", restriction=restriction,
                )
            self._active_operation = operation_id
            self._pilot_operation = pilot
            if _stream is not None:
                _stream.turn_count_before = 0
            self.state = ChatSessionState.GENERATING

        result: StructuredChatTurn | None = None
        tool_event_bytes: object = None

        def check_snapshot() -> None:
            if (self.state is not ChatSessionState.GENERATING or self._pilot_operation is not pilot
                or self._turns):
                raise ChatTurnInterrupted("The turn was interrupted")

        def ready(turn: StructuredChatTurn | None) -> None:
            with self._lock:
                pilot.check(client=True)
                check_snapshot()
                if turn is not None:
                    assert turn.metrics.generated_tokens is not None
                    if _stream is not None:
                        _stream.committed = (1, turn.metrics.generated_tokens)
                        _stream.mark("commit_ms", time.monotonic())
                    if _measure is not None:
                        _measure("commit_ms", time.monotonic())
                self._active_operation = None
                self._pilot_operation = None
                self.state = ChatSessionState.READY

        def fail_response(reason: str) -> None:
            generation_diagnostics.failure(
                "response", reason,
                max_tokens=limit,
                tool_count=structured.tool_count,
                tool_definitions_bytes=structured.definitions_bytes,
                tool_choice_mode=structured.tool_choice,
                validation_outcome="rejected",
            )

        def work() -> None:
            nonlocal result, tool_event_bytes
            try:
                initial = self._authorize(operation=pilot)
                if self._sanitize is not None and _measure is not None:
                    _measure("authorized_ms", time.monotonic())
                payload, final = initial.complete_prolonged_chat(structured, limit, pilot)
                tool_event_bytes = payload.get("_tool_event_bytes")
            except RuntimeContextLimitError as error:
                pilot.reject_context(ChatContextLimitError(str(error)), lambda: ready(None))
                return
            choice = _observed_chat_choice(payload)
            message = choice.get("message")
            usage = payload.get("usage")
            count = usage.get("completion_tokens") if isinstance(usage, dict) else None
            finish = choice.get("finish_reason")
            if not isinstance(message, dict):
                fail_response("response_shape_invalid")
                raise StreamProtocolError()
            if count is None:
                fail_response("token_count_missing")
                raise StreamProtocolError()
            if type(count) is not int or count < 1:
                fail_response("token_count_invalid")
                raise StreamProtocolError()
            if count > limit:
                fail_response("token_count_over_budget")
                raise StreamProtocolError()
            if pilot.input_tokens is None:
                fail_response("response_shape_invalid")
                raise StreamProtocolError()
            seconds, rate = observed_chat_generation_timing(payload, count, final.target.runtime_version)
            metrics = RuntimeMetrics(
                generated_tokens=count, generation_time_seconds=seconds,
                generation_tokens_per_second=rate, source=RuntimeMetricSource.LLAMA_SERVER_JSON,
                input_tokens=pilot.input_tokens,
            )
            if finish == "tool_calls":
                raw_calls = message.get("tool_calls")
                if (
                    not structured.allows_tool_calls
                    or message.get("content") not in (None, "")
                    or not isinstance(raw_calls, list) or len(raw_calls) != 1
                ):
                    fail_response("tool_call_invalid")
                    raise StreamProtocolError()
                raw_call = raw_calls[0]
                if (
                    not isinstance(raw_call, dict)
                    or (raw_call.keys() - {"id", "type", "function", "index"})
                    or ("index" in raw_call and (type(raw_call["index"]) is not int or raw_call["index"] != 0))
                    or raw_call.get("type") != "function"
                ):
                    fail_response("tool_call_invalid")
                    raise StreamProtocolError()
                call_id = raw_call.get("id")
                fn = raw_call.get("function")
                if (
                    not isinstance(call_id, str) or not _TOOL_ID_RE.fullmatch(call_id)
                    or not isinstance(fn, dict) or set(fn) != {"name", "arguments"}
                ):
                    fail_response("tool_call_invalid")
                    raise StreamProtocolError()
                call_name = fn["name"]
                call_args = fn["arguments"]
                if not isinstance(call_name, str) or not isinstance(call_args, str):
                    fail_response("tool_call_invalid")
                    raise StreamProtocolError()
                try:
                    structured.validate_call(call_name, call_args)
                    validated = ValidatedToolCall(id=call_id, name=call_name, arguments=call_args)
                    result = StructuredChatTurn(
                        assistant=None, tool_calls=(validated,), finish_reason="tool_calls", metrics=metrics,
                        context_compaction=pilot.context_compaction,
                    )
                except (StreamProtocolError, ValueError):
                    fail_response("tool_call_invalid")
                    raise StreamProtocolError() from None
            elif finish == "stop":
                if message.get("tool_calls") not in (None, []):
                    fail_response("tool_call_invalid")
                    raise StreamProtocolError()
                output = message.get("content")
                if not isinstance(output, str) or not output.strip():
                    fail_response("visible_text_missing")
                    raise StreamProtocolError()
                try:
                    structured.validate_text(output)
                    result = StructuredChatTurn(
                        assistant=output, tool_calls=(), finish_reason="stop", metrics=metrics,
                        context_compaction=pilot.context_compaction,
                    )
                except (StreamProtocolError, ValueError):
                    fail_response("tool_call_invalid")
                    raise StreamProtocolError() from None
            else:
                fail_response("finish_not_stop" if finish == "length" else "finish_unknown")
                raise StreamProtocolError()
            pilot.publish(final, lambda: ready(result))

        try:
            pilot.run(work)
        except BaseException as error:
            self._retire_private_turn(pilot, _measure)
            if isinstance(error, ProlongedTurnError) and error.reason == "cancelled":
                raise ChatTurnInterrupted("The turn was interrupted") from None
            raise
        self._retire_private_turn(pilot, _measure)
        if self._sanitize is not None and not self.sanitized:
            raise ProlongedTurnError("cleanup", "cleanup_unconfirmed")
        assert result is not None and result.metrics.generated_tokens is not None
        arg_bytes = len(result.tool_calls[0].arguments.encode("utf-8")) if result.tool_calls else 0
        generation_diagnostics.event(
            "response", "accepted",
            max_tokens=limit,
            token_count=result.metrics.generated_tokens,
            input_tokens=result.metrics.input_tokens,
            finish_reason=result.finish_reason,
            visible_text_present=result.assistant is not None,
            reasoning_present=False,
            tool_count=structured.tool_count,
            tool_definitions_bytes=structured.definitions_bytes,
            tool_choice_mode=structured.tool_choice,
            tool_call_present=bool(result.tool_calls),
            tool_call_count=len(result.tool_calls),
            tool_arguments_bytes=arg_bytes,
            tool_event_bytes=tool_event_bytes,
            validation_outcome="valid",
            sanitized=self.sanitized,
        )
        return result

    @property
    def retired(self) -> bool:
        with self._lock:
            return self._retired

    @property
    def sanitized(self) -> bool:
        with self._lock:
            return self._sanitized

    def _retire_private_turn(self, pilot: ProlongedTurn, measure: Callable[[str, float], None] | None) -> None:
        if measure is not None:
            measure("cleanup_started_ms", time.monotonic())
        released = pilot.cleanup()
        if measure is not None:
            measure("cleanup_finished_ms", time.monotonic())
        with self._lock:
            self._pilot_operation = None
            self._active_operation = None
            self._sanitized = released and pilot.sanitized
            self._retired = released and not self._sanitized
            self._pilot_cleanup_unconfirmed = not released
            self.state = ChatSessionState.CLOSED if released else ChatSessionState.FAILED
            self._turns.clear()
        if not released:
            raise ProlongedTurnError("cleanup", "cleanup_unconfirmed")

    def _finish_pilot_abort(self, pilot: ProlongedTurn) -> bool:
        released = pilot.cleanup()
        with self._lock:
            if self._pilot_operation is pilot:
                self._pilot_cleanup_unconfirmed = not released
                self._pilot_operation = None
                self._active_operation = None
                self.state = (
                    ChatSessionState.CLOSED if released and self.state is ChatSessionState.CANCELING
                    else ChatSessionState.FAILED
                )
        return released

    def request_cancel(self, operation_id: str) -> str:
        """Reserve cancellation before stopping the server outside the state lock."""
        with self._lock:
            if operation_id == self._cancelled_operation:
                if self.state is ChatSessionState.CANCELING:
                    return "pending"
                if self.state is ChatSessionState.CLOSED:
                    return "cancelled"
                raise ChatProcessError("Owned runtime shutdown was not confirmed")
            if self.state is ChatSessionState.READY and operation_id not in self._used_operations:
                return "not_started"
            if self.state is not ChatSessionState.GENERATING or operation_id != self._active_operation:
                return "not_active"
            pilot = self._pilot_operation
            if pilot is None:
                self._cancelled_operation = operation_id
                self.state = ChatSessionState.CANCELING
        if pilot is not None:
            def claim() -> bool:
                with self._lock:
                    if self._pilot_operation is not pilot or self._active_operation != operation_id:
                        return False
                    self._cancelled_operation = operation_id
                    self.state = ChatSessionState.CANCELING
                    return True

            if not pilot.revoke(ProlongedTurnError("generation", "cancelled"), claim):
                return "not_active"
            if not self._finish_pilot_abort(pilot):
                raise ChatProcessError("Owned runtime shutdown was not confirmed")
            return "cancelled"
        self.close()
        return "cancelled"

    def cancel(self) -> None:
        self.close()

    def _release_runtime(self) -> None:
        with self._release_lock:
            self._release()

    def close(self) -> None:
        with self._lock:
            if self.state is ChatSessionState.CLOSED:
                return
            if self._pilot_cleanup_unconfirmed:
                raise ChatProcessError("Owned runtime shutdown was not confirmed")
            pilot = self._pilot_operation
            if pilot is None:
                self.state = ChatSessionState.CANCELING
        if pilot is not None:
            def claim() -> bool:
                with self._lock:
                    if self._pilot_operation is not pilot:
                        return False
                    self.state = ChatSessionState.CANCELING
                    return True

            pilot.revoke(ProlongedTurnError("generation", "cancelled"), claim)
            with self._lock:
                still_active = self._pilot_operation is pilot
            if still_active:
                if not self._finish_pilot_abort(pilot):
                    raise ChatProcessError("Owned runtime shutdown was not confirmed")
            else:
                self.close()
            return
        try:
            self._release_runtime()
        except Exception:
            with self._lock:
                self.state = ChatSessionState.FAILED
            raise
        with self._lock:
            self._active_operation = None
            self.state = ChatSessionState.CLOSED


def start_chat_session(
    capability: RuntimeCapability,
    executable_artifact: ExecutableArtifact,
    target: ExecutionTarget,
    **kwargs: object,
) -> "LlamaCppChatSession":
    """Build a ready interactive session from already-selected inputs."""
    return LlamaCppChatSession(capability, executable_artifact, target, **kwargs)


def _ready_marker(txt: str) -> bool:
    """True when the accumulated stdout ends at the llama interactive marker."""
    lines = txt.rstrip().splitlines()
    return bool(lines) and lines[-1].strip() == ">"


def _is_end_of_turn(txt: str) -> bool:
    """A turn is complete once a valid metrics block and the ready marker appear.

    The llama runtime prints the metrics block exactly once, at the end of each
    response, immediately followed by the ``> `` prompt marker. Requiring both
    the metrics block (via the reused hardened parser) and a trailing ``> ``
    line avoids ending a turn early on a metrics-shaped substring generated
    inside the model output.
    """
    if parse_llama_human_output(txt) is None:
        return False
    return _ready_marker(txt)


def _extract_assistant(txt: str) -> str:
    """Strip the leading/trailing markers and the timing block from a turn."""
    start = txt.rfind("[ Prompt:")
    if start >= 0:
        end = txt.find("]", start)
        if end >= 0:
            txt = txt[:start]
    txt = re.sub(r"\s*\n?\s*>\s*$", "", txt)
    txt = re.sub(r"^\s*>\s*", "", txt)
    return txt.strip()


class LlamaCppChatSession(ChatSession):
    """A one-process interactive session over the local llama.cpp CLI."""

    def __init__(
        self,
        capability: RuntimeCapability,
        executable_artifact: ExecutableArtifact,
        target: ExecutionTarget,
        *,
        popen_factory: PopenFactory | None = None,
        chunk_callback: ChunkCallback | None = None,
        ready_timeout: float = 30.0,
        operation_timeout: float = 120.0,
        cancel_grace: float = 2.0,
        close_grace: float = 5.0,
    ) -> None:
        _validate_selected_inputs(capability, executable_artifact)
        if not isinstance(target, ExecutionTarget):
            raise ChatLaunchError("chat session requires an ExecutionTarget")

        device = target.requested_device_argument or capability.backend_argument(
            target.backend,
            target.runtime_device.identifier if target.runtime_device is not None else None,
        )
        if device is None:
            raise ChatLaunchError(
                "backend %r is not supported by the runtime capability"
                % target.backend
            )
        if (
            device != capability.backend_argument(
                target.backend,
                target.runtime_device.identifier if target.runtime_device is not None else None,
            )
            or (target.runtime_device is not None and target.runtime_device.identifier != device)
        ):
            raise ChatLaunchError(
                "selected device does not match the runtime capability"
            )

        self._capability = capability
        self._artifact = executable_artifact
        self._target = target
        self._chunk_callback = chunk_callback
        self._ready_timeout = ready_timeout
        self._operation_timeout = operation_timeout
        self._cancel_grace = cancel_grace
        self._close_grace = close_grace
        self._argv = [
            capability.executable_path,
            "cli",
            "--model",
            str(executable_artifact.path),
            "--device",
            device,
            "--simple-io",
        ]

        self._state = ChatSessionState.STARTING
        self._state_lock = threading.Lock()
        self._closing = False
        self._buf = bytearray()
        self._buf_cond = threading.Condition()
        self._err = bytearray()
        self._err_lock = threading.Lock()
        self._turns: list[ChatTurn] = []
        self._closed_event = threading.Event()
        self._reader_threads: list[threading.Thread] = []

        factory: PopenFactory = popen_factory or subprocess.Popen
        try:
            self._proc = factory(
                self._argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                start_new_session=True,
                env={"PATH": os.defpath},
            )
        except (OSError, PermissionError) as error:
            self._set_state(ChatSessionState.FAILED)
            raise ChatLaunchError("could not start runtime: %s" % error) from error

        self._start_reader(self._proc.stdout, self._append_stdout)
        self._start_reader(self._proc.stderr, self._append_stderr)
        self._wait_ready()
# -- lifecycle / state ---------------------------------------------------

    def _set_state(self, state: ChatSessionState) -> None:
        with self._state_lock:
            self._state = state

    @property
    def state(self) -> ChatSessionState:
        with self._state_lock:
            return self._state

    @property
    def turns(self) -> tuple[ChatTurn, ...]:
        with self._state_lock:
            return tuple(self._turns)

    @property
    def stderr_text(self) -> str:
        with self._err_lock:
            return bytes(self._err).decode("utf-8", "replace")

    def _pgid(self) -> int:
        try:
            return os.getpgid(self._proc.pid)
        except (OSError, AttributeError):
            return self._proc.pid

    def _signal_group(self, pgid: int, sig: int) -> None:
        try:
            os.killpg(pgid, sig)
        except OSError:
            # Process group already gone; nothing to signal.
            pass

    # -- readers -----------------------------------------------------------

    def _start_reader(self, stream: object, sink: Callable[[bytes], None]) -> None:
        def loop() -> None:
            while not self._closed_event.is_set():
                try:
                    data = os.read(stream.fileno(), 4096)  # type: ignore[union-attr]
                except OSError:
                    break
                if not data:
                    break
                sink(data)

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        self._reader_threads.append(thread)

    def _append_stdout(self, data: bytes) -> None:
        with self._buf_cond:
            self._buf += data
            self._buf_cond.notify_all()

    def _append_stderr(self, data: bytes) -> None:
        with self._err_lock:
            self._err += data

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self._ready_timeout
        while True:
            with self._buf_cond:
                txt = bytes(self._buf).decode("utf-8", "replace")
            if _ready_marker(txt):
                self._set_state(ChatSessionState.READY)
                return
            if self._proc.poll() is not None:
                raise ChatLaunchError("runtime exited before becoming ready")
            if time.monotonic() >= deadline:
                raise ChatLaunchError("runtime did not become ready in time")
            time.sleep(0.05)
# -- public API ---------------------------------------------------------

    def send(self, prompt: str) -> ChatTurn:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ChatSessionError("prompt must be a non-empty string")
        with self._state_lock:
            if self._closing or self._state in (ChatSessionState.CLOSED, ChatSessionState.FAILED):
                raise ChatSessionClosedError("session is closed")
            if self._state != ChatSessionState.READY:
                raise ChatSessionError(
                    "session is not ready to accept a prompt (state=%s)"
                    % self._state.value
                )
            self._state = ChatSessionState.GENERATING

        try:
            if self._proc.poll() is not None:
                self._fail_turn()
                raise ChatProcessError("runtime process is no longer running")
            self._proc.stdin.write(prompt.encode("utf-8") + b"\n")  # type: ignore[union-attr]
            self._proc.stdin.flush()  # type: ignore[union-attr]
        except (OSError, ValueError) as error:
            self._fail_turn()
            raise ChatProcessError("could not write prompt: %s" % error) from error

        with self._buf_cond:
            snapshot = len(self._buf)
        chunks: list[str] = []
        delivered = 0
        deadline = time.monotonic() + self._operation_timeout
        while True:
            with self._buf_cond:
                txt = bytes(self._buf[snapshot:]).decode("utf-8", "replace")
            increment = txt[delivered:]
            if increment:
                chunks.append(increment)
                delivered = len(txt)
                if self._chunk_callback is not None:
                    self._chunk_callback(increment)
            if _is_end_of_turn(txt):
                break
            if self._proc.poll() is not None:
                self._fail_turn()
                raise ChatProcessError(
                    "runtime process ended before turn completed"
                )
            if time.monotonic() >= deadline:
                self._fail_turn()
                raise ChatSessionError("timed out waiting for the turn to complete")
            time.sleep(0.02)

        turn_bytes = bytes(self._buf[snapshot:])
        turn_text = turn_bytes.decode("utf-8", "replace")
        metrics = parse_llama_human_output(turn_text)
        assistant = _extract_assistant(turn_text)
        turn = ChatTurn(
            user=prompt,
            assistant=assistant,
            chunks=tuple(chunks),
            metrics=metrics,
        )
        with self._state_lock:
            if self._closing:
                raise ChatProcessError("runtime session closed before turn was committed")
            self._turns.append(turn)
            self._state = ChatSessionState.READY
        return turn

    def _fail_turn(self) -> None:
        with self._state_lock:
            if self._state == ChatSessionState.GENERATING and not self._closing:
                self._state = ChatSessionState.FAILED

    def cancel(self) -> None:
        with self._state_lock:
            state = self._state
        if state in (ChatSessionState.CLOSED, ChatSessionState.FAILED):
            raise ChatSessionClosedError("session is closed")
        if state == ChatSessionState.READY:
            # Nothing is generating; nothing to cancel.
            return
        if state == ChatSessionState.CANCELING:
            return
        self._set_state(ChatSessionState.CANCELING)
        pgid = self._pgid()
        self._signal_group(pgid, signal.SIGINT)
        deadline = time.monotonic() + self._cancel_grace
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                break
            time.sleep(0.05)
        if self._proc.poll() is None:
            self._signal_group(pgid, signal.SIGKILL)
            try:
                self._proc.wait(timeout=self._cancel_grace + 2)
            except subprocess.TimeoutExpired:
                pass
        else:
            try:
                self._proc.wait(timeout=self._cancel_grace)
            except subprocess.TimeoutExpired:
                pass
        if self._proc.poll() is None:
            self._set_state(ChatSessionState.READY)
        else:
            self._closed_event.set()
            self._set_state(ChatSessionState.CLOSED)

    def close(self) -> None:
        with self._state_lock:
            self._closing = True
            state = self._state
        if state == ChatSessionState.CLOSED:
            self._join_readers()
            return
        if self._proc.poll() is None:
            try:
                self._proc.stdin.write(b"/exit\n")  # type: ignore[union-attr]
                self._proc.stdin.flush()  # type: ignore[union-attr]
            except (OSError, ValueError):
                pass
            try:
                self._proc.stdin.close()  # type: ignore[union-attr]
            except (OSError, ValueError):
                pass
            try:
                self._proc.wait(timeout=self._close_grace)
            except subprocess.TimeoutExpired:
                pgid = self._pgid()
                self._signal_group(pgid, signal.SIGINT)
                try:
                    self._proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self._signal_group(pgid, signal.SIGKILL)
                    try:
                        self._proc.wait(timeout=self._close_grace)
                    except subprocess.TimeoutExpired:
                        pass
        self._closed_event.set()
        self._join_readers()
        self._set_state(ChatSessionState.CLOSED)

    def _join_readers(self, timeout: float = 2.0) -> None:
        for thread in self._reader_threads:
            thread.join(timeout=timeout)


def _validate_selected_inputs(
    capability: RuntimeCapability, artifact: ExecutableArtifact
) -> None:
    """Reject any capability/artifact that must never reach subprocess launch."""
    if not isinstance(capability, RuntimeCapability):
        raise ChatLaunchError("chat session requires a RuntimeCapability")
    if not isinstance(artifact, ExecutableArtifact):
        raise ChatLaunchError("chat session requires an ExecutableArtifact")

    exe = capability.executable_path
    if not exe:
        raise ChatLaunchError("no runtime executable is available")
    try:
        mode = os.lstat(exe).st_mode
    except FileNotFoundError as error:
        raise ChatLaunchError("runtime executable does not exist") from error
    except PermissionError as error:
        raise ChatLaunchError(f"runtime executable is not accessible: {error}") from error
    if stat.S_ISLNK(mode) or not stat.S_ISREG(mode) or not os.access(exe, os.X_OK):
        raise ChatLaunchError("runtime executable is not a regular executable file")

    path = artifact.path
    if not os.path.isabs(path):
        raise ChatLaunchError("validated artifact path must be absolute")
    try:
        amode = os.lstat(path).st_mode
    except FileNotFoundError as error:
        raise ChatLaunchError("validated artifact does not exist") from error
    if stat.S_ISLNK(amode) or not stat.S_ISREG(amode):
        raise ChatLaunchError("validated artifact is not a regular non-symlink file")
    if str(path).endswith(".part"):
        raise ChatLaunchError("partial artifacts cannot be executed")
    return None

class OpenVINOChatAuthorizationError(ChatSessionError):
    """The session's pinned artifact or admission is no longer usable."""


class OpenVINOChatSession(ChatSession):
    """An admitted OpenVINO conversation with one exclusively owned pipeline."""

    max_tokens = 32
    max_generation_tokens = 128
    max_history_turns = 10
    max_history_chars = 4000

    def __init__(
        self,
        admission: OpenVINOAdmission,
        identity: OpenVINOArtifactIdentity,
        *,
        device: str,
        service: OpenVINOInferenceService,
        initial_turns: tuple[ChatTurn, ...] = (),
    ) -> None:
        self._identity = identity
        self._device = device
        self._admission = admission
        self._service = service
        self._history = [(turn.user, turn.assistant) for turn in initial_turns]
        self._turn_count = len(initial_turns)
        self._restoring = bool(initial_turns)
        self._lock = threading.Lock()
        self._operation_lock = threading.Lock()
        self._active_operation: tuple[str, threading.Event] | None = None
        self._used_operations: set[str] = set()
        self._cancelled_operation: str | None = None
        self._closing = threading.Event()
        self.state = ChatSessionState.STARTING
        try:
            if len(initial_turns) > self.max_history_turns:
                raise ChatContextLimitError(
                    "Restored OpenVINO history exceeds the session limits", restriction=Restriction.HISTORY_TURNS,
                )
            if sum(len(user) + len(reply) for user, reply in self._history) >= self.max_history_chars:
                raise ChatContextLimitError(
                    "Restored OpenVINO history exceeds the session limits",
                    restriction=Restriction.HISTORY_CHARACTERS,
                )
            self._service.initialize_chat(
                admission, identity, device=device, history=tuple(self._history),
            )
            self.cancel_supported = device == "CPU" and service.supports_chat_cancellation()
        except Exception:
            self._service.close()
            raise
        self.state = ChatSessionState.READY

    def send(
        self, prompt: str, *, max_tokens: int | None = None, operation_id: str | None = None,
    ) -> ChatTurn:
        with self._lock:
            if self._closing.is_set() or self.state != ChatSessionState.READY:
                raise ChatSessionClosedError("session is closed or has failed")
            tokens = self.max_tokens if max_tokens is None else max_tokens
            if type(tokens) is not int or not 1 <= tokens <= self.max_generation_tokens:
                raise ChatTokenLimitError(
                    f"max_tokens must be between 1 and {self.max_generation_tokens}"
                )
            if not prompt.strip():
                raise ChatSessionConfigError("prompt must be non-empty")
            if len(prompt) > self.max_history_chars:
                raise ChatContextLimitError(
                    "OpenVINO chat prompt exceeds 4000 characters", restriction=Restriction.MESSAGE_CHARACTERS,
                )

            # Keep a contiguous suffix of complete exchanges. This guard caps
            # message storage and input text independently of model context.
            selected = self._history.copy()
            remaining = self.max_history_chars - len(prompt)
            while sum(len(user) + len(reply) for user, reply in selected) > remaining:
                if self._restoring:
                    raise ChatContextLimitError(
                        "Prompt and restored OpenVINO history exceed the session limits",
                        restriction=Restriction.HISTORY_CHARACTERS,
                    )
                selected.pop(0)

            cancellation = None
            with self._operation_lock:
                if self._closing.is_set():
                    raise ChatSessionClosedError("session is closing")
                if operation_id is not None:
                    if not self.cancel_supported or operation_id in self._used_operations:
                        raise ChatSessionConfigError("The operation cannot be started")
                    cancellation = threading.Event()
                    self._used_operations.add(operation_id)
                    self._active_operation = (operation_id, cancellation)
                self._cancelled_operation = None
                self.state = ChatSessionState.GENERATING
            try:
                result = self._service.generate(
                    self._admission, self.identity, self.identity.manifest_path, prompt,
                    device=self.device, max_new_tokens=tokens, history=tuple(selected),
                    **({"cancellation": cancellation} if cancellation is not None else {}),
                )
            except OpenVINOGenerationCancelled as error:
                with self._operation_lock:
                    self._active_operation = None
                    self._cancelled_operation = operation_id
                    self.state = ChatSessionState.READY
                raise OpenVINOChatTurnCancelled(str(error)) from error
            except (AdmissionDeniedError, OpenVINOPreparationError) as error:
                self._fail()
                raise OpenVINOChatAuthorizationError(str(error)) from error
            except OpenVINOInferenceError as error:
                self._fail()
                raise ChatProcessError(str(error)) from error
            except Exception:
                self._fail()
                raise
            finally:
                with self._operation_lock:
                    self._active_operation = None

            self._history = [*selected, (prompt, result.text)][-self.max_history_turns:]
            while sum(len(user) + len(reply) for user, reply in self._history) > self.max_history_chars:
                self._history.pop(0)
            self._turn_count += 1
            self._restoring = False
            self.state = ChatSessionState.READY
            return ChatTurn(user=prompt, assistant=result.text, metrics=result.metrics)

    def _fail(self) -> None:
        with self._operation_lock:
            self._active_operation = None
            self.state = ChatSessionState.FAILED
        self._service.close()

    def request_cancel(self, operation_id: str) -> str:
        with self._operation_lock:
            if not self.cancel_supported or self._closing.is_set():
                return "not_active"
            if operation_id == self._cancelled_operation:
                return "cancelled"
            active = self._active_operation
            if active is not None and operation_id == active[0]:
                active[1].set()
                self.state = ChatSessionState.CANCELING
                return "pending"
            if self.state is ChatSessionState.READY and operation_id not in self._used_operations:
                return "not_started"
            return "not_active"

    def cancel(self) -> None:
        with self._operation_lock:
            if self._active_operation is not None:
                self._active_operation[1].set()

    def begin_shutdown(self) -> None:
        """Request cooperative cancellation while the handler owns the result."""
        self._closing.set()
        self.cancel()

    def close(self) -> None:
        self.begin_shutdown()
        with self._lock:
            if self.state is ChatSessionState.CLOSED:
                return
            self._service.close()
            self._history.clear()
            self.state = ChatSessionState.CLOSED

    @property
    def identity(self) -> OpenVINOArtifactIdentity:
        return self._identity

    @property
    def device(self) -> str:
        return self._device

    @property
    def history(self) -> list[tuple[str, str]]:
        return self._history.copy()

    @property
    def turn_count(self) -> int:
        return self._turn_count
