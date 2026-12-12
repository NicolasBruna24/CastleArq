# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Private wire formats for the pinned observed GGUF streaming pilot."""

from __future__ import annotations

import json
import re
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from http.client import HTTPResponse
from math import isfinite
from select import select
from typing import BinaryIO

from ._generation_diagnostics import SSECode, SSEProgress

READ_BYTES = 8 * 1024
MAX_EVENT_BYTES = 64 * 1024
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_RECORDS = 8192
MAX_VISIBLE_BYTES = 1024 * 1024
MAX_DELTA_BYTES = 4 * 1024
MAX_OUTPUT_FRAME = 32 * 1024
MAX_PENDING_FRAMES = 16
MAX_PENDING_BYTES = 64 * 1024
MAX_WRITE_BYTES = 16 * 1024
STALL_SECONDS = 1.0
MAX_TOOL_FRAGMENTS = 256
MAX_TOOL_ID_CHARS = 128
MAX_TOOL_NAME_CHARS = 64
MAX_TOOL_ARGS_BYTES = 8 * 1024

_CHUNK_SIZE = re.compile(rb"[0-9a-fA-F]+\r\n")
_LINE_END = re.compile(rb"\r\n|[\r\n]")
_TOOL_ID_RE = re.compile(rf"[A-Za-z0-9_-]{{1,{MAX_TOOL_ID_CHARS}}}", re.ASCII)
_TOOL_NAME_RE = re.compile(rf"[A-Za-z0-9_-]{{1,{MAX_TOOL_NAME_CHARS}}}", re.ASCII)
_HEADERS = (
    b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
    b"Cache-Control: no-store\r\nConnection: close\r\n\r\n"
)
_TIMING_KEYS = ("predicted_n", "predicted_ms", "predicted_per_second")


class StreamProtocolError(ValueError):
    def __init__(self, sse_code: SSECode | None = None) -> None:
        super().__init__("Invalid observed runtime stream")
        self.sse_code = sse_code
        self.sse_progress: SSEProgress | None = None


class StreamRuntimeError(ValueError):
    def __init__(self) -> None:
        super().__init__("Observed runtime aborted its stream")


def runtime_stream_body(response: HTTPResponse) -> BinaryIO:
    """Use the existing HTTP header parser but enforce the pinned body framing."""
    headers = response.headers
    if (
        headers.get_all("Transfer-Encoding", []) != ["chunked"]
        or headers.get_all("Content-Length")
        or headers.get_all("Content-Encoding", ["identity"]) != ["identity"]
        or len(headers.get_all("Content-Type", [])) != 1
        or headers.get_content_type() != "text/event-stream"
        or headers.get_content_charset("utf-8") != "utf-8"
        or response.fp is None
    ):
        raise StreamProtocolError(SSECode.HTTP_HEADERS)
    return response.fp


def _http_chunks(body: BinaryIO) -> Iterator[bytes]:
    total = 0
    while True:
        line = body.readline(65)
        if len(line) > 64 or not _CHUNK_SIZE.fullmatch(line):
            raise StreamProtocolError(SSECode.HTTP_CHUNK_SIZE)
        remaining = int(line, 16)
        if remaining == 0:
            if body.read(2) != b"\r\n":
                raise StreamProtocolError(SSECode.HTTP_FINAL_CHUNK)
            return
        total += remaining
        if total > MAX_BODY_BYTES:
            raise StreamProtocolError(SSECode.HTTP_BODY_LIMIT)
        while remaining:
            data = body.read1(min(READ_BYTES, remaining))
            if not data:
                raise StreamProtocolError(SSECode.HTTP_CHUNK_TRUNCATED)
            remaining -= len(data)
            yield data
        if body.read(2) != b"\r\n":
            raise StreamProtocolError(SSECode.HTTP_CHUNK_DELIMITER)


def _lines(chunks: Iterable[bytes]) -> Iterator[tuple[bytes, int]]:
    pending = bytearray()
    for chunk in chunks:
        start = 0
        # Resolve a CR at a chunk boundary before accounting for its delimiter.
        if pending.endswith(b"\r"):
            lf = int(chunk.startswith(b"\n"))
            yield bytes(pending[:-1]), len(pending) + lf
            pending.clear()
            start = lf
        for match in _LINE_END.finditer(chunk, start):
            end = match.end()
            line_length = len(pending) + end - start
            if line_length > MAX_EVENT_BYTES:
                raise StreamProtocolError(SSECode.SSE_LINE_LIMIT)
            if match[0] == b"\r" and end == len(chunk):
                break
            yield bytes(pending) + chunk[start:match.start()], line_length
            pending.clear()
            start = end
        if len(pending) + len(chunk) - start > MAX_EVENT_BYTES:
            raise StreamProtocolError(SSECode.SSE_LINE_LIMIT)
        pending.extend(chunk[start:])
    if pending.endswith(b"\r"):
        yield bytes(pending[:-1]), len(pending)
    elif pending:
        raise StreamProtocolError(SSECode.SSE_LINE_TRUNCATED)


def _events(chunks: Iterable[bytes]) -> Iterator[str]:
    data: list[str] = []
    event_bytes = 0
    records = 0
    done = False
    first = True
    for raw, length in _lines(chunks):
        if done:
            raise StreamProtocolError(SSECode.SSE_AFTER_DONE)
        if event_bytes + length > MAX_EVENT_BYTES:
            raise StreamProtocolError(SSECode.SSE_EVENT_LIMIT)
        event_bytes += length
        try:
            line = raw.decode("utf-8-sig" if first else "utf-8")
        except UnicodeError:
            raise StreamProtocolError(SSECode.SSE_UTF8) from None
        first = False
        if line.startswith(":"):
            records += 1
            if not data:
                event_bytes = 0
        elif not line:
            if data:
                records += 1
            event_bytes = 0
        else:
            name, _, value = line.partition(":")
            if name != "data":
                raise StreamProtocolError(SSECode.SSE_FIELD)
            data.append(value.removeprefix(" "))
        if records > MAX_RECORDS:
            raise StreamProtocolError(SSECode.SSE_RECORD_LIMIT)
        if not line and data:
            event = "\n".join(data)
            data.clear()
            done = event == "[DONE]"
            yield event
    if not done or data:
        raise StreamProtocolError(SSECode.SSE_DONE_MISSING)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise StreamProtocolError(SSECode.JSON_DUPLICATE_KEY)
        obj[key] = value
    return obj


def _finite_float(value: str) -> float:
    result = float(value)
    if not isfinite(result):
        raise StreamProtocolError(SSECode.JSON_NONFINITE)
    return result


def _parse_event(event: str) -> dict[str, object]:
    try:
        obj = json.loads(event, object_pairs_hook=_unique_object, parse_float=_finite_float,
                         parse_constant=_finite_float)
    except (ValueError, RecursionError) as error:
        code = error.sse_code if isinstance(error, StreamProtocolError) else SSECode.JSON_INVALID
        raise StreamProtocolError(code) from None
    if not isinstance(obj, dict):
        raise StreamProtocolError(SSECode.JSON_ROOT)
    if "error" in obj:
        raise StreamRuntimeError()
    return obj


def verify_uncached_usage(payload: dict[str, object], input_count: int) -> None:
    usage = payload.get("usage")
    timings = payload.get("timings")
    details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
    if not isinstance(usage, dict) or not isinstance(details, dict) or not isinstance(timings, dict):
        raise StreamProtocolError(SSECode.USAGE_SHAPE)
    n = usage.get("completion_tokens")
    if type(n) is not int:
        raise StreamProtocolError(SSECode.USAGE_COMPLETION_TYPE)
    counts = (
        (usage.get("prompt_tokens"), input_count), (usage.get("total_tokens"), input_count + n),
        (details.get("cached_tokens"), 0), (timings.get("cache_n"), 0),
        (timings.get("prompt_n"), input_count), (timings.get("predicted_n"), n),
    )
    if any(type(value) is not int or value != expected for value, expected in counts):
        raise StreamProtocolError(SSECode.USAGE_UNCACHED_MISMATCH)


def read_runtime_stream(
    body: BinaryIO, limit: int, emit: Callable[[str], None], *,
    uncached_input: int | None = None,
    expected_input: int | None = None,
    structured: bool = False,
    allow_tool_calls: bool = False,
    on_first_input: Callable[[], None] | None = None,
) -> dict[str, object]:
    """Validate one completion and project it into the pilot's terminal payload."""
    progress = SSEProgress()
    try:
        return _read_runtime_stream(
            body, limit, emit, uncached_input, expected_input, structured, allow_tool_calls, on_first_input, progress,
        )
    except StreamProtocolError as error:
        error.sse_progress = progress
        raise


def _read_runtime_stream(
    body: BinaryIO, limit: int, emit: Callable[[str], None],
    uncached_input: int | None, expected_input: int | None, structured: bool,
    allow_tool_calls: bool, on_first_input: Callable[[], None] | None, progress: SSEProgress,
) -> dict[str, object]:
    fragments: list[str] = []
    visible_bytes = 0
    reasoning_present = False
    runtime_id = None
    finished = False
    finish_reason = "stop"
    count = None
    timings: dict[str, object] = {}
    arg_fragments: list[str] = []
    tool_id: str | None = None
    tool_name: str | None = None
    first_input_seen = False

    for event in _events(_http_chunks(body)):
        progress.events_seen += 1
        progress.event_bytes = len(event.encode("utf-8"))
        progress.choices = progress.calls = None
        if event == "[DONE]":
            progress.done_seen = True
            progress.events_accepted += 1
            continue
        obj = _parse_event(event)
        identity = obj.get("id")
        if not isinstance(identity, str) or not identity:
            raise StreamProtocolError(SSECode.CHUNK_ID)
        if runtime_id is not None and identity != runtime_id:
            raise StreamProtocolError(SSECode.CHUNK_ID_CHANGED)
        if obj.get("object") != "chat.completion.chunk":
            raise StreamProtocolError(SSECode.CHUNK_OBJECT)
        if count is not None:
            raise StreamProtocolError(SSECode.CHUNK_AFTER_USAGE)
        runtime_id = identity
        choices = obj.get("choices")
        if isinstance(choices, list):
            progress.choices = len(choices)
        if choices == []:
            usage = obj.get("usage")
            native = usage.get("completion_tokens") if isinstance(usage, dict) else None
            if not finished:
                raise StreamProtocolError(SSECode.USAGE_BEFORE_FINISH)
            if type(native) is not int or not 1 <= native <= limit:
                raise StreamProtocolError(SSECode.USAGE_COMPLETION_COUNT)
            if uncached_input is not None:
                verify_uncached_usage(obj, uncached_input)
            elif expected_input is not None and "prompt_tokens" in usage:
                details = usage.get("prompt_tokens_details")
                if (
                    type(usage.get("prompt_tokens")) is not int or usage["prompt_tokens"] != expected_input
                    or type(usage.get("total_tokens")) is not int or usage["total_tokens"] != expected_input + native
                    or (details is not None and (not isinstance(details, dict) or details.get("cached_tokens", 0) != 0))
                ):
                    raise StreamProtocolError(SSECode.USAGE_INPUT_MISMATCH)
            count = native
            progress.usage_accepted = True
            progress.events_accepted += 1
            metadata = obj.get("timings")
            if isinstance(metadata, dict):
                timings = {key: metadata[key] for key in _TIMING_KEYS if type(metadata.get(key)) in (int, float)}
            continue

        if finished or obj.get("usage") is not None or not isinstance(choices, list) or len(choices) != 1:
            raise StreamProtocolError(SSECode.CHUNK_CHOICES)
        choice = choices[0]
        if not isinstance(choice, dict):
            raise StreamProtocolError(SSECode.CHOICE_SHAPE)
        if type(choice.get("index")) is not int or choice["index"] != 0:
            raise StreamProtocolError(SSECode.CHOICE_INDEX)
        finish = choice.get("finish_reason")
        allowed_finishes = (None, "stop", "tool_calls") if (structured and allow_tool_calls) else (None, "stop")
        if finish not in allowed_finishes:
            raise StreamProtocolError(SSECode.TERMINAL_FINISH)
        delta = choice.get("delta")
        if delta is None:
            delta = {}
        if not isinstance(delta, dict):
            raise StreamProtocolError(SSECode.DELTA_SHAPE)
        if delta.get("role") not in (None, "assistant"):
            raise StreamProtocolError(SSECode.DELTA_ROLE)
        if delta.get("function_call") is not None:
            raise StreamProtocolError(SSECode.DELTA_LEGACY_CALL)
        if structured and (delta.keys() - {"role", "content", "reasoning_content", "reasoning", "tool_calls", "function_call"}):
            raise StreamProtocolError(SSECode.DELTA_FIELD)
        raw_calls = delta.get("tool_calls")
        if isinstance(raw_calls, list):
            progress.calls = len(raw_calls)
        has_calls = raw_calls not in (None, [])
        if has_calls and not (structured and allow_tool_calls):
            raise StreamProtocolError(SSECode.TOOL_NOT_ALLOWED)
        reasoning = delta.get("reasoning_content")
        visible = delta.get("content")
        if (reasoning is not None and not isinstance(reasoning, str)) or (
            visible is not None and not isinstance(visible, str)
        ):
            raise StreamProtocolError(SSECode.DELTA_CONTENT_TYPE)
        reasoning_present |= isinstance(reasoning, str) and bool(reasoning.strip())
        if (uncached_input is not None or structured) and (reasoning or delta.get("reasoning")):
            raise StreamProtocolError(SSECode.DELTA_REASONING)
        if finish is not None and (visible or reasoning or has_calls):
            # The pinned build puts final diffs in ordinary deltas before stop/tool_calls.
            raise StreamProtocolError(SSECode.TERMINAL_WITH_DELTA)
        if has_calls:
            if visible or visible_bytes > 0:
                raise StreamProtocolError(SSECode.TOOL_WITH_TEXT)
            if not isinstance(raw_calls, list) or len(raw_calls) != 1:
                raise StreamProtocolError(SSECode.TOOL_CARDINALITY)
            diff = raw_calls[0]
            if not isinstance(diff, dict) or (diff.keys() - {"index", "id", "type", "function"}):
                raise StreamProtocolError(SSECode.TOOL_SHAPE)
            if type(diff.get("index")) is not int or diff["index"] != 0:
                raise StreamProtocolError(SSECode.TOOL_INDEX)
            progress.tool_fragments += 1
            if progress.tool_fragments > MAX_TOOL_FRAGMENTS:
                raise StreamProtocolError(SSECode.TOOL_FRAGMENT_LIMIT)
            # Count complete tool events for diagnostics. Only argument pieces
            # and the call identity survive processing of the event.
            progress.tool_event_bytes += progress.event_bytes
            fn = diff.get("function")
            if not isinstance(fn, dict) or (fn.keys() - {"name", "arguments"}):
                raise StreamProtocolError(SSECode.TOOL_FUNCTION_SHAPE)
            cid = diff.get("id")
            ctype = diff.get("type")
            cname = fn.get("name")
            if progress.tool_fragments == 1:
                if not isinstance(cid, str) or not _TOOL_ID_RE.fullmatch(cid):
                    raise StreamProtocolError(SSECode.TOOL_INITIAL_ID)
                if ctype != "function":
                    raise StreamProtocolError(SSECode.TOOL_INITIAL_TYPE)
                if not isinstance(cname, str) or not _TOOL_NAME_RE.fullmatch(cname):
                    raise StreamProtocolError(SSECode.TOOL_INITIAL_NAME)
                tool_id = cid
                tool_name = cname
            else:
                if cid is not None and (not isinstance(cid, str) or cid not in ("", tool_id)):
                    raise StreamProtocolError(SSECode.TOOL_ID_CHANGED)
                if ctype is not None and ctype != "function":
                    raise StreamProtocolError(SSECode.TOOL_TYPE_CHANGED)
                if cname is not None and (not isinstance(cname, str) or cname not in ("", tool_name)):
                    raise StreamProtocolError(SSECode.TOOL_NAME_CHANGED)
            cargs = fn.get("arguments")
            if cargs is not None:
                if not isinstance(cargs, str):
                    raise StreamProtocolError(SSECode.TOOL_ARGUMENT_TYPE)
                try:
                    progress.argument_bytes += len(cargs.encode("utf-8"))
                except UnicodeError:
                    raise StreamProtocolError(SSECode.TOOL_ARGUMENT_UTF8) from None
                if progress.argument_bytes > MAX_TOOL_ARGS_BYTES:
                    raise StreamProtocolError(SSECode.TOOL_ARGUMENT_LIMIT)
                if cargs:
                    arg_fragments.append(cargs)
            if not first_input_seen:
                first_input_seen = True
                if on_first_input is not None:
                    on_first_input()
        if visible:
            if progress.tool_fragments > 0:
                raise StreamProtocolError(SSECode.TEXT_AFTER_TOOL)
            try:
                visible_bytes += len(visible.encode("utf-8"))
            except UnicodeError:
                raise StreamProtocolError(SSECode.TEXT_UTF8) from None
            text_limit = MAX_PENDING_BYTES if structured else MAX_VISIBLE_BYTES
            if visible_bytes > text_limit:
                raise StreamProtocolError(SSECode.TEXT_LIMIT)
            fragments.append(visible)
            if structured:
                if not first_input_seen:
                    first_input_seen = True
                    if on_first_input is not None:
                        on_first_input()
            else:
                emit(visible)
        if finish is not None:
            if structured:
                if finish == "tool_calls":
                    if progress.tool_fragments < 1 or visible_bytes > 0 or tool_id is None or tool_name is None:
                        raise StreamProtocolError(SSECode.TERMINAL_TOOL_MISSING)
                elif progress.tool_fragments > 0 or visible_bytes == 0:
                    raise StreamProtocolError(SSECode.TERMINAL_TEXT_SHAPE)
            finish_reason = finish
            finished = True
            progress.finish_accepted = True
        progress.events_accepted += 1

    progress.eof_accepted = True
    if not finished:
        raise StreamProtocolError(SSECode.TERMINAL_FINISH_MISSING)
    if count is None:
        raise StreamProtocolError(SSECode.TERMINAL_USAGE_MISSING)
    if structured and finish_reason == "tool_calls":
        assert tool_id is not None and tool_name is not None
        return {
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": tool_id,
                        "type": "function",
                        "function": {"name": tool_name, "arguments": "".join(arg_fragments)},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"completion_tokens": count},
            "timings": timings,
            "_stream_reasoning_present": False,
            "_tool_fragments": progress.tool_fragments,
            "_tool_event_bytes": progress.tool_event_bytes,
        }
    return {
        "choices": [{"message": {"content": "".join(fragments)}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": count},
        "timings": timings,
        "_stream_reasoning_present": reasoning_present,
    }


def _frame(event: str, operation_id: str, fields: dict[str, object]) -> bytes:
    data = json.dumps({"operation_id": operation_id, **fields}, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n".encode("utf-8")


class StreamOutput:
    """Bounded FIFO owned by the operation condition until terminal egress."""

    def __init__(self, connection, operation_id: str, started: float) -> None:
        self.connection = connection
        self.operation_id = operation_id
        self.started = started
        self.turn_count_before = 0
        self.committed: tuple[int, int] | None = None
        self.sealed = False
        self.last_progress: float | None = None
        self.last_kind: str | None = None
        self._frames: deque[tuple[str, bytes]] = deque()
        self._offset = 0
        self._pending_bytes = 0
        self._sequence = 0
        self._partial = False
        self._headers_written = False
        self._terminal_started = False
        self._coalesce_terminal = False
        self._bytes_sent = 0
        self._events_sent = 0
        self._milestones: dict[str, float] = {}

    @property
    def started_response(self) -> bool:
        return self._bytes_sent > 0

    @property
    def pending(self) -> bool:
        return bool(self._frames)

    def mark(self, name: str, now: float) -> None:
        self._milestones.setdefault(name, max(0, now - self.started) * 1000)

    def start_frames(self) -> Iterator[tuple[str, bytes]]:
        yield "headers", _HEADERS
        yield "start", self._start_frame()

    def _start_frame(self) -> bytes:
        return _frame("start", self.operation_id, {"turn_count_before": self.turn_count_before})

    def delta_frames(self, text: str) -> Iterator[tuple[str, bytes]]:
        data = text.encode("utf-8")
        start = 0
        while start < len(data):
            end = min(start + MAX_DELTA_BYTES, len(data))
            while end < len(data) and data[end] & 0xc0 == 0x80:
                end -= 1
            self._sequence += 1
            yield "delta", self._delta_frame(data[start:end].decode("utf-8"))
            start = end

    def _delta_frame(self, text: str) -> bytes:
        return _frame("delta", self.operation_id, {
            "seq": self._sequence, "text": text, "provisional": True,
        })

    def offer(self, kind: str, frame: bytes, now: float) -> bool:
        if self.sealed or len(frame) > MAX_OUTPUT_FRAME:
            raise StreamProtocolError()
        if len(self._frames) >= MAX_PENDING_FRAMES or self._pending_bytes + len(frame) > MAX_PENDING_BYTES:
            return False
        if not self._frames:
            self.last_progress = now
        self._frames.append((kind, frame))
        self._pending_bytes += len(frame)
        return True

    def discard(self) -> None:
        self.sealed = True
        self._frames.clear()
        self._pending_bytes = 0
        self._offset = 0
        self.last_progress = None

    def pump(self, now: float) -> bool:
        """One non-blocking send. Caller holds the authorization condition."""
        if not self._frames:
            return False
        kind, frame = self._frames[0]
        try:
            sent = self.connection.send(frame[self._offset:self._offset + MAX_WRITE_BYTES])
        except BlockingIOError:
            return False
        if not sent:
            raise ConnectionResetError()
        self.last_progress = now
        self._bytes_sent += sent
        self._pending_bytes -= sent
        self._offset += sent
        self._partial = self._offset != len(frame)
        if not self._partial:
            self.last_kind = kind
            self._frames.popleft()
            self._offset = 0
            if kind == "headers":
                self._headers_written = True
                self.mark("headers_ms", now)
            else:
                self._events_sent += 1
                self.mark("start_ms" if kind == "start" else "first_delta_sent_ms", now)
            if not self._frames:
                self.last_progress = None
        return True

    def _terminal_frames(self, error_code: str) -> Iterator[bytes]:
        if self.committed is None:
            kind = "error"
            fields = {"error_code": error_code, "committed": False}
        else:
            kind = "commit"
            count, tokens = self.committed
            fields = {"turn_count": count, "generated_tokens": tokens, "finish_reason": "stop"}
        yield _frame(kind, self.operation_id, fields)

    def terminal(self, deadline: float, *, error_code: str = "EXECUTION_FAILED") -> bool:
        """Send control data only, outside the authorization mutex."""
        if not self._headers_written or self._partial or self._terminal_started:
            return False
        self._terminal_started = True
        try:
            if self._coalesce_terminal:
                frames = tuple(self._terminal_frames(error_code))
                payload = b"".join(frames)
                offset = 0
                while offset < len(payload):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    try:
                        sent = self.connection.send(payload[offset:])
                    except BlockingIOError:
                        select([], [self.connection], [], remaining)
                        continue
                    if not sent:
                        return False
                    offset += sent
                    self._bytes_sent += sent
                self._events_sent += len(frames)
                return True
            for frame in self._terminal_frames(error_code):
                offset = 0
                while offset < len(frame):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    try:
                        sent = self.connection.send(frame[offset:])
                    except BlockingIOError:
                        select([], [self.connection], [], remaining)
                        continue
                    if not sent:
                        return False
                    offset += sent
                    self._bytes_sent += sent
                self._events_sent += 1
        except (OSError, ValueError):
            return False
        return True

    def measurements(self) -> dict[str, object]:
        return {
            **self._milestones, "stream_events": self._events_sent, "stream_bytes": self._bytes_sent,
            "stream_total_ms": max(0, time.monotonic() - self.started) * 1000,
        }
