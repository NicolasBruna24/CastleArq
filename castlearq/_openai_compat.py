# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Private loopback Chat Completions adapter for the observed pilot."""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import ceil, floor, isfinite
from types import MappingProxyType
from uuid import uuid4

from . import _generation_diagnostics as diagnostics
from . import api
from ._context_compaction import validate_discardable_turns
from ._observed_chat_stream import (
    MAX_DELTA_BYTES, MAX_TOOL_ARGS_BYTES, MAX_TOOL_ID_CHARS, MAX_TOOL_NAME_CHARS,
    StreamOutput, StreamProtocolError, _finite_float, _unique_object,
)
from ._prolonged_chat import EGRESS, EVIDENCE_SECONDS, MAX_TOKENS as _MAX_PILOT_TOKENS, OPERATION_SECONDS, ProlongedTurnError
from ._resident_context import ResidentContextEstimate
from .chat import (
    ChatContextLimitError, ChatProcessError, ChatTurnInterrupted, ObservedLlamaServerChatSession, StructuredChatTurn,
)
from .execute_model import ExecuteAdmissionDeniedError, ExecutePreparationError
from .execution_preparation import AdmissionDeniedError
from .resolver import ModelArtifactResolutionError
from .runtime_artifact_observer import (
    ChatMessages, OBSERVED_CHAT_DEFAULT_TOKENS, RuntimeObservationError, StructuredChatPayload, _GenerationHTTPDeadline,
)

_LOG = logging.getLogger(__name__)
_HTTP_WINDOW = 5
_RECEIVERS = 4
# Availability budget for background admission. The observer separately retains its load timeout.
_OPENING_WINDOW = 100
_RETIRE_WINDOW = 10
_TOKEN = re.compile(r"[A-Za-z0-9._~+/-]+={0,2}")
_TOOL_NAME = re.compile(rf"[A-Za-z0-9_-]{{1,{MAX_TOOL_NAME_CHARS}}}", re.ASCII)
_TOOL_ID = re.compile(rf"[A-Za-z0-9_-]{{1,{MAX_TOOL_ID_CHARS}}}", re.ASCII)
_FIELDS = frozenset(("model", "messages", "stream", "max_tokens", "max_completion_tokens", "n", "stream_options"))
_TOOL_FIELDS = frozenset(("tools", "tool_choice", "parallel_tool_calls"))
_COMPACTION_FIELD = "castlearq_compaction"
_UNSUPPORTED = frozenset((
    "temperature", "top_p", "stop", "tools", "tool_choice", "parallel_tool_calls", "functions", "function_call",
    "response_format", "reasoning_effort", "store", "modalities", "audio", "seed", "frequency_penalty",
    "presence_penalty", "logprobs", "top_logprobs",
))
MAX_TOOLS = 8
MAX_TOOL_DESC_BYTES = 4 * 1024
MAX_TOOL_SCHEMA_BYTES = 8 * 1024
MAX_TOOLS_TOTAL_BYTES = 24 * 1024
MAX_SCHEMA_DEPTH = 8
MAX_SCHEMA_PROPERTIES = 64
MAX_SCHEMA_NODES = 256
MAX_ENUM_ITEMS = 64
MAX_ANYOF_ALTERNATIVES = 8
MAX_SCHEMA_EVAL_STEPS = 2048
MAX_ARRAY_SCHEMA_ITEMS = 8 * 1024
ALLOWED_SCHEMA_DIALECTS = frozenset(("https://json-schema.org/draft/2020-12/schema",))
MAX_TOOL_RESULT_BYTES = 16 * 1024
_MAX_JSON_BRACKET_DEPTH = 32
_RESERVED_CHAT_DELIMITERS = (
    "<|im_start|>", "<|im_end|>", "<|endoftext|>",
    "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
)
_RESERVED_TOOL_DELIMITERS = (
    *_RESERVED_CHAT_DELIMITERS,
    "<tools>", "</tools>",
    "<tool_call>", "</tool_call>",
    "<function=", "</function>",
    "<parameter=", "</parameter>",
    "<tool_response>", "</tool_response>",
    "<think>", "</think>",
)


@dataclass(frozen=True)
class _Problem:
    status: int
    kind: str
    code: str
    message: str
    param: str | None = None

    def body(self) -> dict[str, object]:
        return {"error": {"message": self.message, "type": self.kind, "param": self.param, "code": self.code}}


_INVALID = _Problem(400, "invalid_request_error", "invalid_request", "Invalid chat request.")
_UNSUPPORTED_PARAM = _Problem(400, "invalid_request_error", "unsupported_parameter", "Unsupported request parameter.")
_BUDGET = _Problem(400, "invalid_request_error", "invalid_token_budget", "Invalid generation budget.")
_CONTEXT = _Problem(400, "invalid_request_error", "context_length_exceeded", "The request exceeds the effective context.", "messages")
_KEY = _Problem(401, "authentication_error", "invalid_api_key", "A valid API key is required.")
_DENIED = _Problem(403, "permission_error", "access_denied", "Access denied.")
_MODEL = _Problem(404, "invalid_request_error", "model_not_found", "Model not found.", "model")
_ROUTE = _Problem(404, "invalid_request_error", "not_found", "Endpoint not found.")
_CANCELLED = _Problem(409, "server_error", "request_cancelled", "The request was cancelled.")
_LARGE = _Problem(413, "invalid_request_error", "request_too_large", "Request body is too large.")
_BUSY = _Problem(429, "rate_limit_error", "server_busy", "The observed runtime is busy.")
_FAILED = _Problem(502, "server_error", "generation_failed", "The observed runtime could not complete the response.")
_UNAVAILABLE = _Problem(503, "server_error", "runtime_unavailable", "The observed runtime is unavailable.")
_TIMEOUT = _Problem(504, "server_error", "request_timeout", "The request deadline expired.")


class _Rejected(Exception):
    def __init__(self, problem: _Problem, param: str | None = None) -> None:
        super().__init__(problem.code)
        self.problem = replace(problem, param=param) if param is not None else problem


def credential_digest(value: str | None) -> bytes:
    if not isinstance(value, str) or not 32 <= len(value) <= 256 or not _TOKEN.fullmatch(value):
        raise api.APIConfigurationError("Set CASTLEARQ_OPENAI_API_KEY to a local Bearer token of 32–256 characters")
    return hashlib.sha256(value.encode("ascii")).digest()


def validate_openai_default_max_tokens(
    value: int, *, ceiling: int = _MAX_PILOT_TOKENS,
) -> int:
    if type(ceiling) is not int or not 1 <= ceiling <= _MAX_PILOT_TOKENS:
        raise ValueError(
            f"OpenAI adapter generation ceiling must be an integer from 1 to {_MAX_PILOT_TOKENS} tokens"
        )
    if type(value) is not int or not 1 <= value <= ceiling:
        raise ValueError(
            f"OpenAI default generation budget must be an integer from 1 to {ceiling} tokens"
        )
    return value


@dataclass(frozen=True)
class _Request:
    model: str
    messages: ChatMessages
    stream: bool
    limit: int
    usage: bool
    discardable_turns: tuple[int, ...] = ()


@dataclass(frozen=True)
class _StructuredRequest:
    model: str
    payload: StructuredChatPayload
    stream: bool
    limit: int
    usage: bool
    discardable_turns: tuple[int, ...] = ()


@dataclass(frozen=True)
class _SchemaNode:
    kind: str
    properties: MappingProxyType[str, _SchemaNode] | None = None
    required: frozenset[str] = frozenset()
    items: _SchemaNode | None = None
    min_items: int | None = None
    max_items: int | None = None
    enum: tuple[object, ...] | None = None
    min_length: int | None = None
    minimum: int | float | None = None
    maximum: int | float | None = None
    exclusive_minimum: int | float | None = None
    any_of: tuple[_SchemaNode, ...] | None = None
    dialect: str | None = None


class _SchemaEvalBudgetExceeded(ValueError):
    """Raised when argument validation exceeds its bounded evaluation budget."""


def _utf8_size(value: str) -> int:
    return len(value.encode("utf-8"))


def _has_delimiter(value: str, delimiters: tuple[str, ...]) -> bool:
    return any(marker in value for marker in delimiters)


def _is_finite_number(value: object) -> bool:
    if type(value) is int:
        return True
    if type(value) is float:
        return isfinite(value)
    return False


def _num_lt(left: int | float, right: int | float) -> bool:
    try:
        return left < right
    except OverflowError:
        return left < 0 if type(left) is int else right > 0


def _num_le(left: int | float, right: int | float) -> bool:
    try:
        return left <= right
    except OverflowError:
        return left < 0 if type(left) is int else right > 0


def _check_bracket_depth(text: str, limit: int) -> None:
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > limit:
                raise ValueError("JSON nesting depth exceeded")
        elif ch in "}]":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced JSON brackets")


def _validate_schema_description(raw: dict[str, object], param: str) -> None:
    if "description" not in raw:
        return
    desc = raw["description"]
    try:
        if not isinstance(desc, str) or _has_delimiter(desc, _RESERVED_TOOL_DELIMITERS):
            raise _Rejected(_INVALID, param)
        _utf8_size(desc)
    except UnicodeEncodeError:
        raise _Rejected(_INVALID, param) from None


def _compile_schema(
    raw: object, param: str, *, depth: int = 1, counter: list[int],
) -> _SchemaNode:
    if depth > MAX_SCHEMA_DEPTH or not isinstance(raw, dict):
        raise _Rejected(_INVALID, param)
    counter[0] += 1
    if counter[0] > MAX_SCHEMA_NODES:
        raise _Rejected(_INVALID, param)
    _validate_schema_description(raw, param)

    dialect: str | None = None
    if "$schema" in raw:
        raw_dialect = raw["$schema"]
        if depth != 1 or type(raw_dialect) is not str or raw_dialect not in ALLOWED_SCHEMA_DIALECTS:
            raise _Rejected(_INVALID, param)
        dialect = raw_dialect

    if "anyOf" in raw:
        if depth == 1 or raw.keys() - {"anyOf", "description"}:
            raise _Rejected(_INVALID, param)
        raw_alts = raw["anyOf"]
        if not isinstance(raw_alts, list) or not 2 <= len(raw_alts) <= MAX_ANYOF_ALTERNATIVES:
            raise _Rejected(_INVALID, param)
        branches: list[_SchemaNode] = []
        for sub in raw_alts:
            branch = _compile_schema(sub, param, depth=depth + 1, counter=counter)
            if branch.kind == "anyOf":
                raise _Rejected(_INVALID, param)
            branches.append(branch)
        return _SchemaNode("anyOf", any_of=tuple(branches))

    kind = raw.get("type")
    if depth == 1 and kind != "object":
        raise _Rejected(_INVALID, param)
    if not isinstance(kind, str) or kind not in {"object", "array", "string", "integer", "number", "boolean", "null"}:
        raise _Rejected(_INVALID, param)

    if kind == "object":
        allowed_obj_keys = {"type", "properties", "required", "additionalProperties", "description"}
        if depth == 1:
            allowed_obj_keys = allowed_obj_keys | {"$schema"}
        if raw.keys() - allowed_obj_keys:
            raise _Rejected(_INVALID, param)
        if "properties" not in raw or "additionalProperties" not in raw:
            raise _Rejected(_INVALID, param)
        ap = raw["additionalProperties"]
        if type(ap) is not bool or ap is not False:
            raise _Rejected(_INVALID, param)
        props = raw["properties"]
        if not isinstance(props, dict) or len(props) > MAX_SCHEMA_PROPERTIES:
            raise _Rejected(_INVALID, param)
        compiled_props: dict[str, _SchemaNode] = {}
        for name, sub in props.items():
            try:
                if (
                    not isinstance(name, str) or not 1 <= len(name) <= MAX_TOOL_NAME_CHARS
                    or any(ch in name for ch in "<>\r\n\x00")
                    or _has_delimiter(name, _RESERVED_TOOL_DELIMITERS)
                ):
                    raise _Rejected(_INVALID, param)
                _utf8_size(name)
            except UnicodeEncodeError:
                raise _Rejected(_INVALID, param) from None
            compiled_props[name] = _compile_schema(sub, param, depth=depth + 1, counter=counter)
        required_keys: frozenset[str] = frozenset()
        if "required" in raw:
            req = raw["required"]
            if (
                not isinstance(req, list) or any(not isinstance(item, str) for item in req)
                or len(set(req)) != len(req) or not (set(req) <= compiled_props.keys())
            ):
                raise _Rejected(_INVALID, param)
            required_keys = frozenset(req)
        return _SchemaNode(
            "object", properties=MappingProxyType(compiled_props), required=required_keys, dialect=dialect,
        )

    if kind == "array":
        if raw.keys() - {"type", "items", "description", "minItems", "maxItems"} or "items" not in raw:
            raise _Rejected(_INVALID, param)
        min_items: int | None = None
        if "minItems" in raw:
            raw_min_items = raw["minItems"]
            if type(raw_min_items) is not int or not 0 <= raw_min_items <= MAX_ENUM_ITEMS:
                raise _Rejected(_INVALID, param)
            min_items = raw_min_items
        max_items: int | None = None
        if "maxItems" in raw:
            raw_max_items = raw["maxItems"]
            if type(raw_max_items) is not int or not 0 <= raw_max_items <= MAX_ARRAY_SCHEMA_ITEMS:
                raise _Rejected(_INVALID, param)
            max_items = raw_max_items
        if min_items is not None and max_items is not None and min_items > max_items:
            raise _Rejected(_INVALID, param)
        return _SchemaNode(
            "array",
            items=_compile_schema(raw["items"], param, depth=depth + 1, counter=counter),
            min_items=min_items,
            max_items=max_items,
        )

    if kind == "null":
        if raw.keys() - {"type", "description"}:
            raise _Rejected(_INVALID, param)
        return _SchemaNode("null")

    allowed_scalar_keys: dict[str, set[str]] = {
        "string": {"type", "description", "enum", "minLength"},
        "integer": {"type", "description", "enum", "minimum", "maximum", "exclusiveMinimum"},
        "number": {"type", "description", "enum", "minimum", "maximum", "exclusiveMinimum"},
        "boolean": {"type", "description", "enum"},
    }
    if raw.keys() - allowed_scalar_keys[kind]:
        raise _Rejected(_INVALID, param)

    min_length: int | None = None
    if "minLength" in raw:
        raw_min_len = raw["minLength"]
        if type(raw_min_len) is not int or not 0 <= raw_min_len <= MAX_TOOL_ARGS_BYTES:
            raise _Rejected(_INVALID, param)
        min_length = raw_min_len

    minimum: int | float | None = None
    if "minimum" in raw:
        raw_min = raw["minimum"]
        if not _is_finite_number(raw_min):
            raise _Rejected(_INVALID, param)
        minimum = raw_min

    maximum: int | float | None = None
    if "maximum" in raw:
        raw_max = raw["maximum"]
        if not _is_finite_number(raw_max):
            raise _Rejected(_INVALID, param)
        maximum = raw_max

    exclusive_minimum: int | float | None = None
    if "exclusiveMinimum" in raw:
        raw_excl_min = raw["exclusiveMinimum"]
        if not _is_finite_number(raw_excl_min):
            raise _Rejected(_INVALID, param)
        exclusive_minimum = raw_excl_min

    if minimum is not None and maximum is not None and _num_lt(maximum, minimum):
        raise _Rejected(_INVALID, param)
    if exclusive_minimum is not None and maximum is not None and _num_le(maximum, exclusive_minimum):
        raise _Rejected(_INVALID, param)
    if kind == "integer":
        int_lows: list[int] = []
        if minimum is not None:
            int_lows.append(minimum if type(minimum) is int else ceil(minimum))
        if exclusive_minimum is not None:
            int_lows.append(
                exclusive_minimum + 1 if type(exclusive_minimum) is int else floor(exclusive_minimum) + 1
            )
        if int_lows and maximum is not None:
            int_high = maximum if type(maximum) is int else floor(maximum)
            if max(int_lows) > int_high:
                raise _Rejected(_INVALID, param)

    base_node = _SchemaNode(
        kind,
        min_length=min_length,
        minimum=minimum,
        maximum=maximum,
        exclusive_minimum=exclusive_minimum,
    )
    if "enum" in raw:
        raw_enum = raw["enum"]
        if not isinstance(raw_enum, list) or not 1 <= len(raw_enum) <= MAX_ENUM_ITEMS:
            raise _Rejected(_INVALID, param)
        for item in raw_enum:
            if kind == "string":
                try:
                    if not isinstance(item, str) or _has_delimiter(item, _RESERVED_TOOL_DELIMITERS):
                        raise _Rejected(_INVALID, param)
                    _utf8_size(item)
                except UnicodeEncodeError:
                    raise _Rejected(_INVALID, param) from None
            elif kind == "integer":
                if type(item) is not int:
                    raise _Rejected(_INVALID, param)
            elif kind == "number":
                if not _is_finite_number(item):
                    raise _Rejected(_INVALID, param)
            elif type(item) is not bool:
                raise _Rejected(_INVALID, param)
            try:
                _validate_instance(item, base_node)
            except ValueError:
                raise _Rejected(_INVALID, param) from None
        if len(set(raw_enum)) != len(raw_enum):
            raise _Rejected(_INVALID, param)
        return replace(base_node, enum=tuple(raw_enum))
    return base_node


def _validate_instance(
    value: object, schema: _SchemaNode, *, depth: int = 1, steps: list[int] | None = None,
) -> None:
    if steps is None:
        steps = [0]
    steps[0] += 1
    if steps[0] > MAX_SCHEMA_EVAL_STEPS:
        raise _SchemaEvalBudgetExceeded("Schema validation step budget exceeded")
    if depth > MAX_SCHEMA_DEPTH:
        raise ValueError("Argument depth exceeded")
    kind = schema.kind
    if kind == "anyOf":
        assert schema.any_of is not None
        for branch in schema.any_of:
            try:
                _validate_instance(value, branch, depth=depth + 1, steps=steps)
                return
            except _SchemaEvalBudgetExceeded:
                raise
            except ValueError:
                continue
        raise ValueError("Argument does not satisfy anyOf")
    if kind == "null":
        if value is not None:
            raise ValueError("Expected JSON null")
        return
    if kind == "object":
        assert schema.properties is not None
        if type(value) is not dict:
            raise ValueError("Expected JSON object")
        if not (schema.required <= value.keys() and value.keys() <= schema.properties.keys()):
            raise ValueError("Object keys do not satisfy schema")
        for key, item in value.items():
            _validate_instance(item, schema.properties[key], depth=depth + 1, steps=steps)
        return
    if kind == "array":
        assert schema.items is not None
        if type(value) is not list or len(value) > MAX_ENUM_ITEMS:
            raise ValueError("Invalid JSON array")
        if schema.min_items is not None and len(value) < schema.min_items:
            raise ValueError("JSON array shorter than minItems")
        if schema.max_items is not None and len(value) > schema.max_items:
            raise ValueError("JSON array longer than maxItems")
        for item in value:
            _validate_instance(item, schema.items, depth=depth + 1, steps=steps)
        return
    if kind == "string":
        if type(value) is not str or _has_delimiter(value, _RESERVED_TOOL_DELIMITERS):
            raise ValueError("Invalid string argument")
        _utf8_size(value)
        if schema.min_length is not None and len(value) < schema.min_length:
            raise ValueError("String shorter than minLength")
        if schema.enum is not None and value not in schema.enum:
            raise ValueError("String argument not in enum")
        return
    if kind == "integer":
        if type(value) is not int:
            raise ValueError("Invalid integer argument")
        if schema.minimum is not None and _num_lt(value, schema.minimum):
            raise ValueError("Integer below minimum")
        if schema.maximum is not None and _num_lt(schema.maximum, value):
            raise ValueError("Integer above maximum")
        if schema.exclusive_minimum is not None and _num_le(value, schema.exclusive_minimum):
            raise ValueError("Integer not above exclusiveMinimum")
        if schema.enum is not None and value not in schema.enum:
            raise ValueError("Integer argument not in enum")
        return
    if kind == "number":
        if not _is_finite_number(value):
            raise ValueError("Invalid number argument")
        if schema.minimum is not None and _num_lt(value, schema.minimum):
            raise ValueError("Number below minimum")
        if schema.maximum is not None and _num_lt(schema.maximum, value):
            raise ValueError("Number above maximum")
        if schema.exclusive_minimum is not None and _num_le(value, schema.exclusive_minimum):
            raise ValueError("Number not above exclusiveMinimum")
        if schema.enum is not None and not any(value == allowed for allowed in schema.enum):
            raise ValueError("Number argument not in enum")
        return
    if type(value) is not bool or (schema.enum is not None and value not in schema.enum):
        raise ValueError("Invalid boolean argument")


def _validate_arguments_json(raw_args: object, schema: _SchemaNode) -> None:
    if not isinstance(raw_args, str):
        raise ValueError("Arguments must be a JSON string")
    if _utf8_size(raw_args) > MAX_TOOL_ARGS_BYTES:
        raise ValueError("Arguments exceed maximum UTF-8 size")
    _check_bracket_depth(raw_args, MAX_SCHEMA_DEPTH)
    parsed = json.loads(
        raw_args, object_pairs_hook=_unique_object, parse_float=_finite_float, parse_constant=_finite_float,
    )
    if type(parsed) is not dict:
        raise ValueError("Root arguments must be a JSON object")
    _validate_instance(parsed, schema, depth=1)


def _parse_tools(raw_tools: object) -> tuple[list[dict[str, object]], dict[str, _SchemaNode], int]:
    if not isinstance(raw_tools, list) or len(raw_tools) > MAX_TOOLS:
        raise _Rejected(_INVALID, "tools")
    if not raw_tools:
        return [], {}, 0
    canonical: list[dict[str, object]] = []
    schemas: dict[str, _SchemaNode] = {}
    for i, entry in enumerate(raw_tools):
        param = f"tools[{i}]"
        if not isinstance(entry, dict) or set(entry) != {"type", "function"} or entry["type"] != "function":
            raise _Rejected(_INVALID, param)
        fn = entry["function"]
        fn_param = f"{param}.function"
        if not isinstance(fn, dict):
            raise _Rejected(_INVALID, fn_param)
        if "strict" in fn:
            raise _Rejected(_UNSUPPORTED_PARAM, f"{fn_param}.strict")
        if fn.keys() - {"name", "description", "parameters"} or "name" not in fn or "parameters" not in fn:
            raise _Rejected(_INVALID, fn_param)
        name = fn["name"]
        if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name) or name in schemas:
            raise _Rejected(_INVALID, f"{fn_param}.name")
        fn_doc: dict[str, object] = {"name": name}
        if "description" in fn:
            desc = fn["description"]
            try:
                if (
                    not isinstance(desc, str) or _utf8_size(desc) > MAX_TOOL_DESC_BYTES
                    or _has_delimiter(desc, _RESERVED_TOOL_DELIMITERS)
                ):
                    raise _Rejected(_INVALID, f"{fn_param}.description")
            except UnicodeEncodeError:
                raise _Rejected(_INVALID, f"{fn_param}.description") from None
            fn_doc["description"] = desc
        params = fn["parameters"]
        schema_param = f"{fn_param}.parameters"
        compiled = _compile_schema(params, schema_param, depth=1, counter=[0])
        try:
            schema_bytes = len(json.dumps(params, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        except (TypeError, ValueError, UnicodeEncodeError):
            raise _Rejected(_INVALID, schema_param) from None
        if schema_bytes > MAX_TOOL_SCHEMA_BYTES:
            raise _Rejected(_INVALID, schema_param)
        fn_doc["parameters"] = params
        canonical.append({"type": "function", "function": fn_doc})
        schemas[name] = compiled
    total_bytes = len(json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if total_bytes > MAX_TOOLS_TOTAL_BYTES:
        raise _Rejected(_INVALID, "tools")
    return canonical, schemas, total_bytes


def _unwrap_text_content(content: object, max_bytes: int, param: str) -> str:
    if isinstance(content, list) and len(content) == 1:
        part = content[0]
        if isinstance(part, dict) and set(part) == {"type", "text"} and part["type"] == "text":
            content = part["text"]
    try:
        if not isinstance(content, str) or not content.strip() or _utf8_size(content) > max_bytes:
            raise _Rejected(_INVALID, param)
    except UnicodeEncodeError:
        raise _Rejected(_INVALID, param) from None
    return content


def _messages(raw: object, max_message_bytes: int) -> ChatMessages:
    if not isinstance(raw, list) or not 1 <= len(raw) <= 2 * ObservedLlamaServerChatSession.max_turns:
        raise _Rejected(_INVALID, "messages")
    messages = []
    system = False
    for i, message in enumerate(raw):
        param = f"messages[{i}]"
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise _Rejected(_INVALID, param)
        role, content = message["role"], message["content"]
        if i == 0 and role == "system":
            system = True
        elif role != ("user" if (i - system) % 2 == 0 else "assistant"):
            raise _Rejected(_INVALID, param)
        content = _unwrap_text_content(content, max_message_bytes, param)
        messages.append({"role": role, "content": content})
    if messages[-1]["role"] != "user":
        raise _Rejected(_INVALID, "messages")
    return tuple(messages)


def _structured_messages(
    raw: object, max_message_bytes: int, schemas: dict[str, _SchemaNode],
) -> list[dict[str, object]]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= 2 * ObservedLlamaServerChatSession.max_turns:
        raise _Rejected(_INVALID, "messages")
    messages: list[dict[str, object]] = []
    expect = "start"
    pending_call_id: str | None = None
    seen_call_ids: set[str] = set()
    tool_result_limit = min(MAX_TOOL_RESULT_BYTES, max_message_bytes)

    for i, message in enumerate(raw):
        param = f"messages[{i}]"
        if not isinstance(message, dict) or "role" not in message:
            raise _Rejected(_INVALID, param)
        role = message["role"]
        if role == "system":
            if expect != "start" or set(message) != {"role", "content"}:
                raise _Rejected(_INVALID, param)
            text = _unwrap_text_content(message["content"], max_message_bytes, param)
            if _has_delimiter(text, _RESERVED_CHAT_DELIMITERS):
                raise _Rejected(_INVALID, param)
            messages.append({"role": "system", "content": text})
            expect = "user_only"
        elif role == "user":
            if expect not in ("start", "user_only") or set(message) != {"role", "content"}:
                raise _Rejected(_INVALID, param)
            text = _unwrap_text_content(message["content"], max_message_bytes, param)
            trimmed = text.strip()
            if _has_delimiter(text, _RESERVED_CHAT_DELIMITERS) or (
                trimmed.startswith("<tool_response>") and trimmed.endswith("</tool_response>")
            ):
                raise _Rejected(_INVALID, param)
            messages.append({"role": "user", "content": text})
            expect = "assistant_only"
        elif role == "assistant":
            if expect != "assistant_only":
                raise _Rejected(_INVALID, param)
            if "tool_calls" in message:
                if message.keys() - {"role", "content", "tool_calls"}:
                    raise _Rejected(_INVALID, param)
                if message.get("content") not in (None, ""):
                    raise _Rejected(_INVALID, param)
                calls = message["tool_calls"]
                if not isinstance(calls, list) or len(calls) != 1:
                    raise _Rejected(_INVALID, f"{param}.tool_calls")
                call = calls[0]
                call_param = f"{param}.tool_calls[0]"
                if not isinstance(call, dict) or set(call) != {"id", "type", "function"} or call["type"] != "function":
                    raise _Rejected(_INVALID, call_param)
                call_id = call["id"]
                if not isinstance(call_id, str) or not _TOOL_ID.fullmatch(call_id) or call_id in seen_call_ids:
                    raise _Rejected(_INVALID, f"{call_param}.id")
                fn = call["function"]
                if not isinstance(fn, dict) or set(fn) != {"name", "arguments"}:
                    raise _Rejected(_INVALID, f"{call_param}.function")
                fn_name = fn["name"]
                if not isinstance(fn_name, str) or not _TOOL_NAME.fullmatch(fn_name) or fn_name not in schemas:
                    raise _Rejected(_INVALID, f"{call_param}.function.name")
                fn_args = fn["arguments"]
                try:
                    _validate_arguments_json(fn_args, schemas[fn_name])
                except (ValueError, UnicodeEncodeError, RecursionError):
                    raise _Rejected(_INVALID, f"{call_param}.function.arguments") from None
                seen_call_ids.add(call_id)
                pending_call_id = call_id
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": fn_args},
                    }],
                })
                expect = "tool_only"
            else:
                if set(message) != {"role", "content"}:
                    raise _Rejected(_INVALID, param)
                text = _unwrap_text_content(message["content"], max_message_bytes, param)
                if _has_delimiter(text, _RESERVED_TOOL_DELIMITERS):
                    raise _Rejected(_INVALID, param)
                messages.append({"role": "assistant", "content": text})
                expect = "user_only"
        elif role == "tool":
            if expect != "tool_only" or pending_call_id is None or set(message) != {"role", "tool_call_id", "content"}:
                raise _Rejected(_INVALID, param)
            tc_id = message["tool_call_id"]
            if not isinstance(tc_id, str) or tc_id != pending_call_id:
                raise _Rejected(_INVALID, f"{param}.tool_call_id")
            content = message["content"]
            try:
                if (
                    not isinstance(content, str) or _utf8_size(content) > tool_result_limit
                    or _has_delimiter(content, _RESERVED_TOOL_DELIMITERS)
                ):
                    raise _Rejected(_INVALID, f"{param}.content")
            except UnicodeEncodeError:
                raise _Rejected(_INVALID, f"{param}.content") from None
            messages.append({"role": "tool", "tool_call_id": tc_id, "content": content})
            pending_call_id = None
            expect = "assistant_only"
        else:
            raise _Rejected(_INVALID, param)

    if pending_call_id is not None or messages[-1]["role"] not in ("user", "tool"):
        raise _Rejected(_INVALID, "messages")
    return messages


def _make_output_validators(
    schemas: MappingProxyType[str, _SchemaNode],
) -> tuple[object, object]:
    def validate_call(name: str, arguments: str) -> None:
        schema = schemas.get(name)
        if schema is None:
            raise StreamProtocolError()
        try:
            _validate_arguments_json(arguments, schema)
        except (ValueError, UnicodeEncodeError, RecursionError):
            raise StreamProtocolError() from None

    def validate_text(text: str) -> None:
        try:
            if not isinstance(text, str) or not text.strip() or _has_delimiter(text, _RESERVED_TOOL_DELIMITERS):
                raise StreamProtocolError()
            _utf8_size(text)
        except UnicodeEncodeError:
            raise StreamProtocolError() from None

    return validate_call, validate_text


def _parse_request(
    raw: bytes, max_tokens: int, max_message_bytes: int, *, allow_tools: bool = False,
    default_max_tokens: int = OBSERVED_CHAT_DEFAULT_TOKENS,
    allow_compaction: bool = False,
) -> _Request | _StructuredRequest:
    validate_openai_default_max_tokens(default_max_tokens, ceiling=max_tokens)
    try:
        decoded = raw.decode("utf-8")
        _check_bracket_depth(decoded, _MAX_JSON_BRACKET_DEPTH)
        body = json.loads(decoded, object_pairs_hook=_unique_object,
                          parse_float=_finite_float, parse_constant=_finite_float)
    except (ValueError, RecursionError):
        raise _Rejected(_INVALID) from None
    if not isinstance(body, dict):
        raise _Rejected(_INVALID)
    allowed_fields = _FIELDS | _TOOL_FIELDS if allow_tools else _FIELDS
    if allow_compaction:
        allowed_fields = allowed_fields | {_COMPACTION_FIELD}
    unknown = body.keys() - allowed_fields
    if unknown:
        safe = next(iter(sorted(unknown & _UNSUPPORTED)), None)
        raise _Rejected(_UNSUPPORTED_PARAM, safe)
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise _Rejected(_INVALID, "model")
    streamed = body.get("stream", False)
    if type(streamed) is not bool:
        raise _Rejected(_INVALID, "stream")
    choices = body.get("n", 1)
    if type(choices) is not int or choices != 1:
        raise _Rejected(_INVALID, "n")
    budgets = body.keys() & {"max_tokens", "max_completion_tokens"}
    if len(budgets) > 1:
        raise _Rejected(_BUDGET)
    budget = next(iter(budgets), None)
    limit = body[budget] if budget is not None else default_max_tokens
    if type(limit) is not int or not 1 <= limit <= max_tokens:
        raise _Rejected(_BUDGET, budget)
    options = body.get("stream_options", {})
    if "stream_options" in body and not streamed:
        raise _Rejected(_INVALID, "stream_options")
    if not isinstance(options, dict) or any(type(v) is not bool for v in options.values()):
        raise _Rejected(_INVALID, "stream_options")
    if options.keys() - {"include_usage", "include_obfuscation"}:
        raise _Rejected(_UNSUPPORTED_PARAM, "stream_options")
    if options.get("include_obfuscation", False):
        raise _Rejected(_UNSUPPORTED_PARAM, "stream_options.include_obfuscation")
    include_usage = options.get("include_usage", False)

    def discardable_turns(messages) -> tuple[int, ...]:
        if _COMPACTION_FIELD not in body:
            return ()
        config = body[_COMPACTION_FIELD]
        if not isinstance(config, dict) or config.keys() != {"discardable_turns"}:
            raise _Rejected(_INVALID, _COMPACTION_FIELD)
        try:
            return validate_discardable_turns(config["discardable_turns"], messages)
        except ValueError:
            raise _Rejected(_INVALID, _COMPACTION_FIELD + ".discardable_turns") from None

    if not allow_tools:
        messages = _messages(body.get("messages"), max_message_bytes)
        return _Request(model, messages, streamed, limit, include_usage, discardable_turns(messages))

    canonical_tools, schemas, definitions_bytes = (
        _parse_tools(body["tools"]) if "tools" in body else ([], {}, 0)
    )
    if "parallel_tool_calls" in body:
        ptc = body["parallel_tool_calls"]
        if not canonical_tools or type(ptc) is not bool or ptc is not False:
            raise _Rejected(_INVALID, "parallel_tool_calls")
    if "tool_choice" not in body:
        effective_choice = "auto" if canonical_tools else None
    else:
        raw_choice = body["tool_choice"]
        if raw_choice == "auto":
            if not canonical_tools:
                raise _Rejected(_INVALID, "tool_choice")
            effective_choice = "auto"
        elif raw_choice == "none":
            effective_choice = "none"
        else:
            raise _Rejected(_INVALID, "tool_choice")

    if not canonical_tools and effective_choice is None:
        messages = _messages(body.get("messages"), max_message_bytes)
        return _Request(model, messages, streamed, limit, include_usage, discardable_turns(messages))

    assert effective_choice in ("auto", "none")
    structured_messages = _structured_messages(body.get("messages"), max_message_bytes, schemas)
    validate_call, validate_text = _make_output_validators(MappingProxyType(schemas))
    payload = StructuredChatPayload.create(
        model=model,
        messages=structured_messages,
        tools=canonical_tools,
        tool_choice=effective_choice,
        definitions_bytes=definitions_bytes,
        validate_call=validate_call,
        validate_text=validate_text,
    )
    return _StructuredRequest(model, payload, streamed, limit, include_usage, discardable_turns(payload.messages))


@dataclass(frozen=True)
class _Reservation:
    opening: api._ObservedOpening
    generation: int


_RESERVED_STATES = {"leased", "running", "sanitizing", "egress"}
_OFFER_STATES = {"ready"} | _RESERVED_STATES


class _RuntimeSlot:
    """Own a single runtime and grant one exclusive reservation at a time."""

    def __init__(self, open_observed, quarantined, quarantine, *, clock=None, resident=False, integrity_check=None):
        self._open_observed = open_observed
        self._integrity_check = integrity_check
        self._quarantined = quarantined
        self._quarantine = quarantine
        self._clock = clock or time.monotonic
        self._cv = threading.Condition()
        self.closing = threading.Event()
        self._state = "preparing"
        self._opening = None
        self._resident = resident
        self._generation = 0
        self._reservation = None
        self._requested = True
        self._leased_at = None
        self._unavailable_at = self._clock()
        self._worker = threading.Thread(target=self._run, name="openai-runtime-owner", daemon=True)

    def start(self):
        self._worker.start()

    def _record(self, phase: str, start: float) -> None:
        _LOG.info("openai_runtime phase=%s elapsed_ms=%.3f", phase, (self._clock() - start) * 1000)

    def _expired(self) -> bool:
        return self._clock() >= self._opening.observed_at + EVIDENCE_SECONDS

    def _integrity_authorized(self) -> bool:
        if self._integrity_check is not None:
            try:
                self._integrity_check()
            except OSError:
                self._quarantine()
                self._cv.notify_all()
                return False
        return True

    def offers_model(self) -> bool:
        return self._offered_opening() is not None

    def offered_context(self) -> int | None:
        opening = self._offered_opening()
        return opening.session.context_tokens if opening is not None else None

    def _offered_opening(self):
        with self._cv:
            if self.closing.is_set() or self._quarantined() or not self._integrity_authorized():
                return None
            if self._state not in _OFFER_STATES or (self._state == "ready" and self._expired()):
                return None
            opening = self._opening
        try:
            opening.verify_offer()
        except (RuntimeObservationError, OSError):
            with self._cv:
                if self._state == "ready" and self._opening is opening:
                    self._quarantine()
                    self._state = "discard"
                    self._cv.notify_all()
            return None
        with self._cv:
            if (self._opening is opening and self._state in _OFFER_STATES and not self.closing.is_set()
                    and not self._quarantined() and self._integrity_authorized()):
                return opening
        return None

    def claim(self):
        with self._cv:
            if self.closing.is_set() or self._quarantined() or not self._integrity_authorized():
                raise _Rejected(_UNAVAILABLE)
            if self._state == "ineligible":
                raise _Rejected(_MODEL)
            if self._state in _RESERVED_STATES:
                raise _Rejected(_BUSY)
            if self._state == "ready" and not self._expired():
                self._state = "leased"
                self._leased_at = self._unavailable_at = self._clock()
                self._record("reserved", self._leased_at)
                self._generation += 1
                self._reservation = _Reservation(self._opening, self._generation)
                self._cv.notify_all()
                return self._reservation
            if self._state == "idle" or (self._state == "ready" and self._expired()):
                self._requested = True
                self._cv.notify_all()
            raise _Rejected(_UNAVAILABLE)

    def starts_turn(self, reservation: _Reservation) -> None:
        with self._cv:
            if self._reservation is not reservation or self._state != "leased" or self.closing.is_set():
                raise ChatTurnInterrupted("The turn was interrupted")
            self._state = "running"

    def has_authority(self, reservation: _Reservation) -> bool:
        with self._cv:
            return (self._reservation is reservation and not self.closing.is_set()
                    and not self._quarantined() and self._state in _RESERVED_STATES
                    and self._integrity_authorized())

    def sanitize(self, reservation: _Reservation, check, end: float) -> None:
        began = self._clock()
        with self._cv:
            if self._reservation is not reservation or self._state != "running" or self.closing.is_set():
                raise RuntimeObservationError("Resident reservation no longer owns its runtime")
            self._state = "sanitizing"
        try:
            assert reservation.opening.sanitize is not None
            reservation.opening.sanitize(check, end)
            with self._cv:
                if self._reservation is not reservation or self._state != "sanitizing":
                    raise RuntimeObservationError("Resident sanitation lost its reservation")
                self._state = "egress"
            self._record("sanitized", began)
        except BaseException:
            self._record("sanitation_failed", began)
            raise

    def release(self, reservation: _Reservation, session, *, delivered: bool = False) -> None:
        retired = session is not None and session.retired
        reusable = delivered and session is not None and session.sanitized
        with self._cv:
            if self._reservation is not reservation:
                return
            self._reservation = None
            if not self._resident and retired:
                self._record("retired", self._leased_at)
                self._opening = None
                self._state = "idle"
                self._requested = True
            elif not self._resident:
                self._quarantine()
                self._state = "discard"
            elif (reusable and self._state == "egress"
                  and not self.closing.is_set() and not self._quarantined()):
                self._state = "reoffer"
                self._record("reused", self._leased_at)
            else:
                self._state = "discard"
                self._requested = True
                self._record("fallback", self._leased_at)
            self._cv.notify_all()

    def _prepare(self, previous=None) -> None:
        began = self._clock()
        opening = previous
        state = "unavailable"
        end = began + _OPENING_WINDOW

        def check() -> None:
            if self.closing.is_set() or self._quarantined() or self._clock() >= end:
                raise RuntimeObservationError("Observed opening expired or is closing")

        def expire() -> None:
            with self._cv:
                if self._state in {"preparing", "reoffering"}:
                    self._quarantine()
                    self._record("preparation_expired", began)

        budget = threading.Timer(_OPENING_WINDOW, expire)
        budget.daemon = True
        budget.start()
        try:
            check()
            if previous is None:
                opening = self._open_observed(check)
            else:
                assert previous.reoffer is not None
                opening = replace(previous, observed_at=previous.reoffer(check, end))
            check()
            if opening.verify_offer is None:
                raise RuntimeObservationError("Observed opening has no profile verification")
            if self._resident and not (opening.new_resident_session and opening.sanitize and opening.reoffer):
                raise RuntimeObservationError("Observed opening has no resident controls")
            opening.verify_offer()
            check()
            state = "ready"
        except api._ObservedOpenError as error:
            if error.status in (403, 404, 422):
                state = "ineligible"
        except Exception:
            if previous is None and opening is not None and not self.closing.is_set():
                self._quarantine()
        finally:
            budget.cancel()
            budget.join()
        with self._cv:
            if previous is not None and self._state != "reoffering":
                # Shutdown already took this opening for retirement.
                return
            if opening is not None and (
                self.closing.is_set() or self._quarantined() or self._clock() >= began + _OPENING_WINDOW
                or state != "ready" or not self._integrity_authorized()
            ):
                state = "discard"
            phase = "preparation_failed"
            if state == "ready":
                phase = "prepared" if previous is None else "reoffer_verified"
            elif previous is not None:
                self._requested = True
            self._record(phase, began)
            self._opening = opening
            self._state = state
            if state == "ready":
                self._record("available", self._unavailable_at)
            self._cv.notify_all()

    def _dispose(self, opening) -> bool:
        began = self._clock()
        try:
            opening.session.close()
        except Exception:
            self._quarantine()
            self._record("retirement_failed", began)
            return False
        self._record("retired_unused", began)
        return True

    def _finish_disposal(self, opening) -> None:
        closed = self._dispose(opening)
        with self._cv:
            if closed:
                self._opening = None
            self._state = "idle" if closed else "quarantined"
            self._cv.notify_all()

    def _run(self) -> None:
        while True:
            previous = None
            with self._cv:
                if self._state in _RESERVED_STATES:
                    self._cv.wait()
                    continue
                stopping = self.closing.is_set()
                if self._state in {"disposing", "quarantined"}:
                    return
                if self._state == "reoffer" and not stopping and not self._quarantined():
                    previous = self._opening
                    self._state = "reoffering"
                    opening = None
                elif self._opening is not None:
                    if (self._state == "ready" and not stopping and not self._expired()
                        and self._integrity_authorized()
                    ):
                        wait = max(0, self._opening.observed_at + EVIDENCE_SECONDS - self._clock())
                        self._cv.wait(min(wait, 0.25) if self._integrity_check is not None else wait)
                        continue
                    opening = self._opening
                    self._state = "disposing"
                    self._unavailable_at = self._clock()
                elif not stopping and self._requested and not self._quarantined():
                    self._requested = False
                    self._state = "preparing"
                    opening = None
                elif stopping:
                    return
                else:
                    self._cv.wait()
                    continue
            if opening is None:
                self._prepare(previous)
            else:
                self._finish_disposal(opening)

    def begin_shutdown(self) -> None:
        with self._cv:
            self.closing.set()
            self._cv.notify_all()

    def finish_shutdown(self) -> None:
        end = time.monotonic() + _RETIRE_WINDOW
        with self._cv:
            opening = None
            if self._state == "reoffering":
                # Revalidation can be blocked while the sanitized runtime is idle.
                # Claim retirement before waiting for the verifier to leave.
                opening = self._opening
                self._state = "disposing"
        if opening is not None:
            self._finish_disposal(opening)
        if self._worker.ident is not None:
            self._worker.join(max(0, end - time.monotonic()))
        if self._worker.is_alive() or self._quarantined():
            self._quarantine()
            raise RuntimeObservationError("OpenAI adapter runtime shutdown was not confirmed")


def _operation_problem(error: Exception) -> _Problem | None:
    if isinstance(error, ChatContextLimitError):
        return _CONTEXT
    if isinstance(error, ChatTurnInterrupted):
        return _CANCELLED
    if isinstance(error, (ExecuteAdmissionDeniedError, AdmissionDeniedError,
                          ExecutePreparationError, ModelArtifactResolutionError)):
        return _DENIED
    if isinstance(error, ProlongedTurnError):
        if error.reason == "client_disconnected":
            return None
        if error.reason in {"verification_failed", "authorization_expired", "renewal_failed"}:
            return _DENIED
        if error.reason in {"count_timeout", "generation_timeout", "operation_timeout"}:
            return _TIMEOUT
        if error.reason in {"cleanup_unconfirmed", "workers_quarantined"}:
            return _UNAVAILABLE
    if isinstance(error, TimeoutError):
        return _TIMEOUT
    return _FAILED


@dataclass(frozen=True)
class _Completion:
    id: str
    model: str
    created: int

    def envelope(self, kind: str, choices: list[dict[str, object]]) -> dict[str, object]:
        return {"id": self.id, "object": kind, "created": self.created, "model": self.model, "choices": choices}


def _usage(turn) -> dict[str, int]:
    metrics = turn.metrics
    assert metrics is not None and metrics.input_tokens is not None and metrics.generated_tokens is not None
    return {"prompt_tokens": metrics.input_tokens, "completion_tokens": metrics.generated_tokens,
            "total_tokens": metrics.input_tokens + metrics.generated_tokens}


def _sse(data: dict[str, object]) -> bytes:
    return b"data: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n\n"


class _ChatStream(StreamOutput):
    def __init__(self, connection, operation_id: str, started: float, envelope: _Completion, include_usage: bool):
        super().__init__(connection, operation_id, started)
        self.envelope = envelope
        self.include_usage = include_usage
        self.result = None
        self.problem = _FAILED

    def _chunk(self, delta: dict[str, object], finish: str | None = None) -> bytes:
        chunk = self.envelope.envelope("chat.completion.chunk", [
            {"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None},
        ])
        if self.include_usage:
            chunk["usage"] = None
        if finish is not None and self.result is not None and self.result.context_compaction is not None:
            chunk[_COMPACTION_FIELD] = self.result.context_compaction.to_dict()
        return _sse(chunk)

    def _start_frame(self) -> bytes:
        return self._chunk({"role": "assistant"})

    def _delta_frame(self, text: str) -> bytes:
        return self._chunk({"content": text})

    def _terminal_frames(self, error_code: str):
        if self.result is None or self.committed is None:
            yield _sse(self.problem.body())
            return
        usage = _usage(self.result)
        yield self._chunk({}, "stop")
        if self.include_usage:
            chunk = self.envelope.envelope("chat.completion.chunk", [])
            chunk["usage"] = usage
            yield _sse(chunk)
        yield b"data: [DONE]\n\n"


def _utf8_pieces(text: str):
    data = text.encode("utf-8")
    start = 0
    while start < len(data):
        end = min(start + MAX_DELTA_BYTES, len(data))
        while end < len(data) and data[end] & 0xc0 == 0x80:
            end -= 1
        yield data[start:end].decode("utf-8")
        start = end


class _StructuredChatStream(_ChatStream):
    def __init__(self, connection, operation_id: str, started: float, envelope: _Completion, include_usage: bool):
        super().__init__(connection, operation_id, started, envelope, include_usage)
        self._coalesce_terminal = True

    def _terminal_frames(self, error_code: str):
        if not isinstance(self.result, StructuredChatTurn) or self.committed is None:
            yield _sse(self.problem.body())
            return
        usage = _usage(self.result)
        if self.result.finish_reason == "tool_calls":
            call = self.result.tool_calls[0]
            yield self._chunk({
                "tool_calls": [{
                    "index": 0,
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }],
            })
            yield self._chunk({}, "tool_calls")
        else:
            assert self.result.assistant is not None
            for piece in _utf8_pieces(self.result.assistant):
                yield self._chunk({"content": piece})
            yield self._chunk({}, "stop")
        if self.include_usage:
            chunk = self.envelope.envelope("chat.completion.chunk", [])
            chunk["usage"] = usage
            yield _sse(chunk)
        yield b"data: [DONE]\n\n"


def _completion_choice(turn) -> dict[str, object]:
    if isinstance(turn, StructuredChatTurn) and turn.finish_reason == "tool_calls":
        call = turn.tool_calls[0]
        return {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }],
            },
            "finish_reason": "tool_calls",
            "logprobs": None,
        }
    return {
        "index": 0,
        "message": {"role": "assistant", "content": turn.assistant},
        "finish_reason": "stop",
        "logprobs": None,
    }


def _make_handler(
    slot, key_digest: bytes, model: str, max_tokens: int, message_bytes: int, *, allow_tools: bool = False,
    default_max_tokens: int = OBSERVED_CHAT_DEFAULT_TOKENS,
    context_estimate: ResidentContextEstimate | None = None,
    allow_compaction: bool = False,
):
    effective_default = validate_openai_default_max_tokens(default_max_tokens, ceiling=max_tokens)
    created = int(time.time())

    class OpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def handle_one_request(self):
            self._header_window = _GenerationHTTPDeadline(_HTTP_WINDOW)
            try:
                self.connection.settimeout(self._header_window.remaining())
                self._header_window.arm(self.connection)
                super().handle_one_request()
            finally:
                self._header_window.close()

        def parse_request(self):
            accepted = super().parse_request()
            if accepted:
                self._header_window.finish()
                self._header_window.close()
            return accepted

        def send_error(self, code, message=None, explain=None):
            self._problem(_ROUTE if code == 501 else _INVALID)

        def _json(self, status, body, *, deadline=None, measure=None):
            self.close_connection = True
            end = time.monotonic() + EGRESS
            response = _GenerationHTTPDeadline(EGRESS, ends_at=end if deadline is None else min(end, deadline))
            payload = api._json_bytes(body)
            try:
                self.connection.settimeout(response.remaining())
                response.arm(self.connection)
                self.send_response(status)
                self.send_header("Content-Type", api._JSON_CONTENT_TYPE)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                if status == 401:
                    self.send_header("WWW-Authenticate", "Bearer")
                self.end_headers()
                if measure is not None:
                    measure("headers_ms", time.monotonic())
                self.wfile.write(payload)
                response.finish()
                return True
            except OSError:
                return False
            finally:
                response.close()

        def _problem(self, problem, *, deadline=None):
            self._json(problem.status, problem.body(), deadline=deadline)

        def _authenticate(self):
            if not api._local_stream_client(self.server.server_address, self.client_address, self.headers):
                raise _Rejected(_DENIED)
            auth = self.headers.get_all("Authorization", [])
            if len(auth) != 1:
                raise _Rejected(_KEY)
            scheme, _, value = auth[0].partition(" ")
            if (scheme.lower() != "bearer" or not 32 <= len(value) <= 256 or not _TOKEN.fullmatch(value)
                    or not hmac.compare_digest(hashlib.sha256(value.encode("ascii")).digest(), key_digest)):
                raise _Rejected(_KEY)
            if self.headers.get_all("Transfer-Encoding") or self.headers.get_all("Expect"):
                raise _Rejected(_INVALID)

        def _length(self):
            headers = self.headers.get_all("Content-Length", [])
            if not headers:
                return 0
            if len(headers) != 1 or not re.fullmatch(r"[0-9]+", headers[0]):
                raise _Rejected(_INVALID)
            digits = headers[0].lstrip("0")
            if len(digits) > len(str(api.MAX_REQUEST_BODY_BYTES)):
                raise _Rejected(_LARGE)
            size = int(digits or "0")
            if size > api.MAX_REQUEST_BODY_BYTES:
                raise _Rejected(_LARGE)
            return size

        def do_GET(self):
            try:
                self._authenticate()
                if self.path != "/v1/models":
                    raise _Rejected(_ROUTE)
                if self._length():
                    raise _Rejected(_INVALID)
                model_info = {"id": model, "object": "model", "created": created, "owned_by": "castlearq"}
                if context_estimate is None:
                    data = [model_info] if slot.offers_model() else []
                else:
                    effective = slot.offered_context()
                    data = []
                    if effective == context_estimate.recommended_tokens:
                        model_info["castlearq_context"] = context_estimate.confirmed(effective, max_tokens)
                        data.append(model_info)
                self._json(200, {"object": "list", "data": data})
            except _Rejected as error:
                self._problem(error.problem)

        def do_POST(self):
            try:
                self._authenticate()
                if self.path != "/v1/chat/completions":
                    raise _Rejected(_ROUTE)
                media = self.headers.get_all("Content-Type", [])
                encodings = self.headers.get_all("Content-Encoding", [])
                if len(media) != 1 or media[0].split(";", 1)[0].strip().lower() != "application/json":
                    raise _Rejected(_INVALID)
                if encodings not in ([], ["identity"]):
                    raise _Rejected(_INVALID)
                try:
                    raw = api._read_bounded_body(self.connection, self.rfile, self._length(), time.monotonic() + _HTTP_WINDOW)
                except OSError:
                    raise _Rejected(_INVALID) from None
                request = _parse_request(
                    raw, max_tokens, message_bytes, allow_tools=allow_tools,
                    default_max_tokens=effective_default, allow_compaction=allow_compaction,
                )
                if request.model != model:
                    raise _Rejected(_MODEL)
                self._complete(request)
            except _Rejected as error:
                self._problem(error.problem)

        def _complete(self, request: _Request | _StructuredRequest):
            started = time.monotonic()
            deadline = started + OPERATION_SECONDS
            structured = isinstance(request, _StructuredRequest)

            def disconnected():
                return api._pilot_socket_disconnected(self.connection)

            if disconnected():
                return
            reservation = slot.claim()
            opening = reservation.opening
            output = None
            session = None
            delivered = False
            timing = {}
            problem = None
            turn = None

            def mark(name, now):
                timing[name] = max(0, now - started) * 1000

            try:
                with diagnostics.attempt("chat"):
                    try:
                        slot.starts_turn(reservation)
                        session = opening.session
                        if opening.new_resident_session is not None:
                            session = opening.new_resident_session(
                                lambda check, end: slot.sanitize(reservation, check, end),
                            )
                        op_id = str(uuid4())
                        envelope = _Completion("chatcmpl-" + uuid4().hex, request.model, int(time.time()))
                        if request.stream:
                            self.connection.setblocking(False)
                            stream_cls = _StructuredChatStream if structured else _ChatStream
                            output = stream_cls(self.connection, op_id, started, envelope, request.usage)
                        mark("turn_ms", time.monotonic())
                        if structured:
                            turn = session.send_structured(
                                request.payload,
                                operation_id=op_id, max_tokens=request.limit, started=started,
                                disconnected=disconnected, _closing=lambda: not slot.has_authority(reservation),
                                _stream=output, _measure=mark, _discardable_turns=request.discardable_turns,
                            )
                        else:
                            turn = session.send(
                                request.messages[-1]["content"], _messages=request.messages,
                                operation_id=op_id, max_tokens=request.limit, started=started,
                                disconnected=disconnected, _closing=lambda: not slot.has_authority(reservation),
                                _stream=output, _measure=mark, _discardable_turns=request.discardable_turns,
                            )
                        if not (session.retired or session.sanitized):
                            turn, problem = None, _UNAVAILABLE
                        elif session.sanitized and not slot.has_authority(reservation):
                            turn, problem = None, _UNAVAILABLE
                    except Exception as error:
                        problem = _operation_problem(error)
                    if disconnected() or (turn is None and problem is None):
                        return
                    if turn is not None and slot._integrity_check is not None and not slot.has_authority(reservation):
                        turn, problem = None, _UNAVAILABLE
                    if output is not None and output.started_response:
                        output.result = turn
                        output.problem = problem or _FAILED
                        delivered = output.terminal(min(deadline, time.monotonic() + EGRESS)) and turn is not None
                    elif problem is not None:
                        self._problem(problem, deadline=deadline)
                    else:
                        body = envelope.envelope("chat.completion", [_completion_choice(turn)])
                        body["usage"] = _usage(turn)
                        if turn.context_compaction is not None:
                            body[_COMPACTION_FIELD] = turn.context_compaction.to_dict()
                        delivered = self._json(200, body, deadline=deadline, measure=mark)
            finally:
                slot.release(reservation, session, delivered=delivered)
                if output is not None:
                    timing.update(output.measurements())
                mark("total_ms", time.monotonic())
                _LOG.info("openai_turn metrics=%s", timing)

    return OpenAIHandler


class OpenAIServer(ThreadingHTTPServer):
    """A dedicated listener with bounded HTTP receivers and one runtime owner."""

    daemon_threads = False
    allow_reuse_address = True
    request_queue_size = _RECEIVERS

    def __init__(
        self, address, *, slot, key_digest, model, max_tokens, message_bytes, allow_tools: bool = False,
        default_max_tokens: int | None = None,
        context_estimate: ResidentContextEstimate | None = None,
        allow_compaction: bool = False,
    ):
        self._slot = None
        self.context_estimate = context_estimate
        self._close_lock = threading.Lock()
        self._receivers = threading.BoundedSemaphore(_RECEIVERS)
        resolved_default = OBSERVED_CHAT_DEFAULT_TOKENS if default_max_tokens is None else default_max_tokens
        try:
            validate_openai_default_max_tokens(resolved_default, ceiling=max_tokens)
        except ValueError as error:
            raise api.APIConfigurationError(str(error)) from error
        handler = _make_handler(
            slot, key_digest, model, max_tokens, message_bytes, allow_tools=allow_tools,
            default_max_tokens=resolved_default,
            context_estimate=context_estimate, allow_compaction=allow_compaction,
        )
        super().__init__(address, handler)
        self._slot = slot

    def serve_forever(self, poll_interval=0.5):
        # The CLI installs its shutdown hooks before any runtime can start.
        self._slot.start()
        return super().serve_forever(poll_interval)

    def process_request(self, request, client_address):
        if not self._receivers.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._receivers.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._receivers.release()

    def handle_error(self, request, client_address):
        _LOG.warning("openai_http_handler_failed")

    def server_close(self):
        with self._close_lock:
            if self._slot is not None:
                self._slot.begin_shutdown()
            try:
                super().server_close()
            finally:
                if self._slot is not None:
                    self._slot.finish_shutdown()
                    self._slot = None
