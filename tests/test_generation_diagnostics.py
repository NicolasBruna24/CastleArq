"""Observed GGUF diagnostics exercised through both API handlers with fake runtimes."""

from contextvars import copy_context
import http.client
import json
import logging
import socket
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from castlearq import _generation_diagnostics as diagnostics, api, chat
from castlearq import runtime_artifact_observer as observation
from tests import test_llama_server_load_observer as simulated

LOGGER = diagnostics.__name__
PROMPT = "SYNTHETIC_DIAGNOSTIC_PROMPT"
HISTORY = "SYNTHETIC_DIAGNOSTIC_HISTORY"
VISIBLE = "SYNTHETIC_DIAGNOSTIC_VISIBLE"
REASONING = "SYNTHETIC_DIAGNOSTIC_REASONING"
EXCEPTION = "SYNTHETIC_DIAGNOSTIC_EXCEPTION"
REMOTE = "SYNTHETIC_DIAGNOSTIC_REMOTE"
MARKERS = (PROMPT, HISTORY, VISIBLE, REASONING, EXCEPTION, REMOTE)


def events(caplog):
    return [
        json.loads(record.getMessage().removeprefix("observed_generation "))
        for record in caplog.records if record.name == LOGGER
    ]


@pytest.fixture
def runtime(request, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    fixture = simulated.LlamaServerLoadObserverTests()
    request.addfinalizer(fixture.doCleanups)
    fixture.setUp()
    return fixture


def completion(output=VISIBLE, count=16, *, finish="stop", usage=True):
    payload = {
        "choices": [{"message": {"content": output, "reasoning_content": REASONING}, "finish_reason": finish}],
        "ignored_remote_field": REMOTE,
    }
    if usage:
        payload["usage"] = {"completion_tokens": count}
    return payload


def open_chat(runtime, **options):
    handler, registry, _ = runtime.persistent_fixture(**options)
    handler._handle_chat_create()
    status, body = handler._send_json.call_args.args
    assert status == 201, body
    sid = body["session_id"]
    return handler, sid, registry.get(sid).session


def exchange(runtime, route, response, *, expected_replies=1):
    if route == "run":
        reply, _ = runtime.run_http_fixture(
            response, template="template", prompt=PROMPT, expected_replies=expected_replies,
        )
        return reply, runtime.run_handler, None
    handler, sid, session = open_chat(runtime)
    runtime.http.return_value.getresponse.side_effect = (runtime.response(200, {"input_tokens": 32}), response)
    handler._read_json_body.return_value = {"prompt": PROMPT, "max_tokens": 16}
    handler._handle_chat_turn(sid)
    return handler._send_json.call_args.args, handler, session


@pytest.mark.parametrize("route", ["run", "chat"])
@pytest.mark.parametrize(("payload", "reason", "run_ok", "chat_ok"), [
    (completion(), None, True, True),
    (completion(finish="length"), None, True, True),
    (completion(output=None), "visible_text_missing", False, False),
    (completion(output="  "), "visible_text_missing", False, False),
    (completion(usage=False), "token_count_missing", False, True),
    (completion(count=True), "token_count_invalid", False, True),
    (completion(count="16"), "token_count_invalid", False, True),
    (completion(count=0), "token_count_invalid", False, True),
    (completion(count=-4), "token_count_invalid", False, True),
    (completion(count=17), "token_count_over_budget", False, False),
    ([], "response_shape_invalid", False, False),
    ({"choices": [{"message": []}]}, "response_shape_invalid", False, False),
], ids=[
    "stop", "length", "reasoning-only", "empty", "missing-count", "bool-count",
    "string-count", "zero-count", "negative-count", "over-budget", "top-level-shape", "message-shape",
])
def test_observed_response(runtime, caplog, route, payload, reason, run_ok, chat_ok):
    (status, body), handler, session = exchange(runtime, route, runtime.response(200, payload))
    accepted = run_ok if route == "run" else chat_ok
    assert status == (200 if accepted else 503), body
    records = events(caplog)
    primary, *cleanup = records
    assert primary["route"] == route
    assert primary.get("reason") == reason
    assert primary["outcome"] == ("accepted" if reason is None else "tolerated" if accepted else "failure")
    assert primary["max_tokens"] == 16
    assert len({event["attempt_id"] for event in records}) == 1
    if primary["phase"] == "response":
        message = payload["choices"][0]["message"]
        assert primary["reasoning_present"] == isinstance(message, dict)
        assert primary["visible_text_present"] == (isinstance(message, dict) and message["content"] == VISIBLE)
    if reason is None:
        assert primary["token_count"] == 16
        assert primary["finish_reason"] == payload["choices"][0]["finish_reason"]
        assert body["runtime_metrics"]["generated_tokens"] == 16
    else:
        assert "token_count" not in primary or reason == "visible_text_missing"
        if accepted:
            assert "runtime_metrics" not in body
        else:
            assert body["error_code"] == "EXECUTION_FAILED"
            assert all(marker not in json.dumps(body) for marker in MARKERS)
    if route == "chat":
        assert session.state.value == ("ready" if accepted else "failed")
        assert len(session.turns) == int(accepted)
        if accepted:
            assert body["turn_count"] == 1
            assert session.turns[0].assistant == VISIBLE
            assert runtime.process.poll() is None
    if route == "run" or not accepted:
        assert [event["cleanup_result"] for event in cleanup] == ["succeeded"]
        runtime.assert_stopped()
    else:
        assert cleanup == []
    logs = caplog.text + str(handler.log_error.call_args_list) + str(handler.log_message.call_args_list)
    assert all(marker not in logs for marker in MARKERS)


@pytest.mark.parametrize("route", ["run", "chat"])
@pytest.mark.parametrize(("case", "reason", "status"), [
    ("json", "response_decode_error", 503),
    ("decode", "response_decode_error", 503),
    ("protocol", "response_decode_error", 503),
    ("timeout", "generation_timeout", 503),
    ("http", "runtime_http_error", 503),
    ("disconnect", "runtime_disconnected", 503),
    ("exit", "runtime_disconnected", 503),
    ("verification", "verification_failed", 503),
    ("internal", "internal_error", 500),
    ("cleanup", "runtime_http_error", 503),
])
def test_observed_failure(runtime, caplog, route, case, reason, status):
    response = {
        "json": mock.Mock(status=200, read=mock.Mock(return_value=b'{"broken":')),
        "decode": mock.Mock(status=200, read=mock.Mock(return_value=b"\xff")),
        "protocol": http.client.BadStatusLine(EXCEPTION),
        "timeout": TimeoutError(EXCEPTION),
        "http": runtime.response(502, {"error": {"message": REMOTE}}),
        "disconnect": http.client.RemoteDisconnected(EXCEPTION),
        "exit": runtime.response(200, {}),
        "verification": runtime.response(200, {}),
        "internal": RuntimeError(EXCEPTION),
        "cleanup": runtime.response(502, {"error": {"message": REMOTE}}),
    }[case]
    expected_replies = 1
    if case == "exit":
        def read(_size):
            runtime.process.returncode = 7
            runtime.set_listener()
            raise ConnectionResetError(EXCEPTION)

        response.read.side_effect = read
        runtime.assert_stopped = lambda: (
            runtime.process.wait.assert_not_called(), observation.os.killpg.assert_not_called(),
        )
    elif case == "verification":
        def read(_size):
            runtime.set_listener("99")
            return b"{}"

        response.read.side_effect = read
    elif case == "cleanup":
        stop = observation._stop_server

        def fail_after_stop(process):
            stop(process)
            raise observation.RuntimeObservationError(EXCEPTION)

        patcher = mock.patch.object(observation, "_stop_server", side_effect=fail_after_stop)
        if route == "run":
            expected_replies = 2
    with patcher if case == "cleanup" else mock.patch.object(observation, "_stop_server", wraps=observation._stop_server):
        (actual_status, body), handler, session = exchange(
            runtime, route, response, expected_replies=expected_replies,
        )
    assert actual_status == status
    assert body["error_code"] == ("INTERNAL_ERROR" if status == 500 else "EXECUTION_FAILED")
    assert "runtime_metrics" not in body
    records = events(caplog)
    primary, *subsequent = records
    assert primary["reason"] == reason
    assert primary["outcome"] == "failure"
    assert len({event["attempt_id"] for event in records}) == 1
    if case in ("http", "cleanup"):
        assert primary["http_status"] == 502
        if route == "run":
            assert body["error"] == "Observed llama-server returned HTTP 502"
    if case == "timeout":
        assert primary["timeout_seconds"] == 45.0
        if route == "run":
            assert body["error"] == "Observed llama-server timed out"
    if case == "exit":
        exit_event = subsequent.pop(0)
        assert exit_event["reason"] == "runtime_exited"
        assert exit_event["exit_code"] == 7
    else:
        assert all("exit_code" not in event for event in records)
    if case == "cleanup":
        assert subsequent[-1]["reason"] == "cleanup_failed"
        assert subsequent[-1]["cleanup_result"] == "failed"
        if route == "run":
            assert [call.args[0] for call in handler._send_json.call_args_list] == [503, 500]
    else:
        assert subsequent[-1]["cleanup_result"] == "succeeded"
    runtime.assert_stopped()
    if session is not None:
        assert session.state.value == "failed"
        assert session.turns == ()
    logs = caplog.text + str(handler.log_error.call_args_list) + str(handler.log_message.call_args_list)
    assert all(marker not in logs and marker not in json.dumps(body) for marker in MARKERS)


@pytest.mark.parametrize(("response", "reason", "status"), [
    (TimeoutError(EXCEPTION), "count_timeout", 503),
    ({}, "token_count_missing", 503),
    ({"input_tokens": True}, "token_count_invalid", 503),
    ({"input_tokens": 1000}, "context_exceeded", 422),
    ({"error": {"type": "exceed_context_size_error", "message": REMOTE}}, "context_exceeded", 422),
])
def test_observed_chat_count(runtime, caplog, response, reason, status):
    handler, sid, session = open_chat(runtime)
    if isinstance(response, dict):
        response = runtime.response(400 if "error" in response else 200, response)
    runtime.http.return_value.getresponse.side_effect = (response,)
    handler._read_json_body.return_value = {"prompt": PROMPT}
    handler._handle_chat_turn(sid)
    assert handler._send_json.call_args.args[0] == status
    assert session.turns == ()
    assert session.state.value == ("ready" if status == 422 else "failed")
    assert events(caplog)[0]["reason"] == reason
    assert events(caplog)[0]["phase"] == "count"
    if status == 422:
        assert handler._send_json.call_args.args[1]["error_code"] == "CHAT_CONTEXT_EXCEEDED"
        assert events(caplog)[0]["outcome"] == "rejected"
        assert len(events(caplog)) == 1
        assert runtime.process.poll() is None
    else:
        assert events(caplog)[0]["timeout_seconds"] == 5.0
        runtime.assert_stopped()
    requests = runtime.http.return_value.request.call_args_list
    assert [call.args[1] for call in requests if call.args[0] == "POST"] == [
        "/v1/chat/completions/input_tokens",
    ]


def test_observed_chat_history_and_log_privacy(runtime, caplog):
    handler, sid, session = open_chat(runtime)
    count = runtime.response(200, {"input_tokens": 32})
    runtime.http.return_value.getresponse.side_effect = (
        count, runtime.response(200, completion(output=HISTORY)), count,
        runtime.response(200, completion(count=17, finish=REMOTE)),
    )
    handler._read_json_body.return_value = {"prompt": PROMPT, "max_tokens": 16}
    handler._handle_chat_turn(sid)
    assert handler._send_json.call_args.args[0] == 200
    handler._handle_chat_turn(sid)
    status, body = handler._send_json.call_args.args
    assert status == 503
    assert session.state.value == "failed"
    assert len(session.turns) == 1
    assert session.turns[0].assistant == HISTORY
    submitted = json.loads(runtime.http.return_value.request.call_args.kwargs["body"])
    assert submitted["messages"][1] == {"role": "assistant", "content": HISTORY}
    first, rejected, cleanup = events(caplog)
    assert rejected["reason"] == "token_count_over_budget"
    assert "finish_reason" not in rejected
    assert first["attempt_id"] != rejected["attempt_id"] == cleanup["attempt_id"]
    logs = caplog.text + str(handler.log_error.call_args_list) + str(handler.log_message.call_args_list)
    assert sid not in caplog.text
    assert all(marker not in logs and marker not in json.dumps(body) for marker in MARKERS)
    runtime.assert_stopped()


def test_observed_chat_cancel_discards_late_response(runtime, caplog):
    runtime.assert_cancel_discards_late_output()
    [event] = events(caplog)
    assert event["reason"] == "cancelled"
    assert event["outcome"] == "interrupted"


@pytest.mark.parametrize("route", ["run", "chat"])
@pytest.mark.parametrize("accepted", [True, False])
def test_emitter_failure_preserves_observed_outcome(runtime, route, accepted):
    response = runtime.response(200, completion() if accepted else completion(output=None))
    with mock.patch.object(diagnostics._LOG, "log", side_effect=RuntimeError(EXCEPTION)) as emitter:
        (status, _), _, session = exchange(runtime, route, response)
        assert emitter.called
    assert status == (200 if accepted else 503)
    assert not diagnostics.active()
    if session is not None:
        assert session.state.value == ("ready" if accepted else "failed")
        assert len(session.turns) == int(accepted)
    if route == "run" or not accepted:
        runtime.assert_stopped()


def test_context_isolation_closed_schema_and_exception_reset(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with diagnostics.attempt("run"):
        diagnostics.event("response", "accepted", finish_reason="stop", visible_text_present=True,
                          extra=REMOTE, token_count=True, exit_code=1 << 90, timeout_seconds=float("inf"))
        copied = copy_context()
        thread = threading.Thread(target=lambda: copied.run(diagnostics.event, "response", "accepted"))
        thread.start()
        thread.join()
        with pytest.raises(RuntimeError, match=EXCEPTION), diagnostics.attempt("chat"):
            diagnostics.event("response", "accepted", finish_reason=REMOTE, max_tokens=16)
            raise RuntimeError(EXCEPTION)
        with diagnostics.attempt(None):
            diagnostics.event("response", "accepted")
        with mock.patch.object(diagnostics.uuid, "uuid4", side_effect=RuntimeError(EXCEPTION)):
            with diagnostics.attempt("chat"):
                diagnostics.event("response", "accepted")
        diagnostics.event("response", "accepted", finish_reason="length")
    diagnostics.event("response", "accepted")
    assert not diagnostics.active()
    outer, inner, restored = events(caplog)
    assert outer["attempt_id"] == restored["attempt_id"] != inner["attempt_id"]
    assert outer["route"] == restored["route"] == "run"
    assert inner["route"] == "chat"
    assert set(outer) == {
        "attempt_id", "route", "phase", "outcome", "elapsed_ms", "finish_reason", "visible_text_present",
    }
    assert all(record["elapsed_ms"] >= 0 for record in (outer, inner, restored))
    assert "finish_reason" not in inner
    assert REMOTE not in caplog.text


class _ManualTimer:
    def __init__(self, clock, delay, action, args):
        self.clock = clock
        self.ends_at = clock.monotonic() + delay
        self.action = action
        self.args = args
        self.cancelled = self.fired = self.joined = False

    def start(self):
        self.clock.timers.append(self)

    def cancel(self):
        self.cancelled = True

    def join(self):
        self.joined = True


class _ExchangeClock:
    def __init__(self):
        self.now = 1000.0
        self.timers = []

    def monotonic(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds
        for timer in self.timers:
            if not timer.cancelled and not timer.fired and self.now >= timer.ends_at:
                timer.fired = True
                timer.action(*timer.args)

    sleep = advance

    def timer(self, delay, action, args=()):
        return _ManualTimer(self, delay, action, args)


@pytest.fixture
def exchange_clock(monkeypatch):
    clock = _ExchangeClock()
    monkeypatch.setattr(observation, "time", clock)
    monkeypatch.setattr(observation, "threading", SimpleNamespace(Lock=threading.Lock, Timer=clock.timer))
    return clock


def send_observed_turn(handler, sid):
    handler._read_json_body.return_value = {"prompt": PROMPT, "max_tokens": 16}
    handler._handle_chat_turn(sid)
    return handler._send_json.call_args.args


@pytest.mark.parametrize("seconds,vulkan,advance", [(45, False, 0), (60, True, 50), (75, False, 70)])
def test_chat_applies_generation_timeout(runtime, caplog, exchange_clock, seconds, vulkan, advance):
    handler, sid, session = open_chat(runtime, chat_generation_timeout_seconds=seconds, vulkan=vulkan)
    conn = runtime.http.return_value
    payload = runtime.response(200, completion())

    def read(size):
        exchange_clock.advance(advance)
        return json.dumps(completion()).encode()

    payload.read.side_effect = read
    runtime.http.reset_mock()
    conn.getresponse.side_effect = (runtime.response(200, {"input_tokens": 32}), payload)
    status, body = send_observed_turn(handler, sid)
    assert status == 200
    assert body["turn_count"] == 1
    assert conn.request.call_args_list[-2].args[1] == "/v1/chat/completions/input_tokens"
    assert conn.request.call_args_list[-1].args[1] == "/v1/chat/completions"
    outgoing = json.loads(conn.request.call_args.kwargs["body"])
    assert outgoing == {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 16, "stream": False}
    assert [call.kwargs["timeout"] for call in runtime.http.call_args_list] == [5.0, seconds]
    [record] = events(caplog)
    assert record["outcome"] == "accepted"
    if seconds == 45:
        assert not exchange_clock.timers
        assert "timeout_seconds" not in record
        conn.sock.dup.assert_not_called()
    else:
        [timer] = exchange_clock.timers
        assert record["timeout_seconds"] == seconds
        assert timer.cancelled and timer.joined and not timer.fired
        conn.sock.dup.return_value.close.assert_called_once_with()
        payload.close.assert_called_once_with()
    assert session.state.value == "ready"


def test_chat_option_does_not_change_point_inference(runtime, exchange_clock):
    server = runtime.observer(chat_generation_timeout_seconds=75)
    (status, body), _ = runtime.run_http_fixture(
        runtime.response(200, completion()), template="template", server=server,
    )
    assert status == 200
    assert body["output"] == VISIBLE
    assert runtime.http.call_args.kwargs["timeout"] == 45.0
    assert not exchange_clock.timers


@pytest.mark.parametrize(("case", "reason"), [
    ("exact", "generation_timeout"),
    ("after", "generation_timeout"),
    ("receipt_expires_during_exchange", "generation_timeout"),
    ("eof_after_shutdown", "generation_timeout"),
    ("headers_after_deadline", "generation_timeout"),
    ("context_error_body", "generation_timeout"),
    ("disconnect_before_deadline", "runtime_disconnected"),
    ("oversize", "response_shape_invalid"),
    ("verify_after_body", "verification_failed"),
    ("receipt_expires_during_post_verification", "verification_failed"),
    ("receipt_expires_before_commit", "verification_failed"),
])
def test_chat_deadline_and_response_verification(runtime, caplog, exchange_clock, case, reason):
    handler, sid, session = open_chat(runtime, chat_generation_timeout_seconds=60)
    conn = runtime.http.return_value
    conn.connect.side_effect = (None, None)
    ready_to_verify = False
    confirm_listener = observation._verify_listener

    def listener(*args, **kwargs):
        if ready_to_verify and case == "verify_after_body":
            return False
        if ready_to_verify and case == "receipt_expires_during_post_verification":
            exchange_clock.advance(121)
        return confirm_listener(*args, **kwargs)

    def read(size):
        nonlocal ready_to_verify
        if case in ("exact", "after", "eof_after_shutdown", "context_error_body"):
            # Fragmented progress within 60-second socket waits still shares the deadline.
            exchange_clock.advance(28)
            exchange_clock.advance(32 if case == "exact" else 33)
            if case == "eof_after_shutdown":
                conn.sock.dup.return_value.shutdown.assert_called_once_with(socket.SHUT_RDWR)
                raise http.client.IncompleteRead(b"")
        if case == "receipt_expires_during_exchange":
            exchange_clock.advance(121)
        if case == "disconnect_before_deadline":
            exchange_clock.advance(5)
            raise http.client.RemoteDisconnected(EXCEPTION)
        if case == "oversize":
            assert size == (1 << 20) + 1
            return b"x" * size
        ready_to_verify = True
        return json.dumps(completion()).encode()

    payload = runtime.response(200 if case != "context_error_body" else 400, completion())
    payload.read.side_effect = read
    if case == "headers_after_deadline":
        def get_response():
            exchange_clock.advance(61)
            return payload
        count_response = runtime.response(200, {"input_tokens": 32})
        responses = iter((lambda: count_response, get_response))
        conn.getresponse.side_effect = lambda: next(responses)()
    else:
        conn.getresponse.side_effect = (runtime.response(200, {"input_tokens": 32}), payload)

    def timing(*args):
        if case == "receipt_expires_before_commit":
            exchange_clock.advance(121)
        return None, None

    with (
        mock.patch.object(observation, "_verify_listener", side_effect=listener),
        mock.patch.object(chat, "observed_chat_generation_timing", side_effect=timing),
    ):
        status, body = send_observed_turn(handler, sid)
    assert status == 503 and body["error_code"] == "EXECUTION_FAILED"
    assert session.turns == () and session.state.value == "failed"
    primary, cleanup = events(caplog)
    assert primary["reason"] == reason
    if reason == "generation_timeout":
        assert primary["timeout_seconds"] == 60 and primary["phase"] == "generation"
    assert primary["attempt_id"] == cleanup["attempt_id"]
    assert cleanup["cleanup_result"] == "succeeded"
    runtime.assert_stopped()
    [timer] = exchange_clock.timers
    assert timer.joined
    conn.sock.dup.return_value.close.assert_called_once_with()


def test_chat_connect_write_and_read_share_deadline(runtime, caplog, exchange_clock):
    handler, sid, session = open_chat(runtime, chat_generation_timeout_seconds=60)
    conn = runtime.http.return_value

    def connect():
        if conn.connect.call_count == 2:
            assert conn.timeout == 60
            exchange_clock.advance(10)

    def request(method, endpoint, **kwargs):
        if endpoint == "/v1/chat/completions":
            exchange_clock.advance(20)

    def headers():
        exchange_clock.advance(20)
        return completion_response

    def body(size):
        exchange_clock.advance(11)
        return json.dumps(completion()).encode()

    completion_response = runtime.response(200, completion())
    completion_response.read.side_effect = body
    responses = iter((lambda: runtime.response(200, {"input_tokens": 32}), headers))
    conn.connect.side_effect = connect
    conn.request.side_effect = request
    conn.getresponse.side_effect = lambda: next(responses)()

    assert send_observed_turn(handler, sid)[0] == 503
    assert conn.sock.settimeout.call_args_list == [mock.call(50), mock.call(30), mock.call(10)]
    assert session.turns == ()
    assert events(caplog)[0]["reason"] == "generation_timeout"
    [timer] = exchange_clock.timers
    assert timer.fired and timer.joined
    runtime.assert_stopped()


@pytest.mark.parametrize("age,status", [(55, 200), (56, 503)])
def test_chat_same_receipt_must_cover_generation(runtime, caplog, exchange_clock, age, status):
    handler, sid, session = open_chat(runtime, chat_generation_timeout_seconds=60)
    authorize = session._authorize
    checked = []

    def authorize_turn():
        receipt = authorize()
        exchange_clock.now = receipt.observed_at + age
        checked.append(receipt)
        return receipt

    session._authorize = authorize_turn
    conn = runtime.http.return_value
    conn.getresponse.side_effect = (runtime.response(200, {"input_tokens": 32}), runtime.response(200, completion()))
    verify = observation.VerifiedGGUFLoad.evidence_for

    def verify_receipt(receipt, target):
        if checked:
            assert receipt is checked[0]
        return verify(receipt, target)

    with mock.patch.object(observation.VerifiedGGUFLoad, "evidence_for", new=verify_receipt):
        assert send_observed_turn(handler, sid)[0] == status

    posts = [call.args[1] for call in conn.request.call_args_list if call.args[0] == "POST"]
    assert observation._GGUF_OBSERVATION_MAX_AGE == 120
    if status == 503:
        assert posts == ["/v1/chat/completions/input_tokens"]
        assert not exchange_clock.timers and session.turns == ()
        assert events(caplog)[0]["reason"] == "verification_failed"
        assert events(caplog)[0]["timeout_seconds"] == 60
        runtime.assert_stopped()
    else:
        assert posts == ["/v1/chat/completions/input_tokens", "/v1/chat/completions"]
        assert len(session.turns) == 1 and len(checked) == 1


@pytest.mark.parametrize("value", [44, 76, True, 60.0, "60", float("inf"), float("nan"), None])
def test_internal_chat_timeout_rejected_before_probe(runtime, value):
    with pytest.raises(ValueError, match="integer from 45 to 75"):
        runtime.observer(chat_generation_timeout_seconds=value)
    runtime.probe.assert_not_called()
    runtime.popen.assert_not_called()


def test_generation_deadline_interrupts_detached_response(exchange_clock):
    started = threading.Event()
    completed = []
    client, peer = socket.socketpair()
    with client, peer:
        conn = http.client.HTTPConnection("localhost")
        conn.sock = client
        deadline = observation._GenerationHTTPDeadline(60)
        deadline.arm(client)
        conn.request("POST", "/completion", b"")
        peer.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\n")
        response = conn.getresponse()
        assert conn.sock is None
        client.settimeout(deadline.remaining())

        def read():
            started.set()
            try:
                response.read()
            except http.client.IncompleteRead as error:
                completed.append(error.partial)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            assert started.wait(2)
            exchange_clock.advance(60)
            reader.join(2)
            assert not reader.is_alive()
            assert completed == [b""]
            assert deadline.expired()
        finally:
            deadline.close()
            response.close()
            conn.close()


@pytest.mark.parametrize(("action", "expires_while_stopping"), [
    ("cancel", False), ("cancel", True), ("shutdown", False),
])
def test_extended_chat_releases_runtime_while_generation_active(
    runtime, caplog, exchange_clock, action, expires_while_stopping,
):
    handler, control, registry, sid = runtime.cancellable_http_fixture(
        restore=True, chat_generation_timeout_seconds=60,
    )
    control.send_response = mock.Mock()
    control.end_headers = mock.Mock()
    session = registry.get(sid).session
    history = session.turns
    assert len(history) == 1
    operation = "11111111-1111-4111-8111-111111111111"
    handler._read_json_body.return_value = {"prompt": PROMPT, "operation_id": operation, "max_tokens": 16}
    active = threading.Event()
    process_stopped = threading.Event()
    original_wait = runtime.process.wait.side_effect

    def read(size):
        exchange_clock.advance(50)
        active.set()
        if not process_stopped.wait(3):
            raise AssertionError("runtime stop waited for the generation deadline")
        return json.dumps(completion()).encode()

    def stop(timeout):
        result = original_wait(timeout)
        if expires_while_stopping:
            exchange_clock.advance(10)
        process_stopped.set()
        return result

    payload = runtime.response(200, completion())
    payload.read.side_effect = read
    runtime.process.wait.side_effect = stop
    runtime.http.return_value.getresponse.side_effect = (runtime.response(200, {"input_tokens": 32}), payload)
    worker = threading.Thread(target=handler._handle_chat_turn, args=(sid,), daemon=True)
    worker.start()
    try:
        assert active.wait(2)
        [timer] = exchange_clock.timers
        assert not timer.fired
        control._handle_chat_delete(sid)
        assert control._send_json.call_args.args[0] == 409
        if action == "cancel":
            control._read_json_body.return_value = {"operation_id": operation}
            control._handle_chat_cancel(sid)
            assert control._send_json.call_args.args == (200, {
                "operation_id": operation, "status": "cancelled", "session_status": "closed",
            })
        else:
            core = api._APIServer.__new__(api._APIServer)
            core._chat_registry = registry
            core._openvino_service = None

            def join_handlers():
                assert process_stopped.is_set()
                worker.join(2)
                assert not worker.is_alive()

            with mock.patch.object(api.ThreadingHTTPServer, "server_close", side_effect=join_handlers):
                core.server_close()
            assert registry.get(sid) is None
        worker.join(2)
        assert not worker.is_alive()
        assert handler._send_json.call_args.args[0] == 409
        assert session.state.value == "closed" and session.turns == history
        [record] = events(caplog)
        assert record["reason"] == "cancelled"
        assert timer.fired == expires_while_stopping
        assert timer.cancelled and timer.joined
        owned = runtime.http.return_value.sock.dup.return_value
        owned.close.assert_called_once_with()
        if expires_while_stopping:
            owned.shutdown.assert_called_once_with(socket.SHUT_RDWR)
        else:
            owned.shutdown.assert_not_called()
        runtime.assert_stopped()
        if action == "cancel":
            control._handle_chat_delete(sid)
            assert control.send_response.call_args.args == (204,)
            assert registry.get(sid) is None
    finally:
        process_stopped.set()
        worker.join(2)


def test_extended_timeout_keeps_primary_and_cleanup_records(runtime, caplog, exchange_clock):
    handler, sid, session = open_chat(runtime, chat_generation_timeout_seconds=75)
    payload = runtime.response(200, completion())

    def read(size):
        exchange_clock.advance(75)
        raise http.client.IncompleteRead(b"")

    payload.read.side_effect = read
    runtime.http.return_value.getresponse.side_effect = (runtime.response(200, {"input_tokens": 32}), payload)
    original_stop = observation._stop_server

    def fail_after_stop(process):
        original_stop(process)
        raise observation.RuntimeObservationError(EXCEPTION)

    with mock.patch.object(observation, "_stop_server", side_effect=fail_after_stop):
        status, body = send_observed_turn(handler, sid)
    assert status == 503 and body["error_code"] == "EXECUTION_FAILED"
    primary, cleanup = events(caplog)
    assert primary["reason"] == "generation_timeout" and primary["timeout_seconds"] == 75
    assert cleanup["reason"] == "cleanup_failed"
    assert primary["attempt_id"] == cleanup["attempt_id"]
    assert session.turns == () and session.state.value == "failed"
    assert EXCEPTION not in caplog.text and EXCEPTION not in json.dumps(body)
    runtime.assert_stopped()


def test_extended_receipt_renews_at_reserve_boundary_with_verified_health(runtime, exchange_clock):
    _, _, server = runtime.persistent_fixture(chat_generation_timeout_seconds=60)
    target = runtime.target(server)
    with server.observe(target, persistent_chat=True) as (receipt, _):
        exchange_clock.advance(40)
        assert receipt.chat_receipt_for(target) is receipt
        conn = runtime.http.return_value
        conn.request.reset_mock()
        exchange_clock.advance(0.5)
        conn.getresponse.side_effect = (runtime.response(503, {}), runtime.response(200, {"status": "ok"}))
        with pytest.raises(observation.RuntimeObservationError, match="Could not renew"):
            receipt.chat_receipt_for(target)
        renewed = receipt.chat_receipt_for(target)
        assert renewed is not receipt and renewed.observed_at == exchange_clock.monotonic()
        assert [call.args for call in conn.request.call_args_list] == [("GET", "/health"), ("GET", "/health")]
        with pytest.raises(observation.RuntimeObservationError, match="scope is closed"):
            receipt.evidence_for(target)
        exchange_clock.advance(120)
        assert renewed.evidence_for(target) is not None
        exchange_clock.advance(0.5)
        with pytest.raises(observation.RuntimeObservationError, match="expired"):
            renewed.evidence_for(target)
    runtime.assert_stopped()


def test_extended_chat_restoration_keeps_count_timeout(runtime, exchange_clock):
    handler, registry, _ = runtime.persistent_fixture(
        slot_context=2048, model_context=8192, chat_generation_timeout_seconds=75,
    )
    handler._read_json_body.return_value.update(
        context_size=2048,
        initial_history=[{"role": "user", "content": PROMPT}, {"role": "assistant", "content": HISTORY}],
    )
    conn = runtime.http.return_value
    conn.getresponse.side_effect = (
        runtime.response(200, {"status": "ok"}), runtime.response(200, {"input_tokens": 32}),
    )
    handler._handle_chat_create()
    status, body = handler._send_json.call_args.args
    assert status == 201
    assert registry.get(body["session_id"]).session.turns[0].assistant == HISTORY
    assert conn.request.call_args.args == ("POST", "/v1/chat/completions/input_tokens")
    assert runtime.http.call_args.kwargs["timeout"] == 5.0
    assert not exchange_clock.timers


def test_extended_chat_connection_cannot_consume_entire_exchange(runtime, caplog, exchange_clock):
    handler, sid, session = open_chat(runtime, chat_generation_timeout_seconds=60)
    conn = runtime.http.return_value

    def connect():
        if conn.connect.call_count == 2:
            exchange_clock.advance(60)
            raise TimeoutError(EXCEPTION)

    conn.connect.side_effect = connect
    conn.getresponse.side_effect = (runtime.response(200, {"input_tokens": 32}),)
    assert send_observed_turn(handler, sid)[0] == 503
    posts = [call.args[1] for call in conn.request.call_args_list if call.args[0] == "POST"]
    assert posts == ["/v1/chat/completions/input_tokens"]
    assert not exchange_clock.timers
    assert events(caplog)[0]["reason"] == "generation_timeout"
    assert session.turns == ()
    runtime.assert_stopped()
