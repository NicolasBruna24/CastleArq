"""Synthetic coverage for the private llama-server framing and native streaming pilot."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import random
import socket
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from email.message import Message
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

import pytest

from castlearq import _observed_chat_stream as stream, _prolonged_chat as pilot, api
from castlearq._generation_diagnostics import SSECode
from castlearq import runtime_artifact_observer as observation
from tests.test_generation_diagnostics import HISTORY, PROMPT, REASONING, VISIBLE, events, runtime
from tests.test_prolonged_chat import clock, exchange, launch, joined, open_pilot, turn

_HTTPConnection = http.client.HTTPConnection
_socket = socket.socket
_HEADER = (
    b"HTTP/1.1 200 OK\r\n"
    b"Content-Type: text/event-stream; charset=utf-8\r\n"
    b"Transfer-Encoding: chunked\r\n\r\n"
)
_END = b"0\r\n\r\n"
_DONE = b"data: [DONE]\n\n"
_SECRET = "runtime-secret-id"


def _packet(*, delta=None, finish=None, usage=None, identity=_SECRET):
    choices = [] if usage is not None else [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
    packet = {"id": identity, "object": "chat.completion.chunk", "choices": choices}
    if usage is not None:
        packet["usage"] = usage
    return packet


def _event(packet, boundary=b"\n"):
    return b"data: " + json.dumps(packet, ensure_ascii=False).encode() + boundary * 2


def _text(text, **more):
    return _event(_packet(delta={"content": text, **more}))


def _finish(count=7, reason="stop"):
    return _event(_packet(finish=reason)) + _event(_packet(usage={"completion_tokens": count})) + _DONE


def _chunk(data):
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


def _wire(data, *, step=None, end=_END):
    size = len(data) if step is None else step
    return b"".join(_chunk(data[i:i + size]) for i in range(0, len(data), size)) + end


def _parse(data, *, step=None, end=_END, emit=None):
    return stream.read_runtime_stream(io.BytesIO(_wire(data, step=step, end=end)), 16, emit or (lambda _: None))


@pytest.mark.parametrize("step", [1, 2, 5, 11, 8192, "variable"])
def test_b03_b04_b05_split_utf8_delimiters_and_multiple_events(step):
    data = (
        b": heart\r\n\r\n"
        + _event(_packet(delta={"role": "assistant", "content": None}), b"\r")
        + _event(_packet(delta={"content": "niño 🔮", "reasoning_content": REASONING}), b"\r\n")
        + _text(" y final")
        + _finish()
    )
    deltas = []
    if step == "variable":
        random_sizes = random.Random(303)
        offset = 0
        wire = bytearray()
        while offset < len(data):
            size = random_sizes.randint(1, 29)
            wire.extend(_chunk(data[offset:offset + size]))
            offset += size
        wire.extend(_END)
        payload = stream.read_runtime_stream(io.BytesIO(wire), 16, deltas.append)
    else:
        payload = _parse(data, step=step, emit=deltas.append)
    assert deltas == ["niño 🔮", " y final"]
    assert observation.observed_chat_output(payload) == ("niño 🔮 y final", 7)
    assert payload["_stream_reasoning_present"] is True
    assert REASONING not in repr(payload)


@pytest.mark.parametrize("count", [None, True, False, 0, -1, 17, "7", 3.0])
def test_b10_rejects_invalid_native_count(count):
    with pytest.raises(stream.StreamProtocolError):
        _parse(_text("provisional") + _finish(count))


@pytest.mark.parametrize("body", [
    _text("text") + _event(_packet(finish="stop")) + _DONE,
    _text("text") + _event(_packet(usage={"completion_tokens": 9})) + _event(_packet(finish="stop")) + _DONE,
    _text("text") + _event(_packet(finish="stop")) + _event(_packet(usage={"completion_tokens": 7}, identity="foreign")) + _DONE,
    _text("text") + _finish()[:-len(_DONE)] + _event(_packet(usage={"completion_tokens": 8})) + _DONE,
    _text("text") + _event(_packet(finish="stop")) + _text("late") + _DONE,
    _text("text") + _event(_packet(finish="stop")) * 2 + _DONE,
    _text("text") + _finish(reason="length"),
    _text("text") + _finish(reason="tool_calls"),
    _text("text") + _finish(reason="unknown"),
    _event(_packet(delta={"tool_calls": [{"type": "function"}]})) + _finish(),
    b'data: {"id":"same","id":"different"}\n\n' + _finish(),
    b'data: {"error":{},"overflow":1e999}\n\n' + _finish(),
    b'data: {"error":{},"bad":NaN}\n\n' + _finish(),
    b'data: \xff\n\n' + _finish(),
    b'id: replay\n\n' + _text("text") + _finish(),
    b'retry: 30\n\n' + _text("text") + _finish(),
    b'event: unexpected\ndata: {}\n\n' + _finish(),
    b'data: {"id":"runtime-secret-id","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"\\ud800"}}]}\n\n' + _finish(),
    _text("text") + _finish()[:-1],
    _text("text") + _finish()[:-len(_DONE)],
    _text("text") + _finish() + _DONE,
    _text("text") + _finish() + b"partial",
])
def test_b04_b10_b11_b13_b26_rejects_invalid_sequence(body):
    with pytest.raises(stream.StreamProtocolError):
        _parse(body)


@pytest.mark.parametrize("end", [b"", b"0\r\n", b"0\r\nX: y\r\n\r\n", b"0;x=1\r\n\r\n"])
def test_b26_http_close_must_be_complete(end):
    with pytest.raises(stream.StreamProtocolError):
        _parse(_text("text") + _finish(), end=end)


def test_b26_rejects_bad_chunk_ending_and_ambiguous_headers():
    prefix = _text("text") + _finish()
    for body in (_chunk(prefix)[:-2] + b"!!" + _END, b"1" * 63 + b"\r\n" + _END):
        with pytest.raises(stream.StreamProtocolError):
            stream.read_runtime_stream(io.BytesIO(body), 16, lambda _: None)
    for extra in (b"Content-Length: 22\r\n", b"Transfer-Encoding: chunked\r\n", b"Content-Encoding: gzip\r\n"):
        response = http.client.HTTPResponse(SimpleNamespace(makefile=lambda _: io.BytesIO(
            _HEADER[:-2] + extra + b"\r\n" + _wire(prefix),
        )))
        response.begin()
        try:
            with pytest.raises(stream.StreamProtocolError):
                stream.runtime_stream_body(response)
        finally:
            response.close()


def test_b20_parser_bounds_before_accepting_oversize(monkeypatch):
    # The terminal object itself fits. Exact-boundary comments and data are valid.
    data = _text("text") + _finish()
    size = len(data)
    monkeypatch.setattr(stream, "MAX_BODY_BYTES", size)
    assert observation.observed_chat_output(_parse(data))[0] == "text"
    with pytest.raises(stream.StreamProtocolError):
        _parse(b"\n" + data)
    monkeypatch.setattr(stream, "MAX_BODY_BYTES", 100_000)
    monkeypatch.setattr(stream, "MAX_RECORDS", 5)
    assert _parse(b":ping\n" + data)
    with pytest.raises(stream.StreamProtocolError):
        _parse(b":ping\n:ping\n" + data)
    monkeypatch.setattr(stream, "MAX_EVENT_BYTES", 256)
    assert _parse(b":" + b"a" * 254 + b"\n" + data)
    with pytest.raises(stream.StreamProtocolError):
        _parse(b":" + b"a" * 255 + b"\n" + data)
    monkeypatch.setattr(stream, "MAX_VISIBLE_BYTES", 4)
    assert _parse(_text("abcd") + _finish())
    seen = []
    with pytest.raises(stream.StreamProtocolError):
        _parse(_text("abcd") + _text("e") + _finish(), emit=seen.append)
    assert seen == ["abcd"]


@pytest.fixture
def pilot_api(runtime, monkeypatch):
    @contextmanager
    def start(mode="direct", *, initial_history=None):
        overrides = None
        if initial_history is not None:
            runtime.http.return_value.getresponse.side_effect = (
                runtime.response(503, {"error": {"message": "Loading model"}}),
                runtime.response(200, {"status": "ok"}),
                runtime.response(200, {"input_tokens": 30}),
            )
            overrides = {"initial_history": initial_history}
        handler, registry, observer, _, sid = open_pilot(
            runtime, monkeypatch, reasoning_mode=mode, body_overrides=overrides,
        )
        assert sid
        runtime.http.return_value.request.reset_mock()
        session = registry.get(sid).session
        if mode == "model_default":
            # Represent the actual loaded library identities in the existing proc fixture.
            libraries = []
            maps = runtime.proc / str(session.pid) / "maps"
            with maps.open("a") as file:
                for name, _ in observation.EXPERIMENTAL_TARGET.direct_libraries:
                    path = runtime.executable.with_name(name)
                    content = name.encode()
                    path.write_bytes(content)
                    libraries.append((name, hashlib.sha256(content).hexdigest()))
                    info = path.stat()
                    dev = f"{os.major(info.st_dev):x}:{os.minor(info.st_dev):x}"
                    file.write(f"01-ff r--s 0 {dev} {info.st_ino} {path}\n")
            monkeypatch.setattr(observation, "EXPERIMENTAL_TARGET", replace(
                observation.EXPERIMENTAL_TARGET, direct_libraries=tuple(libraries),
                template_sha256=hashlib.sha256(b"template").hexdigest(),
            ))
        with monkeypatch.context() as m:
            m.setattr(socket, "socket", _socket)
            service = api._APIServer(("127.0.0.1", 0), type(handler), chat_registry=registry)
            thread = threading.Thread(target=service.serve_forever, kwargs={"poll_interval": 0.02})
            thread.start()
            try:
                yield service, session, observer, sid
            finally:
                service.shutdown()
                service.server_close()
                thread.join(3)
                assert not thread.is_alive()
    return start


@contextmanager
def runtime_wire(runtime, *, input_tokens=20, renewal_response=None):
    source, upstream = socket.socketpair()
    with source, upstream:
        source.settimeout(5)
        upstream.settimeout(5)
        upstream.sendall(_HEADER)
        response = http.client.HTTPResponse(source)
        response.begin()
        replies = [
            runtime.response(200, {"status": "ok"}),
            runtime.response(200, {"input_tokens": input_tokens}),
            response,
        ]
        if renewal_response is not None:
            replies.append(renewal_response)
        runtime.http.return_value.getresponse.side_effect = replies
        runtime.http.return_value.sock.dup.return_value.shutdown.side_effect = source.shutdown
        try:
            yield upstream, response
        finally:
            response.close()


def _request(service, path, body=None, *, accept="text/event-stream", headers=None):
    conn = _HTTPConnection("127.0.0.1", service.server_port, timeout=4)
    headers = dict(headers or {})
    if body is not None:
        headers.setdefault("Content-Type", "application/json")
    if accept is not None:
        headers.setdefault("Accept", accept)
    conn.request("GET" if body is None else "POST", path,
                 body=None if body is None else json.dumps(body), headers=headers)
    return conn, conn.getresponse()


def _events(response):
    while line := response.readline():
        assert line.startswith(b"event: ")
        data = response.readline()
        assert data.startswith(b"data: ")
        assert response.readline() == b"\n"
        yield line.removeprefix(b"event: ").strip().decode(), json.loads(data.removeprefix(b"data: "))


def _body(operation=None):
    return {"prompt": PROMPT, "operation_id": operation or str(uuid4()), "max_tokens": 16}


def _clean(conn, response):
    response.close()
    conn.close()


@pytest.mark.parametrize("mode", ["model_default", "direct"])
def test_b02_b07_b08_b23_b25_b30_progressive_and_unique(runtime, pilot_api, caplog, mode, monkeypatch):
    hashes = []
    evaluate_hash = observation._fingerprint_file
    from castlearq import gguf_evaluation, model_store
    from castlearq.execution import ArtifactExecutionPreflight
    history = [{"role": "user", "content": HISTORY}, {"role": "assistant", "content": "saved answer"}]
    with pilot_api(mode, initial_history=history) as (service, session, _, sid), runtime_wire(
        runtime, input_tokens=16384 - 16 - 1,
    ) as (upstream, native):
        previous = session.turns
        assert len(previous) == 1
        artifact = runtime.artifact
        for module, name, stage in (
            (observation, "_fingerprint_file", "fresh"), (gguf_evaluation, "_sha256_file", "evaluation"),
            (model_store, "_sha256", "resolve"),
        ):
            original = getattr(module, name)
            def record(path, original=original, stage=stage):
                if path == artifact:
                    hashes.append(stage)
                return original(path)
            monkeypatch.setattr(module, name, record)
        validate = ArtifactExecutionPreflight.validate
        def preflight(preparer, specification):
            result = validate(preparer, specification)
            if result.path == artifact:
                hashes.append("preflight")
            return result
        monkeypatch.setattr(ArtifactExecutionPreflight, "validate", preflight)

        root = f"/v1/chat/sessions/{sid}"
        body = _body()
        upstream.sendall(_chunk(_event(_packet(delta={"role": "assistant", "content": None}))
                                + _text(VISIBLE, reasoning_content=REASONING)))
        conn, response = _request(service, root + "/turns/stream", body)
        try:
            assert response.status == 200 and response.version == 10
            assert response.getheader("Content-Type") == "text/event-stream; charset=utf-8"
            assert response.getheader("Cache-Control") == "no-store"
            received = _events(response)
            assert next(received) == ("start", {"operation_id": body["operation_id"], "turn_count_before": 1})
            assert next(received) == ("delta", {
                "operation_id": body["operation_id"], "seq": 1, "text": VISIBLE, "provisional": True,
            })
            assert session.turns == previous
            status_conn, status_response = _request(service, root)
            assert json.loads(status_response.read())["turn_count"] == 1
            _clean(status_conn, status_response)
            second, conflict = _request(service, root + "/turns", _body())
            assert conflict.status == 409
            _clean(second, conflict)
            upstream.sendall(_chunk(_text(" final")))
            assert next(received) == (
                "delta", {"operation_id": body["operation_id"], "seq": 2, "text": " final", "provisional": True},
            )
            assert session.turns == previous
            upstream.sendall(_wire(_finish()))
            assert list(received) == [
                ("commit", {"operation_id": body["operation_id"], "turn_count": 2, "generated_tokens": 7, "finish_reason": "stop"}),
            ]
            assert session.turns[:1] == previous and session.turns[1].assistant == VISIBLE + " final"
            assert len(session.turns) == 2 and native.fp is None
        finally:
            _clean(conn, response)
        status_conn, status_response = _request(service, root)
        assert json.loads(status_response.read())["turn_count"] == 2
        _clean(status_conn, status_response)
        repeated, duplicate = _request(service, root + "/turns/stream", body)
        assert duplicate.status == 409
        _clean(repeated, duplicate)
        posts = [call for call in runtime.http.return_value.request.call_args_list if call.args[0] == "POST"]
        count_req, generate = [json.loads(call.kwargs["body"]) for call in posts]
        assert count_req["stream"] is False and generate["stream"] is True
        assert generate.pop("stream_options") == {"include_usage": True} and generate.pop("n") == 1
        generate["stream"] = False
        assert generate == count_req
        expected = {"enable_thinking": False} if mode == "direct" else None
        assert count_req.get("chat_template_kwargs") == expected
        assert count_req["messages"] == [*history, {"role": "user", "content": PROMPT}]
        assert count_req["max_tokens"] == 16
        assert all(call.kwargs["headers"]["Authorization"].startswith("Bearer ") for call in posts)
        assert sorted(hashes) == ["evaluation", "fresh", "preflight", "resolve"]
        assert any(item["phase"] == "stream" and item["token_count"] == 7 for item in events(caplog))
        assert not any(marker in caplog.text for marker in (PROMPT, HISTORY, REASONING, VISIBLE, _SECRET, "Bearer "))


@pytest.mark.parametrize(("tail", "error_code"), [
    (_event({"error": {"message": REASONING}}), "EXECUTION_FAILED"),
    (b"data: malformed\n\n", "CHAT_STREAM_INVALID"),
    (_finish(reason="length"), "CHAT_STREAM_INVALID"),
    (_finish(count=None), "CHAT_STREAM_INVALID"),
    (_finish(count=True), "CHAT_STREAM_INVALID"),
])
def test_b06_b10_b11_b13_keeps_history_on_terminal_failure(runtime, pilot_api, tail, error_code):
    with pilot_api() as (service, session, _, sid), runtime_wire(runtime) as (upstream, native):
        upstream.sendall(_chunk(_text("display first")))
        request = _body()
        conn, response = _request(service, f"/v1/chat/sessions/{sid}/turns/stream", request)
        try:
            events_in = _events(response)
            assert next(events_in)[0] == "start"
            assert next(events_in)[1]["provisional"] is True
            upstream.sendall(_wire(tail))
            assert list(events_in) == [
                ("error", {"operation_id": request["operation_id"], "committed": False, "error_code": error_code}),
            ]
            assert session.turns == () and native.fp is None
            runtime.assert_stopped()
        finally:
            _clean(conn, response)


@pytest.mark.parametrize("message", [
    _event(_packet(delta={"reasoning_content": REASONING})), _text(" \t\n"),
])
def test_b09_rejects_no_visible_text(runtime, pilot_api, message):
    with pilot_api() as (service, session, _, sid), runtime_wire(runtime) as (upstream, _):
        upstream.sendall(_chunk(message))
        conn, response = _request(service, f"/v1/chat/sessions/{sid}/turns/stream", _body())
        try:
            received = _events(response)
            assert next(received)[0] == "start"
            upstream.sendall(_wire(_finish()))
            tail = list(received)
            assert tail[-1][0] == "error"
            assert tail[-1][1]["error_code"] == "CHAT_STREAM_INVALID"
            assert REASONING not in repr(tail)
            assert session.turns == ()
        finally:
            _clean(conn, response)


@pytest.mark.parametrize(("input_count", "http_error", "status"), [
    (16368, None, 422), (True, None, 503), (50, 500, 503),
])
def test_b12_b30_json_error_before_stream(runtime, pilot_api, input_count, http_error, status):
    with pilot_api() as (service, session, _, sid):
        replies = [runtime.response(200, {"status": "ok"}), runtime.response(200, {"input_tokens": input_count})]
        if http_error:
            replies.append(runtime.response(http_error, {"error": {"message": REASONING}}))
        runtime.http.return_value.getresponse.side_effect = replies
        conn, response = _request(service, f"/v1/chat/sessions/{sid}/turns/stream", _body())
        try:
            assert response.status == status
            assert response.getheader("Content-Type").startswith("application/json")
            assert REASONING not in response.read().decode()
            assert session.turns == ()
            posts = [call for call in runtime.http.return_value.request.call_args_list if call.args[0] == "POST"]
            assert len(posts) == (2 if http_error else 1)
            if status == 422:
                assert session.state.value == "ready"
        finally:
            _clean(conn, response)


@pytest.mark.parametrize("anchor", ["library", "listener", "pci", "exclusive_render", "birth"])
def test_b27_stream_pin_loss_before_first_delta(runtime, pilot_api, monkeypatch, anchor):
    shutdown = (
        pytest.raises(observation.RuntimeObservationError, match="shutdown was not confirmed")
        if anchor == "birth" else nullcontext()
    )
    with shutdown, pilot_api("model_default") as (service, session, observer, sid), runtime_wire(runtime) as (upstream, _):
        conn, response = _request(service, f"/v1/chat/sessions/{sid}/turns/stream", _body())
        try:
            received = _events(response)
            assert next(received)[0] == "start"
            if anchor == "library":
                library, _ = observation.EXPERIMENTAL_TARGET.direct_libraries[0]
                runtime.executable.with_name(library).write_bytes(b"changed")
            elif anchor == "listener":
                monkeypatch.setattr(observation, "_verify_listener", lambda *args: False)
            elif anchor == "pci":
                monkeypatch.setattr(observation, "verify_device_pci_identity", lambda device: device)
            elif anchor == "exclusive_render":
                runtime.verify_vulkan_process.side_effect = observation.RuntimeObservationError("Lost exclusive render device")
            else:
                monkeypatch.setattr(observation, "_process_birth", lambda pid: "other birth")
            upstream.sendall(_wire(_text("must not escape") + _finish()))
            history = list(received)
            assert [name for name, _ in history] == ["error"]
            assert history[0][1]["error_code"] == "CHAT_OBSERVED_AUTHORIZATION_FAILED"
            assert session.turns == ()
            if anchor == "birth":
                assert observer._pilot_quarantine.is_set()
                assert runtime.process.poll() is None
        finally:
            _clean(conn, response)


def test_b12_rejects_invalid_stream_pins_before_headers(runtime, pilot_api):
    with pilot_api("model_default") as (service, session, _, sid):
        library, _ = observation.EXPERIMENTAL_TARGET.direct_libraries[0]
        runtime.executable.with_name(library).write_bytes(b"changed before count")
        runtime.http.return_value.getresponse.side_effect = [runtime.response(200, {"status": "ok"})]
        conn, response = _request(service, f"/v1/chat/sessions/{sid}/turns/stream", _body())
        try:
            assert response.status == 403
            assert json.loads(response.read())["error_code"] == "CHAT_OBSERVED_AUTHORIZATION_FAILED"
            assert session.turns == ()
            assert all(call.args[0] != "POST" for call in runtime.http.return_value.request.call_args_list)
        finally:
            _clean(conn, response)


@pytest.mark.parametrize("when", ["before_headers", "before_delta", "after_delta"])
def test_b14_cancel_during_stream(runtime, pilot_api, when):
    with pilot_api() as (service, session, _, sid):
        path = f"/v1/chat/sessions/{sid}"
        request = _body()
        if when == "before_headers":
            entered = threading.Event()
            interrupted = threading.Event()
            replies = iter([runtime.response(200, {"status": "ok"}), runtime.response(200, {"input_tokens": 20})])

            def upstream():
                try:
                    return next(replies)
                except StopIteration:
                    entered.set()
                    assert interrupted.wait(3)
                    raise ConnectionResetError()

            runtime.http.return_value.getresponse.side_effect = upstream
            runtime.http.return_value.sock.dup.return_value.shutdown.side_effect = lambda _: interrupted.set()
            worker, result = launch(lambda: _request(service, path + "/turns/stream", request))
            try:
                assert entered.wait(3)
                cancel, response = _request(service, path + "/cancel", {"operation_id": request["operation_id"]})
                assert response.status == 200
                _clean(cancel, response)
            finally:
                interrupted.set()
                joined(worker)
            conn, response = result[0]
            try:
                assert response.status == 409 and json.loads(response.read())["error_code"] == "CHAT_TURN_INTERRUPTED"
            finally:
                _clean(conn, response)
        else:
            with runtime_wire(runtime) as (upstream, _):
                if when == "after_delta":
                    upstream.sendall(_chunk(_text("already provisional")))
                conn, response = _request(service, path + "/turns/stream", request)
                try:
                    received = _events(response)
                    assert next(received)[0] == "start"
                    if when == "after_delta":
                        assert next(received)[0] == "delta"
                    cancel, reply = _request(service, path + "/cancel", {"operation_id": request["operation_id"]})
                    assert reply.status == 200
                    _clean(cancel, reply)
                    tail = list(received)
                    assert [name for name, _ in tail] == ["error"]
                    assert tail[0][1]["error_code"] == "CHAT_TURN_INTERRUPTED"
                finally:
                    _clean(conn, response)
        assert session.turns == ()
        runtime.assert_stopped()


@pytest.mark.parametrize("after_delta", [False, True])
def test_b15_b22_disconnect_revokes_and_releases(runtime, pilot_api, after_delta):
    with pilot_api() as (service, session, _, sid), runtime_wire(runtime) as (upstream, native):
        if after_delta:
            upstream.sendall(_chunk(_text("temporary")))
        conn, response = _request(service, f"/v1/chat/sessions/{sid}/turns/stream", _body())
        received = _events(response)
        assert next(received)[0] == "start"
        if after_delta:
            assert next(received)[0] == "delta"
        response.fp.raw._sock.shutdown(socket.SHUT_RDWR)
        _clean(conn, response)
        # The real request thread is joined by server_close before the fixture returns.
    assert session.turns == () and native.fp is None
    runtime.assert_stopped()


@pytest.mark.parametrize("via", ["shutdown", "runtime_exit"])
def test_b22_interrupts_the_runtime_stream_and_cleans_up(runtime, pilot_api, via):
    with pilot_api() as (service, session, _, sid), runtime_wire(runtime) as (upstream, native):
        upstream.sendall(_chunk(_text("temporary")))
        conn, response = _request(service, f"/v1/chat/sessions/{sid}/turns/stream", _body())
        try:
            received = _events(response)
            assert next(received)[0] == "start" and next(received)[0] == "delta"
            if via == "shutdown":
                service._chat_registry.begin_shutdown()
            else:
                runtime.process.returncode = 17
                runtime.set_listener()
                upstream.shutdown(socket.SHUT_RDWR)
            assert [event for event, _ in received] == ["error"]
            assert session.turns == () and native.fp is None
            if via == "shutdown":
                runtime.assert_stopped()
            assert session.state.value != "ready"
        finally:
            _clean(conn, response)


def test_b07_b15_b21_commit_wins_before_terminal_egress(runtime, pilot_api, monkeypatch):
    committed = threading.Event()
    release = threading.Event()
    original = stream.StreamOutput.terminal

    def pause(output, *args, **kwargs):
        if output.committed is not None:
            committed.set()
            assert release.wait(3)
        return original(output, *args, **kwargs)

    monkeypatch.setattr(stream.StreamOutput, "terminal", pause)
    with pilot_api() as (service, session, _, sid), runtime_wire(runtime) as (upstream, _):
        upstream.sendall(_wire(_text("confirmed") + _finish()))
        body = _body()
        path = f"/v1/chat/sessions/{sid}"
        conn, response = _request(service, path + "/turns/stream", body)
        try:
            received = _events(response)
            assert next(received)[0] == "start"
            assert next(received)[0] == "delta"
            assert committed.wait(3)
            assert session.turns[0].assistant == "confirmed"
            cancel, denied = _request(service, path + "/cancel", {"operation_id": body["operation_id"]})
            assert denied.status == 409
            _clean(cancel, denied)
            response.fp.raw._sock.shutdown(socket.SHUT_RDWR)
        finally:
            release.set()
            _clean(conn, response)
    assert len(session.turns) == 1


@pytest.mark.parametrize("outcome", ["success", "cutoff", "failed", "cancel", "disconnect"])
def test_b17_b18_renewal_while_streaming(runtime, pilot_api, clock, monkeypatch, caplog, outcome):
    monkeypatch.setattr(stream, "time", SimpleNamespace(monotonic=clock.monotonic))
    renew_entered = threading.Event()
    resume_renew = threading.Event()
    successor = runtime.response(200, {"status": "ok"})

    def renew_health(_size):
        renew_entered.set()
        assert resume_renew.wait(3)
        return b'{"status":"ok"}' if outcome != "failed" else b'{"status":"loading"}'

    successor.read.side_effect = renew_health
    with pilot_api() as (service, session, _, sid), runtime_wire(runtime, renewal_response=successor) as (upstream, _):
        request = _body()
        path = f"/v1/chat/sessions/{sid}"
        upstream.sendall(_chunk(_text("before renewal")))
        conn, response = _request(service, path + "/turns/stream", request)
        try:
            received = _events(response)
            assert next(received)[0] == "start" and next(received)[1]["text"] == "before renewal"
            clock.shift(85)
            assert renew_entered.wait(3)
            upstream.sendall(_chunk(_text("still authorized")))
            assert next(received)[1]["text"] == "still authorized"
            if outcome == "success":
                resume_renew.set()
                upstream.sendall(_wire(_finish()))
                assert list(received)[0][0] == "commit"
                assert len(session.turns) == 1
                assert sum(record["phase"] == "renewal" and record["outcome"] == "completed"
                           for record in events(caplog)) == 1
            elif outcome == "cancel":
                worker, result = launch(lambda: _request(service, path + "/cancel", {"operation_id": request["operation_id"]}))
                resume_renew.set()
                joined(worker)
                cancel, reply = result[0]
                assert reply.status == 200
                _clean(cancel, reply)
                assert list(received)[0][1]["error_code"] == "CHAT_TURN_INTERRUPTED"
                assert session.turns == ()
            elif outcome == "disconnect":
                response.fp.raw._sock.shutdown(socket.SHUT_RDWR)
                resume_renew.set()
                assert list(received) == []
            else:
                if outcome == "cutoff":
                    clock.shift(25)
                resume_renew.set()
                assert list(received)[0][1]["error_code"] == "CHAT_OBSERVED_AUTHORIZATION_FAILED"
                assert session.turns == ()
        finally:
            resume_renew.set()
            _clean(conn, response)
    if outcome == "disconnect":
        assert session.turns == ()
        runtime.assert_stopped()


@pytest.mark.parametrize("outcome", ["stall", "resume", "cancel"])
def test_b19_b20_b14_backpressure_and_partial_write(runtime, pilot_api, clock, monkeypatch, outcome):
    monkeypatch.setattr(stream, "time", SimpleNamespace(monotonic=clock.monotonic))
    partial = threading.Event()
    original_pump = stream.StreamOutput.pump
    written = []
    resume = threading.Event()

    class PartialSocket:
        def __init__(self, socket_):
            self.socket = socket_

        def send(self, data):
            assert not self.socket.getblocking()
            if partial.is_set():
                if not resume.is_set():
                    raise BlockingIOError()
                return self.socket.send(data)
            written.append(self.socket.send(data[:9]))
            partial.set()
            return written[-1]

    def pump(output, now):
        sock = output.connection
        if output._frames[0][0] == "delta":
            output.connection = PartialSocket(sock)
        try:
            return original_pump(output, now)
        finally:
            output.connection = sock

    monkeypatch.setattr(stream.StreamOutput, "pump", pump)
    with pilot_api() as (service, session, _, sid), runtime_wire(runtime) as (upstream, _):
        upstream.sendall(_chunk(_text("provisional" * 500)))
        body = _body()
        path = f"/v1/chat/sessions/{sid}"
        conn, response = _request(service, path + "/turns/stream", body)
        try:
            assert response.readline() == b"event: start\n"
            assert response.readline().startswith(b"data:")
            assert response.readline() == b"\n"
            assert partial.wait(3)
            if outcome == "resume":
                clock.shift(0.5)
                resume.set()
                upstream.sendall(_wire(_finish()))
                result = list(_events(response))
                assert result[-1][0] == "commit"
                assert session.turns[0].assistant == "provisional" * 500
                return
            if outcome == "cancel":
                cancel, reply = _request(service, path + "/cancel", {"operation_id": body["operation_id"]})
                assert reply.status == 200
                _clean(cancel, reply)
            else:
                clock.shift(1)
            assert response.read() == b"event: de"
            assert written == [9]
            assert session.turns == ()
            runtime.assert_stopped()
        finally:
            _clean(conn, response)


def test_b20_fifo_and_delta_utf8_limits():
    output = stream.StreamOutput(None, "operation", 1.0)
    deltas = list(output.delta_frames("a" * 4095 + "😀\x00" + "b" * 9000))
    assert all(len(frame) <= stream.MAX_OUTPUT_FRAME for _, frame in deltas)
    texts = [json.loads(frame.split(b"\n")[1].removeprefix(b"data: "))["text"] for _, frame in deltas]
    assert len(texts[0].encode()) == 4095 and texts[1].startswith("😀")
    assert "".join(texts) == "a" * 4095 + "😀\x00" + "b" * 9000
    for _ in range(stream.MAX_PENDING_FRAMES):
        assert output.offer("delta", b"x", 1)
    assert not output.offer("delta", b"y", 1)
    output.discard()
    another = stream.StreamOutput(None, "operation", 1.0)
    assert another.offer("delta", b"x" * stream.MAX_OUTPUT_FRAME, 1)
    assert another.offer("delta", b"x" * stream.MAX_OUTPUT_FRAME, 1)
    assert not another.offer("delta", b"y", 1)


@pytest.mark.parametrize("phase", ["enqueue", "send"])
def test_b16_expiration_denies_pending_content_and_purges_fifo(clock, phase):
    connection = mock.Mock()
    connection.send.return_value = 1
    output = stream.StreamOutput(connection, "operation", clock.monotonic())
    operation = pilot.ProlongedTurn(
        clock.monotonic(), lambda: None, lambda: None, lambda: False,
        clock=clock.monotonic, stream=output,
    )
    operation.begin_count()
    receipt = SimpleNamespace(observed_at=clock.monotonic(), direct_policy=None)
    operation.begin_exchange(receipt, mock.Mock())
    operation.stream_delta("pending")
    with operation._cv:
        assert operation._stream_pump_locked()
        assert output.pending and output._partial
        clock.shift(pilot.EVIDENCE_SECONDS)
        with pytest.raises(pilot.ProlongedTurnError) as failure:
            if phase == "enqueue":
                operation.stream_delta("denied")
            else:
                operation._stream_pump_locked()
        assert failure.value.reason == "authorization_expired"
        assert operation.revoke(failure.value)
    connection.send.assert_called_once()
    assert not output.pending and output.committed is None


def test_b28_pings_and_partial_native_body_do_not_extend_deadline(runtime, pilot_api, clock, monkeypatch):
    monkeypatch.setattr(stream, "time", SimpleNamespace(monotonic=clock.monotonic))
    with pilot_api() as (service, session, _, sid), runtime_wire(runtime) as (upstream, _):
        upstream.sendall(_chunk(b": ping\n\n" + _text("temporary")))
        conn, response = _request(service, f"/v1/chat/sessions/{sid}/turns/stream", _body())
        try:
            received = _events(response)
            assert next(received)[0] == "start" and next(received)[0] == "delta"
            clock.shift(80)
            upstream.sendall(_chunk(b": ping\n\ndata: "))
            clock.shift(95)
            name, data = next(received)
            assert name == "error" and data["error_code"] == "EXECUTION_FAILED"
            assert list(received) == [] and session.turns == ()
            runtime.assert_stopped()
        finally:
            _clean(conn, response)


@pytest.mark.parametrize(("headers", "status"), [
    ({"Host": "remote.test"}, 403),
    ({"Host": "localhost:0"}, 403),
    ({"Origin": "http://remote.test"}, 403),
    ({"Origin": "null"}, 403),
    ({"Accept": "application/json"}, 406),
    ({"Accept": "*/*;q=1,text/event-stream;q=0"}, 406),
    ({"Content-Type": "text/plain"}, 400),
    ({"Content-Length": "+90"}, 400),
    ({"Transfer-Encoding": "chunked"}, 400),
    ({"Content-Length": str(api.MAX_REQUEST_BODY_BYTES + 1)}, 413),
])
def test_b29_local_headers_and_media(runtime, pilot_api, headers, status):
    with pilot_api() as (service, session, _, sid):
        conn, response = _request(service, f"/v1/chat/sessions/{sid}/turns/stream", _body(), headers=headers)
        try:
            assert response.status == status
            assert response.getheader("Content-Type").startswith("application/json")
            assert session.turns == ()
            assert not any(call.args[0] == "POST" for call in runtime.http.return_value.request.call_args_list)
        finally:
            _clean(conn, response)


def test_b29_bind_and_peer_ignore_forwarded_identity():
    headers = Message()
    headers["Host"] = "localhost:8000"
    headers["Origin"] = "http://LOCALHOST:8000"
    headers["X-Forwarded-For"] = "127.0.0.1"
    local, remote = ("127.0.0.1", 8000), ("192.0.2.7", 8000)
    assert api._local_stream_client(local, local, headers)
    assert not api._local_stream_client(local, remote, headers)
    assert not api._local_stream_client(remote, local, headers)
    headers.replace_header("Host", "[::1]suffix:8000")
    assert not api._local_stream_client(local, local, headers)
    headers.replace_header("Host", "[127.0.0.1]:8000")
    headers.replace_header("Origin", "http://127.0.0.1:8000")
    assert not api._local_stream_client(local, local, headers)


def test_b29_truncated_client_request_is_rejected_before_slot(runtime, pilot_api):
    with pilot_api() as (service, session, _, sid), socket.create_connection(
        ("127.0.0.1", service.server_port), timeout=3,
    ) as client:
        client.sendall(
            f"POST /v1/chat/sessions/{sid}/turns/stream HTTP/1.0\r\n"
            f"Host: localhost:{service.server_port}\r\nContent-Type: application/json\r\n"
            "Content-Length: 200\r\n\r\n{}".encode()
        )
        client.shutdown(socket.SHUT_WR)
        response = http.client.HTTPResponse(client)
        try:
            response.begin()
            assert response.status == 400 and "REQUEST_INVALID" in response.read().decode()
            assert session.turns == () and session.state.value == "ready"
            runtime.http.return_value.request.assert_not_called()
        finally:
            response.close()


def test_b29_partial_headers_do_not_allow_second_response(runtime, pilot_api, monkeypatch):
    first_write = threading.Event()
    original_pump = stream.StreamOutput.pump

    class HeaderSocket:
        def __init__(self, sock):
            self.sock = sock

        def send(self, data):
            if first_write.is_set():
                raise BlockingIOError()
            sent = self.sock.send(data[:8])
            first_write.set()
            return sent

    def pump(output, now):
        sock = output.connection
        output.connection = HeaderSocket(sock)
        try:
            return original_pump(output, now)
        finally:
            output.connection = sock

    monkeypatch.setattr(stream.StreamOutput, "pump", pump)
    with pilot_api() as (service, session, _, sid), runtime_wire(runtime), socket.create_connection(
        ("127.0.0.1", service.server_port), timeout=3,
    ) as client:
        body = _body()
        path = f"/v1/chat/sessions/{sid}"
        raw = json.dumps(body).encode()
        client.sendall((
            f"POST {path}/turns/stream HTTP/1.0\r\nHost: localhost:{service.server_port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n"
        ).encode() + raw)
        assert first_write.wait(3)
        cancel, reply = _request(service, path + "/cancel", {"operation_id": body["operation_id"]})
        assert reply.status == 200
        _clean(cancel, reply)
        with client.makefile("rb") as response:
            assert response.read() == b"HTTP/1.0"
        assert session.turns == ()
        runtime.assert_stopped()


def test_b01_b24_legacy_rejects_stream_before_reserving_id(runtime, monkeypatch):
    from castlearq import gguf_evaluation, model_store
    from castlearq.execution import ArtifactExecutionPreflight
    handler, registry, _ = runtime.persistent_fixture(vulkan=True, model_context=4096, slot_context=4096)
    handler._handle_chat_create()
    status, session_info = handler._send_json.call_args.args
    assert status == 201
    sid = session_info["session_id"]
    body = _body()
    path = f"/v1/chat/sessions/{sid}/turns"
    hashes = []
    for module, name, stage in (
        (observation, "_fingerprint_file", "observer"), (gguf_evaluation, "_sha256_file", "evaluation"),
        (model_store, "_sha256", "resolve"),
    ):
        original = getattr(module, name)
        def record(file, original=original, stage=stage):
            if file == runtime.artifact:
                hashes.append(stage)
            return original(file)
        monkeypatch.setattr(module, name, record)
    validate = ArtifactExecutionPreflight.validate
    def preflight(preparer, spec):
        entry = validate(preparer, spec)
        if entry.path == runtime.artifact:
            hashes.append("preflight")
        return entry
    monkeypatch.setattr(ArtifactExecutionPreflight, "validate", preflight)
    monkeypatch.setattr(socket, "socket", _socket)
    service = api._APIServer(("127.0.0.1", 0), type(handler), chat_registry=registry)
    thread = threading.Thread(target=service.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    try:
        client, response = _request(service, path + "/stream", body)
        assert response.status == 422 and json.loads(response.read())["error_code"] == "CHAT_STREAM_UNSUPPORTED"
        _clean(client, response)
        client, response = _request(service, path, {**body, "stream": True})
        assert response.status == 400
        _clean(client, response)
        runtime.http.return_value.getresponse.side_effect = (
            runtime.response(200, {"input_tokens": 20}),
            runtime.response(200, {"choices": [{"message": {"content": "answer"}, "finish_reason": "length"}]}),
        )
        client, response = _request(service, path, body, accept="application/json")
        assert response.status == 200 and json.loads(response.read())["response"] == "answer"
        _clean(client, response)
        assert sorted(hashes) == ["evaluation", "preflight", "resolve"]
        assert all(json.loads(call.kwargs["body"])["stream"] is False
                   for call in runtime.http.return_value.request.call_args_list if call.args[0] == "POST")
    finally:
        service.shutdown()
        service.server_close()
        thread.join(3)
        assert not thread.is_alive()


def _tool_diff(*, index=0, call_id=None, call_type=None, name=None, arguments=None, extra=None):
    fn = {}
    if name is not None:
        fn["name"] = name
    if arguments is not None:
        fn["arguments"] = arguments
    diff = {"index": index, "function": fn}
    if call_id is not None:
        diff["id"] = call_id
    if call_type is not None:
        diff["type"] = call_type
    if extra:
        diff.update(extra)
    return _event(_packet(delta={"tool_calls": [diff]}))


def _t3_fragments(args_str='{"code":"COBALT_17"}', call_id="b4Y6H2WlsyqENuX3wRaZ2EhoXgOSeyDk", name="get_fixture_value"):
    sizes = (1, 8, 2, 1, 3, 1, 1, 1, 1, 1)
    assert sum(sizes) == len(args_str)
    pos = 0
    parts = [_event(_packet(delta={"role": "assistant", "content": None}))]
    for idx, width in enumerate(sizes):
        piece = args_str[pos:pos + width]
        pos += width
        if idx == 0:
            parts.append(_tool_diff(call_id=call_id, call_type="function", name=name, arguments=piece))
        else:
            parts.append(_tool_diff(arguments=piece))
    return b"".join(parts)


@pytest.mark.parametrize("step", [1, 3, 17, None])
def test_v14_structured_stream_reconstructs_ten_fragments_privately(step):
    emitted = []
    first_marks = []
    usage = {
        "prompt_tokens": 351, "completion_tokens": 32, "total_tokens": 383,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    end_pkt = _packet(usage=usage)
    end_pkt["timings"] = {"cache_n": 0, "prompt_n": 351, "predicted_n": 32}
    raw = _t3_fragments() + _event(_packet(finish="tool_calls")) + _event(end_pkt) + _DONE
    payload = stream.read_runtime_stream(
        io.BytesIO(_wire(raw, step=step)), 128, emitted.append,
        uncached_input=351, structured=True, allow_tool_calls=True,
        on_first_input=lambda: first_marks.append(True),
    )
    assert emitted == []
    assert first_marks == [True]
    assert payload["_tool_fragments"] == 10
    assert payload["_stream_reasoning_present"] is False
    choice = payload["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "b4Y6H2WlsyqENuX3wRaZ2EhoXgOSeyDk",
            "type": "function",
            "function": {"name": "get_fixture_value", "arguments": '{"code":"COBALT_17"}'},
        }],
    }
    assert payload["usage"] == {"completion_tokens": 32}


@pytest.mark.parametrize("allow_calls", [True, False])
def test_v06_v14_structured_stream_buffers_candidate_text_until_stop(allow_calls):
    emitted = []
    marks = []
    raw = (
        _event(_packet(delta={"role": "assistant", "content": None}))
        + _text("VERDE_")
        + _text("483")
        + _finish(count=7, reason="stop")
    )
    payload = stream.read_runtime_stream(
        io.BytesIO(_wire(raw)), 128, emitted.append,
        expected_input=406, structured=True, allow_tool_calls=allow_calls,
        on_first_input=lambda: marks.append(1),
    )
    assert emitted == []
    assert marks == [1]
    assert payload["choices"] == [{"message": {"content": "VERDE_483"}, "finish_reason": "stop"}]
    assert payload["usage"] == {"completion_tokens": 7}


@pytest.mark.parametrize("bad_stream,allow_calls", [
    # Divergent ID, name, or type across fragments
    (
        _tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments="{")
        + _tool_diff(call_id="id_2", arguments="}")
        + _finish(reason="tool_calls"),
        True,
    ),
    (
        _tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments="{")
        + _tool_diff(name="fn_b", arguments="}")
        + _finish(reason="tool_calls"),
        True,
    ),
    (
        _tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments="{")
        + _tool_diff(call_type="custom", arguments="}")
        + _finish(reason="tool_calls"),
        True,
    ),
    # Out-of-order: arguments before ID / name fixed
    (_tool_diff(arguments='{"a":1}') + _finish(reason="tool_calls"), True),
    (_tool_diff(call_id="id_1", call_type="function", arguments='{"a":1}') + _finish(reason="tool_calls"), True),
    # Invalid index or boolean index
    (_tool_diff(index=1, call_id="id_1", call_type="function", name="fn_a", arguments="{}") + _finish(reason="tool_calls"), True),
    (_tool_diff(index=True, call_id="id_1", call_type="function", name="fn_a", arguments="{}") + _finish(reason="tool_calls"), True),
    # Invalid ID or name characters
    (_tool_diff(call_id="bad space", call_type="function", name="fn_a", arguments="{}") + _finish(reason="tool_calls"), True),
    (_tool_diff(call_id="id_1", call_type="function", name="bad/name", arguments="{}") + _finish(reason="tool_calls"), True),
    # Multiple tool calls in one delta
    (
        _event(_packet(delta={"tool_calls": [
            {"index": 0, "id": "id_1", "type": "function", "function": {"name": "fn_a", "arguments": "{}"}},
            {"index": 1, "id": "id_2", "type": "function", "function": {"name": "fn_a", "arguments": "{}"}},
        ]})) + _finish(reason="tool_calls"),
        True,
    ),
    # Mixed visible content and tool calls
    (_text("thinking") + _tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments="{}") + _finish(reason="tool_calls"), True),
    (_tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments="{}") + _text(" ") + _finish(reason="tool_calls"), True),
    # Tool call when allow_tool_calls is False (tool_choice="none")
    (_tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments="{}") + _finish(reason="tool_calls"), False),
    # Incompatible finish_reason
    (_tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments="{}") + _finish(reason="stop"), True),
    (_tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments="{}") + _finish(reason="length"), True),
    (_text("plain text") + _finish(reason="tool_calls"), True),
    (_event(_packet(delta={"role": "assistant"})) + _finish(reason="tool_calls"), True),
    (_event(_packet(delta={"role": "assistant"})) + _finish(reason="stop"), True),
    # Reasoning content present in Direct structured stream
    (
        _event(_packet(delta={"reasoning_content": REASONING}))
        + _tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments="{}")
        + _finish(reason="tool_calls"),
        True,
    ),
    # Tool diff embedded inside finish chunk
    (
        _event(_packet(
            delta={"tool_calls": [{"index": 0, "id": "id_1", "type": "function", "function": {"name": "fn_a", "arguments": "{}"}}]},
            finish="tool_calls",
        )) + _event(_packet(usage={"completion_tokens": 5})) + _DONE,
        True,
    ),
    # Truncated before DONE
    (
        _tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments="{}")
        + _event(_packet(finish="tool_calls"))
        + _event(_packet(usage={"completion_tokens": 5})),
        True,
    ),
])
def test_v15_v16_structured_stream_rejects_malformed_or_divergent_sequences(bad_stream, allow_calls):
    with pytest.raises(stream.StreamProtocolError):
        stream.read_runtime_stream(
            io.BytesIO(_wire(bad_stream)), 128, lambda _: None,
            structured=True, allow_tool_calls=allow_calls,
        )


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_r5_structured_fragment_boundary(offset):
    fragments = stream.MAX_TOOL_FRAGMENTS + offset
    pieces = ["{", *([" "] * (fragments - 2)), "}"]
    first = _tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments=pieces[0])
    raw = first + b"".join(_tool_diff(arguments=x) for x in pieces[1:]) + _finish(reason="tool_calls")
    if offset > 0:
        with pytest.raises(stream.StreamProtocolError) as rejected:
            _parse_r5(raw)
        assert rejected.value.sse_code is SSECode.TOOL_FRAGMENT_LIMIT
    else:
        result = _parse_r5(raw)
        assert result["_tool_fragments"] == fragments
        assert _r5_arguments(result) == "".join(pieces)


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_r5_structured_utf8_argument_boundary(offset):
    target = stream.MAX_TOOL_ARGS_BYTES + offset
    arguments = '{"x":"' + "é" * 2048 + "a" * (target - 4104) + '"}'
    assert len(arguments.encode("utf-8")) == target
    raw = _tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments=arguments) + _finish(reason="tool_calls")
    if offset > 0:
        with pytest.raises(stream.StreamProtocolError) as rejected:
            _parse_r5(raw)
        assert rejected.value.sse_code is SSECode.TOOL_ARGUMENT_LIMIT
    else:
        assert _r5_arguments(_parse_r5(raw)) == arguments


def _parse_r5(raw):
    return stream.read_runtime_stream(
        io.BytesIO(_wire(raw, step=8192)), 512, lambda _: None, structured=True, allow_tool_calls=True,
    )


def _r5_arguments(payload):
    return payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("boundary,code", [
    ("event", SSECode.SSE_EVENT_LIMIT), ("records", SSECode.SSE_RECORD_LIMIT), ("body", SSECode.HTTP_BODY_LIMIT),
])
def test_r5_structured_transport_boundaries(boundary, code, offset):
    call = _tool_diff(call_id="id_1", call_type="function", name="fn_a", arguments="{}")
    valid = call + _finish(reason="tool_calls")
    if boundary == "event":
        noop = _event(_packet())
        size = stream.MAX_EVENT_BYTES + offset
        raw = noop[:-2] + b" " * (size - len(noop)) + b"\n\n" + valid
    elif boundary == "records":
        raw = b": ping\n\n" * (stream.MAX_RECORDS - 4 + offset) + valid
    else:
        target = stream.MAX_BODY_BYTES + offset
        full, tail = divmod(target - len(valid), stream.MAX_EVENT_BYTES)
        assert tail >= 3
        def comment(size):
            return b":" + b" " * (size - 3) + b"\n\n"
        raw = comment(stream.MAX_EVENT_BYTES) * full + comment(tail) + valid
        assert len(raw) == target
    if offset > 0:
        with pytest.raises(stream.StreamProtocolError) as rejected:
            _parse_r5(raw)
        assert rejected.value.sse_code is code
    else:
        assert _r5_arguments(_parse_r5(raw)) == "{}"


@pytest.mark.parametrize("envelope_bytes,fragments", [(10640, 40), (16730, 40), (22000, 40), (22000, 76)])
def test_r5_structured_accepts_identical_arguments_with_larger_envelopes(envelope_bytes, fragments):
    arguments = json.dumps({"code": "a" * 65}, separators=(",", ":"))
    assert len(arguments) == 76
    first_size = len(arguments) - fragments + 1
    pieces = [arguments[:first_size], *arguments[first_size:]]
    raw = []
    for index, piece in enumerate(pieces):
        function = {"arguments": piece}
        diff = {"index": 0, "function": function}
        if index == 0:
            function["name"] = "fn_a"
            diff.update(id="id_1", type="function")
        packet = _packet(delta={"tool_calls": [diff]})
        raw.append(_event(packet))
    remaining = envelope_bytes - sum(len(x) - 8 for x in raw)
    assert remaining >= 0
    width, extra = divmod(remaining, fragments)
    raw = [event[:-2] + b" " * (width + (index < extra)) + b"\n\n" for index, event in enumerate(raw)]
    assert sum(len(x) - 8 for x in raw) == envelope_bytes
    result = _parse_r5(b"".join(raw) + _finish(reason="tool_calls"))
    assert _r5_arguments(result) == arguments
    assert result["_tool_fragments"] == fragments
    assert result["_tool_event_bytes"] == envelope_bytes


def _r2_observed_fragment_pattern():
    arguments = json.dumps({"code": "a" * 92})
    # R1 stored only these lengths. The contents and event envelopes are synthetic.
    sizes = [1, 8, 7, 3, 1, 20, *([1] * 21), 2, *([1] * 12)]
    packets = []
    start = 0
    for width in sizes:
        function = {"arguments": arguments[start:start + width]}
        diff = {"index": 0, "function": function}
        if start == 0:
            function["name"] = "get_fixture_value"
            diff.update(id="synthetic-call", type="function")
        packets.append(_packet(delta={"tool_calls": [diff]}))
        start += width
    return packets, arguments, start


@pytest.mark.parametrize("expected", [
    SSECode.TOOL_TYPE_CHANGED, SSECode.CHOICE_INDEX, SSECode.JSON_DUPLICATE_KEY,
])
def test_r2_native_sse_distinguishes_rejections_with_same_fragment_projection(expected):
    packets, _, size = _r2_observed_fragment_pattern()
    assert size == 75 and len(packets) == 40
    raw = [_event(packet) for packet in packets]
    if expected is SSECode.TOOL_TYPE_CHANGED:
        packets[-1]["choices"][0]["delta"]["tool_calls"][0]["type"] = ""
        raw[-1] = _event(packets[-1])
    elif expected is SSECode.CHOICE_INDEX:
        packets[-1]["choices"][0]["index"] = 1
        raw[-1] = _event(packets[-1])
    else:
        raw[-1] = raw[-1].replace(b"data: {", b'data: {"id":"other",', 1)
    body = _event(_packet(delta={"role": "assistant"})) + b"".join(raw)
    with pytest.raises(stream.StreamProtocolError, match="^Invalid observed runtime stream$") as rejected:
        stream.read_runtime_stream(io.BytesIO(_wire(body, step=137)), 512, lambda _: None,
                                   structured=True, allow_tool_calls=True)
    error = rejected.value
    assert error.sse_code is expected
    progress = error.sse_progress
    assert progress.events_seen == 41 and progress.events_accepted == 40
    assert progress.argument_bytes == 74 and not progress.finish_accepted and not progress.done_seen


def test_r2_native_sse_accepts_valid_continuation_of_equivalent_fragment_sizes():
    packets, arguments, size = _r2_observed_fragment_pattern()
    body = b"".join(map(_event, packets)) + _tool_diff(arguments=arguments[size:]) + _finish(reason="tool_calls")
    payload = stream.read_runtime_stream(
        io.BytesIO(_wire(body, step=137)), 512, lambda _: None, structured=True, allow_tool_calls=True,
    )
    assert payload["_tool_fragments"] == 41
    call, = payload["choices"][0]["message"]["tool_calls"]
    assert call["function"]["arguments"] == arguments


def test_v14_coalesced_terminal_writes_frames_together():
    sent_buffers = []
    sock = mock.Mock()
    sock.send.side_effect = lambda buf: (sent_buffers.append(bytes(buf)), len(buf))[1]
    out = stream.StreamOutput(sock, "op-coalesced", 1.0)
    out._headers_written = True
    out._coalesce_terminal = True
    out.committed = (1, 12)
    assert out.terminal(stream.time.monotonic() + 2.0)
    assert len(sent_buffers) == 1
    assert out.measurements()["stream_events"] == 1


def test_v25_native_session_routes_reject_tool_parameters(runtime, pilot_api):
    with pilot_api() as (service, session, _, sid):
        path = f"/v1/chat/sessions/{sid}"
        for suffix in ("/turns", "/turns/stream"):
            for extra in (
                {"tools": [{"type": "function", "function": {"name": "fn", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}]},
                {"tool_choice": "auto"},
            ):
                conn, response = _request(
                    service, path + suffix, {**_body(), **extra},
                    accept="text/event-stream" if suffix.endswith("/stream") else "application/json",
                )
                try:
                    assert response.status == 400
                finally:
                    _clean(conn, response)
        assert session.turns == ()
        assert not any(call.args[0] == "POST" for call in runtime.http.return_value.request.call_args_list)
