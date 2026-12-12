"""Resident Direct adapter against the stateful simulated llama-server."""

from __future__ import annotations

import json
import socket
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from castlearq import _openai_compat as compat, _prolonged_chat as pilot, api, gguf_evaluation, main, model_store
from castlearq import runtime_artifact_observer as observation
from castlearq._resident_context import MemoryBreakdown, ResidentContextEstimate, ResidentMemoryEstimate
from castlearq.execution import ArtifactExecutionPreflight
from tests.test_generation_diagnostics import REASONING, runtime
from tests.test_observed_chat_stream import _DONE, _chunk, _event, _packet, _text, _wire
from tests.test_openai_compat import (
    _CHAT, _HTTP, _KEY, _MODELS, _AUTH, adapter, chunks, client, is_ready, post_body, posts, request,
    upstream_stream, wait_for,
)
from tests.test_prolonged_chat import clock, joined, launch, open_pilot

_ERASE = "/slots/0?action=erase"
_SLOTS = "/slots?fail_on_no_slot=1"


def resident_finish(count=7, *, cached=0):
    end = _packet(usage={
        "prompt_tokens": 20, "completion_tokens": count, "total_tokens": 20 + count,
        "prompt_tokens_details": {"cached_tokens": cached},
    })
    end["timings"] = {"cache_n": cached, "prompt_n": 20, "predicted_n": count}
    return _event(_packet(finish="stop")) + _event(end) + _DONE


def test_resident_cli_requires_explicit_direct_adapter(capsys):
    for arguments in ({}, {"openai_compatible": True}, {"observed_chat_reasoning_mode": "direct"}):
        assert main.serve_command(openai_resident=True, **arguments) == 2
        assert "--openai-resident requires" in capsys.readouterr().err
    with pytest.raises(api.APIConfigurationError, match="Direct"):
        api.build_server(openai_resident=True)


@pytest.mark.parametrize("context_size", [None, 32768, 65536, 25088, "auto"])
def test_resident_cli_passes_opt_in_to_serve(monkeypatch, context_size):
    target = pilot.EXPERIMENTAL_TARGET
    loader = mock.Mock(chat_generation_timeout_seconds=45)
    monkeypatch.setattr(main, "LlamaServerLoadObserver", mock.Mock(return_value=loader))
    serving = mock.Mock(return_value=0)
    monkeypatch.setattr(main, "serve", serving)
    monkeypatch.setenv("CASTLEARQ_OPENAI_API_KEY", _KEY)
    monkeypatch.setattr(sys, "argv", [
        "castlearq", "serve", "--openai-compatible", "--openai-resident", "--observed-chat-reasoning-mode", "direct",
        "--llama-server", "/tmp/synthetic-llama-server", "--llama-server-sha256", target.executable_sha,
        "--observed-content-id", target.content_id, "--observed-vulkan",
        target.device, target.pci, "/tmp/synthetic-icd.json", target.plugin_sha,
        "--observed-chat-max-generation-tokens", "2048", "--observed-chat-operation-timeout-seconds", "240",
        *([] if context_size is None else ["--openai-resident-context-size", str(context_size)]),
    ])
    assert main.main() == 0
    assert serving.call_args.kwargs["openai_resident"] is True
    assert serving.call_args.kwargs["pilot_policy"].resident_context_size == context_size


@pytest.mark.parametrize("reported", [25088, 16384])
def test_auto_context_only_offers_confirmed_capacity(adapter, reported):
    expected = 25088
    estimate = ResidentContextEstimate(262144, expected, ResidentMemoryEstimate(
        MemoryBreakdown(15088, 1717, 520), MemoryBreakdown(682, 0, 36),
    ))
    with adapter(resident=True, resident_context="auto", context_estimate=estimate,
                 reported_context=reported, model_context=262144, ready=reported == expected,
                 allow_quarantine=reported != expected) as (server, state, observer):
        observer.estimate_resident_context.assert_called_once()
        if reported != expected:
            wait_for(lambda: state.processes and state.processes[0].poll() is not None)
            assert not is_ready(server)
            assert not posts(state)
        else:
            assert state.argv[state.argv.index("--ctx-size") + 1] == str(expected)
            assert request(server, "GET", _MODELS)[1]["data"][0]["castlearq_context"] == {
                "native_tokens": 262144, "recommended_tokens": expected, "requested_tokens": expected,
                "effective_tokens": expected, "max_output_tokens": 2048,
                "input_tokens_at_max_output": expected - 2049, "reserved_tokens": 1,
            }


def test_expanded_context_requires_resident_before_runtime_probe(monkeypatch, capsys):
    observer = mock.Mock()
    monkeypatch.setattr(main, "LlamaServerLoadObserver", observer)
    assert main.serve_command(openai_resident_context_size=32768) == 2
    assert "requires --openai-resident" in capsys.readouterr().err
    observer.assert_not_called()


@pytest.mark.parametrize("context_size", [32768, 65536])
def test_expanded_resident_counts_and_enforces_exact_boundary(adapter, context_size):
    with adapter(resident=True, resident_context=context_size, reported_context=context_size,
                 model_context=262144) as (server, state, observer):
        assert state.argv[state.argv.index("--ctx-size") + 1] == str(context_size)
        assert observer.chat_context_policy(Path(state.argv[state.argv.index("--model") + 1])).max_tokens == 16384
        pid = state.processes[0].pid
        for count in (context_size // 2, context_size - 18, context_size - 17):
            before = len(posts(state))
            state.count = count
            status, result, _ = request(server, "POST", _CHAT, post_body(max_tokens=16))
            assert status == 200
            native = posts(state)[before:]
            assert result["usage"]["prompt_tokens"] == count
            assert [item[0] for item in native] == [_CHAT + "/input_tokens", _CHAT, _ERASE]
            assert native[0][1] == native[1][1]
            wait_for(lambda: is_ready(server))
            assert state.processes[-1].pid == pid
            assert state.tokens == 0


@pytest.mark.parametrize(("count", "output"), [(32768 - 17, 17), (32768, 16)])
def test_expanded_resident_rejects_over_budget_before_generation(adapter, count, output):
    with adapter(resident=True, resident_context=32768, reported_context=32768,
                 model_context=65536, count=count) as (server, state, _):
        status, result, _ = request(server, "POST", _CHAT, post_body(max_tokens=output))
        assert status == 400 and result["error"]["code"] == "context_length_exceeded"
        assert [item[0] for item in posts(state)] == [_CHAT + "/input_tokens"]


def test_expanded_resident_does_not_offer_reduced_runtime_context(adapter):
    with adapter(resident=True, resident_context=32768, model_context=65536, ready=False,
                 allow_quarantine=True) as (server, state, _):
        wait_for(lambda: state.processes and state.processes[0].poll() is not None)
        assert not is_ready(server)
        assert not posts(state)


def test_expanded_resident_respects_model_declaration(adapter, runtime):
    with pytest.raises(api.APIConfigurationError, match="verified local model and runtime"):
        with adapter(resident=True, resident_context=32768, model_context=16384):
            pytest.fail("listener should not bind")
    runtime.popen.assert_not_called()


def test_resident_validates_runtime_options_before_binding(runtime, monkeypatch):
    _, _, observer, _, _ = open_pilot(runtime, monkeypatch, reasoning_mode="direct", create=False)
    monkeypatch.setattr(compat, "OpenAIServer", mock.Mock(side_effect=AssertionError("unexpected listener")))
    with pytest.raises(api.APIConfigurationError, match="verified local model and runtime"):
        api.build_server(
            catalog=(), model_store=api.ModelStore(runtime.artifact.parents[2]),
            server_load_observer=observer, observed_content_id=runtime.content_id,
            pilot_policy=pilot.ProlongedChatPolicy(2048, "direct"),
            openai_compatible=True, openai_resident=True, openai_key=_KEY,
        )
    assert not runtime.popen.called


def test_resident_json_and_sse_reuse_exact_revisions(adapter, runtime, monkeypatch, caplog):
    first = [
        {"role": "system", "content": "shared synthetic system"},
        {"role": "user", "content": "client alpha"},
        {"role": "assistant", "content": "alpha history"},
        {"role": "user", "content": "alpha current"},
    ]
    second = [first[0], {"role": "user", "content": "client beta"}]
    receipts = []
    publish = pilot.ProlongedTurn.publish

    def published(self, receipt, commit):
        result = publish(self, receipt, commit)
        receipts.append(receipt)
        return result

    monkeypatch.setattr(pilot.ProlongedTurn, "publish", published)
    with adapter(resident=True) as (server, state, _):
        pid = state.processes[0].pid
        assert state.argv[state.argv.index("--parallel") + 1] == "1"
        assert state.argv[state.argv.index("--cache-ram") + 1] == "0"
        assert state.argv[state.argv.index("--ctx-checkpoints") + 1] == "0"
        assert "--no-cache-prompt" in state.argv and "--no-cache-idle-slots" in state.argv
        directory = Path(state.argv[state.argv.index("--slot-save-path") + 1])
        assert directory.stat().st_mode & 0o777 == 0o500
        for verb, path in [("GET", "/slots"), ("GET", "/metrics"),
                           ("POST", _ERASE), ("POST", "/slots/0?action=restore"),
                           ("GET", "/v1/stream")]:
            assert request(server, verb, path, {} if verb == "POST" else None)[0] == 404
        for fields in ({"id_slot": 0}, {"cache_prompt": True}, {"resident": False}):
            assert request(server, "POST", _CHAT, post_body(**fields))[0] == 400
        status, result, _ = request(server, "POST", _CHAT, post_body(messages=first))
        assert status == 200 and result["usage"] == {"prompt_tokens": 20, "completion_tokens": 16, "total_tokens": 36}
        assert state.tokens == 0
        wait_for(lambda: is_ready(server))
        with upstream_stream(runtime, state, _chunk(_text("beta delta"))) as wire:
            conn, response = client(server, "POST", _CHAT,
                                    post_body(messages=second, stream=True, stream_options={"include_usage": True}))
            try:
                assert response.status == 200
                events = chunks(response)
                assert next(events)["choices"][0]["delta"] == {"role": "assistant"}
                assert next(events)["choices"][0]["delta"] == {"content": "beta delta"}
                assert request(server, "POST", _CHAT, post_body())[0] == 429
                wire.sendall(_wire(resident_finish()))
                tail = list(events)
                assert tail[-1] == "[DONE]"
                assert tail[0]["choices"][0]["finish_reason"] == "stop"
                assert tail[1]["usage"] == {"prompt_tokens": 20, "completion_tokens": 7, "total_tokens": 27}
            finally:
                response.close()
                conn.close()
        wait_for(lambda: is_ready(server))
        assert [p.pid for p in state.processes] == [pid]
        assert state.tokens == 0 and state.task == 2
        assert len(receipts) == 2 and receipts[0] is not receipts[1]
        assert receipts[0].observed_at < receipts[1].observed_at
        assert server._slot._generation == 2
        assert len([url for url, _, _ in state.calls if url == _ERASE]) == 2
        native = [(url, body) for url, body, _ in posts(state) if url != _ERASE]
        assert [body["messages"] for _, body in native] == [first, first, second, second]
        for _, body in native:
            assert (body["id_slot"], body["cache_prompt"], body["cache_reuse"]) == (0, False, 0)
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert all(headers["Authorization"] == "Bearer " + state.internal_key for _, _, headers in state.calls)
        assert state.internal_key != _KEY
        assert all(secret not in caplog.text for secret in (REASONING, _KEY, state.internal_key, "alpha history"))
    assert not directory.exists()


def test_resident_hashes_repeat_for_turn_and_reoffer(adapter, runtime, monkeypatch):
    seen = {}
    for module, name, label in (
        (observation, "_fingerprint_file", "fingerprint"), (gguf_evaluation, "_sha256_file", "evaluation"),
        (model_store, "_sha256", "resolve"),
    ):
        original = getattr(module, name)

        def fingerprint(path, original=original, label=label):
            if path == runtime.artifact:
                seen.setdefault(threading.current_thread().name, []).append(label)
            return original(path)

        monkeypatch.setattr(module, name, fingerprint)
    original_validate = ArtifactExecutionPreflight.validate

    def preflight(owner, artifact):
        result = original_validate(owner, artifact)
        if result.path == runtime.artifact:
            seen.setdefault(threading.current_thread().name, []).append("preflight")
        return result

    monkeypatch.setattr(ArtifactExecutionPreflight, "validate", preflight)
    expected = ["evaluation", "fingerprint", "preflight", "resolve"]
    with adapter(resident=True) as (server, state, _):
        assert sorted(seen["openai-runtime-owner"]) == expected
        assert request(server, "POST", _CHAT, post_body())[0] == 200
        wait_for(lambda: is_ready(server))
        assert sorted(seen["gguf-pilot-turn"]) == expected
        assert sorted(seen["openai-runtime-owner"]) == sorted(expected * 2)
        assert request(server, "POST", _CHAT, post_body())[0] == 200
        wait_for(lambda: is_ready(server))
        assert sorted(seen["gguf-pilot-turn"]) == sorted(expected * 2)
        assert sorted(seen["openai-runtime-owner"]) == sorted(expected * 3)
        assert len(state.processes) == 1


@pytest.mark.parametrize("fault", ["erase_denied", "erase_malformed", "retained", "wrong_slot", "active", "deferred",
                                  "missing_counters", "wrong_task", "wrong_erase_count"])
def test_resident_invalid_sanitation_retires_without_success(adapter, runtime, fault):
    with adapter(resident=True) as (server, state, observer):
        previous = state.processes[0]
        erased = False

        def controls(path):
            nonlocal erased
            if state.processes[-1] is not previous:
                return None
            if path == _ERASE:
                erased = True
                if fault == "erase_denied":
                    return runtime.response(401, {"error": REASONING})
                if fault == "erase_malformed":
                    return mock.Mock(status=200, read=mock.Mock(return_value=b"{"))
                if fault == "wrong_erase_count":
                    return runtime.response(200, {"id_slot": 0, "n_erased": state.tokens + 1})
                if fault == "retained":
                    return runtime.response(200, {"id_slot": 0, "n_erased": state.tokens})
            if erased and path == _SLOTS and fault in {"wrong_slot", "active", "missing_counters", "wrong_task"}:
                slot = dict(id=0, n_ctx=16384, is_processing=False, speculative=False,
                            n_prompt_tokens=0, id_task=state.task)
                if fault == "wrong_slot":
                    slot["id"] = 1
                elif fault == "active":
                    slot["is_processing"] = True
                elif fault == "missing_counters":
                    slot.pop("n_prompt_tokens")
                    slot.pop("id_task")
                else:
                    slot["id_task"] += 1
                return runtime.response(200, [slot])
            if erased and path == "/metrics" and fault == "deferred":
                return mock.Mock(status=200, read=mock.Mock(
                    return_value=b"llamacpp:requests_processing 0\nllamacpp:requests_deferred 1\n",
                ))
            return None

        state.controls = controls
        code, payload, _ = request(server, "POST", _CHAT, post_body())
        assert code == 503 and payload["error"]["code"] == "runtime_unavailable"
        assert REASONING not in repr(payload)
        wait_for(lambda: is_ready(server))
        assert previous.poll() == 0 and len(state.processes) == 2
        assert not observer.prolonged_chat_quarantined()


def test_resident_lost_identity_quarantines_without_signalling_other_process(adapter, runtime, monkeypatch):
    with adapter(resident=True, allow_quarantine=True) as (server, state, observer):
        original_identity = observation._process_birth
        runtime.popen.reset_mock()
        previous = state.processes[0]

        def controls(path):
            if path == _ERASE:
                monkeypatch.setattr(observation, "_process_birth", lambda _: "replacement")
            return None

        state.controls = controls
        assert request(server, "POST", _CHAT, post_body())[0] == 503
        assert observer.prolonged_chat_quarantined()
        assert not is_ready(server) and not runtime.popen.called
        assert previous.poll() is None
        assert request(server, "POST", _CHAT, post_body())[0] == 503
        monkeypatch.setattr(observation, "_process_birth", original_identity)


def test_resident_worker_barrier_precedes_erase_and_egress(adapter, monkeypatch):
    published, resume = threading.Event(), threading.Event()
    original = pilot.ProlongedTurn.publish

    def slow_worker(self, receipt, commit):
        original(self, receipt, commit)
        published.set()
        assert resume.wait(3)

    monkeypatch.setattr(pilot.ProlongedTurn, "publish", slow_worker)
    with adapter(resident=True) as (server, state, _):
        worker, calls = launch(lambda: request(server, "POST", _CHAT, post_body()))
        try:
            assert published.wait(3)
            assert calls == [] and not any(path == _ERASE for path, _, _ in state.calls)
            assert request(server, "POST", _CHAT, post_body())[0] == 429
        finally:
            resume.set()
        joined(worker)
        assert calls[0][0] == 200
        assert any(path == _ERASE for path, _, _ in state.calls)


@pytest.mark.parametrize("trigger", ["disconnect", "shutdown_sanitizing", "timeout"])
def test_resident_erase_blocked_retires_and_never_releases_slot(adapter, runtime, monkeypatch, clock, trigger):
    monkeypatch.setattr(compat, "time", SimpleNamespace(monotonic=clock.monotonic, time=lambda: 1000))
    entered, resume = threading.Event(), threading.Event()

    def controls(path):
        if path == _ERASE:
            entered.set()
            assert resume.wait(3)
        return None

    with adapter(resident=True, allow_quarantine=trigger == "timeout") as (server, state, observer):
        state.controls = controls
        conn = _HTTP("127.0.0.1", server.server_port, timeout=4)
        conn.request("POST", _CHAT, json.dumps(post_body()), {**_AUTH, "Content-Type": "application/json"})
        try:
            assert entered.wait(3)
            assert request(server, "POST", _CHAT, post_body())[0] == 429
            if trigger == "disconnect":
                conn.sock.shutdown(socket.SHUT_RDWR)
            elif trigger == "shutdown_sanitizing":
                server._slot.begin_shutdown()
            else:
                clock.shift(10)
                wait_for(observer.prolonged_chat_quarantined)
                assert request(server, "POST", _CHAT, post_body())[0] == 503
            resume.set()
            if trigger != "disconnect":
                with conn.getresponse() as response:
                    assert response.status == 503
            wait_for(lambda: state.processes[0].poll() == 0)
            if trigger == "disconnect":
                wait_for(lambda: is_ready(server))
                assert len(state.processes) == 2
            else:
                assert not is_ready(server) and len(state.processes) == 1
        finally:
            resume.set()
            conn.close()


def test_resident_shutdown_during_reservation(adapter, monkeypatch):
    reserved, resume = threading.Event(), threading.Event()
    original = compat._RuntimeSlot.starts_turn

    def starts(self, turn):
        reserved.set()
        assert resume.wait(3)
        original(self, turn)

    monkeypatch.setattr(compat._RuntimeSlot, "starts_turn", starts)
    with adapter(resident=True) as (server, state, _):
        worker, result = launch(lambda: request(server, "POST", _CHAT, post_body()))
        try:
            assert reserved.wait(3)
            server._slot.begin_shutdown()
        finally:
            resume.set()
        joined(worker)
        assert result[0][0] == 409
        wait_for(lambda: state.processes[0].poll() == 0)
        assert not posts(state)


def test_resident_past_reservation_cannot_emit_cancel_renew_publish_or_sanitize(adapter, monkeypatch):
    reservations, operations = [], []
    claim = compat._RuntimeSlot.claim
    run = pilot.ProlongedTurn.run

    def record_claim(self):
        lease = claim(self)
        reservations.append(lease)
        return lease

    def record_run(self, work):
        operations.append(self)
        return run(self, work)

    monkeypatch.setattr(compat._RuntimeSlot, "claim", record_claim)
    monkeypatch.setattr(pilot.ProlongedTurn, "run", record_run)
    started, resume = threading.Event(), threading.Event()
    with adapter(resident=True) as (server, state, _):
        assert request(server, "POST", _CHAT, post_body())[0] == 200
        wait_for(lambda: is_ready(server))

        def stalled():
            started.set()
            assert resume.wait(3)
            return mock.Mock(status=502, read=mock.Mock(return_value=b"{}"))

        state.result = stalled
        worker, replies = launch(lambda: request(server, "POST", _CHAT, post_body()))
        try:
            assert started.wait(3)
            old, current = reservations
            a, b = operations
            assert old.generation + 1 == current.generation and a is not b
            assert not server._slot.has_authority(old) and server._slot.has_authority(current)
            n = len(state.calls)
            assert not a.revoke(pilot.ProlongedTurnError("generation", "cancelled"))
            a._renew_evidence()
            with pytest.raises(pilot.ProlongedTurnError):
                a.publish(None, lambda: pytest.fail("late publish"))
            with pytest.raises(pilot.ProlongedTurnError):
                a._stream_check_locked()
            with pytest.raises(observation.RuntimeObservationError, match="no longer owns"):
                server._slot.sanitize(old, lambda: None, 0)
            server._slot.release(old, None)
            assert len(state.calls) == n and server._slot.has_authority(current)
            assert request(server, "POST", _CHAT, post_body())[0] == 429
        finally:
            resume.set()
        joined(worker)
        assert replies[0][0] == 502


@pytest.mark.parametrize("fault", ["erase", "cache"])
def test_resident_sse_failure_keeps_only_provisional_content(adapter, runtime, fault):
    with adapter(resident=True) as (server, state, _), upstream_stream(runtime, state, _chunk(_text("provisional"))) as wire:
        if fault == "erase":
            state.controls = lambda path: runtime.response(409, {"error": REASONING}) if path == _ERASE else None
        conn, response = client(server, "POST", _CHAT, post_body(stream=True))
        try:
            stream = chunks(response)
            assert next(stream)["choices"][0]["delta"] == {"role": "assistant"}
            assert next(stream)["choices"][0]["delta"] == {"content": "provisional"}
            wire.sendall(_wire(resident_finish(cached=int(fault == "cache"))))
            tail = list(stream)
            assert len(tail) == 1 and "error" in tail[0] and REASONING not in repr(tail)
            if fault == "cache":
                assert not any(path == _ERASE for path, _, _ in state.calls)
        finally:
            response.close()
            conn.close()


def test_resident_failed_retirement_quarantines(adapter, runtime, monkeypatch):
    with adapter(resident=True, allow_quarantine=True) as (server, state, observer):
        state.controls = lambda path: runtime.response(500, {}) if path == _ERASE else None
        monkeypatch.setattr(observation, "_stop_server", mock.Mock(
            side_effect=observation.RuntimeObservationError("private stop diagnostic"),
        ))
        assert request(server, "POST", _CHAT, post_body())[0] == 503
        assert observer.prolonged_chat_quarantined()
        assert not is_ready(server) and len(state.processes) == 1


def test_resident_reoffer_rechecks_and_retires_if_slot_changed(adapter, runtime):
    with adapter(resident=True) as (server, state, observer):
        old = state.processes[0]

        def changed(path):
            if path == _SLOTS and threading.current_thread().name == "openai-runtime-owner" and state.task is not None:
                return runtime.response(200, [dict(
                    id=0, n_ctx=16384, is_processing=False, speculative=False, n_prompt_tokens=1, id_task=state.task,
                )])
            return None

        state.controls = changed
        assert request(server, "POST", _CHAT, post_body())[0] == 200
        wait_for(lambda: is_ready(server))
        assert old.poll() == 0 and len(state.processes) == 2
        assert not observer.prolonged_chat_quarantined()


def test_resident_incomplete_terminal_delivery_forces_new_runtime(adapter, runtime, monkeypatch):
    monkeypatch.setattr(compat._ChatStream, "terminal", lambda *args, **kwargs: False)
    with adapter(resident=True) as (server, state, _), upstream_stream(runtime, state, _chunk(_text("draft"))) as wire:
        old = state.processes[0]
        conn, response = client(server, "POST", _CHAT, post_body(stream=True))
        try:
            stream = chunks(response)
            assert next(stream)["choices"][0]["delta"] == {"role": "assistant"}
            assert next(stream)["choices"][0]["delta"] == {"content": "draft"}
            wire.sendall(_wire(resident_finish()))
            assert list(stream) == []
        finally:
            response.close()
            conn.close()
        wait_for(lambda: is_ready(server))
        assert any(path == _ERASE for path, _, _ in state.calls)
        assert old.poll() == 0 and len(state.processes) == 2


def test_resident_shutdown_during_resolution_skips_further_admission(adapter, monkeypatch):
    started, proceed = threading.Event(), threading.Event()
    original = api.ModelArtifactResolver.resolve

    def resolve(self, *args, **kwargs):
        resolved = original(self, *args, **kwargs)
        if threading.current_thread().name == "openai-runtime-owner":
            started.set()
            assert proceed.wait(5)
        return resolved

    with adapter(resident=True) as (server, state, _):
        monkeypatch.setattr(api.ModelArtifactResolver, "resolve", resolve)
        assert request(server, "POST", _CHAT, post_body())[0] == 200
        try:
            assert started.wait(5)
            unexpected_admission = mock.Mock(side_effect=AssertionError("reoffer continued after shutdown"))
            monkeypatch.setattr(api, "prepare_execute_evaluation", unexpected_admission)
            server.shutdown()
            slot = server._slot
            worker, _ = launch(server.server_close)
            assert slot.closing.wait(5)
            wait_for(lambda: state.processes[0].poll() == 0)
            proceed.set()
            joined(worker)
            assert not unexpected_admission.called
            assert not slot._worker.is_alive()
            assert [path for path, _, _ in posts(state)] == [_CHAT + "/input_tokens", _CHAT, _ERASE]
        finally:
            proceed.set()


def test_resident_tools_cli_forwards_both_opt_ins(monkeypatch):
    target = pilot.EXPERIMENTAL_TARGET
    loader = mock.Mock(chat_generation_timeout_seconds=45)
    monkeypatch.setattr(main, "LlamaServerLoadObserver", mock.Mock(return_value=loader))
    serving = mock.Mock(return_value=0)
    monkeypatch.setattr(main, "serve", serving)
    monkeypatch.setenv("CASTLEARQ_OPENAI_API_KEY", _KEY)
    monkeypatch.setattr(sys, "argv", [
        "castlearq", "serve", "--openai-compatible", "--openai-resident", "--openai-tools",
        "--observed-chat-reasoning-mode", "direct",
        "--llama-server", "/tmp/synthetic-llama-server", "--llama-server-sha256", target.executable_sha,
        "--observed-content-id", target.content_id, "--observed-vulkan",
        target.device, target.pci, "/tmp/synthetic-icd.json", target.plugin_sha,
        "--observed-chat-max-generation-tokens", "2048", "--observed-chat-operation-timeout-seconds", "240",
    ])
    assert main.main() == 0
    assert serving.call_args.kwargs["openai_resident"] is True
    assert serving.call_args.kwargs["openai_tools"] is True


def test_v18_v20_resident_multiturn_tool_calling_and_isolation(adapter, runtime, monkeypatch, caplog):
    from tests.test_openai_compat import FIXTURE_TOOL, _sse_tool_stream, runtime_response, tool_completion_json

    caplog.set_level("INFO")
    receipts = []
    publish = pilot.ProlongedTurn.publish

    def record_publish(self, receipt, commit):
        out = publish(self, receipt, commit)
        receipts.append(receipt)
        return out

    monkeypatch.setattr(pilot.ProlongedTurn, "publish", record_publish)
    with adapter(resident=True, tools=True, count=351) as (server, state, _):
        pid = state.processes[0].pid
        assert "--jinja" in state.argv and "--no-cache-prompt" in state.argv and "--slots" in state.argv

        # Turn 1 (T1): JSON tool call
        state.result = lambda: runtime_response(tool_completion_json(prompt_tokens=351, completion_tokens=32))
        code1, body1, _ = request(server, "POST", _CHAT, post_body(tools=[FIXTURE_TOOL], max_tokens=128))
        assert code1 == 200 and state.tokens == 0
        call_msg = body1["choices"][0]["message"]
        assert body1["choices"][0]["finish_reason"] == "tool_calls"
        assert call_msg["content"] is None
        assert call_msg["tool_calls"][0]["function"] == {"name": "get_fixture_value", "arguments": '{"code":"COBALT_17"}'}
        wait_for(lambda: is_ready(server))

        # Turn 2 (T2): Correlated tool result -> text stop
        state.count = 406
        cont = {
            "id": "runtime-t2",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "VERDE_483"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 406, "completion_tokens": 7, "total_tokens": 413,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            "timings": {"cache_n": 0, "prompt_n": 406, "predicted_n": 7},
        }
        state.result = lambda: runtime_response(cont)
        t2_messages = [
            {"role": "user", "content": "fetch COBALT_17"},
            call_msg,
            {"role": "tool", "tool_call_id": call_msg["tool_calls"][0]["id"], "content": "VERDE_483"},
        ]
        code2, body2, _ = request(
            server, "POST", _CHAT, post_body(messages=t2_messages, tools=[FIXTURE_TOOL], max_tokens=128),
        )
        assert code2 == 200 and state.tokens == 0
        assert body2["choices"][0] == {
            "index": 0, "message": {"role": "assistant", "content": "VERDE_483"},
            "finish_reason": "stop", "logprobs": None,
        }
        wait_for(lambda: is_ready(server))

        # Turn 3 (T3): 10-fragment SSE tool call with include_usage=True
        state.count = 351
        with upstream_stream(runtime, state, _wire(_sse_tool_stream(prompt_tokens=351, completion_tokens=32))):
            conn, response = client(
                server, "POST", _CHAT,
                post_body(tools=[FIXTURE_TOOL], stream=True, max_tokens=128, stream_options={"include_usage": True}),
            )
            try:
                assert response.status == 200
                ev = list(chunks(response))
                assert ev[0]["choices"][0]["delta"] == {"role": "assistant"}
                assert ev[1]["choices"][0]["delta"]["tool_calls"][0]["function"] == {
                    "name": "get_fixture_value", "arguments": '{"code":"COBALT_17"}',
                }
                assert ev[2]["choices"][0]["finish_reason"] == "tool_calls"
                assert ev[3]["usage"] == {"prompt_tokens": 351, "completion_tokens": 32, "total_tokens": 383}
                assert ev[4] == "[DONE]"
            finally:
                response.close()
                conn.close()
        wait_for(lambda: is_ready(server))

        # Turn 4: Independent plain-text request without tools proves zero retained tool state
        state.count = 20
        state.result = None
        code4, body4, _ = request(server, "POST", _CHAT, post_body(messages=[{"role": "user", "content": "independent"}]))
        assert code4 == 200 and body4["choices"][0]["finish_reason"] == "stop"
        wait_for(lambda: is_ready(server))

        assert [p.pid for p in state.processes] == [pid]
        assert server._slot._generation == 4
        assert len(receipts) == 4 and len({id(r) for r in receipts}) == 4
        assert all(receipts[i].observed_at < receipts[i + 1].observed_at for i in range(3))
        assert len([url for url, _, _ in state.calls if url == _ERASE]) == 4
        native_posts = [(url, body) for url, body, _ in posts(state) if url != _ERASE]
        for _, body in native_posts:
            assert (body["id_slot"], body["cache_prompt"], body["cache_reuse"]) == (0, False, 0)
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
        # Turn 4 count & generation have no tools / tool_choice leaked from Turns 1-3
        assert "tools" not in native_posts[-1][1] and "tool_choice" not in native_posts[-1][1]
        for secret in ("COBALT_17", "VERDE_483", "get_fixture_value", _KEY, state.internal_key):
            assert secret not in caplog.text


def test_v20_v21_resident_sse_tool_call_waits_for_erase_and_withholds_on_erase_failure(adapter, runtime):
    from tests.test_openai_compat import FIXTURE_TOOL, _sse_tool_stream

    erase_entered, release_erase = threading.Event(), threading.Event()
    with adapter(resident=True, tools=True, count=351) as (server, state, _):
        initial_pid = state.processes[0].pid

        def hold_erase(path):
            if path == _ERASE:
                erase_entered.set()
                assert release_erase.wait(3)
            return None

        state.controls = hold_erase
        with upstream_stream(runtime, state, _wire(_sse_tool_stream())):
            conn, response = client(server, "POST", _CHAT, post_body(tools=[FIXTURE_TOOL], stream=True, max_tokens=128))
            try:
                received = chunks(response)
                assert next(received)["choices"][0]["delta"] == {"role": "assistant"}
                assert erase_entered.wait(3)
                # While resident slot erase is still in flight, zero tool_calls have reached the client!
                reader, tail_box = launch(lambda: list(received))
                threading.Event().wait(0.05)
                assert reader.is_alive() and tail_box == []
                release_erase.set()
                joined(reader)
                assert tail_box[0][-1] == "[DONE]"
                assert tail_box[0][0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "get_fixture_value"
            finally:
                release_erase.set()
                response.close()
                conn.close()
        wait_for(lambda: is_ready(server))
        assert [p.pid for p in state.processes] == [initial_pid]

        # Now fail /slots/0?action=erase: tool call MUST NOT be published and resident process MUST retire!
        state.controls = lambda path: runtime.response(500, {"error": REASONING}) if path == _ERASE else None
        with upstream_stream(runtime, state, _wire(_sse_tool_stream())):
            conn, response = client(server, "POST", _CHAT, post_body(tools=[FIXTURE_TOOL], stream=True, max_tokens=128))
            try:
                events = list(chunks(response))
                assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
                assert events[1:] == [compat._UNAVAILABLE.body()]
                assert "tool_calls" not in repr(events) and "COBALT_17" not in repr(events)
            finally:
                response.close()
                conn.close()
        state.controls = None
        wait_for(lambda: is_ready(server))
        assert state.processes[0].poll() == 0 and len(state.processes) == 2


def test_v21_resident_incomplete_tool_terminal_delivery_retires_process(adapter, runtime, monkeypatch):
    from tests.test_openai_compat import FIXTURE_TOOL, _sse_tool_stream

    monkeypatch.setattr(compat._StructuredChatStream, "terminal", lambda *args, **kwargs: False)
    with adapter(resident=True, tools=True, count=351) as (server, state, _):
        old_proc = state.processes[0]
        with upstream_stream(runtime, state, _wire(_sse_tool_stream())):
            conn, response = client(server, "POST", _CHAT, post_body(tools=[FIXTURE_TOOL], stream=True, max_tokens=128))
            try:
                ev = list(chunks(response))
                assert len(ev) == 1 and ev[0]["choices"][0]["delta"] == {"role": "assistant"}
            finally:
                response.close()
                conn.close()
        wait_for(lambda: is_ready(server))
        assert any(path == _ERASE for path, _, _ in state.calls)
        assert old_proc.poll() == 0 and len(state.processes) == 2


def test_v17_v28_resident_shutdown_during_tool_accumulation_reaps_without_publishing(adapter, runtime):
    from tests.test_observed_chat_stream import _tool_diff
    from tests.test_openai_compat import FIXTURE_TOOL

    partial_tool = (
        _event(_packet(delta={"role": "assistant", "content": None}))
        + _tool_diff(call_id="call_partial_1", call_type="function", name="get_fixture_value", arguments='{"code":')
    )
    with adapter(resident=True, tools=True, count=351) as (server, state, _), upstream_stream(
        runtime, state, _chunk(partial_tool),
    ):
        conn, response = client(server, "POST", _CHAT, post_body(tools=[FIXTURE_TOOL], stream=True, max_tokens=128))
        try:
            ev = chunks(response)
            assert next(ev)["choices"][0]["delta"] == {"role": "assistant"}
            server.shutdown()
            closer, _ = launch(server.server_close)
            tail = list(ev)
            assert tail == [compat._CANCELLED.body()]
            assert "call_partial_1" not in repr(tail) and "code" not in repr(tail[0].get("choices", ""))
            joined(closer)
            assert state.processes[0].poll() == 0
        finally:
            response.close()
            conn.close()
