"""Simulated operator, HTTP, physical identity and race tests for CA-M02.09-B."""

import hashlib
import json
import os
import socket
import threading
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

import pytest

from castlearq import _prolonged_chat as pilot, api, chat, main as cli
from castlearq import runtime_artifact_observer as observation
from tests.test_generation_diagnostics import HISTORY, MARKERS, PROMPT, VISIBLE, completion, events, runtime
from tests.test_llama_server_load_observer import gguf_header


def operator_flags():
    pinned = pilot.EXPERIMENTAL_TARGET
    return {
        "llama_server": "/fixture/llama-server",
        "llama_server_sha256": pinned.executable_sha,
        "observed_content_id": pinned.content_id,
        "observed_vulkan": [pinned.device, pinned.pci, "/fixture/intel_icd.json", pinned.plugin_sha],
    }


@pytest.mark.parametrize(("tokens", "seconds", "legacy"), [
    (None, 240, None), (2048, None, None), (True, 240, None),
    (1022, 240, None), (2049, 240, None), (2048, 239, None), (2048, 240, 45),
])
def test_pilot_configuration_fails_before_probe(tokens, seconds, legacy):
    with mock.patch.object(cli, "LlamaServerLoadObserver") as observer, mock.patch.object(cli, "serve") as serve:
        assert cli.serve_command(
            **operator_flags(), observed_chat_max_generation_tokens=tokens,
            observed_chat_operation_timeout_seconds=seconds, observed_chat_generation_timeout_seconds=legacy,
        ) == 2
    observer.assert_not_called()
    serve.assert_not_called()


@pytest.mark.parametrize(("tokens", "reasoning_mode"), [(1023, None), (2048, "model_default"), (2048, "direct")])
def test_pilot_cli_forwards_pinned_policy(tokens, reasoning_mode):
    flags = operator_flags()
    argv = ["castlearq", "serve"]
    for name, value in flags.items():
        argv.extend(["--" + name.replace("_", "-"), *(value if isinstance(value, list) else [value])])
    argv.extend(["--observed-chat-max-generation-tokens", str(tokens),
                 "--observed-chat-operation-timeout-seconds", "240",
                 "--observed-chat-max-message-bytes", "65536"])
    if reasoning_mode is not None:
        argv.extend(["--observed-chat-reasoning-mode", reasoning_mode])
    with (
        mock.patch("sys.argv", argv), mock.patch.object(cli, "LlamaServerLoadObserver") as observer,
        mock.patch.object(cli, "serve", return_value=0) as serve,
    ):
        assert cli.main() == 0
    observer.return_value.supports_prolonged_chat.assert_called_once_with(flags["observed_content_id"])
    assert serve.call_args.kwargs["pilot_policy"] == pilot.ProlongedChatPolicy(tokens, reasoning_mode or "model_default")
    assert serve.call_args.kwargs["observed_chat_max_message_bytes"] == 65536


def test_pilot_binding_requires_configured_observer():
    with mock.patch.object(api, "_APIServer") as bind:
        with pytest.raises(api.APIConfigurationError):
            api.build_server(pilot_policy=pilot.ProlongedChatPolicy(2048))
    bind.assert_not_called()


@pytest.mark.parametrize("options", [
    {"observed_chat_reasoning_mode": "low"},
    {"observed_chat_reasoning_mode": False},
    {"observed_chat_reasoning_mode": "direct"},
    {"observed_chat_reasoning_mode": "direct", "observed_chat_max_generation_tokens": 2048},
    {"observed_chat_reasoning_mode": "direct", "observed_chat_max_generation_tokens": 2048,
     "observed_chat_operation_timeout_seconds": 240, "observed_chat_generation_timeout_seconds": 60},
])
def test_invalid_reasoning_configuration_is_rejected_before_probe(options):
    with mock.patch.object(cli, "LlamaServerLoadObserver") as observer, mock.patch.object(cli, "serve") as serve:
        assert cli.serve_command(**operator_flags(), **options) == 2
    observer.assert_not_called()
    serve.assert_not_called()


def test_explicit_default_without_pilot_matches_an_unconfigured_server():
    with mock.patch.object(cli, "serve", return_value=0) as serve:
        assert cli.serve_command(observed_chat_reasoning_mode="model_default") == 0
    serve.assert_called_once_with(host="127.0.0.1", port=8000, model_store=None)


def open_pilot(
    runtime, monkeypatch, *, layers="66/66", requested=16384, good_pin=True, max_message_bytes=4096,
    reasoning_mode="model_default", create=True, evidence_issue=None, body_overrides=None, model_context=16384,
):
    runtime.artifact.write_bytes(gguf_header("qwen35"))
    handler, registry, server = runtime.persistent_fixture(
        vulkan=True, slot_context=requested, model_context=model_context,
        pilot_policy=pilot.ProlongedChatPolicy(2048, reasoning_mode),
        observed_chat_max_message_bytes=max_message_bytes, context_metadata_key=b"qwen35.context_length",
    )
    target = replace(
        pilot.EXPERIMENTAL_TARGET, content_id=runtime.content_id,
        executable_sha=server._fingerprint[0] if good_pin else pilot.EXPERIMENTAL_TARGET.executable_sha,
        plugin_sha=server._vulkan_plugin[1][0],
    )
    if reasoning_mode == "direct":
        libraries = []
        for name, _ in target.direct_libraries:
            path = runtime.executable.with_name(name)
            path.write_bytes(name.encode())
            libraries.append((name, hashlib.sha256(path.read_bytes()).hexdigest()))
        template_hash = hashlib.sha256(b"template").hexdigest()
        target = replace(
            target, model_id="demo", direct_libraries=tuple(libraries),
            template_sha256="0" * 64 if evidence_issue == "template" else template_hash,
        )
        if evidence_issue == "library":
            path.write_bytes(b"unverified library")
        start_process = runtime.popen.side_effect

        def start_with_mappings(*args, **kwargs):
            process = start_process(*args, **kwargs)
            with (runtime.proc / str(process.pid) / "maps").open("a") as maps:
                for name, _ in libraries:
                    library = runtime.executable.with_name(name)
                    info = library.stat()
                    dev = f"{os.major(info.st_dev):x}:{os.minor(info.st_dev):x}"
                    if evidence_issue != "mapping":
                        maps.write(f"01-ff r--s 0 {dev} {info.st_ino} {library}\n")
            return process

        runtime.popen.side_effect = start_with_mappings
    monkeypatch.setattr(observation, "EXPERIMENTAL_TARGET", target)
    monkeypatch.setattr(api, "EXPERIMENTAL_TARGET", target)
    monkeypatch.setattr("castlearq.gguf_evaluation._QWEN35_LLAMA_SERVER_SHA256", runtime.runtime_sha)
    birth = mock.Mock(return_value="12345")
    monkeypatch.setattr(observation, "_process_birth", birth)
    runtime.cpu_log = runtime.cpu_log.replace("29/29", layers)
    handler._read_json_body.return_value["context_size"] = requested
    handler._read_json_body.return_value.update(body_overrides or {})
    if "initial_history" in handler._read_json_body.return_value:
        handler._read_json_body.return_value.setdefault("device_fingerprint", api._chat_device_fingerprint(server.vulkan_device))
    if not create:
        return handler, registry, server, birth, None
    handler._handle_chat_create()
    status, body = handler._send_json.call_args.args
    if status != 201:
        return handler, registry, server, birth, None
    sid = body["session_id"]
    return handler, registry, server, birth, sid


def exchange(runtime, status=200, payload=None, *, count=32, health=None):
    runtime.http.return_value.getresponse.side_effect = (
        health or runtime.response(200, {"status": "ok"}),
        runtime.response(200, {"input_tokens": count}),
        runtime.response(status, completion(count=32) if payload is None else payload),
    )


def turn(handler, sid, tokens=2048, operation=None, prompt=PROMPT):
    handler._read_json_body.return_value = {
        "prompt": prompt, "max_tokens": tokens, "operation_id": str(uuid4()) if operation is None else operation,
    }
    handler._handle_chat_turn(sid)
    return handler._send_json.call_args.args


@pytest.mark.parametrize("evidence_issue", [None, "template", "library", "artifact", "missing"])
def test_direct_preflight_verifies_model_and_runtime_before_binding(runtime, monkeypatch, evidence_issue):
    _, _, server, _, _ = open_pilot(
        runtime, monkeypatch, reasoning_mode="direct", create=False, evidence_issue=evidence_issue,
    )
    if evidence_issue == "artifact":
        with runtime.artifact.open("ab") as f:
            f.write(b"changed artifact")
    path = None if evidence_issue == "missing" else runtime.artifact
    resolved = SimpleNamespace(path=path, model=SimpleNamespace(model_id="demo"))
    options = dict(server_load_observer=server, observed_content_id=runtime.content_id,
                   pilot_policy=pilot.ProlongedChatPolicy(2048, "direct"))
    with (
        mock.patch.object(api.ModelArtifactResolver, "resolve", return_value=resolved) as resolve,
        mock.patch.object(api, "_APIServer") as bind,
    ):
        if evidence_issue is None:
            assert api.build_server(**options) is bind.return_value
            bind.assert_called_once()
        else:
            with pytest.raises(api.APIConfigurationError, match="verified local model and runtime"):
                api.build_server(**options)
            bind.assert_not_called()
    resolve.assert_called_once_with("demo", content_id=runtime.content_id)
    runtime.popen.assert_not_called()


@pytest.mark.parametrize(("options", "expected"), [
    ({"requested": 8192}, 422),
    ({"body_overrides": {"device": "CPU"}}, 422),
    ({"body_overrides": {"model_id": "other"}}, 422),
    ({"body_overrides": {"content_id": "0" * 64}}, 422),
    ({"body_overrides": {"chat_template_kwargs": {"enable_thinking": True}}}, 400),
    ({"good_pin": False}, 503),
    ({"evidence_issue": "template"}, 503),
    ({"evidence_issue": "library"}, 503),
    ({"evidence_issue": "mapping"}, 503),
    ({"layers": "65/66"}, 503),
])
def test_direct_chat_refuses_ineligible_requests_without_downgrading(runtime, monkeypatch, options, expected):
    handler, registry, _, _, sid = open_pilot(runtime, monkeypatch, reasoning_mode="direct", **options)
    assert handler._send_json.call_args.args[0] == expected
    assert sid is None and len(registry) == 0
    if options.get("evidence_issue") == "mapping" or "layers" in options:
        runtime.assert_stopped()
    else:
        runtime.popen.assert_not_called()
    assert all(call.args[0] != "POST" for call in runtime.http.return_value.request.call_args_list)


@pytest.mark.parametrize("reasoning_mode", ["model_default", "direct"])
def test_restoration_and_multiturn_share_the_exact_rendering_options(runtime, monkeypatch, reasoning_mode, caplog):
    previous = [{"role": "user", "content": HISTORY}, {"role": "assistant", "content": "saved answer"}]
    runtime.http.return_value.getresponse.side_effect = (
        runtime.response(503, {"error": {"message": "Loading model"}}),
        runtime.response(200, {"status": "ok"}),
        runtime.response(200, {"input_tokens": 16382}),
    )
    handler, registry, _, _, sid = open_pilot(
        runtime, monkeypatch, reasoning_mode=reasoning_mode, body_overrides={"initial_history": previous},
    )
    assert sid, handler._send_json.call_args.args
    options = {"chat_template_kwargs": {"enable_thinking": False}} if reasoning_mode == "direct" else {}

    def posts():
        return [(call.args[1], json.loads(call.kwargs["body"])) for call in
                runtime.http.return_value.request.call_args_list if call.args[0] == "POST"]

    assert posts() == [("/v1/chat/completions/input_tokens", {
        "messages": [*previous, {"role": "user", "content": ""}], "max_tokens": 1, "stream": False, **options,
    })]
    session = registry.get(sid).session
    assert session.pilot_policy.reasoning_mode == reasoning_mode and len(session.turns) == 1
    with pytest.raises(FrozenInstanceError):
        session.pilot_policy.reasoning_mode = "model_default"

    runtime.http.return_value.request.reset_mock()
    handler._read_json_body.return_value = {
        "prompt": PROMPT, "operation_id": str(uuid4()), "chat_template_kwargs": {"enable_thinking": True},
    }
    handler._handle_chat_turn(sid)
    assert handler._send_json.call_args.args[0] == 400
    runtime.http.return_value.request.assert_not_called()
    for prompt in (PROMPT, "following user turn"):
        exchange(runtime, count=16384 - 2048 - 1)
        status, response = turn(handler, sid, prompt=prompt)
        assert status == 200 and response["response"] == VISIBLE
        expected = {"messages": [*previous, {"role": "user", "content": prompt}],
                    "max_tokens": 2048, "stream": False, **options}
        assert posts() == [("/v1/chat/completions/input_tokens", expected), ("/v1/chat/completions", expected)]
        if reasoning_mode == "direct":
            assert posts()[0][1]["chat_template_kwargs"]["enable_thinking"] is False
        previous.extend(({"role": "user", "content": prompt}, {"role": "assistant", "content": VISIBLE}))
        runtime.http.return_value.request.reset_mock()
    assert len(session.turns) == 3
    assert all(secret not in caplog.text for secret in MARKERS)


@pytest.mark.parametrize(("count_http", "payload", "expected_status"), [
    (400, {"error": {"message": "template options unsupported"}}, 503),
    (200, {"input_tokens": True}, 503),
    (200, {"input_tokens": 16384 - 2048}, 422),
])
def test_direct_count_refusal_prevents_generation(runtime, monkeypatch, count_http, payload, expected_status):
    handler, registry, _, _, sid = open_pilot(runtime, monkeypatch, reasoning_mode="direct")
    assert sid
    session = registry.get(sid).session
    exchange(runtime)
    assert turn(handler, sid)[0] == 200
    snapshot = session.turns
    runtime.http.return_value.request.reset_mock()
    runtime.http.return_value.getresponse.side_effect = (
        runtime.response(200, {"status": "ok"}), runtime.response(count_http, payload),
    )
    assert turn(handler, sid)[0] == expected_status and session.turns == snapshot
    assert [c.args[1] for c in runtime.http.return_value.request.call_args_list if c.args[0] == "POST"] == [
        "/v1/chat/completions/input_tokens",
    ]
    assert session.state is (chat.ChatSessionState.READY if expected_status == 422 else chat.ChatSessionState.FAILED)


def test_direct_restoration_rejects_incompatible_context_without_registering(runtime, monkeypatch):
    runtime.http.return_value.getresponse.side_effect = (
        runtime.response(503, {"error": {"message": "Loading model"}}),
        runtime.response(200, {"status": "ok"}),
        runtime.response(200, {"input_tokens": 16383}),
    )
    handler, registry, _, _, sid = open_pilot(
        runtime, monkeypatch, reasoning_mode="direct", body_overrides={"initial_history": [
            {"role": "user", "content": HISTORY}, {"role": "assistant", "content": "saved answer"},
        ]},
    )
    assert sid is None and len(registry) == 0
    status, body = handler._send_json.call_args.args
    assert status == 422 and body["error_code"] == "CHAT_CONTEXT_EXCEEDED"
    runtime.assert_stopped()


@pytest.mark.parametrize("wrong_policy", [None, pilot.ProlongedChatPolicy(1023, "direct")])
def test_direct_exchange_refuses_incompatible_initial_receipt(wrong_policy):
    clock = Clock()
    operation = pilot.ProlongedTurn(
        clock.now, lambda: None, lambda: None, lambda: False, clock=clock.monotonic,
        direct_policy=pilot.ProlongedChatPolicy(2048, "direct"),
    )
    receipt = SimpleNamespace(observed_at=clock.now, direct_policy=wrong_policy)
    with pytest.raises(pilot.ProlongedTurnError) as error:
        operation.begin_exchange(receipt, mock.Mock())
    assert error.value.reason == "verification_failed" and operation._receipt is None


@pytest.mark.parametrize("tokens", [1022, 1023, 2048])
def test_pilot_uses_verified_template_and_exact_context_boundary(runtime, monkeypatch, caplog, tokens):
    handler, registry, _, _, sid = open_pilot(runtime, monkeypatch, max_message_bytes=65536)
    assert sid and handler._send_json.call_args.args[1]["generation_limits"]["max_tokens"] == 2048, handler._send_json.call_args.args
    session = registry.get(sid).session
    exchange(runtime, payload=completion(count=tokens), count=16384 - tokens - 1)
    accepted_id = str(uuid4())
    assert turn(handler, sid, tokens, operation=accepted_id, prompt="A" * 4097)[0] == 200
    assert len(session.turns) == 1 and session.turns[0].metrics.generated_tokens == tokens
    messages = [
        json.loads(call.kwargs["body"]) for call in runtime.http.return_value.request.call_args_list
        if call.args[0] == "POST"
    ]
    assert len(messages) == 2 and messages[0] == messages[1]
    assert messages[0] == {
        "messages": [{"role": "user", "content": "A" * 4097}], "max_tokens": tokens, "stream": False,
    }
    runtime.http.return_value.request.reset_mock()
    assert turn(handler, sid, tokens, operation=accepted_id)[0] == 409
    runtime.http.return_value.request.assert_not_called()
    runtime.http.return_value.getresponse.side_effect = (
        runtime.response(200, {"status": "ok"}), runtime.response(200, {"input_tokens": 16384 - tokens}),
    )
    assert turn(handler, sid, tokens)[0] == 422
    assert len(session.turns) == 1 and session.state is chat.ChatSessionState.READY
    assert [c.args[1] for c in runtime.http.return_value.request.call_args_list if c.args[0] == "POST"] == [
        "/v1/chat/completions/input_tokens",
    ]
    assert any(r.get("restriction") == "context_generation_reserve_insufficient" for r in events(caplog))


def test_api_ceiling_and_missing_operation_are_rejected_without_runtime_access(runtime, monkeypatch):
    handler, registry, _, _, sid = open_pilot(runtime, monkeypatch)
    runtime.http.return_value.request.reset_mock()
    assert turn(handler, sid, 2049)[0] == 400
    handler._read_json_body.return_value = {"prompt": PROMPT, "max_tokens": 2048}
    handler._handle_chat_turn(sid)
    assert handler._send_json.call_args.args[0] == 400
    runtime.http.return_value.request.assert_not_called()
    assert registry.get(sid).session.turns == ()


@pytest.mark.parametrize(("layers", "good_pin", "expected"), [("65/66", True, 503), ("66/66", False, 503)])
def test_negotiated_slot_does_not_downgrade_on_bad_evidence(runtime, monkeypatch, layers, good_pin, expected):
    handler, registry, _, _, sid = open_pilot(runtime, monkeypatch, layers=layers, good_pin=good_pin)
    assert sid is None and len(registry) == 0 and handler._send_json.call_args.args[0] == expected


def test_nonpilot_slot_preserves_fixed_parser_and_optional_id(runtime, monkeypatch):
    handler, registry, _, _, sid = open_pilot(runtime, monkeypatch, requested=8192)
    assert registry.get(sid).session.pilot_policy is None
    assert turn(handler, sid, 1023)[0] == 400
    assert handler._send_json.call_args.args[1]["error_code"] == "REQUEST_INVALID"
    runtime.http.return_value.getresponse.side_effect = (
        runtime.response(200, {"input_tokens": 20}), runtime.response(200, completion(finish="length", usage=False)),
    )
    handler._read_json_body.return_value = {"prompt": PROMPT}
    handler._handle_chat_turn(sid)
    assert handler._send_json.call_args.args[0] == 200


@pytest.mark.parametrize("reasoning_mode", ["model_default", "direct"])
@pytest.mark.parametrize(("payload", "reason"), [
    (completion(finish="length"), "finish_not_stop"),
    (completion(output=None, finish="length"), "visible_text_missing"),
    (completion(finish=None), "finish_unknown"),
    (completion(count=True), "token_count_invalid"),
    (completion(count=2049), "token_count_over_budget"),
    (completion(usage=False), "token_count_missing"),
])
def test_pilot_response_validation_is_fail_closed(runtime, monkeypatch, caplog, payload, reason, reasoning_mode):
    handler, registry, _, _, sid = open_pilot(runtime, monkeypatch, reasoning_mode=reasoning_mode)
    session = registry.get(sid).session
    exchange(runtime, payload=payload)
    assert turn(handler, sid)[0] == 503
    assert not session.turns and session.state is chat.ChatSessionState.FAILED
    log = events(caplog)
    first = next(item for item in log if item["outcome"] == "failure")
    assert first["reason"] == reason
    assert any(item.get("cleanup_result") == "succeeded" and item["attempt_id"] == first["attempt_id"] for item in log)
    assert all(secret not in caplog.text for secret in MARKERS)
    runtime.assert_stopped()


def test_pilot_count_failure_precedes_generation(runtime, monkeypatch, caplog):
    handler, registry, _, _, sid = open_pilot(runtime, monkeypatch)
    exchange(runtime, count=False)
    assert turn(handler, sid)[0] == 503
    assert registry.get(sid).session.turns == ()
    assert next(item for item in events(caplog) if item["outcome"] == "failure")["restriction"] == "token_count_unavailable"
    assert not any(c.args == ("POST", "/v1/chat/completions") for c in runtime.http.return_value.request.call_args_list)


class Clock:
    now = 1000.0

    def monotonic(self):
        return self.now

    def shift(self, delta):
        self.now += delta


@pytest.fixture
def clock(monkeypatch):
    fake = Clock()
    for module in (api, observation, pilot):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=fake.monotonic, sleep=fake.shift))
    return fake


def launch(call):
    results = []
    worker = threading.Thread(target=lambda: results.append(call()), daemon=True)
    worker.start()
    return worker, results


def joined(worker):
    worker.join(3)
    assert not worker.is_alive()


@pytest.mark.parametrize("reasoning_mode", ["model_default", "direct"])
def test_single_successor_is_verified_while_original_http_is_in_progress(runtime, monkeypatch, clock, caplog, reasoning_mode):
    handler, registry, _, _, sid = open_pilot(runtime, monkeypatch, reasoning_mode=reasoning_mode)
    assert sid
    renewed = threading.Event()
    receipt_policies = []
    original = pilot.ProlongedTurn._renew_evidence

    def observe_successor(operation):
        receipt_policies.append(operation._receipt.direct_policy)
        original(operation)
        receipt_policies.append(operation._receipt.direct_policy)
        renewed.set()

    monkeypatch.setattr(pilot.ProlongedTurn, "_renew_evidence", observe_successor)
    response = runtime.response(200, completion(count=1700))

    def wait_for_successor(_size):
        clock.shift(85)
        assert renewed.wait(3)
        clock.shift(45)
        return json.dumps(completion(count=1700)).encode()

    response.read.side_effect = wait_for_successor
    runtime.http.return_value.getresponse.side_effect = (
        runtime.response(200, {"status": "ok"}), runtime.response(200, {"input_tokens": 20}),
        response, runtime.response(200, {"status": "ok"}),
    )
    assert turn(handler, sid)[0] == 200
    assert len(registry.get(sid).session.turns) == 1
    expected_policy = pilot.ProlongedChatPolicy(2048, "direct") if reasoning_mode == "direct" else None
    assert receipt_policies == [expected_policy, expected_policy]
    log = events(caplog)
    assert sum(record["phase"] == "renewal" and record["outcome"] == "completed" for record in log) == 1
    assert len({record["attempt_id"] for record in log}) == 1
    calls = runtime.http.return_value.request.call_args_list
    assert [c.args[:2] for c in calls].count(("GET", "/health")) == 4  # two load polls, initial refresh and successor


@pytest.mark.parametrize("reasoning_mode", ["model_default", "direct"])
def test_late_worker_is_quarantined_after_independent_cleanup(runtime, monkeypatch, clock, caplog, reasoning_mode):
    handler, registry, server, _, sid = open_pilot(runtime, monkeypatch, reasoning_mode=reasoning_mode)
    assert sid
    verifier_blocked = threading.Event()
    release_verifier = threading.Event()
    cleanup_done = threading.Event()
    worker_done = threading.Event()
    original_hash = observation._fingerprint_file
    original_stop = observation._stop_server

    def blocked_hash(path):
        if threading.current_thread().name == "gguf-pilot-turn":
            verifier_blocked.set()
            assert release_verifier.wait(3)
            worker_done.set()
        return original_hash(path)

    def stop(*args, **kwargs):
        original_stop(*args, **kwargs)
        cleanup_done.set()

    monkeypatch.setattr(observation, "_fingerprint_file", blocked_hash)
    monkeypatch.setattr(observation, "_stop_server", stop)
    runtime.http.return_value.request.reset_mock()
    worker, results = launch(lambda: turn(handler, sid))
    try:
        assert verifier_blocked.wait(3)
        clock.shift(45)
        assert cleanup_done.wait(3)  # verification is still blocked
        clock.shift(10)
        joined(worker)
        assert results[0][0] == 503
        assert server._pilot_quarantine.is_set()
        assert registry.get(sid).session.turns == ()
        assert not worker_done.is_set()
    finally:
        release_verifier.set()
    assert worker_done.wait(3)
    runtime.http.return_value.request.assert_not_called()
    with pytest.raises(observation.RuntimeObservationError, match="quarantined"):
        with server.observe(runtime.vulkan_target(server)):
            pytest.fail("A quarantined slot must not launch")
    reasons = {r.get("reason") for r in events(caplog)}
    assert {"operation_timeout", "workers_quarantined"} <= reasons
    runtime.assert_stopped()


def test_cleanup_unconfirmed_does_not_make_slot_reusable(runtime, monkeypatch, caplog):
    handler, registry, server, _, sid = open_pilot(runtime, monkeypatch)
    monkeypatch.setattr(observation, "_stop_server", mock.Mock(side_effect=observation.RuntimeObservationError("secret")))
    exchange(runtime, payload=completion(finish="length"))
    assert turn(handler, sid)[0] == 503
    session = registry.get(sid).session
    assert server._pilot_quarantine.is_set() and session.state is chat.ChatSessionState.FAILED
    assert "secret" not in caplog.text
    assert {r.get("reason") for r in events(caplog)} >= {"finish_not_stop", "cleanup_unconfirmed"}
    # Draining an unconfirmed session must report failure rather than reuse it.
    with pytest.raises(observation.RuntimeObservationError):
        registry.close_all()


def test_pilot_birth_changed_rejects_without_signaling_reused_pid(runtime, monkeypatch):
    handler, registry, server, birth, sid = open_pilot(runtime, monkeypatch)
    birth.return_value = "54321"
    runtime.http.return_value.request.reset_mock()
    assert turn(handler, sid)[0] == 503
    runtime.http.return_value.request.assert_not_called()
    observation.os.killpg.assert_not_called()
    assert server._pilot_quarantine.is_set() and not registry.get(sid).session.turns
    with pytest.raises(observation.RuntimeObservationError):
        registry.close_all()


def test_disconnect_detector_distinguishes_live_connection_from_peer_shutdown():
    handler = object.__new__(api._make_handler((), mock.Mock(), "test", threading.Lock()))
    left, right = socket.socketpair()
    with left, right:
        handler.connection = left
        assert not handler._pilot_client_disconnected()
        right.shutdown(socket.SHUT_RDWR)
        assert handler._pilot_client_disconnected()


def test_phase_caps_share_one_absolute_deadline():
    clock = Clock()
    operation = pilot.ProlongedTurn(1000, lambda: None, lambda: None, lambda: False, clock=clock.monotonic)
    clock.shift(41)
    assert operation.begin_count() == 1045
    clock.shift(3)
    receipt = SimpleNamespace(observed_at=1044, direct_policy=None)
    assert operation.begin_exchange(receipt, mock.Mock()) == 1219  # min(1044+175, 1240-20)
    assert operation._end == 1240

    clock.now = 1000
    operation = pilot.ProlongedTurn(1000, lambda: None, lambda: None, lambda: False, clock=clock.monotonic)
    assert operation.begin_count() == 1005
    assert operation.begin_exchange(SimpleNamespace(observed_at=1000, direct_policy=None), mock.Mock()) == 1175
    clock.shift(116)
    body_at = clock.now
    clock.shift(1)
    operation.begin_final(body_at)
    assert operation._phase_end == 1124
    clock.shift(3)
    with pytest.raises(pilot.ProlongedTurnError) as expired:
        operation.publish(operation._receipt, mock.Mock())
    assert expired.value.reason == "authorization_expired"
    assert operation._end == 1240


def test_connected_exchange_is_interrupted_without_waiting_for_body(runtime, monkeypatch, clock, caplog):
    handler, registry, _, _, sid = open_pilot(runtime, monkeypatch)
    reading = threading.Event()
    interrupted = threading.Event()
    resume = threading.Event()
    response = runtime.response(200, completion())
    runtime.http.return_value.sock.dup.return_value.shutdown.side_effect = lambda _how: interrupted.set()

    def blocked_body(_size):
        reading.set()
        assert resume.wait(3)
        return json.dumps(completion()).encode()

    response.read.side_effect = blocked_body
    runtime.http.return_value.getresponse.side_effect = (
        runtime.response(200, {"status": "ok"}), runtime.response(200, {"input_tokens": 100}), response,
    )
    worker, result = launch(lambda: turn(handler, sid))
    try:
        assert reading.wait(3)
        clock.shift(175)
        assert interrupted.wait(3)
    finally:
        resume.set()
    joined(worker)
    assert result[0][0] == 503 and not registry.get(sid).session.turns
    assert any(record.get("reason") == "generation_timeout" for record in events(caplog))
    runtime.assert_stopped()


@pytest.mark.parametrize("via", ["cancel", "shutdown", "disconnect"])
@pytest.mark.parametrize("reasoning_mode", ["model_default", "direct"])
def test_revocation_wins_over_late_response(runtime, monkeypatch, via, reasoning_mode):
    handler, registry, _, _, sid = open_pilot(runtime, monkeypatch, reasoning_mode=reasoning_mode)
    session = registry.get(sid).session
    exchange(runtime)
    assert turn(handler, sid)[0] == 200
    original = session.turns
    reading = threading.Event()
    disconnected = threading.Event()
    resume = threading.Event()
    response = runtime.response(200, completion())

    def blocked_body(_size):
        reading.set()
        assert resume.wait(3)
        return json.dumps(completion()).encode()

    response.read.side_effect = blocked_body
    runtime.http.return_value.sock.dup.return_value.shutdown.side_effect = lambda _how: resume.set()
    handler._pilot_client_disconnected = disconnected.is_set
    runtime.http.return_value.getresponse.side_effect = (
        runtime.response(200, {"status": "ok"}), runtime.response(200, {"input_tokens": 100}), response,
    )
    operation = str(uuid4())
    worker, result = launch(lambda: turn(handler, sid, operation=operation))
    try:
        assert reading.wait(3)
        if via == "cancel":
            assert session.request_cancel(operation) == "cancelled"
        elif via == "shutdown":
            registry.begin_shutdown()
        else:
            disconnected.set()
        joined(worker)
        assert result[0][0] == (503 if via == "disconnect" else 409)
        assert session.turns == original
        runtime.assert_stopped()
    finally:
        resume.set()


def test_renewal_cutoff_discards_late_successor_and_retains_first_receipt():
    clock = Clock()
    blocked = threading.Event()
    release_verifier = threading.Event()
    late = threading.Event()
    stopped = threading.Event()
    exchange = threading.Event()
    resume = threading.Event()
    quarantine = threading.Event()
    initial = SimpleNamespace(
        observed_at=clock.now, target="original", executable_sha256="hash",
        _artifact_identity=(1,), _executable_identity=(2,),
        direct_policy=None,
    )
    operation = pilot.ProlongedTurn(
        clock.now, stopped.set, quarantine.set, lambda: False, clock=clock.monotonic,
    )

    def verify():
        blocked.set()
        assert release_verifier.wait(3)
        late.set()
        return SimpleNamespace(**{**vars(initial), "observed_at": clock.now})

    def work():
        operation.begin_count()
        operation.begin_exchange(initial, verify)
        operation.bind_socket(resume.set)
        exchange.set()
        assert resume.wait(3)
        operation.begin_final(clock.now)

    def supervise():
        with pytest.raises(pilot.ProlongedTurnError) as error:
            operation.run(work)
        operation.cleanup()
        return error.value.reason

    worker, result = launch(supervise)
    try:
        assert exchange.wait(3)
        clock.shift(85)
        assert blocked.wait(3)
        clock.shift(25)
        assert stopped.wait(3)
        clock.shift(10)
        joined(worker)
        assert result == ["renewal_failed"]
        assert quarantine.is_set()
    finally:
        release_verifier.set()
    assert late.wait(3)
    assert operation._receipt is initial


@pytest.mark.parametrize("mismatch", [{"target": "reassigned"}, {"direct_policy": None},
                                     {"direct_policy": pilot.ProlongedChatPolicy(1023, "direct")}])
def test_negative_renewal_identity_requires_abort(mismatch):
    clock = Clock()
    ready = threading.Event()
    interrupted = threading.Event()
    stop = threading.Event()
    initial = SimpleNamespace(
        observed_at=1000, target="target", executable_sha256="hash",
        _artifact_identity=(1,), _executable_identity=(2,),
        direct_policy=pilot.ProlongedChatPolicy(2048, "direct"),
    )
    operation = pilot.ProlongedTurn(
        1000, stop.set, mock.Mock(), lambda: False, clock=clock.monotonic, direct_policy=initial.direct_policy,
    )

    def work():
        operation.begin_count()
        operation.begin_exchange(initial, lambda: SimpleNamespace(
            **{**vars(initial), "observed_at": clock.now, **mismatch}
        ))
        operation.bind_socket(interrupted.set)
        ready.set()
        assert interrupted.wait(3)

    def supervise():
        with pytest.raises(pilot.ProlongedTurnError) as error:
            operation.run(work)
        assert operation.cleanup()
        return error.value.reason

    worker, result = launch(supervise)
    assert ready.wait(3)
    clock.shift(85)
    joined(worker)
    assert result == ["renewal_failed"] and stop.is_set()
    assert operation._receipt is initial


def test_process_birth_parser_uses_identity_after_parenthesized_name(tmp_path):
    (tmp_path / "stat").write_text("123 (a child) with a brace) S " + "0 " * 18 + "9999 0\n")
    assert observation._process_birth(tmp_path) == "9999"
    (tmp_path / "stat").write_text("123 (incomplete) S 0\n")
    with pytest.raises(observation.RuntimeObservationError):
        observation._process_birth(tmp_path)


def test_missing_fresh_pci_evidence_cannot_reuse_cached_verification(runtime, monkeypatch):
    handler, registry, _, _, sid = open_pilot(runtime, monkeypatch)
    # The helper leaves its argument unchanged if sysfs cannot be read.
    monkeypatch.setattr(observation, "verify_device_pci_identity", lambda device: device)
    runtime.http.return_value.request.reset_mock()
    assert turn(handler, sid)[0] == 503
    runtime.http.return_value.request.assert_not_called()
    assert registry.get(sid).session.turns == ()
    runtime.assert_stopped()


@pytest.mark.parametrize("phase", ["preparation", "count", "verification"])
def test_explicit_revocation_is_independent_of_phase_worker(phase):
    clock = Clock()
    blocked = threading.Event()
    stopped = threading.Event()
    published = threading.Event()
    operation = pilot.ProlongedTurn(1000, stopped.set, mock.Mock(), lambda: False, clock=clock.monotonic)
    receipt = SimpleNamespace(observed_at=1000, direct_policy=None)

    def work():
        if phase != "preparation":
            operation.begin_count()
        if phase == "verification":
            operation.begin_exchange(receipt, mock.Mock())
            operation.begin_final(clock.now)
        blocked.set()
        assert stopped.wait(3)
        operation.check()
        published.set()

    def supervise():
        with pytest.raises(pilot.ProlongedTurnError) as error:
            operation.run(work)
        assert operation.cleanup()
        return error.value.reason

    worker, result = launch(supervise)
    assert blocked.wait(3)
    assert operation.revoke(pilot.ProlongedTurnError(phase, "cancelled"))
    joined(worker)
    assert stopped.is_set() and not published.is_set() and result == ["cancelled"]
