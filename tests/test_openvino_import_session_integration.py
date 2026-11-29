import http.client
import json
import threading

import pytest

from castlearq.api import _ChatSessionRegistry, build_server
from castlearq.runtime_artifact_evidence import ArtifactObservation
from tests.test_openvino_chat_session import openvino_environment


@pytest.fixture
def chat_api(openvino_environment):
    registry = _ChatSessionRegistry()
    with build_server(model_store=openvino_environment.store, chat_registry=registry) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()

        def request(method, path, payload=None):
            connection = http.client.HTTPConnection(*server.server_address, timeout=5)
            try:
                body = json.dumps(payload) if payload is not None else None
                connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
                reply = connection.getresponse()
                raw = reply.read()
                return reply.status, json.loads(raw) if raw else None
            finally:
                connection.close()

        try:
            yield request, registry
        finally:
            server.shutdown()
            thread.join(5)


def test_openvino_http_conversation_and_close(openvino_environment, chat_api):
    env = openvino_environment
    request, registry = chat_api
    exact = env.import_artifact("first")
    other = env.import_artifact("second")
    base = "/v1/chat/sessions"
    payload = {"model_id": exact.model_id, "mode": "openvino", "device": "CPU"}

    assert request("POST", base, payload)[0] == 422  # Ambiguous model_id.
    assert request("POST", base, {
        **payload, "artifact_id": exact.artifact_id, "content_id": other.content_id,
    })[0] == 422
    assert len(registry) == 0 and not env.pipelines

    status, opened = request("POST", base, {**payload, "artifact_id": exact.artifact_id})
    assert status == 201 and opened["status"] == "ready" and not opened["cancel_supported"]
    assert opened["backend"] == "openvino" and opened["device"] == "CPU"
    assert opened["artifact_id"] == exact.artifact_id and opened["content_id"] == exact.content_id
    assert opened["generation_limits"]["default_max_tokens"] == 32
    assert "context_size" not in opened
    session_id = opened["session_id"]
    route = f"{base}/{session_id}"
    session = registry.get(session_id).session

    for index, prompt in enumerate(("Name a place", "What place?"), start=1):
        status, turn = request("POST", route + "/turns", {"prompt": prompt, "max_tokens": 16})
        assert status == 200 and turn["session_id"] == session_id
        assert turn["response"] == "castle" and turn["turn_count"] == index
        status, state = request("GET", route)
        assert status == 200 and state["turn_count"] == index
        assert state["artifact_id"] == exact.artifact_id and state["content_id"] == exact.content_id
    assert len(env.pipelines) == 1 and env.pipelines[0].directory == exact.manifest_path.parent
    assert env.pipelines[0].calls[1][0] == [
        {"role": "user", "content": "Name a place"},
        {"role": "assistant", "content": "castle"},
        {"role": "user", "content": "What place?"},
    ]

    assert request("DELETE", route) == (204, None)
    assert len(registry) == 0 and not session.history and session._service._pipeline is None
    assert request("GET", route)[0] == 404
    assert request("DELETE", route)[0] == 404
    assert request("POST", route + "/turns", {"prompt": "too late"})[0] == 404


def test_openvino_http_failure_paths(openvino_environment, chat_api):
    env = openvino_environment
    request, registry = chat_api
    exact = env.import_artifact("first")
    base = "/v1/chat/sessions"
    payload = {"model_id": exact.model_id, "mode": "openvino", "content_id": exact.content_id}
    assert request("POST", base, {**payload, "device": "GPU"})[0] == 403
    assert request("POST", base, {**payload, "model_id": "absent"})[0] == 404
    env.initialization_error = True
    assert request("POST", base, payload)[0] == 503
    assert len(registry) == 0 and not env.pipelines

    env.initialization_error = False
    status, opened = request("POST", base, payload)
    assert status == 201
    route = f"{base}/{opened['session_id']}"
    env.generation_error = True
    assert request("POST", route + "/turns", {"prompt": "fails"})[0] == 503
    status, state = request("GET", route)
    assert status == 200 and state["status"] == "failed" and state["turn_count"] == 0
    assert request("DELETE", route) == (204, None)
    assert len(registry) == 0


def test_openvino_http_rejects_turn_after_content_changes(openvino_environment, chat_api):
    env = openvino_environment
    request, registry = chat_api
    exact = env.import_artifact("first")
    env.import_artifact("second")
    base = "/v1/chat/sessions"
    status, opened = request("POST", base, {
        "model_id": exact.model_id, "mode": "openvino", "artifact_id": exact.artifact_id,
    })
    assert status == 201
    route = f"{base}/{opened['session_id']}"
    (exact.artifact_path.parent / "openvino_model.bin").write_bytes(b"replacement")
    status, error = request("POST", route + "/turns", {"prompt": "first turn"})
    assert status == 403 and "no longer authorized" in error["error"]
    status, state = request("GET", route)
    assert status == 200 and state["status"] == "failed" and state["turn_count"] == 0
    assert len(env.pipelines) == 1 and not env.pipelines[0].calls
    assert request("DELETE", route) == (204, None)
    assert len(registry) == 0


def openvino_restore_payload(identity):
    return {
        "mode": "openvino", "model_id": identity.model_id, "device": "CPU",
        "artifact_id": identity.artifact_id, "content_id": identity.content_id,
        "initial_history": [
            {"role": "user", "content": "Remember: CASTILLO."},
            {"role": "assistant", "content": "Understood."},
        ],
    }


def test_openvino_restore_seeds_exact_turns_and_admits_again(openvino_environment, chat_api, monkeypatch):
    env = openvino_environment
    request, registry = chat_api
    exact = env.import_artifact("first")
    other = env.import_artifact("second")
    base = "/v1/chat/sessions"
    payload = openvino_restore_payload(exact)

    from castlearq.openvino_compatibility import _detect_openvino_runtime

    monkeypatch.setattr("castlearq.api._detect_openvino_runtime", _detect_openvino_runtime)
    status, inventory = request("GET", "/v1/artifacts")
    assert status == 200
    assert all(item["openvino_chat_devices"] == ["CPU"] for item in inventory["artifacts"])
    assert all(item["chat_restore_supported"] for item in inventory["artifacts"])

    status, before = request("POST", base, {
        key: value for key, value in payload.items() if key != "initial_history"
    })
    assert status == 201
    old_session = registry.get(before["session_id"]).session
    assert request("DELETE", f"{base}/{before['session_id']}")[0] == 204

    assert request("POST", base, {**payload, "content_id": other.content_id})[0] == 422
    env.compile_observation = ArtifactObservation.NEGATIVE
    assert request("POST", base, payload)[0] == 403
    assert len(registry) == 0
    env.compile_observation = ArtifactObservation.POSITIVE

    status, opened = request("POST", base, payload)
    assert status == 201 and opened["restored_turn_count"] == 1
    session_id = opened["session_id"]
    assert session_id != before["session_id"]
    new_session = registry.get(session_id).session
    assert new_session._admission is not old_session._admission
    assert new_session.identity == old_session.identity == exact
    route = f"{base}/{session_id}"
    assert request("GET", route)[1]["turn_count"] == 1
    pipeline = env.pipelines[-1]
    assert not pipeline.calls

    # A restored prefix is never silently shortened to accept a new prompt.
    assert request("POST", route + "/turns", {"prompt": "x" * 4000})[0] == 422
    assert request("GET", route)[1]["turn_count"] == 1 and not pipeline.calls
    status, turn = request("POST", route + "/turns", {"prompt": "What was it?"})
    assert status == 200 and turn["turn_count"] == 2
    assert pipeline.calls == [([
        *payload["initial_history"], {"role": "user", "content": "What was it?"},
    ], 32)]
    assert request("DELETE", route)[0] == 204
    assert len(registry) == 0 and new_session._service._pipeline is None


def test_openvino_restore_rejects_invalid_history_before_registering(openvino_environment, chat_api):
    env = openvino_environment
    request, registry = chat_api
    exact = env.import_artifact("first")
    base = "/v1/chat/sessions"
    payload = openvino_restore_payload(exact)
    turn = payload["initial_history"]
    for patch in (
        {"initial_history": turn[::-1]},
        {"initial_history": turn[:1]},
        {"initial_history": turn * 11},
        {"initial_history": [{"role": "user", "content": "x" * 3999}, turn[1]]},
        {"initial_history": [{"role": "user", "content": 17}, turn[1]]},
        {"artifact_id": None},
        {"content_id": None},
    ):
        status, error = request("POST", base, {**payload, **patch})
        assert status == 400 and error["error_code"] == "CHAT_INVALID_HISTORY"
    assert request("POST", base, {**payload, "device": "GPU"})[0] == 403
    assert not env.pipelines and len(registry) == 0

    env.invalid_template = True
    assert request("POST", base, payload)[0] == 503
    assert len(registry) == 0


def test_openvino_cpu_cancel_contract_and_gpu_rejection(openvino_environment, chat_api, monkeypatch):
    from types import SimpleNamespace
    from uuid import uuid4
    from castlearq import openvino_compatibility
    from castlearq.openvino_inference import OpenVINOInferenceService

    env = openvino_environment
    request, registry = chat_api
    artifact = env.import_artifact("cancellable")
    monkeypatch.setattr(OpenVINOInferenceService, "supports_chat_cancellation", lambda self: True)
    monkeypatch.setattr(
        openvino_compatibility, "_detect_openvino_runtime",
        lambda: openvino_compatibility.OpenVINORuntimeCapability(
            available=True, supported_devices=("CPU", "GPU"), genai_available=True,
        ),
    )
    load = OpenVINOInferenceService._load_genai

    def sdk(service):
        genai = load(service)
        genai.StreamerBase = object
        genai.StreamingStatus = SimpleNamespace(RUNNING="running", CANCEL="cancel")
        return genai

    monkeypatch.setattr(OpenVINOInferenceService, "_load_genai", sdk)
    base = "/v1/chat/sessions"
    identity = {"model_id": artifact.model_id, "artifact_id": artifact.artifact_id,
                "content_id": artifact.content_id, "mode": "openvino"}
    routes = {}
    for device in ("CPU", "GPU"):
        status, opened = request("POST", base, {**identity, "device": device})
        assert status == 201 and opened["cancel_supported"] is (device == "CPU")
        routes[device] = f"{base}/{opened['session_id']}"
        assert request("GET", routes[device])[1]["cancel_supported"] is (device == "CPU")
    route = routes["CPU"]
    operation = str(uuid4())
    cancel_body = {"operation_id": operation}
    assert request("POST", routes["GPU"] + "/cancel", cancel_body)[0] == 422
    assert request("POST", routes["GPU"] + "/turns", {**cancel_body, "prompt": "no"})[0] == 400
    assert request("POST", route + "/cancel", cancel_body)[1]["operation_status"] == "not_started"
    assert request("POST", route + "/turns", {"prompt": "confirmed"})[0] == 200

    started, release = threading.Event(), threading.Event()

    def generate(history, *, streamer, max_new_tokens):
        assert streamer.write(1) == "running"
        started.set()
        assert release.wait(5)
        assert streamer.write(2) == "cancel"
        return SimpleNamespace(texts=["partial"], finish_reasons=[SimpleNamespace(name="NONE")])

    monkeypatch.setattr(env.pipelines[0], "generate", generate)
    terminal = []
    thread = threading.Thread(target=lambda: terminal.append(
        request("POST", route + "/turns", {**cancel_body, "prompt": "cancel me"}),
    ))
    thread.start()
    try:
        assert started.wait(5)
        assert request("POST", route + "/turns", {"prompt": "other turn"})[0] == 409
        assert request("DELETE", route)[0] == 409
        for _ in range(2):
            status, pending = request("POST", route + "/cancel", cancel_body)
            assert status == 202 and pending["status"] == "pending"
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    (status, result), = terminal
    assert status == 409 and result["error_code"] == "CHAT_TURN_INTERRUPTED"
    assert result["operation_id"] == operation and result["turn_count"] == 1
    assert "response" not in result and "runtime_metrics" not in result
    assert result["session_status"] == "ready"
    status, confirmation = request("POST", route + "/cancel", cancel_body)
    assert status == 200 and confirmation["status"] == "cancelled"
    assert registry.get(route.rsplit("/", 1)[1]).session.history == [("confirmed", "castle")]
    assert request("DELETE", route) == (204, None)
    assert request("POST", route + "/cancel", cancel_body)[0] == 404


def test_openvino_metrics_are_projected_per_turn_and_only_for_cpu(openvino_environment, chat_api, monkeypatch):
    from types import SimpleNamespace
    from castlearq import openvino_compatibility
    from tests.test_openvino_runtime_metrics import average, metric_result

    env = openvino_environment
    request, registry = chat_api
    artifact = env.import_artifact("metrics")
    monkeypatch.setattr(
        openvino_compatibility, "_detect_openvino_runtime",
        lambda: openvino_compatibility.OpenVINORuntimeCapability(
            available=True, supported_devices=("CPU", "GPU"), genai_available=True,
        ),
    )
    base = "/v1/chat/sessions"
    identity = {"model_id": artifact.model_id, "artifact_id": artifact.artifact_id,
                "content_id": artifact.content_id, "mode": "openvino"}
    for device in ("CPU", "GPU"):
        status, opened = request("POST", base, {**identity, "device": device})
        assert status == 201 and opened["runtime_metrics_supported"] is (device == "CPU")
        route = f"{base}/{opened['session_id']}"
        assert request("GET", route)[1]["runtime_metrics_supported"] is (device == "CPU")
        pipeline = env.pipelines[-1]

        def generate(history, *, max_new_tokens):
            if max_new_tokens == 4:
                return SimpleNamespace(texts=["normal"], perf_metrics=metric_result(
                    num_input_tokens=len(history.messages), num_generated_tokens=4,
                    load_time=123, ttft=average(4), generate_duration=average(10),
                ).perf_metrics)

            class Result:
                texts = ["even if metrics fail"]

                @property
                def perf_metrics(self):
                    raise RuntimeError("metrics collection unavailable")

            return Result()

        monkeypatch.setattr(pipeline, "generate", generate)
        for index, limit in enumerate((4, 4, 5), start=1):
            status, body = request("POST", route + "/turns", {"prompt": "prompt", "max_tokens": limit})
            assert status == 200 and body["turn_count"] == index
            assert registry.get(opened["session_id"]).session._service._pipeline is pipeline
            if device == "GPU":
                assert "runtime_metrics" not in body
                continue
            metrics = body["runtime_metrics"]
            assert metrics["request_time_seconds"] > 0 and metrics["load_time_seconds"] is None
            if limit == 4:
                assert metrics["input_tokens"] == 2 * index - 1 and metrics["generated_tokens"] == 4
                assert metrics["ttft_seconds"] == 0.004 and metrics["generation_time_seconds"] == 0.01
            else:
                assert body["response"] == "even if metrics fail"
                assert metrics["input_tokens"] is None and metrics["ttft_seconds"] is None
        assert request("DELETE", route) == (204, None)
