import hashlib
import json
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from castlearq import openvino_compatibility
from castlearq.chat import (
    ChatContextLimitError,
    ChatProcessError,
    ChatSessionClosedError,
    ChatSessionState,
    ChatTokenLimitError,
    OpenVINOChatAuthorizationError,
)
from castlearq.conversion import OpenVINOImportService
from castlearq.execute_model import ExecuteAdmissionDeniedError
from castlearq.model_store import ModelStore
from castlearq.openvino_admission import apply_openvino_policy_to_admission
from castlearq.openvino_inference import OpenVINOInferenceService
from castlearq.openvino_resolution import resolve_openvino_artifact
from castlearq.run_service import (
    ChatDependencies,
    ChatLaunchFailedError,
    RunPreparationFailedError,
    open_chat_session,
)
from castlearq.runtime_artifact_evidence import ArtifactObservation, RuntimeArtifactEvidence


MODEL_ID = "fixture-openvino-chat"


class NativeChatHistory:
    def __init__(self):
        self.messages = []

    def append(self, message):
        self.messages.append(message.copy())


class NativePipeline:
    def __init__(self, directory, device, native):
        self.directory = Path(directory)
        self.device = device
        self.native = native
        self.calls = []

    def get_tokenizer(self):
        return self

    def apply_chat_template(self, history, add_generation_prompt):
        assert isinstance(history, NativeChatHistory) and add_generation_prompt
        if self.native.invalid_template:
            raise RuntimeError("missing template")
        return " ".join(message["content"] for message in history.messages)

    def generate(self, history, *, max_new_tokens):
        assert isinstance(history, NativeChatHistory)
        self.calls.append((history.messages, max_new_tokens))
        if self.native.generation_error:
            raise RuntimeError("generation failed")
        return SimpleNamespace(texts=["castle"])


class OpenVINOEnvironment:
    def __init__(self, root, monkeypatch):
        self.root = root
        self.store = ModelStore(root / "models")
        self.pipelines = []
        self.initialization_error = False
        self.invalid_template = False
        self.generation_error = False
        self.compile_observation = ArtifactObservation.POSITIVE
        monkeypatch.setattr(
            openvino_compatibility, "_detect_openvino_runtime",
            lambda: openvino_compatibility.OpenVINORuntimeCapability(
                available=True, supported_devices=("CPU",), genai_available=True,
            ),
        )
        monkeypatch.setattr(openvino_compatibility, "observe_openvino_read", self.observe_read)
        monkeypatch.setattr(openvino_compatibility, "observe_openvino_compile", self.observe_compile)
        genai = SimpleNamespace(ChatHistory=NativeChatHistory, LLMPipeline=self.load_pipeline)
        monkeypatch.setattr(OpenVINOInferenceService, "_load_genai", lambda _: genai)

    def import_artifact(self, label):
        source = self.root / label
        source.mkdir()
        (source / "openvino_model.xml").write_text("<model/>")
        (source / "openvino_model.bin").write_bytes(label.encode())
        imported = OpenVINOImportService(self.store).import_directory(source, MODEL_ID)
        assert imported.success, imported.message
        return resolve_openvino_artifact(
            MODEL_ID, self.store, artifact_id=imported.artifact.artifact_id,
        )[0]

    def load_pipeline(self, directory, device):
        if self.initialization_error:
            raise RuntimeError("pipeline failed to initialize")
        pipeline = NativePipeline(directory, device, self)
        self.pipelines.append(pipeline)
        return pipeline

    def evidence(self, artifact_path, artifact_reference, artifact_format, device, observation):
        assert artifact_path.is_file()
        return RuntimeArtifactEvidence(
            runtime_identity="openvino", runtime_version=None,
            artifact_reference=artifact_reference, artifact_format=artifact_format,
            artifact_architecture=None, backend=device, observation=observation,
            provenance="simulated native runtime",
        )

    def observe_read(self, *, artifact_path, artifact_reference, artifact_format, device):
        return self.evidence(
            artifact_path, artifact_reference, artifact_format, device,
            ArtifactObservation.POSITIVE,
        )

    def observe_compile(self, *, artifact_path, artifact_reference, artifact_format, device, identity, model_store):
        assert identity.artifact_path == artifact_path and model_store is self.store
        return self.evidence(
            artifact_path, artifact_reference, artifact_format, device, self.compile_observation,
        )

    def admit(self, identity):
        result = openvino_compatibility.evaluate_openvino_compatibility(
            MODEL_ID, model_store=self.store, artifact_id=identity.artifact_id, device="CPU",
        )
        return apply_openvino_policy_to_admission(result)

    def open(self, identity, *, admission, device="CPU", **selectors):
        return open_chat_session(
            MODEL_ID, dependencies=ChatDependencies(model_store=self.store), device=device,
            openvino_identity=identity, openvino_admission=admission, **selectors,
        ).session


@pytest.fixture
def openvino_environment(tmp_path, monkeypatch):
    return OpenVINOEnvironment(tmp_path, monkeypatch)


def test_two_turns_reuse_admitted_pipeline_with_native_history(openvino_environment):
    env = openvino_environment
    exact = env.import_artifact("first")
    other = env.import_artifact("second")
    session = env.open(exact, admission=env.admit(exact), content_id=exact.content_id)
    assert session.state is ChatSessionState.READY
    (other.artifact_path.parent / "openvino_model.bin").write_bytes(b"changed")
    try:
        assert session.send("name a place").assistant == "castle"
        assert session.send("which place?", max_tokens=17).assistant == "castle"
        assert len(env.pipelines) == 1
        pipeline = env.pipelines[0]
        assert pipeline.directory == exact.manifest_path.parent
        assert pipeline.device == "CPU"
        first, second = pipeline.calls
        assert first == ([{"role": "user", "content": "name a place"}], 32)
        assert second == ([
            {"role": "user", "content": "name a place"},
            {"role": "assistant", "content": "castle"},
            {"role": "user", "content": "which place?"},
        ], 17)
        assert session.turn_count == len(session.history) == 2
    finally:
        session.close()
    session.close()
    assert session.state is ChatSessionState.CLOSED
    assert not session.history and session._service._pipeline is None
    with pytest.raises(ChatSessionClosedError):
        session.send("too late")


def test_admission_rejects_omission_conflicting_artifacts_and_device(openvino_environment):
    env = openvino_environment
    exact = env.import_artifact("first")
    other = env.import_artifact("second")
    admission = env.admit(exact)
    for identity, seal, device in (
        (exact, None, "CPU"),
        (other, admission, "CPU"),
        (replace(exact, manifest_path=other.manifest_path), admission, "CPU"),
        (exact, admission, "GPU"),
    ):
        with pytest.raises(ExecuteAdmissionDeniedError):
            env.open(identity, admission=seal, device=device)
    with pytest.raises(RunPreparationFailedError):
        env.open(exact, admission=admission, content_id=other.content_id)
    env.compile_observation = ArtifactObservation.NEGATIVE
    with pytest.raises(ExecuteAdmissionDeniedError):
        env.open(exact, admission=env.admit(exact))
    assert not env.pipelines


def test_missing_artifact_fails_preparation_without_switching(openvino_environment):
    env = openvino_environment
    exact = env.import_artifact("first")
    env.import_artifact("second")
    admission = env.admit(exact)
    exact.artifact_path.unlink()
    with pytest.raises(RunPreparationFailedError):
        env.open(exact, admission=admission)
    assert not env.pipelines


def test_modified_admitted_content_fails_turn_without_switching(openvino_environment):
    env = openvino_environment
    exact = env.import_artifact("first")
    env.import_artifact("second")
    session = env.open(exact, admission=env.admit(exact))
    session.send("remember this")
    (exact.artifact_path.parent / "openvino_model.bin").write_bytes(b"replacement")
    with pytest.raises(OpenVINOChatAuthorizationError):
        session.send("next")
    assert session.state is ChatSessionState.FAILED
    assert session.turn_count == 1 and len(env.pipelines[0].calls) == 1
    assert len(env.pipelines) == 1 and session._service._pipeline is None
    session.close()


def test_legacy_fingerprint_covers_undeclared_pipeline_files(openvino_environment):
    env = openvino_environment
    imported = env.import_artifact("first")
    manifest = json.loads(imported.manifest_path.read_text())
    manifest.pop("content_id")
    manifest["sha256"] = hashlib.sha256(imported.artifact_path.read_bytes()).hexdigest()
    imported.manifest_path.write_text(json.dumps(manifest))
    template_path = imported.manifest_path.parent / "chat_template.jinja"
    template_path.write_text("original template")
    identity, _, _ = resolve_openvino_artifact(MODEL_ID, env.store)
    assert identity.content_id is None and identity.content_fingerprint
    admission = env.admit(identity)

    template_path.write_text("modified template")
    with pytest.raises(RunPreparationFailedError):
        env.open(identity, admission=admission)
    assert not env.pipelines


@pytest.mark.parametrize("failure", ["initialization_error", "invalid_template"])
def test_initialization_failure_drops_pipeline(openvino_environment, monkeypatch, failure):
    env = openvino_environment
    exact = env.import_artifact("first")
    setattr(env, failure, True)
    closed_services = []
    close = OpenVINOInferenceService.close

    def track_close(service):
        close(service)
        closed_services.append(service)

    monkeypatch.setattr(OpenVINOInferenceService, "close", track_close)
    with pytest.raises(ChatLaunchFailedError):
        env.open(exact, admission=env.admit(exact))
    assert len(closed_services) == 1 and closed_services[0]._pipeline is None


def test_generation_failure_and_close_are_isolated(openvino_environment):
    env = openvino_environment
    exact = env.import_artifact("first")
    admission = env.admit(exact)
    session = env.open(exact, admission=admission)
    other = env.open(exact, admission=admission)
    try:
        assert env.pipelines[0] is not env.pipelines[1]
        session.send("remember this")
        env.generation_error = True
        with pytest.raises(ChatProcessError):
            session.send("fails")
        assert session.state is ChatSessionState.FAILED
        assert session.history == [("remember this", "castle")]
        assert session._service._pipeline is None
        with pytest.raises(ChatSessionClosedError):
            session.send("failed session")
        session.close()
        session.close()
        assert not session.history
        env.generation_error = False
        other.send("still works")
        assert other.turn_count == 1
    finally:
        session.close()
        other.close()


def test_history_and_output_limits(openvino_environment):
    env = openvino_environment
    exact = env.import_artifact("first")
    session = env.open(exact, admission=env.admit(exact))
    try:
        with pytest.raises(ChatContextLimitError):
            session.send("x" * 4001)
        with pytest.raises(ChatTokenLimitError):
            session.send("hello", max_tokens=129)
        assert session.turn_count == 0 and not env.pipelines[0].calls
        for turn in range(12):
            session.send(f"turn {turn}")
        assert session.turn_count == 12 and len(session.history) == 10
        assert session.history[0] == ("turn 2", "castle")
        session.send("x" * 3999)
        assert len(env.pipelines[0].calls[-1][0]) == 1
        assert not session.history
    finally:
        session.close()


def test_close_waits_for_running_turn(openvino_environment, monkeypatch):
    env = openvino_environment
    exact = env.import_artifact("first")
    session = env.open(exact, admission=env.admit(exact))
    started = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    pipeline = env.pipelines[0]
    generate = pipeline.generate
    turns = []

    def blocked_generate(history, *, max_new_tokens):
        started.set()
        assert release.wait(5)
        return generate(history, max_new_tokens=max_new_tokens)

    monkeypatch.setattr(pipeline, "generate", blocked_generate)

    def close():
        session.close()
        closed.set()

    turn_thread = threading.Thread(target=lambda: turns.append(session.send("running")))
    close_thread = threading.Thread(target=close)
    turn_thread.start()
    assert started.wait(5)
    close_thread.start()
    try:
        assert session._closing.wait(5)
        assert not closed.is_set()
    finally:
        release.set()
        turn_thread.join(5)
        close_thread.join(5)
    assert closed.is_set() and len(turns) == 1
    assert session._service._pipeline is None and not session.history


@pytest.mark.parametrize(
    "scenario", ["before_first", "during", "completion_wins", "sdk_error", "close", "shutdown"],
)
def test_cancellable_turn_uses_one_operation_and_preserves_confirmed_history(
    openvino_environment, monkeypatch, scenario,
):
    from castlearq.api import _ChatSessionEntry, _ChatSessionRegistry, _OPENVINO_CHAT_MODE
    from castlearq.chat import ChatSessionConfigError, OpenVINOChatTurnCancelled

    env = openvino_environment
    identity = env.import_artifact("cancel")
    original_load = OpenVINOInferenceService._load_genai

    def genai_with_streamer(service):
        genai = original_load(service)
        genai.StreamerBase = object
        genai.StreamingStatus = SimpleNamespace(RUNNING="running", CANCEL="cancel")
        return genai

    monkeypatch.setattr(OpenVINOInferenceService, "_load_genai", genai_with_streamer)
    session = env.open(identity, admission=env.admit(identity))
    other = env.open(identity, admission=env.admit(identity))
    assert session.cancel_supported
    assert session.request_cancel("target") == "not_started"
    session.send("confirmed")
    pipeline = env.pipelines[0]
    original_generate = pipeline.generate
    started, release = threading.Event(), threading.Event()
    outcomes = []

    def generate(history, *, max_new_tokens, streamer=None):
        if streamer is None:
            return original_generate(history, max_new_tokens=max_new_tokens)
        if scenario != "before_first":
            assert streamer.write(1) == "running"
        started.set()
        assert release.wait(5)
        if scenario == "completion_wins":
            return SimpleNamespace(texts=["finished"])
        assert streamer.write(2) == "cancel"
        streamer.end()
        if scenario == "sdk_error":
            raise RuntimeError("SDK failed after a cancellation request")
        return SimpleNamespace(texts=["discarded"], finish_reasons=[SimpleNamespace(name="NONE")])

    def send():
        try:
            outcomes.append(session.send("interrupted", operation_id="target"))
        except (OpenVINOChatTurnCancelled, ChatProcessError) as error:
            outcomes.append(error)

    monkeypatch.setattr(pipeline, "generate", generate)
    generating = threading.Thread(target=send)
    closing = threading.Thread(target=session.close)
    registry = _ChatSessionRegistry()
    registry.register("session", _ChatSessionEntry(session, "model", mode=_OPENVINO_CHAT_MODE))
    generating.start()
    try:
        assert started.wait(5)
        assert other.request_cancel("target") == "not_started"
        assert session.request_cancel("different") == "not_active"
        if scenario == "close":
            closing.start()
            assert session._closing.wait(5)
            assert session.request_cancel("target") == "not_active"
            assert session._service._pipeline is pipeline
        elif scenario == "shutdown":
            registry.begin_shutdown()
            assert registry.is_closing()
            assert session.request_cancel("target") == "not_active"
            assert session._service._pipeline is pipeline
        else:
            assert session.request_cancel("target") == session.request_cancel("target") == "pending"
    finally:
        release.set()
        generating.join(5)
        if closing.ident is not None:
            closing.join(5)
        other.close()
    assert not generating.is_alive() and not closing.is_alive()
    assert len(outcomes) == 1
    try:
        if scenario == "completion_wins":
            assert outcomes[0].assistant == "finished"
            assert session.history == [("confirmed", "castle"), ("interrupted", "finished")]
            assert session.request_cancel("target") == "not_active"
        elif scenario == "sdk_error":
            assert isinstance(outcomes[0], ChatProcessError)
            assert session.state == ChatSessionState.FAILED
            assert session.history == [("confirmed", "castle")]
            assert session.request_cancel("target") == "not_active"
        elif scenario == "close":
            assert isinstance(outcomes[0], OpenVINOChatTurnCancelled)
            assert session.state == ChatSessionState.CLOSED
            assert session._service._pipeline is None
        elif scenario == "shutdown":
            assert isinstance(outcomes[0], OpenVINOChatTurnCancelled)
            assert session.turn_count == 1
            assert session.history == [("confirmed", "castle")]
            assert session._service._pipeline is pipeline
            registry.close_all()
            assert session.state == ChatSessionState.CLOSED
            assert session._service._pipeline is None
        else:
            assert isinstance(outcomes[0], OpenVINOChatTurnCancelled)
            assert session.state == ChatSessionState.READY
            assert session.turn_count == 1
            assert session.request_cancel("target") == "cancelled"
            with pytest.raises(ChatSessionConfigError):
                session.send("replayed", operation_id="target")
            session.send("next")
            assert session.request_cancel("target") == "not_active"
            assert session._service._pipeline is pipeline
            assert [m["content"] for m in pipeline.calls[-1][0]] == ["confirmed", "castle", "next"]
            assert session.history == [("confirmed", "castle"), ("next", "castle")]
    finally:
        session.close()
