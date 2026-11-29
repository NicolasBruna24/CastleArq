import json
import os
from pathlib import Path
import sys

import pytest

from castlearq import api, openvino_compatibility
from castlearq import openvino_compile_check as check
from castlearq.runtime_artifact_evidence import ArtifactObservation
from castlearq.runtime_artifact_evidence_openvino import (
    OpenVINORuntimeObservationError,
    observe_openvino_compile,
)
from tests.test_openvino_chat_session import openvino_environment
from tests.test_openvino_import_session_integration import chat_api


_HELPER = """
import ctypes
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
assert ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) == 0
request, behavior, marker = json.loads(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
marker.write_text(str(os.getpid()))
response = {
    'device': request['device'], 'identity_digest': request['identity_digest'],
    'status': 'ok', 'execution_devices': ['GPU.0'],
}
if behavior in ('SIGSEGV', 'SIGABRT'):
    os.kill(os.getpid(), getattr(signal, behavior))
if behavior == 'timeout':
    time.sleep(30)
if behavior == 'exit':
    print(json.dumps(response))
    sys.exit(9)
if behavior == 'init':
    response.update(status='core_creation', execution_devices=[])
if behavior == 'controlled':
    response.update(status='compile_model', execution_devices=[])
if behavior == 'unavailable':
    response.update(status='device_unavailable', execution_devices=[])
if behavior == 'malformed':
    print('{')
    sys.exit(0)
if behavior == 'oversized':
    print(' ' * 4100 + json.dumps(response))
    sys.exit(0)
if behavior == 'incomplete':
    del response['identity_digest']
if behavior == 'device':
    response['device'] = 'CPU'
if behavior == 'compiled-on-cpu':
    response['execution_devices'] = ['CPU']
if behavior == 'compiled-on-other-gpu':
    response['execution_devices'] = ['GPU.1']
if behavior == 'identity':
    response['identity_digest'] = 'contradictory'
if behavior == 'duplicate':
    print('{"device":"CPU",' + json.dumps(response)[1:])
    sys.exit(0)
print(json.dumps(response))
"""


def install_helper(monkeypatch, path, behavior):
    commands = []

    def command(request):
        marker = path / f"worker-{len(commands)}.pid"
        commands.append((request, marker))
        return [sys.executable, "-c", _HELPER, json.dumps(request), behavior(), str(marker)]

    monkeypatch.setattr(check, "_command", command)
    return commands


def assert_reaped(marker):
    pid = int(marker.read_text())
    assert not Path(f"/proc/{pid}").exists()
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


@pytest.mark.parametrize(("behavior", "stage"), [
    ("success", None),
    ("controlled", "compile_model"),
    ("unavailable", "device_unavailable"),
    ("init", "core_creation"),
    ("exit", "process_exit"),
    ("SIGSEGV", "signal"),
    ("SIGABRT", "signal"),
    ("timeout", "timeout"),
    ("malformed", "invalid_response"),
    ("oversized", "invalid_response"),
    ("incomplete", "invalid_response"),
    ("duplicate", "invalid_response"),
    ("device", "device_mismatch"),
    ("compiled-on-cpu", "device_mismatch"),
    ("compiled-on-other-gpu", "device_mismatch"),
    ("identity", "identity_mismatch"),
])
def test_compile_process_result_and_cleanup(openvino_environment, monkeypatch, tmp_path, behavior, stage):
    env = openvino_environment
    artifact = env.import_artifact("first")
    calls = install_helper(monkeypatch, tmp_path, lambda: behavior)
    if behavior == "timeout":
        monkeypatch.setattr(check, "_COMPILE_TIMEOUT", 0.75)
    if stage is None:
        assert check.check_gpu_compilation(artifact, env.store) is ArtifactObservation.POSITIVE
    else:
        with pytest.raises(OpenVINORuntimeObservationError) as caught:
            check.check_gpu_compilation(artifact, env.store)
        assert caught.value.stage == stage
        if behavior in ("SIGSEGV", "SIGABRT"):
            assert behavior in str(caught.value)

    (request, marker), = calls
    assert request["artifact_id"] == artifact.artifact_id
    assert request["content_id"] == artifact.content_id
    assert request["manifest"] == str(artifact.manifest_path)
    assert request["device"] == "GPU"
    assert not Path(request["workspace"]).exists()
    assert_reaped(marker)


def test_missing_worker_is_controlled(openvino_environment, tmp_path, monkeypatch):
    artifact = openvino_environment.import_artifact("first")
    monkeypatch.setattr(check, "_command", lambda _: [str(tmp_path / "missing-executable")])
    with pytest.raises(OpenVINORuntimeObservationError) as caught:
        check.check_gpu_compilation(artifact, openvino_environment.store)
    assert caught.value.stage == "process_start"


@pytest.mark.parametrize(("change", "stage"), [
    ("stable", None),
    ("before_compile", "identity_mismatch"),
    ("during_compile", "identity_mismatch"),
])
def test_real_worker_rechecks_managed_content(openvino_environment, tmp_path, monkeypatch, change, stage):
    env = openvino_environment
    artifact = env.import_artifact("fixture")
    marker = tmp_path / "native.pid"
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    telemetry_dir = tmp_path / "openvino_telemetry" / "utils"
    telemetry_dir.mkdir(parents=True)
    (telemetry_dir / "opt_in_checker.py").write_text("""
class OptInChecker:
    @staticmethod
    def consent_file_base_dir():
        raise AssertionError("worker did not isolate SDK telemetry")
""")
    library = tmp_path / "openvino.py"
    library.write_text(f"""
import os
from pathlib import Path
from openvino_telemetry.utils.opt_in_checker import OptInChecker

consent = Path(OptInChecker.consent_file_base_dir()) / "intel/openvino_telemetry"
assert consent.read_text() == "0"

class Core:
    available_devices = ('GPU',)

    def read_model(self, path):
        return Path(path)

    def compile_model(self, path, *, device_name):
        assert device_name == 'GPU'
        assert path == Path({str(artifact.artifact_path)!r})
        Path({str(marker)!r}).write_text(str(os.getpid()))
        if {change!r} == 'during_compile':
            path.with_suffix('.bin').write_bytes(b'changed during compile')
        return self

    def get_property(self, name):
        assert name == 'EXECUTION_DEVICES'
        return ['GPU.0']
""")
    if change == "before_compile":
        artifact.artifact_path.with_suffix(".bin").write_bytes(b"changed before compile")

    def observe():
        return observe_openvino_compile(
            artifact_path=artifact.artifact_path, artifact_reference=artifact.artifact_id,
            artifact_format=artifact.format, device="GPU", identity=artifact, model_store=env.store,
        )

    if stage is None:
        evidence = observe()
        assert evidence.observation is ArtifactObservation.POSITIVE
        assert evidence.backend == "GPU" and evidence.artifact_reference == artifact.artifact_id
    else:
        with pytest.raises(OpenVINORuntimeObservationError) as caught:
            observe()
        assert caught.value.stage == stage
    if change == "before_compile":
        assert not marker.exists()
    else:
        assert_reaped(marker)


def test_gpu_crash_leaves_core_and_existing_session_usable(
    openvino_environment, chat_api, tmp_path, monkeypatch,
):
    env = openvino_environment
    request, registry = chat_api
    artifact = env.import_artifact("first")
    env.import_artifact("second")
    compile_mock = env.observe_compile
    monkeypatch.setattr(
        openvino_compatibility, "_detect_openvino_runtime",
        lambda: openvino_compatibility.OpenVINORuntimeCapability(
            available=True, supported_devices=("CPU", "GPU"), genai_available=True,
        ),
    )
    monkeypatch.setattr(
        openvino_compatibility, "observe_openvino_compile",
        lambda **args: observe_openvino_compile(**args) if args["device"] == "GPU" else compile_mock(**args),
    )
    issued = []
    apply_policy = api.apply_openvino_policy_to_admission

    def apply(compatibility):
        issued.append(compatibility.identity.artifact_id)
        return apply_policy(compatibility)

    monkeypatch.setattr(api, "apply_openvino_policy_to_admission", apply)
    behavior = "SIGSEGV"
    calls = install_helper(monkeypatch, tmp_path, lambda: behavior)
    options = {"model_id": artifact.model_id, "artifact_id": artifact.artifact_id,
               "content_id": artifact.content_id}
    base = "/v1/chat/sessions"
    core_pid = os.getpid()
    assert request("GET", "/health")[0] == 200
    status, opened = request("POST", base, {**options, "mode": "openvino", "device": "CPU"})
    assert status == 201
    cpu_route = f"{base}/{opened['session_id']}"

    for path, payload in (
        ("/v1/openvino/infer", {**options, "device": "GPU", "prompt": "hello"}),
        (base, {**options, "device": "GPU", "mode": "openvino"}),
    ):
        status, error = request("POST", path, payload)
        assert status == 403 and error["admission"] == "deny"
        assert "SIGSEGV" not in json.dumps(error)
        assert len(registry) == len(env.pipelines) == len(issued) == 1
        assert_reaped(calls[-1][1])
        assert request("GET", "/health")[0] == 200 and os.getpid() == core_pid

    assert request("POST", cpu_route + "/turns", {"prompt": "hello"})[0] == 200
    behavior = "success"
    status, opened = request("POST", base, {**options, "mode": "openvino", "device": "GPU"})
    assert status == 201 and opened["artifact_id"] == artifact.artifact_id and opened["device"] == "GPU"
    gpu_route = f"{base}/{opened['session_id']}"
    assert_reaped(calls[-1][1])
    assert request("POST", gpu_route + "/turns", {"prompt": "more"})[0] == 200
    assert request("DELETE", gpu_route)[0] == 204
    assert request("DELETE", cpu_route)[0] == 204
    assert len(registry) == 0
