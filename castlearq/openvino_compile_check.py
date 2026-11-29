"""One fresh process for the OpenVINO GPU pre-admission compile check."""

from __future__ import annotations

import ctypes
import json
import logging
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import time

from .model_store import ModelStore
from .openvino_admission_linkage import _identity_digest
from .openvino_resolution import (
    OpenVINOArtifactIdentity, OpenVINOResolutionError, resolve_openvino_artifact,
)
from .runtime_artifact_evidence import ArtifactObservation
from .runtime_artifact_evidence_openvino import OpenVINORuntimeObservationError, _compile_openvino


_LOG = logging.getLogger(__name__)
_COMPILE_TIMEOUT = 60.0
_REAP_TIMEOUT = 5.0
_MAX_RESULT_BYTES = 4096
_ERROR_STAGES = {
    "identity_mismatch", "device_unavailable", "dependency_import", "core_creation",
    "initialization_failed", "read_model", "compile_model",
}


def _error(stage: str, detail: str) -> OpenVINORuntimeObservationError:
    return OpenVINORuntimeObservationError(detail, operation="compile_model", stage=stage)


def _command(request: dict) -> list[str]:
    return [sys.executable, "-m", "castlearq.openvino_compile_check", json.dumps(request)]


def _wait_for_worker(process: subprocess.Popen) -> tuple[int, bool]:
    # Keep the session leader unreaped until its group has been cleaned up.
    # That keeps the owned process-group ID from being recycled before killpg.
    deadline = time.monotonic() + _COMPILE_TIMEOUT
    timed_out = False
    try:
        while os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            time.sleep(min(0.05, remaining))
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        code = process.wait(timeout=_REAP_TIMEOUT)
    return code, timed_out


def _unique_fields(fields: list[tuple[str, object]]) -> dict:
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("Duplicate response fields")
    return result


def _observation(raw: bytes, request: dict) -> ArtifactObservation:
    if len(raw) > _MAX_RESULT_BYTES:
        raise _error("invalid_response", "OpenVINO compile process returned an oversized response")
    try:
        result = json.loads(raw, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as error:
        raise _error("invalid_response", "OpenVINO compile process returned invalid JSON") from error
    if (
        not isinstance(result, dict)
        or set(result) != {"status", "device", "identity_digest", "execution_devices"}
        or not isinstance(result["status"], str)
        or not isinstance(result["execution_devices"], list)
    ):
        raise _error("invalid_response", "OpenVINO compile process returned an incomplete response")
    if result["device"] != request["device"]:
        raise _error("device_mismatch", "OpenVINO compile response refers to a different device")
    if result["identity_digest"] != request["identity_digest"]:
        raise _error("identity_mismatch", "OpenVINO compile response refers to a different artifact")

    status = result["status"]
    devices = result["execution_devices"]
    if status == "ok":
        if devices not in (["GPU"], ["GPU.0"]):
            raise _error("device_mismatch", "OpenVINO did not confirm GPU compilation")
        return ArtifactObservation.POSITIVE
    if not devices and status == "rejected":
        return ArtifactObservation.NEGATIVE
    if not devices and status in _ERROR_STAGES:
        raise _error(status, f"OpenVINO GPU compilation failed at {status}")
    raise _error("invalid_response", "OpenVINO compile process returned an invalid status")


def check_gpu_compilation(identity: OpenVINOArtifactIdentity, store: ModelStore) -> ArtifactObservation:
    request = {
        "device": "GPU",
        "store": str(store.root.absolute()),
        "manifest": str(identity.manifest_path),
        "model_id": identity.model_id,
        "artifact_id": identity.artifact_id,
        "content_id": identity.content_id,
        "identity_digest": _identity_digest(identity),
    }
    started = time.monotonic()
    with TemporaryDirectory(prefix="castlearq-openvino-compile-") as workspace, TemporaryFile(dir=workspace) as output:
        request["workspace"] = workspace
        try:
            process = subprocess.Popen(
                _command(request), stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.DEVNULL, start_new_session=True,
            )
        except OSError as error:
            raise _error("process_start", "OpenVINO compile process could not start") from error
        try:
            code, timed_out = _wait_for_worker(process)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise _error("process_cleanup", "OpenVINO compile process cleanup failed") from error
        _LOG.info("OpenVINO GPU compile PID %d exited %d in %.2fs (timeout=%s)",
                  process.pid, code, time.monotonic() - started, timed_out)
        if timed_out:
            raise _error("timeout", "OpenVINO GPU compilation timed out")
        if code < 0:
            signum = -code
            try:
                name = signal.Signals(signum).name
            except ValueError:
                name = str(signum)
            raise _error("signal", f"OpenVINO compile process terminated by {name}")
        if code:
            raise _error("process_exit", f"OpenVINO compile process exited with code {code}")
        output.seek(0)
        return _observation(output.read(_MAX_RESULT_BYTES + 1), request)


def _verify_identity(request: dict) -> OpenVINOArtifactIdentity:
    try:
        identity, _, _ = resolve_openvino_artifact(
            request["model_id"], ModelStore(Path(request["store"])),
            artifact_id=request["artifact_id"], content_id=request["content_id"],
            manifest_path=Path(request["manifest"]),
        )
    except OpenVINOResolutionError as error:
        raise _error("identity_mismatch", "OpenVINO artifact could not be reverified") from error
    if _identity_digest(identity) != request["identity_digest"]:
        raise _error("identity_mismatch", "OpenVINO artifact changed before or during compilation")
    return identity


def _isolate_sdk_telemetry(workspace: Path) -> None:
    """Give the optional SDK telemetry package private, declined consent."""
    try:
        from openvino_telemetry.utils.opt_in_checker import OptInChecker
    except ModuleNotFoundError as error:
        if error.name == "openvino_telemetry":
            return
        raise
    consent_dir = workspace / "intel"
    consent_dir.mkdir()
    (consent_dir / "openvino_telemetry").write_text("0", encoding="ascii")
    OptInChecker.consent_file_base_dir = staticmethod(lambda: str(workspace))


def _main(request: dict) -> None:
    # Disable persistent core dumps only for this fresh Linux process.
    response = {"identity_digest": request["identity_digest"], "device": request["device"],
                "execution_devices": []}
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        prctl_set_dumpable = 4
        if ctypes.CDLL(None).prctl(prctl_set_dumpable, 0, 0, 0, 0) != 0:
            raise OSError("Cannot disable native crash dumps")
        if request["device"] != "GPU":
            raise _error("device_unavailable", "OpenVINO GPU compile check requires GPU")
        _isolate_sdk_telemetry(Path(request["workspace"]))
        identity = _verify_identity(request)
        observed, devices = _compile_openvino(identity.artifact_path, "GPU", verify_gpu=True)
        response["identity_digest"] = _identity_digest(_verify_identity(request))
        response["execution_devices"] = devices
        response["status"] = "ok" if observed is ArtifactObservation.POSITIVE else "rejected"
    except OpenVINORuntimeObservationError as error:
        response["status"] = error.stage
    except Exception:
        response["status"] = "initialization_failed"
    print(json.dumps(response), flush=True)


if __name__ == "__main__":
    _main(json.loads(sys.argv[1]))
