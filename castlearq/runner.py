
# Copyright 2026 Nicolas Bruna
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Concrete one-shot model runners."""

from abc import ABC, abstractmethod
from dataclasses import replace
from datetime import datetime, timezone
import os
from pathlib import Path
import stat
import subprocess
import time
from typing import Callable, Protocol

from .execution import (
    ExecutableArtifact,
    ExecutionDiagnostics,
    ExecutionErrorCode,
    ExecutionErrorInfo,
    ExecutionRequest,
    ExecutionResult,
    ExecutionTarget,
    InvalidExecutionRequestError,
    validate_execution_request,
)
from .offload_evidence import GpuOffloadEvidence, assess_gpu_offload
from .runtime_devices import (
    DeviceIdentityStatus,
    PhysicalDeviceIdentity,
    RuntimeDevice,
    verify_device_pci_identity,
)
from .runtime_metrics import parse_llama_human_output
from .runtimes import RuntimeCapability


RunProcess = Callable[..., subprocess.CompletedProcess[str]]


class ExecutionRunnerLike(Protocol):
    """Structural execution contract accepted by RunService injections."""

    def run(
        self,
        executable_artifact: ExecutableArtifact,
        target: ExecutionTarget,
        request: ExecutionRequest,
    ) -> ExecutionResult: ...


class ExecutionRunner(ABC):
    @abstractmethod
    def run(
        self,
        executable_artifact: ExecutableArtifact,
        target: ExecutionTarget,
        request: ExecutionRequest,
    ) -> ExecutionResult:
        """Run one validated artifact with one selected execution target."""
        raise NotImplementedError


class ModelRunner(ExecutionRunner):
    """Base class for the llama.cpp CPU/Vulkan runner family."""


class LlamaCppRunner(ModelRunner):
    """Run the detected llama.cpp CLI exactly once in one-shot mode."""

    def __init__(
        self,
        capability: RuntimeCapability,
        run_process: RunProcess | None = None,
    ) -> None:
        self.capability = capability
        self._run_process = run_process or subprocess.run

    def run(
        self,
        executable_artifact: ExecutableArtifact,
        target: ExecutionTarget,
        request: ExecutionRequest,
    ) -> ExecutionResult:
        try:
            validate_execution_request(request)
        except InvalidExecutionRequestError as error:
            return self._error_result(
                ExecutionErrorCode.INVALID_REQUEST,
                str(error),
                offload_evidence=self._not_executed_offload(),
            )
        validation_error = self._validate_inputs(
            executable_artifact, target, request
        )
        if validation_error is not None:
            if validation_error.offload_evidence is None:
                validation_error = replace(
                    validation_error,
                    offload_evidence=self._not_executed_offload(),
                )
            return validation_error

        executable = self.capability.executable_path
        assert executable is not None
        requested_backend = target.requested_backend
        requested_device_argument = target.requested_device_argument
        effective_backend = target.backend.upper()
        device = target.requested_device_argument or self.capability.backend_argument(
            target.backend,
            target.runtime_device.identifier if target.runtime_device is not None else None,
        )
        assert device is not None
        if target.runtime_device is not None and target.runtime_device.identifier != device:
            return self._error_result(
                ExecutionErrorCode.INVALID_REQUEST,
                "Selected runtime device differs from the requested device argument",
            )
        argv = [
            executable,
            "cli",
            "--simple-io",
            "--model",
            str(executable_artifact.path),
            "--device",
            device,
            "--prompt",
            request.prompt,
            "--single-turn",
        ]
        if request.max_tokens is not None:
            argv.extend(("--n-predict", str(request.max_tokens)))
        if effective_backend == "VULKAN":
            argv.extend(("--gpu-layers", "all", "-lv", "4"))
        environment = {"PATH": os.defpath}
        started_at = datetime.now(timezone.utc)
        started_monotonic = time.monotonic()
        try:
            completed = self._run_process(
                argv,
                capture_output=True,
                text=False,
                check=False,
                shell=False,
                env=environment,
                timeout=request.timeout_seconds,
            )
        except subprocess.TimeoutExpired as error:
            diagnostics = self._diagnostics(
                started_at,
                started_monotonic,
                _output_bytes(error.stdout),
                _output_bytes(error.stderr),
                None,
                timed_out=True,
                terminated_normally=False,
                requested_backend=requested_backend,
                requested_device_argument=requested_device_argument,
            )
            return ExecutionResult(
                False,
                None,
                _output(error.stdout),
                _output(error.stderr),
                ExecutionErrorInfo(ExecutionErrorCode.TIMEOUT, "Execution timed out"),
                diagnostics=diagnostics,
                offload_evidence=assess_gpu_offload(
                    _output(error.stdout),
                    _output(error.stderr),
                    None,
                    timed_out=True,
                    runtime_version=self.capability.version,
                    backend=effective_backend,
                ),
            )
        except FileNotFoundError as error:
            return self._error_result(
                ExecutionErrorCode.EXECUTABLE_MISSING,
                str(error),
                self._diagnostics(
                    started_at,
                    started_monotonic,
                    b"",
                    b"",
                    None,
                    False,
                    False,
                    requested_backend=requested_backend,
                    requested_device_argument=requested_device_argument,
                ),
                offload_evidence=assess_gpu_offload(
                    None,
                    None,
                    None,
                    launch_failed=True,
                    runtime_version=self.capability.version,
                    backend=effective_backend,
                ),
            )
        except PermissionError as error:
            return self._error_result(
                ExecutionErrorCode.PERMISSION_DENIED,
                str(error),
                self._diagnostics(
                    started_at,
                    started_monotonic,
                    b"",
                    b"",
                    None,
                    False,
                    False,
                    requested_backend=requested_backend,
                    requested_device_argument=requested_device_argument,
                ),
                offload_evidence=assess_gpu_offload(
                    None,
                    None,
                    None,
                    launch_failed=True,
                    runtime_version=self.capability.version,
                    backend=effective_backend,
                ),
            )
        except OSError as error:
            return self._error_result(
                ExecutionErrorCode.LAUNCH_FAILED,
                str(error),
                self._diagnostics(
                    started_at,
                    started_monotonic,
                    b"",
                    b"",
                    None,
                    False,
                    False,
                    requested_backend=requested_backend,
                    requested_device_argument=requested_device_argument,
                ),
                offload_evidence=assess_gpu_offload(
                    None,
                    None,
                    None,
                    launch_failed=True,
                    runtime_version=self.capability.version,
                    backend=effective_backend,
                ),
            )

        stdout = _output(completed.stdout)
        stderr = _output(completed.stderr)
        runtime_metrics = parse_llama_human_output(stdout)
        offload_evidence = assess_gpu_offload(
            stdout,
            stderr,
            completed.returncode,
            runtime_version=self.capability.version,
                    backend=effective_backend,
        )
        if offload_evidence.runtime_device is not None:
            final_device = verify_device_pci_identity(offload_evidence.runtime_device)
            selected_device = target.runtime_device
            final_identity = final_device.physical_identity
            selected_identity = (
                selected_device.physical_identity if selected_device is not None else None
            )
            required_identity = target.required_physical_identity
            conflicts = (
                (selected_device is not None
                 and final_device.identifier != selected_device.identifier)
                or (final_identity is not None
                    and final_identity.verified
                    and selected_identity is not None
                    and selected_identity.verified
                    and not final_identity.matches(selected_identity))
                or (final_identity is not None
                    and final_identity.verified
                    and required_identity is not None
                    and not final_identity.matches(required_identity))
            )
            if conflicts:
                final_device = RuntimeDevice(
                    identifier=final_device.identifier,
                    backend=final_device.backend,
                    name=final_device.name,
                    physical_identity=PhysicalDeviceIdentity(
                        pci_bdf=final_identity.pci_bdf if final_identity else None,
                        vendor_id=final_identity.vendor_id if final_identity else None,
                        device_id=final_identity.device_id if final_identity else None,
                        status=DeviceIdentityStatus.CONFLICT,
                        source="execution-target-comparison",
                    ),
                )
            offload_evidence = replace(
                offload_evidence,
                runtime_device=final_device,
            )
        diagnostics = self._diagnostics(
            started_at,
            started_monotonic,
            _output_bytes(completed.stdout),
            _output_bytes(completed.stderr),
            completed.returncode,
            timed_out=False,
            terminated_normally=True,
            requested_backend=requested_backend,
            requested_device_argument=requested_device_argument,
        )
        if completed.returncode == 0:
            return ExecutionResult(
                True,
                completed.returncode,
                stdout,
                stderr,
                diagnostics=diagnostics,
                runtime_metrics=runtime_metrics,
                offload_evidence=offload_evidence,
            )
        return ExecutionResult(
            False,
            completed.returncode,
            stdout,
            stderr,
            ExecutionErrorInfo(
                ExecutionErrorCode.PROCESS_FAILED,
                f"llama.cpp exited with status {completed.returncode}",
            ),
            diagnostics=diagnostics,
            runtime_metrics=runtime_metrics,
            offload_evidence=offload_evidence,
        )

    def _validate_inputs(
        self,
        executable_artifact: ExecutableArtifact,
        target: ExecutionTarget,
        request: ExecutionRequest,
    ) -> ExecutionResult | None:
        if request.artifact != executable_artifact.artifact:
            return self._error_result(
                ExecutionErrorCode.ARTIFACT_INVALID,
                "Execution request does not match the validated artifact",
            )
        if request.target is not None and request.target != target:
            return self._error_result(
                ExecutionErrorCode.INVALID_REQUEST,
                "Execution request target does not match the selected target",
            )
        if not self.capability.invocable:
            return self._error_result(
                ExecutionErrorCode.LAUNCH_FAILED,
                "llama.cpp capability is not invocable",
            )
        if not self.capability.supports_runtime_name(target.runtime):
            return self._error_result(
                ExecutionErrorCode.INVALID_REQUEST,
                "Execution target runtime does not match the capability",
            )
        device = target.requested_device_argument or self.capability.backend_argument(
            target.backend,
            target.runtime_device.identifier if target.runtime_device is not None else None,
        )
        if target.backend not in self.capability.supported_backends or device is None:
            return self._error_result(
                ExecutionErrorCode.INVALID_REQUEST,
                "Execution target backend is not supported",
            )
        expected_device = self.capability.backend_argument(
            target.backend,
            target.runtime_device.identifier if target.runtime_device is not None else None,
        )
        if (
            device != expected_device
            or (target.runtime_device is not None and target.runtime_device.identifier != device)
        ):
            return self._error_result(
                ExecutionErrorCode.INVALID_REQUEST,
                "Execution target device does not match the runtime capability",
            )
        if not os.path.isabs(executable_artifact.path):
            return self._error_result(
                ExecutionErrorCode.ARTIFACT_INVALID,
                "Validated artifact path must be absolute",
            )
        try:
            mode = os.lstat(executable_artifact.path).st_mode
        except FileNotFoundError:
            return self._error_result(
                ExecutionErrorCode.ARTIFACT_INVALID,
                "Validated artifact no longer exists",
            )
        if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
            return self._error_result(
                ExecutionErrorCode.ARTIFACT_INVALID,
                "Validated artifact is not a regular non-symlink file",
            )
        if executable_artifact.path.name.endswith(".part"):
            return self._error_result(
                ExecutionErrorCode.ARTIFACT_INVALID,
                "Partial artifacts cannot be executed",
            )
        if not self.capability.executable_path:
            return self._error_result(
                ExecutionErrorCode.EXECUTABLE_MISSING,
                "llama.cpp executable path is unavailable",
            )
        try:
            executable_mode = os.lstat(self.capability.executable_path).st_mode
        except FileNotFoundError:
            return self._error_result(
                ExecutionErrorCode.EXECUTABLE_MISSING,
                "llama.cpp executable does not exist",
            )
        except PermissionError as error:
            return self._error_result(
                ExecutionErrorCode.PERMISSION_DENIED, str(error)
            )
        if (
            stat.S_ISLNK(executable_mode)
            or not stat.S_ISREG(executable_mode)
            or not os.access(self.capability.executable_path, os.X_OK)
        ):
            return self._error_result(
                ExecutionErrorCode.PERMISSION_DENIED,
                "llama.cpp executable is not a regular executable file",
            )
        return None

    @staticmethod
    def _error_result(
        code: ExecutionErrorCode,
        message: str,
        diagnostics: ExecutionDiagnostics | None = None,
        offload_evidence: GpuOffloadEvidence | None = None,
    ) -> ExecutionResult:
        return ExecutionResult(
            False,
            None,
            "",
            "",
            ExecutionErrorInfo(code, message),
            diagnostics=diagnostics,
            offload_evidence=offload_evidence,
        )

    def _not_executed_offload(self) -> GpuOffloadEvidence:
        """Unknown offload evidence for paths where no subprocess ran."""
        return assess_gpu_offload(
            None,
            None,
            None,
            not_executed=True,
            runtime_version=self.capability.version,
        )

    @staticmethod
    def _diagnostics(
        started_at: datetime,
        started_monotonic: float,
        stdout: bytes,
        stderr: bytes,
        exit_code: int | None,
        timed_out: bool,
        terminated_normally: bool,
        requested_backend: str | None = None,
        requested_device_argument: str | None = None,
    ) -> ExecutionDiagnostics:
        return ExecutionDiagnostics(
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
            elapsed_seconds=max(0.0, time.monotonic() - started_monotonic),
            stdout_bytes=len(stdout),
            stderr_bytes=len(stderr),
            exit_code=exit_code,
            timed_out=timed_out,
            terminated_normally=terminated_normally,
            requested_backend=requested_backend,
            requested_device_argument=requested_device_argument,
        )


def _output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def _output_bytes(value: str | bytes | None) -> bytes:
    if value is None:
        return b""
    return value if isinstance(value, bytes) else value.encode()
