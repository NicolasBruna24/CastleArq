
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
import http.client
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import time
import urllib.error
import urllib.request
from typing import Callable, Protocol

from . import _generation_diagnostics as generation_diagnostics
from .execution import (
    ExecutableArtifact,
    ExecutionDiagnostics,
    ExecutionErrorCode,
    ExecutionErrorInfo,
    ExecutionRequest,
    ExecutionResult,
    ExecutionTarget,
    InvalidExecutionRequestError,
    RuntimeMetrics,
    RuntimeMetricSource,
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
from .runtime_artifact_observer import (
    RuntimeObservationError, VerifiedGGUFLoad, _record_observed_output, observed_chat_output,
)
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

    def run_observed_server(
        self,
        executable_artifact: ExecutableArtifact,
        target: ExecutionTarget,
        request: ExecutionRequest,
        receipt: VerifiedGGUFLoad,
    ) -> ExecutionResult:
        raise RuntimeObservationError("Runner cannot execute on the observed server")


class ModelRunner(ExecutionRunner):
    """Base class for the llama.cpp CPU/Vulkan runner family."""


class _ServerResponseError(Exception):
    """Error en la respuesta HTTP de llama-server con código de ejecución asociado."""

    def __init__(self, code: ExecutionErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


class LlamaCppRunner(ModelRunner):
    """Run the detected llama.cpp CLI or server exactly once in one-shot mode.

    Supports two runtime modes:
    - CLI mode: executes llama CLI binary with --model, --prompt, etc.
    - Server mode: starts llama-server and uses its HTTP API for inference
    """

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

        if self.capability.is_server:
            # Server mode: use llama-server HTTP API
            return self._run_server_mode(executable_artifact, target, request)

        # CLI mode: original behavior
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

    def run_observed_server(
        self,
        executable_artifact: ExecutableArtifact,
        target: ExecutionTarget,
        request: ExecutionRequest,
        receipt: VerifiedGGUFLoad,
    ) -> ExecutionResult:
        """Generate on the process owned by the observation scope."""
        try:
            validate_execution_request(request)
        except InvalidExecutionRequestError as error:
            return self._error_result(ExecutionErrorCode.INVALID_REQUEST, str(error))
        invalid = self._validate_inputs(executable_artifact, target, request)
        if invalid is not None:
            return invalid
        cpu = target.backend == "CPU" and target.requested_device_argument == "none" and target.runtime_device is None
        vulkan = (
            target.backend == "Vulkan" and target.runtime_device is not None
            and target.requested_device_argument == target.runtime_device.identifier
            and target.required_physical_identity is not None
        )
        if not self.capability.is_server or not (cpu or vulkan) or request.max_tokens is None or request.artifact.content_id is None:
            return self._error_result(
                ExecutionErrorCode.INVALID_REQUEST,
                "Observed llama-server execution requires a bound CPU or Vulkan target and token limit",
            )
        load_target = replace(
            receipt.target,
            artifact_path=executable_artifact.path,
            content_id=request.artifact.content_id.lower(),
            artifact_reference=request.artifact.artifact_id,
            artifact_format=request.artifact.format,
            executable_path=self.capability.executable_path,
            runtime_name=self.capability.name,
            runtime_version=self.capability.version,
            backend=target.backend.lower(),
            device=target.requested_device_argument,
            requested_device=target.runtime_device,
        )
        started = datetime.now(timezone.utc)
        monotonic_start = time.monotonic()
        verifying = True
        try:
            evidence = receipt.evidence_for(load_target) if vulkan else None
            verifying = False
            use_chat, payload = receipt.complete_on_observed_server(
                load_target, request.prompt, request.max_tokens, request.timeout_seconds or 60.0,
            )
        except TimeoutError:
            generation_diagnostics.failure(
                "generation", "generation_timeout", max_tokens=request.max_tokens,
                timeout_seconds=request.timeout_seconds or 60.0,
            )
            return self._error_result(ExecutionErrorCode.TIMEOUT, "Observed llama-server timed out")
        except (RuntimeObservationError, OSError, ValueError, http.client.HTTPException) as error:
            if verifying or isinstance(error, RuntimeObservationError):
                generation_diagnostics.failure("verification", "verification_failed", max_tokens=request.max_tokens)
            else:
                generation_diagnostics.failure("generation", "internal_error", max_tokens=request.max_tokens)
            return self._error_result(ExecutionErrorCode.PROCESS_FAILED, str(error))

        if use_chat:
            text, count = observed_chat_output(payload)
        else:
            text = payload.get("content")
            count = payload.get("tokens_predicted")
            timings = payload.get("timings")
            if count is None and isinstance(timings, dict):
                count = timings.get("predicted_n")
        if (
            not isinstance(text, str) or not text.strip()
            or type(count) is not int or not 1 <= count <= request.max_tokens
        ):
            _record_observed_output(payload, text, count, request.max_tokens, use_chat=use_chat, accepted=False)
            return self._error_result(
                ExecutionErrorCode.PROCESS_FAILED,
                "Observed llama-server did not return text and a token count within the request limit",
            )
        result = ExecutionResult(
            True, 0, text, "",
            diagnostics=self._diagnostics(
                started, monotonic_start, text.encode(), b"", 0, False, True,
                requested_backend=target.requested_backend,
                requested_device_argument=target.requested_device_argument,
            ),
            runtime_metrics=RuntimeMetrics(
                generated_tokens=count, source=RuntimeMetricSource.LLAMA_SERVER_JSON,
            ),
            offload_evidence=evidence.offload_evidence if evidence is not None else None,
        )
        _record_observed_output(payload, text, count, request.max_tokens, use_chat=use_chat, accepted=True)
        return result

    def _run_server_mode(
        self,
        executable_artifact: ExecutableArtifact,
        target: ExecutionTarget,
        request: ExecutionRequest,
    ) -> ExecutionResult:
        """Ejecutar inferencia mediante llama-server en modo servidor HTTP.

        Ciclo de vida:
        1. Construir el comando de llama-server.
        2. Iniciar el proceso.
        3. Esperar a que /health responda con HTTP 200.
        4. POST /api/generate con el prompt y los parámetros de generación.
        5. Recuperar el texto generado del JSON de respuesta.
        6. Terminar el servidor y liberar recursos tanto en éxito como en error.
        """
        executable = self.capability.executable_path
        assert executable is not None

        host = "127.0.0.1"
        port = self.capability.server_port

        argv = [
            executable,
            "--host",
            host,
            "--port",
            str(port),
            "--model",
            str(executable_artifact.path),
            "--threads",
            str(os.cpu_count() or 4),
            "--ctx-size",
            str(2048),
        ]
        if request.max_tokens is not None:
            argv.extend(("--n-predict", str(request.max_tokens)))

        started_at = datetime.now(timezone.utc)
        started_monotonic = time.monotonic()

        try:
            server_process = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={"PATH": os.defpath},
            )
        except (OSError, subprocess.SubprocessError) as error:
            return self._error_result(
                ExecutionErrorCode.LAUNCH_FAILED,
                str(error),
                diagnostics=self._diagnostics(
                    started_at,
                    started_monotonic,
                    b"",
                    b"",
                    None,
                    False,
                    False,
                    requested_backend=target.requested_backend,
                    requested_device_argument=target.requested_device_argument,
                ),
                offload_evidence=assess_gpu_offload(
                    None,
                    None,
                    None,
                    launch_failed=True,
                    runtime_version=self.capability.version,
                    backend="CPU",
                ),
            )

        # Esperar a que el servidor esté disponible (máx. 15s).
        health_timeout = 15.0
        healthy = self._wait_for_server_health(
            server_process, host, port, health_timeout
        )
        if not healthy:
            self._terminate_server(server_process)
            return self._error_result(
                ExecutionErrorCode.TIMEOUT,
                "llama-server did not become healthy within timeout",
                diagnostics=self._diagnostics(
                    started_at,
                    started_monotonic,
                    b"",
                    b"",
                    None,
                    False,
                    False,
                    requested_backend=target.requested_backend,
                    requested_device_argument=target.requested_device_argument,
                ),
                offload_evidence=assess_gpu_offload(
                    None,
                    None,
                    None,
                    launch_failed=True,
                    runtime_version=self.capability.version,
                    backend="CPU",
                ),
            )

        # Enviar el prompt mediante HTTP.
        try:
            generated_text = self._post_generate(
                host,
                port,
                request.prompt,
                request.max_tokens,
                request.timeout_seconds,
            )
        except _ServerResponseError as error:
            self._terminate_server(server_process)
            return self._error_result(
                error.code,
                f"llama-server generation failed: {error}",
                diagnostics=self._diagnostics(
                    started_at,
                    started_monotonic,
                    b"",
                    b"",
                    None,
                    False,
                    False,
                    requested_backend=target.requested_backend,
                    requested_device_argument=target.requested_device_argument,
                ),
                offload_evidence=assess_gpu_offload(
                    None,
                    None,
                    None,
                    launch_failed=True,
                    runtime_version=self.capability.version,
                    backend="CPU",
                ),
            )
        except Exception as error:
            self._terminate_server(server_process)
            return self._error_result(
                ExecutionErrorCode.INVALID_REQUEST,
                f"llama-server generation failed: {error}",
                diagnostics=self._diagnostics(
                    started_at,
                    started_monotonic,
                    b"",
                    b"",
                    None,
                    False,
                    False,
                    requested_backend=target.requested_backend,
                    requested_device_argument=target.requested_device_argument,
                ),
                offload_evidence=assess_gpu_offload(
                    None,
                    None,
                    None,
                    launch_failed=True,
                    runtime_version=self.capability.version,
                    backend="CPU",
                ),
            )

        # Detener el servidor y liberar recursos.
        self._terminate_server(server_process)

        finished_at = datetime.now(timezone.utc)
        elapsed = max(0.0, time.monotonic() - started_monotonic)
        diagnostics = ExecutionDiagnostics(
            started_at=started_at,
            finished_at=finished_at,
            elapsed_seconds=elapsed,
            stdout_bytes=len(generated_text.encode()),
            stderr_bytes=0,
            exit_code=0,
            timed_out=False,
            terminated_normally=True,
            requested_backend=target.requested_backend,
            requested_device_argument=target.requested_device_argument,
        )

        return ExecutionResult(
            True,
            0,
            generated_text,
            "",
            diagnostics=diagnostics,
        )

    @staticmethod
    def _wait_for_server_health(
        server_process: subprocess.Popen,
        host: str,
        port: int,
        timeout_seconds: float,
    ) -> bool:
        """Esperar a que el endpoint /health responda con HTTP 200.

        El servidor no se considera listo solo porque el proceso siga vivo;
        se requiere una respuesta exitosa al endpoint de salud.
        """
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            # Si el servidor terminó prematuramente, no seguir esperando.
            if server_process.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(
                    f"http://{host}:{port}/health", timeout=2.0
                ) as response:
                    if response.status == 200:
                        return True
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(0.5)
        return False

    def _post_generate(
        self,
        host: str,
        port: int,
        prompt: str,
        max_tokens: int | None,
        timeout_seconds: float | None,
    ) -> str:
        """Enviar POST /completion a llama-server y devolver el texto generado.

        Utiliza el endpoint nativo de llama.cpp ``/completion``, que acepta
        ``prompt`` y ``n_predict`` y devuelve un objeto JSON con el campo
        ``content``.
        """
        payload: dict[str, object] = {"prompt": prompt}
        if max_tokens is not None:
            payload["n_predict"] = max_tokens

        data = json.dumps(payload).encode("utf-8")
        http_request = urllib.request.Request(
            f"http://{host}:{port}/completion",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        request_timeout = (
            timeout_seconds if timeout_seconds is not None else 60.0
        )
        try:
            with urllib.request.urlopen(http_request, timeout=request_timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            if error.code == 400:
                raise _ServerResponseError(
                    ExecutionErrorCode.INVALID_REQUEST,
                    f"llama-server rechazó la petición (HTTP 400): {error}",
                ) from error
            raise _ServerResponseError(
                ExecutionErrorCode.PROCESS_FAILED,
                f"llama-server respondió con error HTTP {error.code}",
            ) from error
        except (urllib.error.URLError, OSError) as error:
            if isinstance(error, urllib.error.URLError) and isinstance(
                error.reason, socket.timeout
            ):
                raise _ServerResponseError(
                    ExecutionErrorCode.TIMEOUT,
                    f"llama-server no respondió a tiempo: {error}",
                ) from error
            raise _ServerResponseError(
                ExecutionErrorCode.LAUNCH_FAILED,
                f"no se pudo conectar con llama-server: {error}",
            ) from error

        try:
            parsed = json.loads(body)
        except (json.JSONDecodeError, ValueError) as error:
            raise _ServerResponseError(
                ExecutionErrorCode.PROCESS_FAILED,
                f"llama-server devolvió una respuesta no JSON: {error}",
            ) from error

        if not isinstance(parsed, dict):
            raise _ServerResponseError(
                ExecutionErrorCode.PROCESS_FAILED,
                "llama-server devolvió una respuesta JSON que no es un objeto",
            )

        content = parsed.get("content")
        if content is None:
            raise _ServerResponseError(
                ExecutionErrorCode.PROCESS_FAILED,
                "llama-server no devolvió el campo 'content'",
            )
        if not isinstance(content, str):
            raise _ServerResponseError(
                ExecutionErrorCode.PROCESS_FAILED,
                f"el campo 'content' de llama-server no es una cadena: "
                f"{type(content).__name__}",
            )
        return content

    @staticmethod
    def _terminate_server(server_process: subprocess.Popen) -> None:
        """Detener el servidor de forma ordenada, sin dejar procesos huérfanos."""
        try:
            server_process.terminate()
        except OSError:
            pass
        try:
            server_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                server_process.kill()
            except OSError:
                pass
            try:
                server_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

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
        if not self.capability.is_server:
            # La resolución de backend/dispositivo es específica del modo CLI.
            # El modo servidor (llama-server) usa CPU y HTTP, sin backend_argument.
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
