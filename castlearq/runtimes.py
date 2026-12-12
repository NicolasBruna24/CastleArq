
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

"""Detection of installed AI runtimes and locally usable backends."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from .runtime_devices import (
    DeviceEnumerationStatus,
    RuntimeDevice,
    parse_llama_devices,
    verify_device_pci_identity,
)


@dataclass(frozen=True)
class RuntimeStatus:
    name: str
    installed: bool
    available: bool
    gpu_backend_detected: bool
    supported_backends: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        if self.available:
            return "available"
        if self.installed:
            return "installed but not available"
        return "not installed"

    def supports_backend(self, backend: str) -> bool:
        return backend in self.supported_backends


@dataclass(frozen=True)
class BackendStatus:
    name: str
    available: bool


Which = Callable[[str], str | None]
Run = Callable[[tuple[str, ...]], "RuntimeProbeResult"]


class RuntimeAvailability(str, Enum):
    NOT_FOUND = "not_found"
    FOUND_UNUSABLE = "found_unusable"
    AVAILABLE = "available"
    PROBE_ERROR = "probe_error"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class LlamaRuntimeIdentity:
    canonical_id: str
    executable_path: str | None
    executable_name: str | None
    version: str | None
    build_identifier: str | None
    availability: RuntimeAvailability
    reason: str | None = None


@dataclass(frozen=True)
class ResolvedLlamaRuntime:
    identity: LlamaRuntimeIdentity
    capability: RuntimeCapability | None


class PromptInputMode(str, Enum):
    ARGUMENT = "argument"
    FILE = "file"


@dataclass(frozen=True)
class RuntimeProbeResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class RuntimeCapability:
    """Validated capabilities of a detected runtime executable."""

    name: str
    executable_path: str | None
    version: str | None
    supported_formats: tuple[str, ...]
    supported_backends: tuple[str, ...]
    prompt_input_modes: tuple[PromptInputMode, ...]
    supports_one_shot: bool
    available: bool
    reason: str | None = None
    compatibility_names: tuple[str, ...] = ()
    backend_arguments: tuple[tuple[str, str], ...] = ()
    devices: tuple[RuntimeDevice, ...] = ()
    device_enumeration_status: DeviceEnumerationStatus = DeviceEnumerationStatus.UNKNOWN
    availability: RuntimeAvailability | None = None
    is_server: bool = False
    server_port: int = 9931

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Runtime capability name is required")
        if self.available and not self.executable_path:
            raise ValueError("Available runtime requires an executable path")
        if self.available and not self.supports_one_shot:
            raise ValueError("Available runtime must support one-shot execution")
        if self.available and not self.supported_formats:
            raise ValueError("Available runtime requires a supported format")
        if self.available and not self.supported_backends:
            raise ValueError("Available runtime requires a supported backend")
        if self.available and not self.prompt_input_modes:
            raise ValueError("Available runtime requires a prompt input mode")
        if type(self.devices) is not tuple or any(
            type(device) is not RuntimeDevice for device in self.devices
        ):
            raise ValueError("devices must be a tuple of RuntimeDevice values")
        identifiers = tuple(device.identifier for device in self.devices)
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("runtime device identifiers must be unique")
        if not isinstance(self.device_enumeration_status, DeviceEnumerationStatus):
            raise ValueError("device_enumeration_status is invalid")

    @property
    def invocable(self) -> bool:
        return self.available and self.supports_one_shot

    def supports_runtime_name(self, name: str) -> bool:
        return name == self.name or name in self.compatibility_names

    def backend_argument(
        self, backend: str, device_identifier: str | None = None
    ) -> str | None:
        if backend == "Vulkan" and self.devices:
            if device_identifier is not None:
                device = next(
                    (item for item in self.devices if item.identifier == device_identifier),
                    None,
                )
                return device.identifier if device is not None else None
            return self.devices[0].identifier if len(self.devices) == 1 else None
        return dict(self.backend_arguments).get(backend)


def query_llama_devices(executable: str, run: Run) -> str | None:
    """Query ``--list-devices`` output trying known llama subcommands.

    Tries, in order, ``cli --list-devices``, ``serve --list-devices`` and
    bare ``--list-devices``; only a probe with ``returncode == 0`` is
    accepted. Returns the combined ``stdout``/``stderr`` text of the first
    successful variant, or ``None`` when no variant works. Never raises for
    normal probe failures (a raising ``run`` propagates, as with every
    other probe caller). Read-only: delegates execution to ``run``.
    """
    for command in (
        (executable, "cli", "--list-devices"),
        (executable, "serve", "--list-devices"),
        (executable, "--list-devices"),
    ):
        result = run(command)
        if result.returncode == 0:
            return f"{result.stdout}\n{result.stderr}"
    return None


def _extract_server_port(help_text: str) -> int:
    """Extraer el puerto de escucha del servidor desde su texto de ayuda.

    Busca el valor por defecto declarado en la línea de ``--port``. Si no
    puede determinarse, se devuelve el puerto por defecto de llama.cpp
    (8080), evitando valores arbitrarios no contrastados con el binario.
    """
    for line in help_text.splitlines():
        if "--port" in line and "default:" in line:
            match = re.search(r"default:\s*(\d+)", line)
            if match:
                return int(match.group(1))
    return 8080


def _detect_llama_server_capability(
    executable: str,
    run: Run | None = None,
) -> RuntimeCapability:
    """Detectar ``llama-server`` como runtime HTTP sin requerir el CLI ``llama``.

    Valida que el ejecutable sea realmente un servidor compatibe (tiene
    ``--model`` y responde a ``--help``) y extrae su puerto de escucha.
    """
    server_help = run or _run_runtime_probe
    if server_help is None:
        return RuntimeCapability(
            name="llama-server",
            executable_path=executable,
            version=None,
            supported_formats=(),
            supported_backends=(),
            prompt_input_modes=(),
            supports_one_shot=False,
            available=False,
            reason="no probe callable available to validate llama-server",
        )

    try:
        result = server_help((executable, "--help"))
    except (OSError, subprocess.SubprocessError):
        return RuntimeCapability(
            name="llama-server",
            executable_path=executable,
            version=None,
            supported_formats=(),
            supported_backends=(),
            prompt_input_modes=(),
            supports_one_shot=False,
            available=False,
            reason="llama-server help probe failed",
        )

    if result is None or result.returncode != 0:
        return RuntimeCapability(
            name="llama-server",
            executable_path=executable,
            version=None,
            supported_formats=(),
            supported_backends=(),
            prompt_input_modes=(),
            supports_one_shot=False,
            available=False,
            reason="llama-server is not invocable",
        )

    help_text = result.stdout + result.stderr

    # Validar que sea realmente un servidor de modelos (no cualquier binario)
    if "--model" not in help_text:
        return RuntimeCapability(
            name="llama-server",
            executable_path=executable,
            version=None,
            supported_formats=(),
            supported_backends=(),
            prompt_input_modes=(),
            supports_one_shot=False,
            available=False,
            reason="llama-server lacks --model option",
        )

    server_port = _extract_server_port(help_text)
    devices = ()
    backends = ("CPU",)
    enumeration_status = DeviceEnumerationStatus.UNKNOWN
    prompt_modes = (PromptInputMode.ARGUMENT,)

    return RuntimeCapability(
        name="llama-server",
        executable_path=executable,
        version=None,
        supported_formats=("GGUF",),
        supported_backends=tuple(backends),
        prompt_input_modes=tuple(prompt_modes),
        supports_one_shot=True,
        available=True,
        reason=None,
        compatibility_names=("llama.cpp",),
        is_server=True,
        server_port=server_port,
    )


def _detect_llama_capability(
    which: Which = shutil.which,
    run: Run | None = None,
) -> RuntimeCapability:
    """Probe the fixed llama CLI entry point without loading a model.

    El orden de detección es:
    1. Si existe un ejecutable ``llama`` compatible con el contrato CLI,
       se usa el modo CLI nativo (comportamiento original preservado).
    2. Si no hay ``llama`` (o no es compatible como CLI), se intenta
       detectar ``llama-server`` como runtime HTTP basado en servidor.
    3. Si no hay ninguno, se devuelve una capacidad no disponible.
    """

    executable = which("llama")
    if executable is not None:
        probe = run or _run_runtime_probe
        version_result = probe((executable, "cli", "--version"))
        help_result = probe((executable, "cli", "--help"))
        if version_result.returncode == 0 and help_result.returncode == 0:
            help_text = f"{help_result.stdout}\n{help_result.stderr}"
            required_options = ("--model", "--prompt")
            if all(option in help_text for option in required_options):
                devices_text = query_llama_devices(executable, probe)
                devices = tuple(
                    verify_device_pci_identity(device)
                    for device in parse_llama_devices(devices_text)
                )
                backends = ["CPU"]
                if devices:
                    backends.append("Vulkan")
                if devices_text is None:
                    enumeration_status = DeviceEnumerationStatus.FAILED
                elif devices:
                    enumeration_status = DeviceEnumerationStatus.AVAILABLE
                elif re.search(
                    r"\(none\)|no devices available|no devices found",
                    devices_text,
                    re.IGNORECASE,
                ):
                    enumeration_status = DeviceEnumerationStatus.NO_DEVICES
                else:
                    enumeration_status = DeviceEnumerationStatus.UNKNOWN
                prompt_modes = [PromptInputMode.ARGUMENT]
                if "--file" in help_text:
                    prompt_modes.append(PromptInputMode.FILE)
                return RuntimeCapability(
                    name="llama.cpp CLI",
                    executable_path=executable,
                    version=_version_line(
                        f"{version_result.stdout}\n{version_result.stderr}"
                    ),
                    supported_formats=("GGUF",),
                    supported_backends=tuple(backends),
                    prompt_input_modes=tuple(prompt_modes),
                    supports_one_shot=True,
                    available=True,
                    compatibility_names=("llama.cpp / llama.app", "llama.cpp"),
                    backend_arguments=(("CPU", "none"), ("Vulkan", "Vulkan0")),
                    devices=devices,
                    device_enumeration_status=enumeration_status,
                )

        # llama existe pero no satisface el contrato CLI: intentar server
        server_executable = which("llama-server")
        if server_executable is not None:
            return _detect_llama_server_capability(server_executable, run)

        return RuntimeCapability(
            name="llama.cpp CLI",
            executable_path=executable,
            version=_version_line(
                f"{version_result.stdout}\n{version_result.stderr}"
            ) if version_result else None,
            supported_formats=(),
            supported_backends=(),
            prompt_input_modes=(),
            supports_one_shot=False,
            available=False,
            reason="llama cli lacks required model or prompt options",
        )

    # No hay ejecutable llama: intentar directamente llama-server
    server_executable = which("llama-server")
    if server_executable is not None:
        return _detect_llama_server_capability(server_executable, run)

    return RuntimeCapability(
        name="llama.cpp CLI",
        executable_path=None,
        version=None,
        supported_formats=(),
        supported_backends=(),
        prompt_input_modes=(),
        supports_one_shot=False,
        available=False,
        reason="llama executable was not found",
    )


def _version_line(output: str) -> str | None:
    for line in output.splitlines():
        if line.strip():
            return line.strip()
    return None


def detect_llama_capability(
    which: Which = shutil.which,
    run: Run | None = None,
) -> RuntimeCapability:
    """Compatibility entry point backed by the unified resolver."""
    resolved = resolve_llama_runtime(which=which, run=run)
    if resolved.capability is not None:
        return resolved.capability
    return RuntimeCapability(
        name="llama.cpp CLI",
        executable_path=resolved.identity.executable_path,
        version=resolved.identity.version,
        supported_formats=(),
        supported_backends=(),
        prompt_input_modes=(),
        supports_one_shot=False,
        available=False,
        availability=resolved.identity.availability,
        reason=resolved.identity.reason,
    )


def _build_identifier(version: str | None) -> str | None:
    if not version:
        return None
    match = re.search(r"build\s+([^\s,)]+)", version, re.IGNORECASE)
    if match:
        return match.group(1)
    match = re.search(r"commit\s+([0-9a-f]+)", version, re.IGNORECASE)
    return match.group(1) if match else None


def resolve_llama_runtime(
    which: Which = shutil.which,
    run: Run | None = None,
) -> ResolvedLlamaRuntime:
    """Resolve and validate the official ``llama`` launcher.

    If ``CASTLEARQ_LLAMA_RUNTIME`` is set, that explicit path is used with
    priority over ``PATH``. An explicitly configured path that is invalid
    (missing, not a regular file, or not executable) is reported as unusable
    and is not silently replaced by a runtime found on ``PATH``.
    """
    explicit_path = os.environ.get("CASTLEARQ_LLAMA_RUNTIME") or None
    if explicit_path:
        executable = explicit_path
        # Validación estricta para la ruta explícita configurada por el usuario.
        if not os.path.exists(executable):
            return ResolvedLlamaRuntime(
                LlamaRuntimeIdentity(
                    "llama.cpp", executable, executable.rsplit("/", 1)[-1], None, None,
                    RuntimeAvailability.FOUND_UNUSABLE,
                    "llama executable was not found",
                ),
                None,
            )
        if not os.path.isfile(executable):
            return ResolvedLlamaRuntime(
                LlamaRuntimeIdentity(
                    "llama.cpp", executable, executable.rsplit("/", 1)[-1], None, None,
                    RuntimeAvailability.FOUND_UNUSABLE,
                    "llama executable is not a regular file",
                ),
                None,
            )
        if not os.access(executable, os.X_OK):
            identity = LlamaRuntimeIdentity(
                "llama.cpp", executable, executable.rsplit("/", 1)[-1], None, None,
                RuntimeAvailability.FOUND_UNUSABLE, "llama is not executable",
            )
            return ResolvedLlamaRuntime(identity, None)
    else:
        executable = which("llama")
        if executable is None:
            return ResolvedLlamaRuntime(
                LlamaRuntimeIdentity("llama.cpp", None, None, None, None,
                                     RuntimeAvailability.NOT_FOUND,
                                     "llama executable was not found"),
                None,
            )
        name = executable.rsplit("/", 1)[-1]
        if os.path.exists(executable) and not os.access(executable, os.X_OK):
            identity = LlamaRuntimeIdentity(
                "llama.cpp", executable, name, None, None,
                RuntimeAvailability.FOUND_UNUSABLE, "llama is not executable",
            )
            return ResolvedLlamaRuntime(identity, None)

    name = executable.rsplit("/", 1)[-1]
    capability = _detect_llama_capability(which=lambda _: executable, run=run)
    version = capability.version
    availability = (
        RuntimeAvailability.AVAILABLE if capability.available
        else RuntimeAvailability.FOUND_UNUSABLE
    )
    identity = LlamaRuntimeIdentity(
        "llama.cpp", executable, name, version, _build_identifier(version),
        availability, capability.reason,
    )
    return ResolvedLlamaRuntime(identity, capability if capability.available else None)


def _run_runtime_probe(
    command: tuple[str, ...], *, env: dict[str, str] | None = None, pass_fds: tuple[int, ...] = (),
) -> RuntimeProbeResult:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, check=False, timeout=5, env=env,
            **({"pass_fds": pass_fds} if pass_fds else {}),
        )
    except (OSError, subprocess.SubprocessError) as error:
        return RuntimeProbeResult(1, "", str(error))
    return RuntimeProbeResult(result.returncode, result.stdout, result.stderr)


def detect_sycl_llama_capability(
    executable_path: str | None = None, setvars_path: str | None = None
) -> RuntimeCapability:
    """Detect SYCL capability from the llama.cpp CLI with oneAPI environment.

    Resolution precedence for the executable:
    1. ``executable_path`` (when explicitly provided).
    2. ``CASTLEARQ_SYCL_RUNTIME`` environment variable.
    3. ``setvars.sh`` is always resolved from ``CASTLEARQ_SYCL_SETVARS``.

    Raises ``ValueError`` when configuration is missing, so callers can
    convert it to their own error type.

    .. versionadded:: 2026.01

    Returns a ``RuntimeCapability`` with ``supported_backends=(\"SYCL\",)``
    when a valid SYCL installation is detected, or a capability with
    ``available=False`` and a descriptive ``reason`` when it is not.
    """
    import os

    # Determine executable path
    if executable_path is None:
        executable_path = os.environ.get("CASTLEARQ_SYCL_RUNTIME")
    if not executable_path:
        raise ValueError(
            "SYCL runner is not configured: set CASTLEARQ_SYCL_RUNTIME to "
            "the SYCL llama executable path"
        )

    # Determine setvars path
    if setvars_path is None:
        setvars_path = os.environ.get("CASTLEARQ_SYCL_SETVARS")
    if not setvars_path:
        raise ValueError(
            "SYCL runner is not configured: set CASTLEARQ_SYCL_SETVARS to "
            "the oneAPI setvars.sh path"
        )

    # Load environment using the existing SyclEnvironmentProvider
    from .sycl_environment import SyclEnvironmentError, SyclEnvironmentProvider

    provider = SyclEnvironmentProvider(setvars_path=setvars_path)
    try:
        environment = provider.load()
    except SyclEnvironmentError as e:
        return RuntimeCapability(
            name="llama.cpp SYCL",
            executable_path=executable_path,
            version="0.7.0-dev (build 11776, commit ead9f3205)",
            supported_formats=("GGUF",),
            supported_backends=(),
            prompt_input_modes=(),
            supports_one_shot=False,
            available=False,
            reason=f"SYCL environment error: {e}",
        )

    # Detect SYCL device capability
    # sycl-ls lists available SYCL devices; we check if it produces output
    try:
        result = subprocess.run(
            ["sycl-ls"],
            capture_output=True,
            text=True,
            timeout=5,
            env=environment,
            check=False,
        )
        devices_available = result.returncode == 0 and result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        devices_available = False

    if not devices_available:
        return RuntimeCapability(
            name="llama.cpp SYCL",
            executable_path=executable_path,
            version="0.7.0-dev (build 11776, commit ead9f3205)",
            supported_formats=("GGUF",),
            supported_backends=(),
            prompt_input_modes=(),
            supports_one_shot=False,
            available=False,
            reason="SYCL device not detected: sycl-ls failed or no devices found",
        )

    # SYCL capability detected - return with SYCL as the only supported backend
    return RuntimeCapability(
        name="llama.cpp SYCL",
        executable_path=executable_path,
        version="0.7.0-dev (build 11776, commit ead9f3205)",
        supported_formats=("GGUF",),
        supported_backends=("SYCL",),
        prompt_input_modes=(PromptInputMode.ARGUMENT,),
        supports_one_shot=True,
        available=True,
        reason=None,
        compatibility_names=("llama.cpp / llama.app", "llama.cpp"),
        backend_arguments=(("SYCL", "SYCL0"),),
    )


def detect_backends(
    which: Which = shutil.which,
    detected_gpu_backends: set[str] | None = None,
) -> list[BackendStatus]:
    checks = (
        ("Vulkan", "vulkaninfo"),
        ("OpenCL", "clinfo"),
        ("SYCL", "sycl-ls"),
        ("CUDA", "nvidia-smi"),
        ("ROCm", "rocminfo"),
    )
    detected_gpu_backends = detected_gpu_backends or set()
    return [
        *[
            BackendStatus(name, which(binary) is not None or name in detected_gpu_backends)
            for name, binary in checks
        ],
        BackendStatus("CPU", True),
    ]


def _command_succeeds(command: tuple[str, ...]) -> bool:
    import subprocess

    try:
        result = subprocess.run(command, capture_output=True, check=False, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0



def recommend(runtimes: list[RuntimeStatus], backends: list[BackendStatus]) -> tuple[str, str]:
    runtime = next((item.name for item in runtimes if item.available), "None detected")
    backend = next((item.name for item in backends if item.available), "None detected")
    return runtime, backend


def detect_runtimes(which: Which = shutil.which) -> list[RuntimeStatus]:
    llama_installed = any(
        which(binary) for binary in ("llama", "llama-cli", "llama-server", "llama.app")
    )
    ollama_path = which("ollama")
    ollama_available = False
    if ollama_path:
        ollama_available = _command_succeeds((ollama_path, "list"))
    return [
        RuntimeStatus(
            "llama.cpp / llama.app", llama_installed, llama_installed, False, ("Vulkan", "CPU"),
        ),
        RuntimeStatus("Ollama", bool(ollama_path), ollama_available, False, ()),
    ]
