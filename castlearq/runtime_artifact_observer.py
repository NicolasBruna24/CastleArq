
# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License").

"""B9.79: read-only runtime/artifact observation producer (pre-admission).

Separate from ``LlamaCppRunner`` on purpose: this observer belongs to the
*pre-admission* physical observation boundary and must never be the
post-admission execution path. It runs one isolated, bounded ``llama cli``
invocation that loads the artifact without meaningful generation::

    llama cli --simple-io --single-turn --model <artifact> --device <device>
      --prompt <prompt> -n 0 -lv 4

``-n 0`` prevents significant generation, ``--single-turn`` avoids a REPL and
``-lv 4`` raises log verbosity so load/rejection signals are observable. The
observation is read-only and ephemeral: nothing is persisted, the ModelStore
and the artifact are never modified, and no execution result is produced.

The classification is deliberately conservative (B9.79 sections 4, 6, 9): a
zero exit code alone is never ``POSITIVE`` and a non-zero exit code alone is
never ``NEGATIVE``. ``POSITIVE`` requires an explicit load marker *and* a zero
exit code; ``NEGATIVE`` requires an explicit rejection marker; everything else
is ``UNKNOWN``.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import secrets
import signal
import socket
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field, replace as dataclass_replace
from math import isclose, isfinite
from pathlib import Path
from threading import Event
from typing import Callable

from . import _generation_diagnostics as generation_diagnostics
from ._generation_diagnostics import Restriction
from ._prolonged_chat import EXPERIMENTAL_TARGET, ProlongedChatPolicy, ProlongedTurn
from .gguf_reader import (
    GGUFReadError, chat_template_sha256, has_chat_template, read_architecture_evidence, read_context_length,
)
from .runtime_artifact_evidence import (
    ArtifactObservation,
    RuntimeArtifactEvidence,
)
from .offload_evidence import (
    GpuOffloadEvidence, OffloadEvidenceCategory, OffloadPlacement, OffloadStatus, assess_gpu_offload,
)
from .runtime_devices import (
    DeviceEnumerationStatus, PciReader, PhysicalDeviceIdentity, RuntimeDevice,
    parse_llama_devices, parse_runtime_selected_device, verify_device_pci_identity,
)
from .runtimes import _detect_llama_server_capability, _run_runtime_probe, _version_line

__all__ = [
    "DEFAULT_OBSERVATION_PROMPT",
    "DEFAULT_OBSERVATION_TIMEOUT_SECONDS",
    "LlamaServerLoadObserver",
    "RuntimeArtifactObserver",
    "RuntimeObservationError",
]

DEFAULT_OBSERVATION_PROMPT = "hi"
DEFAULT_OBSERVATION_TIMEOUT_SECONDS = 120.0
_GGUF_OBSERVATION_ISSUER = object()
_GGUF_OBSERVATION_MAX_AGE = DEFAULT_OBSERVATION_TIMEOUT_SECONDS
# Reserve time for strict evaluation, token counting and a bounded chat turn.
_GGUF_CHAT_MIN_LIFETIME = 60.0
OBSERVED_CHAT_GENERATION_TIMEOUT_SECONDS = 45
_OBSERVED_CHAT_MAX_GENERATION_TIMEOUT_SECONDS = 75
_GGUF_CHAT_EXTENDED_RESERVE_SECONDS = 20
_GGUF_CHAT_POST_VERIFICATION_SECONDS = 5


def validate_observed_chat_generation_timeout(value: int) -> int:
    if type(value) is not int or not (
        OBSERVED_CHAT_GENERATION_TIMEOUT_SECONDS <= value <= _OBSERVED_CHAT_MAX_GENERATION_TIMEOUT_SECONDS
    ):
        raise ValueError("Observed chat generation timeout must be an integer from 45 to 75 seconds")
    return value

#: llama.cpp log signatures that witness an artifact load. They are
#: deliberately conservative: ``POSITIVE`` requires one of these *and* a zero
#: exit code, so arbitrary or empty output stays ``UNKNOWN``.
_LOAD_MARKERS: tuple[str, ...] = (
    "llama_model_loader",
    "load_tensors",
    "llama_model_load",
    "model loaded",
    "llama_new_context_with_model",
)

#: llama.cpp log signatures that witness an explicit artifact rejection or load
#: failure. They are matched before the load markers.
_REJECTION_MARKERS: tuple[str, ...] = (
    "failed to load model",
    "failed to load gguf",
    "failed to open gguf",
    "error loading model",
    "unable to load model",
    "cannot load model",
    "unknown model architecture",
)

RunProcess = Callable[..., subprocess.CompletedProcess]


_RUN_PROTOCOL_FAILURE = "Observed llama-server transport or response protocol failed"


class RuntimeObservationError(RuntimeError):
    """The observation could not be acquired or verified against its target."""


class RuntimeContextProfileError(RuntimeObservationError):
    """The requested profile is incompatible with the runtime or artifact."""


class RuntimeContextVerificationError(RuntimeObservationError):
    """The slot size of an explicit request was not confirmed."""


class RuntimeContextMismatchError(RuntimeContextVerificationError):
    """The observed slot does not have the requested context size."""

    def __init__(self, requested: int, effective: int) -> None:
        self.requested = requested
        self.effective = effective
        super().__init__(f"llama-server reported {effective} tokens for a request of {requested}")


class RuntimeResourceError(RuntimeObservationError):
    """The owned runtime reported a buffer allocation failure."""


class RuntimeContextLimitError(RuntimeObservationError):
    """The conversation would exceed the observed server's context."""


ChatMessages = tuple[dict[str, str], ...]
ServerCompletion = Callable[..., tuple[bool, "dict[str, object] | tuple[dict[str, object], VerifiedGGUFLoad]"]]


@dataclass(frozen=True)
class GGUFLoadTarget:
    """Exact physical and runtime context of a pre-admission load."""

    artifact_path: Path
    content_id: str
    artifact_reference: str
    artifact_format: str
    artifact_architecture: str | None
    executable_path: str
    runtime_name: str
    runtime_family: str
    runtime_version: str | None
    backend: str
    device: str
    requested_device: RuntimeDevice | None


def _stat_identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    if not stat.S_ISREG(info.st_mode):
        raise RuntimeObservationError("GGUF observation requires regular files")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _fingerprint_file(path: Path) -> tuple[str, tuple[int, int, int, int, int]]:
    with path.open("rb") as stream:
        identity = _stat_identity(os.fstat(stream.fileno()))
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if _stat_identity(path.stat()) != identity:
        raise RuntimeObservationError("File changed while fingerprinting the GGUF load")
    return digest, identity


@dataclass(frozen=True, init=False)
class VerifiedGGUFLoad:
    """Short-lived observation issued by this process's load observer."""

    target: GGUFLoadTarget
    executable_sha256: str
    observed_at: float
    direct_policy: ProlongedChatPolicy | None
    _artifact_identity: tuple[int, int, int, int, int]
    _executable_identity: tuple[int, int, int, int, int]
    _process_id: int
    _issuer: object
    _evidence: RuntimeArtifactEvidence
    _still_active: Callable[[], bool] | None
    _complete: ServerCompletion | None
    _refresh_chat: Callable[..., VerifiedGGUFLoad] | None

    def __init__(
        self,
        target: GGUFLoadTarget,
        executable_sha256: str,
        artifact_identity: tuple[int, int, int, int, int],
        executable_identity: tuple[int, int, int, int, int],
        evidence: RuntimeArtifactEvidence,
        *,
        _issuer: object,
        direct_policy: ProlongedChatPolicy | None = None,
        _still_active: Callable[[], bool] | None = None,
        _complete: ServerCompletion | None = None,
        _refresh_chat: Callable[..., VerifiedGGUFLoad] | None = None,
    ) -> None:
        if _issuer is not _GGUF_OBSERVATION_ISSUER:
            raise RuntimeObservationError("GGUF observation has no trusted issuer")
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "executable_sha256", executable_sha256)
        object.__setattr__(self, "observed_at", time.monotonic())
        object.__setattr__(self, "direct_policy", direct_policy)
        object.__setattr__(self, "_artifact_identity", artifact_identity)
        object.__setattr__(self, "_executable_identity", executable_identity)
        object.__setattr__(self, "_process_id", os.getpid())
        object.__setattr__(self, "_issuer", _issuer)
        object.__setattr__(self, "_evidence", evidence)
        object.__setattr__(self, "_still_active", _still_active)
        object.__setattr__(self, "_complete", _complete)
        object.__setattr__(self, "_refresh_chat", _refresh_chat)

    def _require_fresh(self) -> None:
        age = time.monotonic() - self.observed_at
        if self._process_id != os.getpid() or not 0 <= age <= _GGUF_OBSERVATION_MAX_AGE:
            raise RuntimeObservationError("GGUF observation has expired or belongs to another process")

    def evidence_for(self, target: GGUFLoadTarget) -> RuntimeArtifactEvidence:
        if getattr(self, "_issuer", None) is not _GGUF_OBSERVATION_ISSUER:
            raise RuntimeObservationError("GGUF observation has no trusted issuer")
        self._require_fresh()
        if self._still_active is not None and not self._still_active():
            raise RuntimeObservationError("GGUF server observation scope is closed")
        if self.target != target:
            raise RuntimeObservationError("GGUF observation does not match the requested load target")
        if _stat_identity(target.artifact_path.stat()) != self._artifact_identity:
            raise RuntimeObservationError("GGUF file changed after observation")
        if _fingerprint_file(Path(target.executable_path)) != (
            self.executable_sha256, self._executable_identity
        ):
            raise RuntimeObservationError("Runtime executable changed after observation")
        evidence = self._evidence
        if (
            evidence.runtime_identity != target.executable_path
            or evidence.runtime_version != target.runtime_version
            or evidence.artifact_reference != target.artifact_reference
            or evidence.artifact_format != target.artifact_format
            or evidence.artifact_architecture != target.artifact_architecture
            or evidence.backend != target.device
            or evidence.requested_device != target.requested_device
        ):
            raise RuntimeObservationError("Runtime observation contradicts the bound GGUF target")
        _validate_observed_device(target, evidence)
        return self._evidence

    def complete_on_observed_server(
        self, target: GGUFLoadTarget, prompt: str, max_tokens: int, timeout: float,
    ) -> tuple[bool, dict[str, object]]:
        """Return whether chat was used and the response from the owned server."""
        if self.evidence_for(target).observation is not ArtifactObservation.POSITIVE:
            raise RuntimeObservationError("Generation requires a positive load observation")
        if self._complete is None:
            raise RuntimeObservationError("GGUF observation has no owned server")
        if self._refresh_chat is not None:
            raise RuntimeObservationError("Independent completion requires an independent observation")
        return self._complete(self, prompt, max_tokens, timeout)

    def chat_receipt_for(self, target: GGUFLoadTarget, operation: ProlongedTurn | None = None) -> VerifiedGGUFLoad:
        if self.target != target or self._refresh_chat is None:
            raise RuntimeObservationError("GGUF observation does not match the persistent chat target")
        if operation is not None:
            operation.verify_direct_policy(self)
            return self._refresh_chat(self, operation)
        if self.direct_policy is not None:
            raise RuntimeObservationError("Direct GGUF chat requires its authorized turn policy")
        return self._refresh_chat(self)

    def complete_chat_on_observed_server(
        self, messages: ChatMessages, max_tokens: int, timeout: float,
    ) -> dict[str, object]:
        if self._refresh_chat is None or self._complete is None:
            raise RuntimeObservationError("GGUF observation has no persistent server")
        if self.evidence_for(self.target).observation is not ArtifactObservation.POSITIVE:
            raise RuntimeObservationError("Generation requires a positive load observation")
        _, payload = self._complete(self, messages, max_tokens, timeout)
        return payload

    def complete_prolonged_chat(
        self, messages: ChatMessages, max_tokens: int, operation: ProlongedTurn,
    ) -> tuple[dict[str, object], VerifiedGGUFLoad]:
        operation.check()
        operation.verify_direct_policy(self)
        if self._refresh_chat is None or self._complete is None:
            raise RuntimeObservationError("GGUF observation has no persistent server")
        if self.evidence_for(self.target).observation is not ArtifactObservation.POSITIVE:
            raise RuntimeObservationError("Generation requires a positive load observation")
        _, result = self._complete(self, messages, max_tokens, 45.0, operation=operation)
        return result

    def verify_chat_history_fits(
        self, messages: ChatMessages, *, direct_policy: ProlongedChatPolicy | None = None,
    ) -> None:
        """Check the restored history with the owned server's tokenizer."""
        if self._refresh_chat is None or self._complete is None:
            raise RuntimeObservationError("GGUF observation has no persistent server")
        if self.direct_policy != direct_policy:
            raise RuntimeObservationError("Restored GGUF chat must match the observed rendering policy")
        self._complete(self, messages, None, 5.0)


def _observed_chat_choice(payload: dict[str, object]) -> dict[str, object]:
    choices = payload.get("choices")
    choice = choices[0] if isinstance(choices, list) and len(choices) == 1 else None
    return choice if isinstance(choice, dict) else {}


def observed_chat_output(payload: dict[str, object]) -> tuple[object, object]:
    message = _observed_chat_choice(payload).get("message")
    usage = payload.get("usage")
    return (
        message.get("content") if isinstance(message, dict) else None,
        usage.get("completion_tokens") if isinstance(usage, dict) else None,
    )


def _record_observed_output(
    payload: dict[str, object], output: object, count: object, limit: int, *,
    use_chat: bool, accepted: bool, timeout_seconds: int | None = None, require_stop: bool = False,
) -> None:
    with suppress(Exception):
        if not generation_diagnostics.active():
            return
        choice = _observed_chat_choice(payload) if use_chat else payload
        message = choice.get("message") if use_chat else payload
        visible = isinstance(output, str) and bool(output.strip())
        reasoning = message.get("reasoning_content") if isinstance(message, dict) else None
        count_valid = type(count) is int and 1 <= count <= limit
        fields = {
            "max_tokens": limit, "token_count": count if count_valid else None,
            "finish_reason": choice.get("finish_reason"),
            "visible_text_present": visible,
            "reasoning_present": isinstance(reasoning, str) and bool(reasoning.strip()),
            "timeout_seconds": timeout_seconds,
        }
        if not isinstance(message, dict):
            reason = "response_shape_invalid"
        elif not visible:
            reason = "visible_text_missing"
        elif count is None:
            reason = "token_count_missing"
        elif type(count) is not int or count < 1:
            reason = "token_count_invalid"
        elif count > limit:
            reason = "token_count_over_budget"
        elif require_stop and choice.get("finish_reason") != "stop":
            reason = "finish_not_stop" if choice.get("finish_reason") == "length" else "finish_unknown"
        else:
            reason = None
        if accepted:
            generation_diagnostics.event("response", "accepted" if reason is None else "tolerated", reason, **fields)
        elif reason is not None:
            generation_diagnostics.failure("response", reason, **fields)


def observed_chat_generation_timing(
    payload: dict[str, object], generated_tokens: int, runtime_version: str | None,
) -> tuple[float | None, float | None]:
    """Read decode time and validated step rate for the checked server format."""
    if (runtime_version or "").removeprefix("version:").strip() != _VULKAN_SERVER_VERSION:
        return None, None
    timings = payload.get("timings")
    if not isinstance(timings, dict) or generated_tokens < 2:
        return None, None
    predicted = timings.get("predicted_n")
    milliseconds = timings.get("predicted_ms")
    if type(predicted) is not int or predicted != generated_tokens or type(milliseconds) not in (int, float):
        return None, None
    try:
        seconds = milliseconds / 1000
    except OverflowError:
        return None, None
    # This build clamps the recorded decoding interval to one microsecond.
    if not isfinite(seconds) or seconds < 0.000001:
        return None, None
    # The first token uses the last prompt logits. The timed interval covers
    # the remaining decode steps, which also define llama-server's rate.
    calculated = (generated_tokens - 1) / seconds
    reported = timings.get("predicted_per_second")
    if type(reported) in (int, float):
        try:
            if isclose(reported, calculated, rel_tol=1e-6):
                return seconds, float(reported)
        except OverflowError:
            pass
    return seconds, calculated


class RuntimeArtifactObserver:
    """Produce :class:`RuntimeArtifactEvidence` by observing one runtime load."""

    def __init__(
        self,
        run_process: RunProcess | None = None,
        *,
        pci_identity_reader: PciReader | None = None,
    ) -> None:
        self._run_process = run_process or subprocess.run
        self._pci_identity_reader = pci_identity_reader

    def observe_verified_gguf(self, target: GGUFLoadTarget) -> VerifiedGGUFLoad:
        """Measure an existing llama.cpp CLI load and bind it to its local files."""
        if target.runtime_family != "llama.cpp":
            raise RuntimeObservationError("GGUF observer requires the llama.cpp runtime")
        if target.backend == "cpu":
            if target.device != "none" or target.requested_device is not None:
                raise RuntimeObservationError("CPU GGUF observation requires disabled offload")
        elif target.backend != "vulkan" or not re.fullmatch(r"Vulkan[0-9]+", target.device):
            raise RuntimeObservationError("GGUF observation requires an explicit CPU or Vulkan target")
        else:
            requested = target.requested_device
            if (
                requested is None
                or requested.identifier != target.device
                or requested.backend != "Vulkan"
                or requested.physical_identity is None
                or not requested.physical_identity.verified
            ):
                raise RuntimeObservationError("GGUF observation requires a verified Vulkan device")

        executable_path = Path(target.executable_path)
        executable_sha256, executable_identity = _fingerprint_file(executable_path)
        artifact_sha256, artifact_identity = _fingerprint_file(target.artifact_path)
        if artifact_sha256 != target.content_id:
            raise RuntimeObservationError("GGUF bytes do not match the observation content_id")

        evidence = self.observe(
            executable_path=target.executable_path,
            runtime_identity=target.executable_path,
            runtime_version=target.runtime_version,
            artifact_path=target.artifact_path,
            artifact_reference=target.artifact_reference,
            artifact_format=target.artifact_format,
            artifact_architecture=target.artifact_architecture,
            device=target.device,
            expected_device=target.requested_device,
        )
        if (
            _stat_identity(target.artifact_path.stat()) != artifact_identity
            or _fingerprint_file(executable_path) != (executable_sha256, executable_identity)
        ):
            raise RuntimeObservationError("GGUF or runtime file changed during observation")
        _validate_observed_device(target, evidence)
        return VerifiedGGUFLoad(
            target, executable_sha256, artifact_identity, executable_identity,
            evidence, _issuer=_GGUF_OBSERVATION_ISSUER,
        )

    def observe(
        self,
        *,
        executable_path: str | None,
        runtime_identity: str,
        runtime_version: str | None,
        artifact_path: str | Path | None,
        artifact_reference: str,
        artifact_format: str,
        artifact_architecture: str | None,
        device: str | None,
        expected_device: RuntimeDevice | None = None,
        prompt: str = DEFAULT_OBSERVATION_PROMPT,
        timeout_seconds: float = DEFAULT_OBSERVATION_TIMEOUT_SECONDS,
    ) -> RuntimeArtifactEvidence:
        """Observe one runtime loading the artifact; never persists anything.

        Returns ``UNKNOWN`` without running anything when the physical context
        is incomplete (no executable, no resolved artifact path, or no concrete
        device/backend). A launch failure raises
        :class:`RuntimeObservationError`; a timeout, a zero exit code without a
        load signal and a non-zero exit code without an explicit rejection
        signal all yield ``UNKNOWN`` (never a fabricated ``NEGATIVE``).
        """
        base_identity = runtime_identity
        base_version: str | None = runtime_version
        base_reference = artifact_reference
        base_format = artifact_format
        base_architecture: str | None = artifact_architecture
        base_backend: str | None = device
        missing = self._missing_context(executable_path, artifact_path, device)
        if missing is not None:
            return RuntimeArtifactEvidence(
                runtime_identity=base_identity,
                runtime_version=base_version,
                artifact_reference=base_reference,
                artifact_format=base_format,
                artifact_architecture=base_architecture,
                backend=base_backend,
                observation=ArtifactObservation.UNKNOWN,
                provenance=f"runtime artifact observation not performed: {missing}",
            )
        argv = [
            str(executable_path),
            "cli",
            "--simple-io",
            "--single-turn",
            "--model",
            str(artifact_path),
            "--device",
            str(device),
            "--prompt",
            prompt,
            "-n",
            "0",
            "-lv",
            "4",
        ]
        provenance = "RuntimeArtifactObserver: " + " ".join(argv)
        try:
            completed = self._run_process(
                argv,
                capture_output=True,
                text=False,
                check=False,
                shell=False,
                env={"PATH": os.defpath},
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return RuntimeArtifactEvidence(
                runtime_identity=base_identity,
                runtime_version=base_version,
                artifact_reference=base_reference,
                artifact_format=base_format,
                artifact_architecture=base_architecture,
                backend=base_backend,
                observation=ArtifactObservation.UNKNOWN,
                provenance=provenance + " [timed out]",
            )
        except OSError as error:
            raise RuntimeObservationError(
                f"runtime artifact observation could not be launched: {error}"
            ) from error

        stdout = _text(completed.stdout)
        stderr = _text(completed.stderr)
        observation = _classify(completed.returncode, stdout, stderr)
        reported_device = parse_runtime_selected_device(f"{stdout}\n{stderr}")
        if reported_device is not None:
            if self._pci_identity_reader is None:
                reported_device = verify_device_pci_identity(reported_device)
            else:
                reported_device = verify_device_pci_identity(
                    reported_device, pci_reader=self._pci_identity_reader
                )
        requested_is_vulkan = bool(device and device.lower().startswith("vulkan"))
        if not requested_is_vulkan:
            backend_initialized = None
        elif reported_device is None:
            backend_initialized = None
        else:
            backend_initialized = reported_device.identifier == device
        if expected_device is not None and reported_device is not None:
            backend_initialized = (
                backend_initialized is True
                and reported_device.identifier == expected_device.identifier
            )
        offload = assess_gpu_offload(
            stdout,
            stderr,
            completed.returncode,
            runtime_version=runtime_version,
            backend="VULKAN" if requested_is_vulkan else "CPU",
        )
        if reported_device is not None:
            from dataclasses import replace
            offload = replace(offload, runtime_device=reported_device)
        return RuntimeArtifactEvidence(
            runtime_identity=base_identity,
            runtime_version=base_version,
            artifact_reference=base_reference,
            artifact_format=base_format,
            artifact_architecture=base_architecture,
            backend=base_backend,
            observation=observation,
            provenance=provenance,
            requested_device=expected_device,
            backend_initialized=backend_initialized,
            selected_device=reported_device,
            offload_evidence=offload,
        )

    @staticmethod
    def _missing_context(
        executable_path: str | None,
        artifact_path: str | Path | None,
        device: str | None,
    ) -> str | None:
        if not executable_path:
            return "no runtime executable was resolved"
        if artifact_path is None:
            return "no physical artifact path was resolved"
        if not device:
            return "no concrete backend/device was determined"
        return None


_SERVER_HOST = "127.0.0.1"
_PROC_ROOT = Path("/proc")
OBSERVED_CHAT_DEFAULT_CONTEXT = 1024
_SERVER_CHAT_CONTEXT_RESERVE = 1
_MIN_COUNTED_CHAT_INPUT_TOKENS = 1
OBSERVED_CHAT_DEFAULT_TOKENS = 32
# Output policy is independent of the requested window.
OBSERVED_CHAT_MAX_TOKENS = 1022
_VALIDATED_CHAT_CONTEXT_PROFILES = (OBSERVED_CHAT_DEFAULT_CONTEXT, 2048)
_SUGGESTED_CHAT_CONTEXTS = (*_VALIDATED_CHAT_CONTEXT_PROFILES, 4096, 8192, 12288, 16384)
OBSERVED_CHAT_OPERATIONAL_MAX = 16384
# The pinned build pads the single slot to 256 and parses --ctx-size as a signed integer.
_SERVER_CONTEXT_STEP = 256
_SERVER_CONTEXT_LIMIT = (1 << 31) - 1
_RESOURCE_FAILURE_MARKERS = (
    "failed to allocate buffer for kv cache", "failed to allocate compute buffers",
    "failed to allocate compute pp buffers", "failed to allocate compute tg buffers",
    "vk_error_out_of_device_memory", "vk_error_out_of_host_memory",
)
_LEGACY_CHAT_MAX_TOKENS = 512
_SERVER_CPU_OPTIONS = (
    "--device", "none", "--n-gpu-layers", "0",
    "--threads", "4", "--threads-batch", "4", "--ctx-size", str(OBSERVED_CHAT_DEFAULT_CONTEXT),
    "--parallel", "1", "--fit", "off", "--no-warmup", "--offline",
    "--no-webui", "--no-webui-mcp-proxy", "--log-colors", "off",
)
_SERVER_READY_LOG = re.compile(r"\bsrv\s+llama_server: model loaded\s*$", re.MULTILINE)
_SERVER_SLOT_CONTEXT = re.compile(
    r"^(?:[0-9]+(?:\.[0-9]+){3} I )?srv\s+load_model: initializing, n_slots = ([0-9]{1,9}), n_ctx_slot = ([0-9]{1,10})(?:,|$)",
    re.MULTILINE,
)
_SERVER_CPU_LOG = re.compile(r"\bllama threadpool init, n_threads = 4\b")
_SERVER_GPU_LOG = re.compile(
    r"\b(?:using device\s+(?!CPU\b)\w+|offloaded\s+[1-9][0-9]*/[0-9]+ layers to GPU)",
    re.IGNORECASE,
)
_DRM_SYSFS = Path("/sys/dev/char")
_VULKAN_SERVER_VERSION = "0.3.0-dev (build 10666, commit 4e97ac86e)"
_VULKAN_GPU_LAYERS = 99


@dataclass(frozen=True)
class ServerVulkanTarget:
    device: str
    pci_bdf: str
    icd_path: Path
    plugin_sha256: str


@dataclass(frozen=True)
class ServerLoadDetails:
    """Diagnostic facts from one owned server load."""

    pid: int
    argv: tuple[str, ...]
    health: tuple[tuple[int, float], ...]
    ready_seconds: float
    log_lines: tuple[str, ...]
    stop_owned: Callable[[], None] | None = field(default=None, repr=False, compare=False)
    offload: GpuOffloadEvidence | None = None
    context_tokens: int | None = None


@dataclass(frozen=True)
class ObservedChatContextPolicy:
    model_max_tokens: int
    operational_max_tokens: int

    @property
    def max_tokens(self) -> int:
        ceiling = min(self.model_max_tokens, self.operational_max_tokens, _SERVER_CONTEXT_LIMIT)
        return ceiling - ceiling % _SERVER_CONTEXT_STEP

    def validate(self, size: int) -> None:
        if type(size) is not int or not OBSERVED_CHAT_DEFAULT_CONTEXT <= size <= self.max_tokens:
            raise RuntimeContextProfileError(
                f"Requested context must be between {OBSERVED_CHAT_DEFAULT_CONTEXT} and {self.max_tokens} tokens"
            )
        if size % _SERVER_CONTEXT_STEP:
            raise RuntimeContextProfileError(f"This runtime requires context in multiples of {_SERVER_CONTEXT_STEP}")

    def capabilities(self) -> dict[str, object]:
        return {
            "min_tokens": OBSERVED_CHAT_DEFAULT_CONTEXT,
            "max_tokens": self.max_tokens,
            "step_tokens": _SERVER_CONTEXT_STEP,
            "model_max_tokens": self.model_max_tokens,
            "operational_max_tokens": self.operational_max_tokens,
            "suggested_tokens": [size for size in _SUGGESTED_CHAT_CONTEXTS if size <= self.max_tokens],
        }

    def validated_profiles(self) -> list[int]:
        return [size for size in _VALIDATED_CHAT_CONTEXT_PROFILES if size <= self.max_tokens]


def observed_chat_max_tokens(context_tokens: int | None) -> int:
    """Ceiling before counting a turn's messages, including the context reserve."""
    if context_tokens is None:
        return _LEGACY_CHAT_MAX_TOKENS
    return min(OBSERVED_CHAT_MAX_TOKENS, context_tokens - _SERVER_CHAT_CONTEXT_RESERVE - _MIN_COUNTED_CHAT_INPUT_TOKENS)


def _reported_slot_context(logs: str, maximum: int) -> int | None:
    ready = _SERVER_READY_LOG.search(logs)
    matches = _SERVER_SLOT_CONTEXT.findall(logs[:ready.start()]) if ready is not None else []
    if len(matches) != 1 or matches[0][0] != "1":
        return None
    context = int(matches[0][1])
    return context if 0 < context <= maximum else None


class _GenerationHTTPDeadline:
    """Bound one exchange, including buffered reads with intermittent progress."""

    def __init__(self, timeout: float, *, ends_at: float | None = None) -> None:
        self.ends_at = time.monotonic() + timeout if ends_at is None else ends_at
        self._lock = threading.Lock()
        self._finished = False
        self._expired = False
        self._socket: socket.socket | None = None
        self._timer: threading.Timer | None = None

    def _remaining(self) -> float:
        remaining = self.ends_at - time.monotonic()
        if self._expired or remaining <= 0:
            raise TimeoutError("Observed chat generation deadline expired")
        return remaining

    def remaining(self) -> float:
        with self._lock:
            return self._remaining()

    def expired(self) -> bool:
        with self._lock:
            return not self._finished and (self._expired or time.monotonic() >= self.ends_at)

    def arm(self, connected: socket.socket) -> None:
        # HTTPResponse can retain the connection after HTTPConnection lets go.
        owned = self._socket = connected.dup()
        timer = threading.Timer(self.remaining(), self._interrupt, args=(owned,))
        timer.daemon = True
        timer.start()
        self._timer = timer

    def _interrupt(self, owned: socket.socket) -> None:
        with self._lock:
            if self._finished:
                return
            self._expired = True
        with suppress(OSError):
            owned.shutdown(socket.SHUT_RDWR)

    def interrupt(self) -> None:
        owned = self._socket
        if owned is not None:
            self._interrupt(owned)

    def finish(self) -> None:
        with self._lock:
            self._remaining()
            self._finished = True
        if self._timer is not None:
            self._timer.cancel()

    def close(self) -> None:
        with self._lock:
            self._finished = True
        try:
            if self._timer is not None:
                self._timer.cancel()
                self._timer.join()
        finally:
            if self._socket is not None:
                self._socket.close()


class LlamaServerLoadObserver:
    """Observe a hash-pinned server in CPU mode or on one configured Vulkan device."""

    def __init__(
        self,
        executable_path: str,
        executable_sha256: str,
        *,
        port: int = 8080,
        timeout_seconds: float = 55,
        vulkan_target: ServerVulkanTarget | None = None,
        chat_context_max: int = OBSERVED_CHAT_OPERATIONAL_MAX,
        chat_generation_timeout_seconds: int = OBSERVED_CHAT_GENERATION_TIMEOUT_SECONDS,
    ) -> None:
        self._chat_generation_timeout_seconds = validate_observed_chat_generation_timeout(
            chat_generation_timeout_seconds,
        )
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid llama-server observation port")
        if not isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Invalid llama-server observation timeout")
        if (
            type(chat_context_max) is not int
            or not OBSERVED_CHAT_DEFAULT_CONTEXT <= chat_context_max <= _SERVER_CONTEXT_LIMIT
            or chat_context_max % _SERVER_CONTEXT_STEP
        ):
            raise ValueError("Invalid observed chat context maximum (expected a multiple of 256, at least 1024)")
        self._chat_context_max = chat_context_max
        self._port = port
        self._timeout = timeout_seconds
        self._executable = Path(executable_path)
        if not self._executable.is_absolute() or not os.access(self._executable, os.X_OK):
            raise RuntimeObservationError("llama-server executable is missing or not executable")
        self._fingerprint = _fingerprint_file(self._executable)
        self._pilot_quarantine = Event()
        if self._fingerprint[0] != executable_sha256.lower():
            raise RuntimeObservationError("llama-server executable SHA-256 mismatch")

        help_result = _run_runtime_probe((executable_path, "--help"))
        help_text = help_result.stdout + help_result.stderr
        required = ("--model", "--host", "--port", "LLAMA_API_KEY") + tuple(
            option for option in _SERVER_CPU_OPTIONS if option.startswith("--")
        )
        if help_result.returncode != 0 or any(
            not re.search(r"(?<![\w-])" + re.escape(option) + r"(?![\w-])", help_text)
            for option in required
        ):
            raise RuntimeObservationError("llama-server does not expose the controlled CPU load options")
        capability = _detect_llama_server_capability(
            executable_path, run=lambda _: help_result
        )
        version_result = _run_runtime_probe((executable_path, "--version"))
        version = _version_line(version_result.stdout + "\n" + version_result.stderr)
        if not capability.available or version_result.returncode != 0 or not version:
            raise RuntimeObservationError("Cannot identify the llama-server runtime version")
        self._verify_executable()
        self._vulkan_env: dict[str, str] = {}
        self._vulkan_plugin: tuple[Path, tuple[str, tuple[int, ...]]] | None = None
        self.vulkan_device = (
            self._configure_vulkan(vulkan_target, version, help_text)
            if vulkan_target is not None else None
        )
        self.capability = dataclass_replace(
            capability, version=version, server_port=port,
            compatibility_names=(*capability.compatibility_names, "llama.cpp / llama.app"),
            backend_arguments=(("CPU", "none"),),
        )
        if self.vulkan_device is not None:
            self.capability = dataclass_replace(
                self.capability, supported_backends=("CPU", "Vulkan"),
                devices=(self.vulkan_device,), device_enumeration_status=DeviceEnumerationStatus.AVAILABLE,
                backend_arguments=(("CPU", "none"), ("Vulkan", self.vulkan_device.identifier)),
            )

    @property
    def chat_generation_timeout_seconds(self) -> int:
        return self._chat_generation_timeout_seconds

    def supports_prolonged_chat(self, content_id: str | None) -> bool:
        pinned = EXPERIMENTAL_TARGET
        device = self.vulkan_device
        physical = device.physical_identity if device is not None else None
        return bool(
            content_id == pinned.content_id and self._fingerprint[0] == pinned.executable_sha
            and self._vulkan_plugin is not None and self._vulkan_plugin[1][0] == pinned.plugin_sha
            and (self.capability.version or "").removeprefix("version:").strip() == pinned.version
            and self._chat_context_max == pinned.slot
            and self._chat_generation_timeout_seconds == OBSERVED_CHAT_GENERATION_TIMEOUT_SECONDS
            and device is not None and device.identifier == pinned.device
            and physical is not None and physical.verified and physical.matches(
                PhysicalDeviceIdentity(pci_bdf=pinned.pci, vendor_id=pinned.vendor, device_id=pinned.device_id)
            )
        )

    def quarantine_prolonged_chat(self) -> None:
        self._pilot_quarantine.set()

    def _configure_vulkan(
        self, config: ServerVulkanTarget, version: str, help_text: str,
    ) -> RuntimeDevice:
        if version.removeprefix("version:").strip() != _VULKAN_SERVER_VERSION:
            raise RuntimeObservationError("llama-server version has no verified Vulkan load log format")
        if not re.fullmatch(r"Vulkan[0-9]+", config.device):
            raise RuntimeObservationError("Invalid Vulkan device identifier")
        if not all(option in help_text for option in ("--list-devices", "--verbosity")):
            raise RuntimeObservationError("llama-server lacks Vulkan enumeration or load logging options")
        if not config.icd_path.is_absolute() or not config.icd_path.is_file():
            raise RuntimeObservationError("Vulkan requires an explicit local ICD file")
        plugin = self._executable.with_name("libggml-vulkan.so").resolve(strict=True)
        fingerprint = _fingerprint_file(plugin)
        if fingerprint[0] != config.plugin_sha256.lower():
            raise RuntimeObservationError("Vulkan backend plugin SHA-256 mismatch")
        self._vulkan_plugin = plugin, fingerprint
        self._vulkan_env = {
            "VK_DRIVER_FILES": str(config.icd_path), "MESA_SHADER_CACHE_DISABLE": "true",
        }
        result = _run_runtime_probe(
            (str(self._executable), "--list-devices"), env=self._server_environment(vulkan=True),
        )
        devices = parse_llama_devices(result.stdout + "\n" + result.stderr)
        matches = [item for item in devices if item.identifier == config.device]
        if result.returncode != 0 or len(matches) != 1:
            raise RuntimeObservationError("Configured Vulkan device is not enumerated by llama-server")
        # Enumeration may omit PCI. Check the configured expectation now and
        # require the actual BDF when the owned process loads the model.
        listed = matches[0]
        identity = listed.physical_identity or PhysicalDeviceIdentity()
        expected = dataclass_replace(identity, pci_bdf=config.pci_bdf.lower())
        checked = verify_device_pci_identity(dataclass_replace(listed, physical_identity=expected))
        if (
            checked.physical_identity is None or not checked.physical_identity.verified
            or identity.pci_bdf not in (None, expected.pci_bdf)
        ):
            raise RuntimeObservationError("Configured Vulkan PCI identity cannot be verified")
        return checked

    def chat_context_policy(self, artifact_path: Path | None) -> ObservedChatContextPolicy | None:
        """Explicit contexts require verified slot logs and a usable GGUF declaration."""
        if artifact_path is None or (
            (self.capability.version or "").removeprefix("version:").strip() != _VULKAN_SERVER_VERSION
        ):
            return None
        try:
            model_max = read_context_length(artifact_path)
        except (GGUFReadError, OSError):
            return None
        if model_max is None or model_max < OBSERVED_CHAT_DEFAULT_CONTEXT:
            return None
        return ObservedChatContextPolicy(model_max, self._chat_context_max)

    def _server_environment(self, *, vulkan: bool) -> dict[str, str]:
        env = {"HOME": str(Path.home()), "PATH": os.defpath, "LANG": "C.UTF-8"}
        if vulkan:
            env.update(self._vulkan_env)
        return env

    def _verify_vulkan_plugin(self, child: Path | None = None) -> None:
        if self._vulkan_plugin is None:
            raise RuntimeObservationError("Vulkan backend plugin is not configured")
        plugin, fingerprint = self._vulkan_plugin
        if _fingerprint_file(plugin) != fingerprint or (
            child is not None and not _has_mapped_artifact(child, plugin, fingerprint[1])
        ):
            raise RuntimeObservationError("Vulkan backend plugin does not match the pinned mapping")

    def _verify_vulkan_process(self, child: Path, target: GGUFLoadTarget) -> None:
        self._verify_vulkan_plugin(child)
        if not _vulkan_render_fds(child, target):
            raise RuntimeObservationError("Observed server lacks the expected exclusive Vulkan render device")

    def _verify_executable(self) -> None:
        if _fingerprint_file(self._executable) != self._fingerprint:
            raise RuntimeObservationError("llama-server executable changed after verification")

    def _verify_direct_libraries(self, child: Path | None = None) -> None:
        runtime_dir = self._executable.resolve().parent
        for name, expected_sha256 in EXPERIMENTAL_TARGET.direct_libraries:
            library = (runtime_dir / name).resolve()
            digest, identity = _fingerprint_file(library)
            if digest != expected_sha256 or (
                child is not None and not _has_mapped_artifact(child, library, identity)
            ):
                raise RuntimeObservationError("Direct GGUF chat requires the pinned runtime libraries")

    @staticmethod
    def _verify_direct_template(path: Path, identity: tuple[int, ...]) -> None:
        try:
            digest = chat_template_sha256(path)
        except GGUFReadError as error:
            raise RuntimeObservationError("Direct GGUF chat requires a readable pinned template") from error
        if digest != EXPERIMENTAL_TARGET.template_sha256 or _stat_identity(path.stat()) != identity:
            raise RuntimeObservationError("Direct GGUF chat requires the pinned template")

    def verify_direct_chat(self, artifact_path: Path) -> None:
        """Validate the fixed direct-mode candidate before Core binds its listener."""
        pinned = EXPERIMENTAL_TARGET
        if self._pilot_quarantine.is_set() or not self.supports_prolonged_chat(pinned.content_id):
            raise RuntimeObservationError("Direct GGUF chat requires the pinned pilot target")
        self._verify_executable()
        self._verify_vulkan_plugin()
        self._verify_direct_libraries()
        digest, identity = _fingerprint_file(artifact_path)
        if digest != pinned.content_id or read_architecture_evidence(artifact_path).architecture_raw != pinned.architecture:
            raise RuntimeObservationError("Direct GGUF chat requires the pinned model content")
        self._verify_direct_template(artifact_path, identity)

    @contextmanager
    def observe(
        self, target: GGUFLoadTarget, *, persistent_chat: bool = False,
        context_size: int | None = None, report: Callable[[str], None] | None = None,
        prolonged_chat: bool = False,
        direct_policy: ProlongedChatPolicy | None = None,
    ) -> Iterator[tuple[VerifiedGGUFLoad, ServerLoadDetails]]:
        """Keep the process and its receipt within a single observation scope."""
        if self._pilot_quarantine.is_set():
            raise RuntimeObservationError("Owned llama-server slot is quarantined")
        if direct_policy is not None and (
            not isinstance(direct_policy, ProlongedChatPolicy) or direct_policy.reasoning_mode != "direct"
            or not prolonged_chat
        ):
            raise RuntimeObservationError("Direct GGUF chat requires its prolonged chat policy")
        if prolonged_chat and not (
            persistent_chat and context_size == EXPERIMENTAL_TARGET.slot
            and self.supports_prolonged_chat(target.content_id)
            and target.artifact_architecture == EXPERIMENTAL_TARGET.architecture
            and target.backend == "vulkan" and target.device == EXPERIMENTAL_TARGET.device
        ):
            raise RuntimeObservationError("Observed GGUF pilot identity does not match")
        if (
            target.executable_path != self.capability.executable_path
            or target.runtime_name != self.capability.name
            or target.runtime_version != self.capability.version
            or target.runtime_family != "llama.cpp"
        ):
            raise RuntimeObservationError("llama-server observation requires its pinned runtime target")
        vulkan = target.backend == "vulkan"
        if vulkan:
            if self.vulkan_device is None:
                raise RuntimeObservationError("llama-server observation requires its pinned CPU target")
            if (
                target.device != self.vulkan_device.identifier
                or target.requested_device != self.vulkan_device
            ):
                raise RuntimeObservationError("llama-server requires its configured Vulkan target")
            self._verify_vulkan_plugin()
        elif target.backend != "cpu" or target.device != "none" or target.requested_device is not None:
            raise RuntimeObservationError("llama-server observation requires its pinned CPU target")
        if not target.artifact_path.is_absolute() or target.artifact_format.strip().lower() != "gguf":
            raise RuntimeObservationError("llama-server observation requires a local GGUF")

        self._verify_executable()
        artifact_digest, artifact_identity = _fingerprint_file(target.artifact_path)
        if artifact_digest != target.content_id:
            raise RuntimeObservationError("GGUF bytes do not match the observation content_id")
        if direct_policy is not None:
            self._verify_direct_template(target.artifact_path, artifact_identity)
            self._verify_direct_libraries()
        if context_size is not None:
            policy = self.chat_context_policy(target.artifact_path) if persistent_chat else None
            if policy is None:
                raise RuntimeContextProfileError("Explicit context requires a verified runtime and GGUF context declaration")
            policy.validate(context_size)
        if persistent_chat and not has_chat_template(target.artifact_path):
            raise RuntimeObservationError("Persistent GGUF chat requires a model chat template")
        _check_server_port(self._port)
        options = _SERVER_CPU_OPTIONS
        if vulkan:
            options = (
                "--device", target.device, "--n-gpu-layers", str(_VULKAN_GPU_LAYERS),
                "--verbosity", "4", *options[4:],
            )
        if context_size is not None:
            value_index = options.index("--ctx-size") + 1
            options = (*options[:value_index], str(context_size), *options[value_index + 1:])
        args = (
            target.executable_path, "--model", str(target.artifact_path),
            "--host", _SERVER_HOST, "--port", str(self._port), *options,
        )
        token = secrets.token_urlsafe(32)
        env = self._server_environment(vulkan=vulkan)
        env["LLAMA_API_KEY"] = token
        with tempfile.TemporaryFile() as log:
            started = time.monotonic()
            process = subprocess.Popen(
                args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=env, start_new_session=True,
            )
            active = True
            stopped = False
            child = _PROC_ROOT / str(process.pid)
            birth = None
            stop_lock = threading.Lock()

            def stop_owned() -> None:
                nonlocal active, stopped
                with stop_lock:
                    active = False
                    if not stopped:
                        try:
                            if prolonged_chat:
                                _stop_server(process, pilot_birth=birth or "unverified")
                                if _server_listeners(self._port):
                                    raise RuntimeObservationError("Observed GGUF pilot port was not released")
                            else:
                                _stop_server(process)
                        except BaseException:
                            if prolonged_chat:
                                self.quarantine_prolonged_chat()
                            generation_diagnostics.cleanup(succeeded=False)
                            raise
                        stopped = True
                        generation_diagnostics.cleanup(succeeded=True)

            def process_running() -> bool:
                code = process.poll()
                if code is not None:
                    generation_diagnostics.failure("verification", "runtime_exited", exit_code=code)
                return code is None

            def report_exit_before_cleanup(phase: str) -> None:
                try:
                    if not generation_diagnostics.active() or not stop_lock.acquire(blocking=False):
                        return
                    try:
                        if active:
                            generation_diagnostics.failure(phase, "runtime_exited", exit_code=process.poll())
                    finally:
                        stop_lock.release()
                except Exception:
                    pass

            ready = False
            try:
                if prolonged_chat:
                    birth = _process_birth(child)
                details = self._await_load(
                    process, args, log.fileno(), token, started, target, artifact_identity,
                    context_size=context_size,
                )
                if context_size is not None:
                    if details.context_tokens is None:
                        raise RuntimeContextVerificationError("llama-server did not report a verified slot context")
                    if details.context_tokens != context_size:
                        raise RuntimeContextMismatchError(context_size, details.context_tokens)
                if persistent_chat and observed_chat_max_tokens(details.context_tokens) < OBSERVED_CHAT_DEFAULT_TOKENS:
                    raise RuntimeContextLimitError("Observed slot cannot support the default chat generation limit")
                if prolonged_chat and (
                    details.offload is None or details.offload.placement is not OffloadPlacement.COMPLETE
                    or details.offload.offloaded_layers != EXPERIMENTAL_TARGET.layers
                    or details.offload.total_layers != EXPERIMENTAL_TARGET.layers
                ):
                    raise RuntimeObservationError("Observed GGUF pilot requires verified full offload")
                self._verify_executable()
                if _stat_identity(target.artifact_path.stat()) != artifact_identity:
                    raise RuntimeObservationError("GGUF file changed during llama-server load")
                if direct_policy is not None:
                    self._verify_direct_libraries(child)
                generation_lock = threading.Lock()
                attempted = False
                if vulkan and report is not None:
                    report(f"Vulkan load pid={process.pid}")

                def verify_bound_process() -> None:
                    if (
                        not active or not process_running()
                        or (prolonged_chat and _process_birth(child) != birth)
                        or not _verify_listener(child, self._port, args, self._fingerprint[1])
                        or not _has_mapped_artifact(child, target.artifact_path, artifact_identity)
                    ):
                        raise RuntimeObservationError("Observed server is no longer bound to the GGUF")
                    if direct_policy is not None:
                        self._verify_direct_libraries(child)
                    if vulkan:
                        self._verify_vulkan_process(child, target)
                        if prolonged_chat:
                            assert self.vulkan_device is not None
                            expected = self.vulkan_device.physical_identity
                            assert expected is not None
                            unverified = dataclass_replace(
                                self.vulkan_device, physical_identity=PhysicalDeviceIdentity(pci_bdf=expected.pci_bdf),
                            )
                            if verify_device_pci_identity(unverified).physical_identity != expected:
                                raise RuntimeObservationError("Observed server physical device changed or is unverified")

                def verify_pilot_fresh(operation: ProlongedTurn) -> None:
                    operation.check()
                    verify_bound_process()
                    with stop_lock:
                        operation.check()
                        if not active:
                            raise RuntimeObservationError("Observed server is closing")
                        fd = os.dup(log.fileno())
                    try:
                        if _vulkan_server_offload(_read_server_log(fd, token), target) != details.offload:
                            raise RuntimeObservationError("Observed server Vulkan load evidence changed")
                    finally:
                        os.close(fd)
                    self._verify_executable()
                    if _fingerprint_file(target.artifact_path) != (target.content_id, artifact_identity):
                        raise RuntimeObservationError("GGUF file changed after observation")
                    operation.check()
                    conn = http.client.HTTPConnection(_SERVER_HOST, self._port, timeout=2.0)
                    response = None
                    try:
                        conn.connect()
                        verify_bound_process()
                        operation.check()
                        conn.request("GET", "/health", headers={"Authorization": "Bearer " + token})
                        response = conn.getresponse()
                        body = response.read(4097)
                        if response.status != 200 or len(body) > 4096 or not _healthy_body(body):
                            raise RuntimeObservationError("Could not renew observed GGUF load evidence")
                    finally:
                        with ExitStack() as cleanup:
                            cleanup.callback(conn.close)
                            if response is not None:
                                cleanup.callback(response.close)
                    verify_bound_process()
                    self._verify_executable()
                    if _stat_identity(target.artifact_path.stat()) != artifact_identity:
                        raise RuntimeObservationError("GGUF file changed after verification")
                    operation.check()

                def renew_pilot(operation: ProlongedTurn) -> VerifiedGGUFLoad:
                    # Independent of generation_lock. It cannot extend or
                    # replace the session receipt after this operation.
                    verify_pilot_fresh(operation)
                    return issue_receipt(operation)

                def refresh_chat(current: VerifiedGGUFLoad, operation: ProlongedTurn | None = None) -> VerifiedGGUFLoad:
                    nonlocal receipt
                    with generation_lock:
                        if current is not receipt or current._process_id != os.getpid():
                            raise RuntimeObservationError("GGUF server observation has been superseded")
                        if operation is not None:
                            if not prolonged_chat:
                                raise RuntimeObservationError("Observed GGUF pilot was not admitted")
                            verify_pilot_fresh(operation)
                            receipt = issue_receipt()
                            return receipt
                        verify_bound_process()
                        if vulkan and _vulkan_server_offload(
                            _read_server_log(log.fileno(), token), target,
                        ) != details.offload:
                            raise RuntimeObservationError("Observed server Vulkan load evidence changed")
                        age = time.monotonic() - current.observed_at
                        reserve = _GGUF_CHAT_MIN_LIFETIME
                        if self.chat_generation_timeout_seconds > OBSERVED_CHAT_GENERATION_TIMEOUT_SECONDS:
                            reserve = self.chat_generation_timeout_seconds + _GGUF_CHAT_EXTENDED_RESERVE_SECONDS
                        if 0 <= age <= _GGUF_OBSERVATION_MAX_AGE - reserve:
                            current.evidence_for(target)
                            return current
                        if age < 0:
                            raise RuntimeObservationError("Invalid GGUF observation clock")
                        self._verify_executable()
                        if _fingerprint_file(target.artifact_path) != (target.content_id, artifact_identity):
                            raise RuntimeObservationError("GGUF file changed after observation")
                        _, healthy = _get_server_health(self._port, token, 2.0)
                        verify_bound_process()
                        self._verify_executable()
                        if not healthy or _stat_identity(target.artifact_path.stat()) != artifact_identity:
                            raise RuntimeObservationError("Could not renew observed GGUF load evidence")
                        receipt = issue_receipt()
                        return receipt

                def complete(
                    current: VerifiedGGUFLoad, prompt: str | ChatMessages, limit: int | None, timeout: float,
                    *, operation: ProlongedTurn | None = None,
                ) -> tuple[bool, dict[str, object] | tuple[dict[str, object], VerifiedGGUFLoad]]:
                    nonlocal attempted
                    with generation_lock:
                        if operation is not None and not prolonged_chat:
                            raise RuntimeObservationError("Observed GGUF pilot was not admitted")
                        if direct_policy is not None and limit is not None and (
                            operation is None or not 1 <= limit <= direct_policy.max_tokens
                        ):
                            raise RuntimeObservationError("Direct GGUF chat requires its authorized turn budget")
                        if not persistent_chat:
                            if attempted:
                                raise RuntimeObservationError("Observed server already received a generation attempt")
                            attempted = True

                        def verify_server(*, check_final_age: bool = False,
                                          evidence: VerifiedGGUFLoad = current) -> None:
                            try:
                                if operation is not None:
                                    operation.check()
                                evidence.evidence_for(target)
                                verify_bound_process()
                                if check_final_age:
                                    evidence._require_fresh()
                                if operation is not None:
                                    operation.check()
                            except (RuntimeObservationError, OSError):
                                if active:
                                    generation_diagnostics.failure("verification", "verification_failed")
                                raise

                        def require_generation_window(ends_at: float, timeout_seconds: float) -> None:
                            expires_at = current.observed_at + _GGUF_OBSERVATION_MAX_AGE
                            if expires_at - ends_at < _GGUF_CHAT_POST_VERIFICATION_SECONDS:
                                generation_diagnostics.failure(
                                    "verification", "verification_failed", timeout_seconds=timeout_seconds,
                                    max_tokens=limit,
                                )
                                raise RuntimeObservationError("GGUF observation cannot cover the generation deadline")

                        def post(
                            endpoint: str, request: dict[str, object], *, request_timeout: float = timeout,
                            generation: bool = True,
                        ) -> dict[str, object] | tuple[dict[str, object], VerifiedGGUFLoad]:
                            phase = "generation" if generation else "count"
                            deadline = None
                            if operation is not None:
                                phase_started = time.monotonic()
                                ends_at = (
                                    operation.begin_exchange(current, lambda: renew_pilot(operation))
                                    if generation else operation.begin_count()
                                )
                                request_timeout = ends_at - phase_started
                                deadline = _GenerationHTTPDeadline(request_timeout, ends_at=ends_at)
                            verify_server()
                            if (
                                operation is None and persistent_chat and generation
                                and self.chat_generation_timeout_seconds > OBSERVED_CHAT_GENERATION_TIMEOUT_SECONDS
                            ):
                                request_timeout = self.chat_generation_timeout_seconds
                                deadline = _GenerationHTTPDeadline(request_timeout)
                                require_generation_window(deadline.ends_at, request_timeout)
                            conn = http.client.HTTPConnection(_SERVER_HOST, self._port, timeout=request_timeout)
                            fields = {"timeout_seconds": request_timeout, "max_tokens": limit}
                            response = None
                            verifying = False
                            try:
                                if deadline is not None:
                                    conn.timeout = deadline.remaining()
                                conn.connect()
                                if deadline is not None:
                                    connected = conn.sock
                                    deadline.arm(connected)
                                    if operation is not None:
                                        operation.bind_socket(deadline.interrupt)
                                verifying = True
                                verify_server()
                                if deadline is not None and operation is None:
                                    require_generation_window(deadline.ends_at, request_timeout)
                                verifying = False
                                measure_vulkan = generation and vulkan and report is not None
                                if measure_vulkan:
                                    report(f"Vulkan generation submission pid={process.pid} endpoint={endpoint}")
                                counters = _drm_compute_counters(child, target) if measure_vulkan else {}
                                before = time.monotonic()
                                if deadline is not None:
                                    connected.settimeout(deadline.remaining())
                                if operation is not None:
                                    operation.check()
                                conn.request(
                                    "POST", endpoint, body=json.dumps(request),
                                    headers={
                                        "Authorization": "Bearer " + token,
                                        "Content-Type": "application/json",
                                    },
                                )
                                if deadline is not None:
                                    connected.settimeout(deadline.remaining())
                                response = conn.getresponse()
                                if deadline is not None:
                                    connected.settimeout(deadline.remaining())
                                if response.status != 200:
                                    context_error = (
                                        persistent_chat and response.status == 400 and _is_runtime_context_error(response)
                                    )
                                    if deadline is not None:
                                        deadline.finish()
                                    if context_error:
                                        verifying = True
                                        verify_server()
                                        generation_diagnostics.reject_context(
                                            phase, http_status=400,
                                            restriction=Restriction.RUNTIME_CONTEXT, **fields,
                                        )
                                        raise RuntimeContextLimitError("The conversation exceeds the model context")
                                    generation_diagnostics.failure(
                                        phase, "runtime_http_error", http_status=response.status, **fields,
                                    )
                                    raise RuntimeObservationError(f"Observed llama-server returned HTTP {response.status}")
                                body = response.read((1 << 20) + 1)
                                if operation is not None:
                                    after_body = time.monotonic()
                                if deadline is not None:
                                    deadline.finish()
                                if operation is not None:
                                    if generation:
                                        operation.begin_final(after_body)
                                    generation_diagnostics.event(
                                        phase, "completed", phase_ms=(after_body - phase_started) * 1000,
                                    )
                                if measure_vulkan:
                                    after = time.monotonic()
                                    after_counters = _drm_compute_counters(child, target)
                                    deltas = {key: value - counters[key] for key, value in after_counters.items()
                                              if key in counters and value >= counters[key]}
                                    report(
                                        f"Vulkan generation pid={process.pid} "
                                        f"interval=({before:.6f},{after:.6f}) elapsed={after-before:.6f}s "
                                        f"before={counters!r} after={after_counters!r} deltas={deltas!r}"
                                    )
                                if len(body) > 1 << 20:
                                    generation_diagnostics.failure(phase, "response_shape_invalid", **fields)
                                    raise RuntimeObservationError("Observed llama-server completion is too large")
                                payload = json.loads(body)
                                if not isinstance(payload, dict):
                                    generation_diagnostics.failure(phase, "response_shape_invalid", **fields)
                                    raise RuntimeObservationError("Observed llama-server returned an invalid completion")
                                verifying = True
                                if operation is not None and generation:
                                    # The session checks that this exact receipt is
                                    # still current at atomic publication.
                                    final = operation.evidence(final=True)
                                    verify_server(check_final_age=True, evidence=final)
                                    generation_diagnostics.event(
                                        "verification", "completed",
                                        phase_ms=(time.monotonic() - after_body) * 1000,
                                    )
                                    return payload, final
                                else:
                                    verify_server(check_final_age=deadline is not None)
                                return payload
                            except TimeoutError:
                                if not verifying and active:
                                    reason = "generation_timeout" if generation else "count_timeout"
                                    generation_diagnostics.failure(phase, reason, **fields)
                                    report_exit_before_cleanup(phase)
                                raise
                            except (OSError, http.client.HTTPException, ValueError) as error:
                                if verifying:
                                    raise
                                if deadline is not None and deadline.expired():
                                    if active:
                                        generation_diagnostics.failure(phase, "generation_timeout", **fields)
                                        report_exit_before_cleanup(phase)
                                    raise TimeoutError("Observed chat generation deadline expired") from error
                                if active:
                                    disconnected = isinstance(error, (OSError, http.client.RemoteDisconnected,
                                                                      http.client.IncompleteRead))
                                    reason = "runtime_disconnected" if disconnected else "response_decode_error"
                                    generation_diagnostics.failure(phase, reason, **fields)
                                    report_exit_before_cleanup(phase)
                                if not persistent_chat:
                                    raise RuntimeObservationError(_RUN_PROTOCOL_FAILURE) from error
                                raise
                            except RuntimeObservationError:
                                if active:
                                    report_exit_before_cleanup(phase)
                                raise
                            except Exception:
                                if active:
                                    generation_diagnostics.failure(phase, "internal_error", **fields)
                                raise
                            finally:
                                if operation is not None:
                                    operation.bind_socket(None)
                                try:
                                    if deadline is None:
                                        conn.close()
                                    else:
                                        with ExitStack() as cleanup:
                                            cleanup.callback(conn.close)
                                            if response is not None:
                                                cleanup.callback(response.close)
                                            cleanup.callback(deadline.close)
                                except BaseException as error:
                                    generation_diagnostics.cleanup(succeeded=False)
                                    if (
                                        not persistent_chat and not isinstance(error, TimeoutError)
                                        and isinstance(error, (OSError, http.client.HTTPException))
                                    ):
                                        raise RuntimeObservationError(_RUN_PROTOCOL_FAILURE) from error
                                    raise

                        if persistent_chat:
                            if isinstance(prompt, str):
                                raise RuntimeObservationError("Persistent GGUF chat requires conversation messages")
                            # An empty user message counts the template overhead for the next turn
                            # and keeps llama-server from prefilling the last saved assistant message.
                            messages = prompt + ({"role": "user", "content": ""},) if limit is None else prompt
                            output_budget = 1 if limit is None else limit
                            chat_request: dict[str, object] = {
                                "messages": messages, "max_tokens": output_budget, "stream": False,
                            }
                            if direct_policy is not None:
                                chat_request["chat_template_kwargs"] = {"enable_thinking": False}
                            token_count = post(
                                "/v1/chat/completions/input_tokens", chat_request, request_timeout=5.0,
                                generation=False,
                            ).get("input_tokens")
                            if type(token_count) is not int or token_count < _MIN_COUNTED_CHAT_INPUT_TOKENS:
                                reason = "token_count_missing" if token_count is None else "token_count_invalid"
                                generation_diagnostics.failure("count", reason, timeout_seconds=5.0, max_tokens=limit)
                                raise RuntimeObservationError("Observed llama-server returned an invalid context size")
                            context_tokens = details.context_tokens or OBSERVED_CHAT_DEFAULT_CONTEXT
                            input_ceiling = context_tokens - _SERVER_CHAT_CONTEXT_RESERVE
                            if token_count + output_budget > input_ceiling:
                                restriction = (
                                    Restriction.CONTEXT_INPUT if token_count > input_ceiling
                                    else Restriction.CONTEXT_RESERVE
                                )
                                generation_diagnostics.reject_context(
                                    timeout_seconds=5.0, max_tokens=limit, restriction=restriction,
                                )
                                raise RuntimeContextLimitError("The conversation exceeds the model context")
                            if limit is None:
                                return True, {}
                            return True, post("/v1/chat/completions", chat_request)

                        verify_server()
                        if has_chat_template(target.artifact_path):
                            return True, post("/v1/chat/completions", {
                                "messages": [{"role": "user", "content": prompt}],
                                "max_tokens": limit, "stream": False,
                            })
                        return False, post("/completion", {"prompt": prompt, "n_predict": limit, "stream": False})

                def issue_receipt(scoped: ProlongedTurn | None = None) -> VerifiedGGUFLoad:
                    evidence = RuntimeArtifactEvidence(
                        runtime_identity=target.executable_path,
                        runtime_version=target.runtime_version,
                        artifact_reference=target.artifact_reference,
                        artifact_format=target.artifact_format,
                        artifact_architecture=target.artifact_architecture,
                        backend=target.device,
                        observation=ArtifactObservation.POSITIVE,
                        provenance=f"Owned llama-server PID {process.pid}: {target.backend} load, GGUF mapping and GET /health",
                        requested_device=target.requested_device,
                        backend_initialized=True if details.offload is not None else None,
                        selected_device=details.offload.runtime_device if details.offload is not None else None,
                        offload_evidence=details.offload,
                    )
                    issued = VerifiedGGUFLoad(
                        target, self._fingerprint[0], artifact_identity,
                        self._fingerprint[1], evidence, _issuer=_GGUF_OBSERVATION_ISSUER,
                        direct_policy=direct_policy,
                        _still_active=lambda: active and process_running() and (
                            scoped.controls(issued) if scoped is not None else receipt is issued
                        ),
                        _complete=complete,
                        _refresh_chat=refresh_chat if persistent_chat else None,
                    )
                    return issued

                receipt = issue_receipt()
                if persistent_chat:
                    details = dataclass_replace(details, stop_owned=stop_owned)
                ready = True
                yield receipt, details
            except Exception:
                if not ready and active:
                    report_exit_before_cleanup("verification")
                    generation_diagnostics.failure("verification", "verification_failed")
                raise
            finally:
                stop_owned()

    def _await_load(
        self,
        process: subprocess.Popen,
        args: tuple[str, ...],
        log_fd: int,
        token: str,
        started: float,
        target: GGUFLoadTarget,
        artifact_identity: tuple[int, ...],
        *,
        context_size: int | None = None,
    ) -> ServerLoadDetails:
        child = _PROC_ROOT / str(process.pid)
        events: list[tuple[int, float]] = []
        deadline = started + self._timeout
        while time.monotonic() < deadline:
            logs = _read_server_log(log_fd, token)
            lower_logs = logs.lower()
            if context_size is not None and any(mark in lower_logs for mark in _RESOURCE_FAILURE_MARKERS):
                raise RuntimeResourceError("llama-server reported a context buffer allocation failure")
            if process.poll() is not None or any(mark in lower_logs for mark in _REJECTION_MARKERS):
                raise RuntimeObservationError("llama-server load failed: " + "\n".join(logs.splitlines()[-12:]))
            if _verify_listener(child, self._port, args, self._fingerprint[1]):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    code, healthy = _get_server_health(self._port, token, min(1.0, remaining))
                except (ConnectionError, TimeoutError, http.client.HTTPException):
                    code, healthy = None, False
                elapsed = time.monotonic() - started
                if code is not None and (not events or events[-1][0] != code):
                    events.append((code, elapsed))
                if healthy and elapsed <= self._timeout:
                    logs = _read_server_log(log_fd, token)
                    if (
                        process.poll() is not None
                        or not _verify_listener(child, self._port, args, self._fingerprint[1])
                        or not _has_mapped_artifact(child, target.artifact_path, artifact_identity)
                    ):
                        backend_label = "CPU" if target.backend == "cpu" else "Vulkan"
                        raise RuntimeObservationError(
                            f"llama-server readiness lacks matching {backend_label} process or artifact evidence: "
                            + "\n".join(logs.splitlines()[-12:])
                        )
                    offload = None
                    if target.backend == "vulkan":
                        self._verify_vulkan_process(child, target)
                        offload = _vulkan_server_offload(logs, target)
                    elif not _valid_cpu_load_logs(logs, target.artifact_path):
                        raise RuntimeObservationError("llama-server readiness lacks matching CPU load evidence")
                    lines = tuple(
                        line for line in logs.splitlines()
                        if re.search(r"loading model|model loaded|threadpool init|using device|offloaded|buffer size|listening", line)
                    )
                    # Only the pinned build's startup format has been checked against the effective slot size.
                    has_verified_format = (target.runtime_version or "").removeprefix("version:").strip() == _VULKAN_SERVER_VERSION
                    return ServerLoadDetails(
                        process.pid, args, tuple(events), elapsed, lines,
                        offload=offload,
                        context_tokens=_reported_slot_context(
                            logs, _SERVER_CONTEXT_LIMIT if context_size is not None else OBSERVED_CHAT_DEFAULT_CONTEXT,
                        ) if has_verified_format else None,
                    )
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
        logs = _read_server_log(log_fd, token)
        raise RuntimeObservationError(
            f"llama-server load timed out; health={events}: " + "\n".join(logs.splitlines()[-12:])
        )


def _server_listeners(port: int) -> dict[str, str]:
    listeners = {}
    for table in ("tcp", "tcp6"):
        rows = (_PROC_ROOT / "net" / table).read_text().splitlines()[1:]
        for row in rows:
            fields = row.split()
            if fields[1].endswith(f":{port:04X}") and fields[3] == "0A":
                listeners[fields[9]] = fields[1]
    return listeners


def _check_server_port(port: int) -> None:
    if _server_listeners(port):
        raise RuntimeObservationError(f"llama-server observation port {port} is already occupied")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            # Match llama-server's bind so its old TIME-WAIT sockets do not
            # prevent a restart. Live listeners still require exclusive ownership.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((_SERVER_HOST, port))
    except OSError as error:
        raise RuntimeObservationError(f"Cannot reserve llama-server observation port {port}: {error}") from error


def _verify_listener(
    child: Path, port: int, args: tuple[str, ...], identity: tuple[int, ...]
) -> bool:
    listeners = _server_listeners(port)
    if not listeners:
        return False
    owned = set()
    for fd in (child / "fd").iterdir():
        try:
            match = re.fullmatch(r"socket:\[(\d+)\]", os.readlink(fd))
        except FileNotFoundError:
            continue
        if match:
            owned.add(match[1])
    if len(listeners) != 1 or listeners.keys() - owned or set(listeners.values()) != {f"0100007F:{port:04X}"}:
        raise RuntimeObservationError("llama-server port is not owned exclusively by the launched process")
    effective = tuple(os.fsdecode(arg) for arg in (child / "cmdline").read_bytes().rstrip(b"\0").split(b"\0"))
    if _stat_identity((child / "exe").stat()) != identity or effective != args:
        raise RuntimeObservationError("launched llama-server executable or arguments do not match")
    return True


def _get_server_health(port: int, token: str, timeout: float) -> tuple[int, bool]:
    conn = http.client.HTTPConnection(_SERVER_HOST, port, timeout=timeout)
    try:
        conn.request("GET", "/health", headers={"Authorization": "Bearer " + token})
        response = conn.getresponse()
        body = response.read(4097)
        return response.status, response.status == 200 and len(body) <= 4096 and _healthy_body(body)
    finally:
        conn.close()


def _is_runtime_context_error(response: http.client.HTTPResponse) -> bool:
    body = response.read(4097)
    if len(body) > 4096:
        return False
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    error = payload.get("error", payload)
    return isinstance(error, dict) and error.get("type") == "exceed_context_size_error"


def _healthy_body(body: bytes) -> bool:
    try:
        data = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        return False
    return isinstance(data, dict) and data.get("status") == "ok"


def _read_server_log(fd: int, token: str) -> str:
    limit = 1 << 20
    start = max(0, os.fstat(fd).st_size - limit)
    return os.pread(fd, limit, start).decode("utf-8", "replace").replace(token, "[redacted]")


def _has_mapped_artifact(child: Path, artifact: Path, identity: tuple[int, ...]) -> bool:
    dev, inode = identity[:2]
    for row in (child / "maps").read_text().splitlines():
        fields = row.split(maxsplit=5)
        if len(fields) != 6 or fields[5] != str(artifact) or int(fields[4]) != inode:
            continue
        if tuple(int(part, 16) for part in fields[3].split(":")) == (os.major(dev), os.minor(dev)):
            return True
    return False


def _vulkan_render_fds(child: Path, target: GGUFLoadTarget) -> tuple[Path, ...]:
    expected = target.requested_device.physical_identity if target.requested_device else None
    if expected is None or not expected.verified:
        return ()
    render_fds = []
    for fd in (child / "fd").iterdir():
        try:
            info = fd.stat()
        except FileNotFoundError:
            continue
        if not stat.S_ISCHR(info.st_mode) or os.major(info.st_rdev) != 226:
            continue
        minor = os.minor(info.st_rdev)
        if not 128 <= minor <= 255:
            continue
        sys_device = _DRM_SYSFS / f"226:{minor}"
        if (sys_device / "device").resolve(strict=True).name != expected.pci_bdf:
            return ()
        render_fds.append(fd)
    return tuple(render_fds)


def _drm_compute_counters(child: Path, target: GGUFLoadTarget) -> dict[str, int]:
    """Capture per-client render/compute counters, excluding copy engines."""
    counters = {}
    expected = target.requested_device.physical_identity if target.requested_device else None
    if expected is None:
        return counters
    try:
        for fd in _vulkan_render_fds(child, target):
            fields = dict(
                line.split(":", 1) for line in (child / "fdinfo" / fd.name).read_text().splitlines()
                if ":" in line
            )
            client_id = fields.get("drm-client-id", "").strip()
            if fields.get("drm-pdev", "").strip() != expected.pci_bdf or not client_id.isdecimal():
                continue
            for key, value in fields.items():
                if re.fullmatch(r"drm-(engine|cycles)-(render|compute|rcs|ccs)\d*", key):
                    match = re.fullmatch(r"\s*(\d+)(?: ns)?\s*", value)
                    if match is not None:
                        counter = f"{client_id}/{key}"
                        counters[counter] = max(counters.get(counter, 0), int(match[1]))
    except OSError:
        return {}
    return counters


def _vulkan_server_offload(logs: str, target: GGUFLoadTarget) -> GpuOffloadEvidence:
    """Recognize the pinned server's load evidence while the server is alive."""
    opening = re.search(r"srv\s+load_model: loading model '" + re.escape(str(target.artifact_path)) + r"'\s*$",
                        logs, re.MULTILINE)
    ready = _SERVER_READY_LOG.search(logs)
    if (
        opening is None or ready is None or opening.start() >= ready.start()
        or len(_SERVER_READY_LOG.findall(logs)) != 1
    ):
        raise RuntimeObservationError("Missing Vulkan load and readiness markers for the GGUF")
    load = logs[opening.start():ready.start()]
    lines = load.splitlines()
    selected = [line for line in lines if re.search(r"\busing device\b", line, re.IGNORECASE)]
    actual = parse_runtime_selected_device(selected[0]) if len(selected) == 1 else None
    if actual is None or actual.identifier != target.device:
        raise RuntimeObservationError("llama-server did not confirm the requested Vulkan device")
    actual = verify_device_pci_identity(actual)
    expected = target.requested_device
    if (
        expected is None or expected.physical_identity is None
        or actual.physical_identity is None or not actual.physical_identity.matches(expected.physical_identity)
        or (expected.name is not None and actual.name != expected.name)
    ):
        raise RuntimeObservationError("llama-server selected a different Vulkan physical device")

    count_lines = [line for line in lines if re.search(r"\boffloaded\b.*\blayers to GPU\b", line, re.IGNORECASE)]
    count = re.search(r"\bload_tensors:\s+offloaded ([0-9]{1,6})/([0-9]{1,6}) layers to GPU\s*$",
                      count_lines[0]) if len(count_lines) == 1 else None
    buffers = [line for line in lines if re.search(r"\bVulkan\d+\s+model buffer size", line)]
    buffer_pattern = re.compile(r"\bload_tensors:\s+" + re.escape(target.device)
                                + r"\s+model buffer size\s*=\s*(\d+(?:\.\d+)?) MiB\s*$")
    sizes = [buffer_pattern.search(line) for line in buffers]
    if (
        count is None or not 0 < int(count[1]) <= min(int(count[2]), _VULKAN_GPU_LAYERS)
        or not sizes or any(size is None or float(size[1]) <= 0 for size in sizes)
    ):
        raise RuntimeObservationError("llama-server Vulkan offload is missing, zero or contradictory")
    offloaded, total = int(count[1]), int(count[2])
    return GpuOffloadEvidence(
        status=OffloadStatus.CONFIRMED, evidence_category=OffloadEvidenceCategory.FINAL_COUNT.value,
        offloaded_layers=offloaded, total_layers=total, source_stream="stderr",
        runtime_version=target.runtime_version, backend="VULKAN",
        placement=OffloadPlacement.COMPLETE if offloaded == total else OffloadPlacement.PARTIAL,
        evidence_lines=tuple(selected + count_lines + buffers), runtime_device=actual,
    )


def _valid_cpu_load_logs(logs: str, path: Path) -> bool:
    opened = re.search(r"\bsrv\s+load_model: loading model '" + re.escape(str(path)) + r"'\s*$", logs, re.MULTILINE)
    ready = _SERVER_READY_LOG.search(logs)
    return bool(
        opened and ready and opened.start() < ready.start()
        and _SERVER_CPU_LOG.search(logs) and not _SERVER_GPU_LOG.search(logs)
        and not any(mark in logs.lower() for mark in _REJECTION_MARKERS)
    )


def _server_group_alive(pid: int) -> bool:
    for entry in _PROC_ROOT.iterdir():
        if entry.name.isdecimal():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
            if fields[0] != "Z" and int(fields[2]) == pid and int(fields[3]) == pid:
                return True
    return False


def _process_birth(child: Path) -> str:
    fields = (child / "stat").read_text().rsplit(")", 1)[-1].split()
    if len(fields) <= 19 or not fields[19].isdecimal():
        raise RuntimeObservationError("Owned llama-server process birth is unverified")
    return fields[19]


def _stop_server(process: subprocess.Popen, *, pilot_birth: str | None = None) -> None:
    # The launcher created a new session. Only signal that session's group.
    for signum, grace in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 3.0)):
        if process.poll() is not None and not _server_group_alive(process.pid):
            return
        try:
            if pilot_birth is not None and _process_birth(_PROC_ROOT / str(process.pid)) != pilot_birth:
                raise RuntimeObservationError("Owned llama-server process birth changed before cleanup")
            os.killpg(process.pid, signum)
        except (FileNotFoundError, ProcessLookupError):
            if pilot_birth is not None and _server_group_alive(process.pid):
                raise RuntimeObservationError("Owned llama-server group could not be verified before cleanup") from None
        deadline = time.monotonic() + grace
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            continue
        while _server_group_alive(process.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
    if process.poll() is None or _server_group_alive(process.pid):
        raise RuntimeObservationError("Owned llama-server process group did not terminate")


def _validate_observed_device(
    target: GGUFLoadTarget, evidence: RuntimeArtifactEvidence
) -> None:
    if evidence.observation is not ArtifactObservation.POSITIVE:
        return
    selected = evidence.selected_device
    if target.backend == "cpu":
        offload = evidence.offload_evidence
        if selected is not None or (
            offload is not None and (
                offload.offloaded_layers not in (None, 0)
                or (offload.offloaded_layers is None and offload.evidence_lines)
            )
        ):
            raise RuntimeObservationError("Runtime observation contradicts the CPU target")
        return

    if selected is None or selected.identifier != target.device or not evidence.backend_initialized:
        raise RuntimeObservationError("Runtime observation does not confirm the Vulkan device")
    expected = target.requested_device
    if expected is not None and expected.physical_identity is not None and (
        selected.physical_identity is None
        or not selected.physical_identity.matches(expected.physical_identity)
    ):
        raise RuntimeObservationError("Runtime observation does not confirm the physical device")


def _text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def _classify(exit_code: int | None, stdout: str, stderr: str) -> ArtifactObservation:
    """Classify one completed observation conservatively.

    A rejection marker -- an explicit artifact load failure -- is ``NEGATIVE``.
    Otherwise a load marker **with** a zero exit code is ``POSITIVE``.
    Everything else (including a bare zero or non-zero exit code with no causal
    marker) is ``UNKNOWN``: ``exit_code == 0`` alone never proves the artifact
    loaded, and ``exit_code != 0`` alone never proves the artifact was the
    cause (B9.79 sections 4, 6, 9).
    """
    haystack = f"{stdout}\n{stderr}".lower()
    if any(marker in haystack for marker in _REJECTION_MARKERS):
        return ArtifactObservation.NEGATIVE
    if exit_code == 0 and any(marker in haystack for marker in _LOAD_MARKERS):
        return ArtifactObservation.POSITIVE
    return ArtifactObservation.UNKNOWN
