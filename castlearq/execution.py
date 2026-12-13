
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

"""Domain types for one-shot model execution."""

from dataclasses import dataclass
from enum import Enum
import errno
import hashlib
import hmac
import math
import os
import stat
from datetime import datetime
from pathlib import Path

from ._verity import ProtectedGGUF, VerityError
from .downloads.inspection import ArtifactFilesystemInspector, ArtifactFilesystemState
from .model_store import ModelStore, UnsafePathError
from .models import ArtifactSpec
from .offload_evidence import GpuOffloadEvidence
from .runtime_devices import PhysicalDeviceIdentity, RuntimeDevice


class ExecutionError(Exception):
    """Base class for execution-domain errors."""


class InvalidExecutionRequestError(ExecutionError):
    """Raised when an execution request cannot be used safely."""


DEFAULT_MAX_TOKENS = 256


def validate_max_tokens(value: object) -> int | None:
    """Validate an optional generation limit, rejecting bool-as-int values."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("max_tokens must be an integer")
    if value <= 0:
        raise ValueError("max_tokens must be greater than zero")
    return value


class PreflightErrorCode(str, Enum):
    MISSING_ARTIFACT = "missing_artifact"
    PARTIAL_ARTIFACT = "partial_artifact"
    INCONSISTENT_ARTIFACT = "inconsistent_artifact"
    UNSAFE_ARTIFACT = "unsafe_artifact"
    INVALID_ARTIFACT = "invalid_artifact"
    MISSING_INTEGRITY_IDENTIFIERS = "missing_integrity_identifiers"
    SIZE_MISMATCH = "size_mismatch"
    CHECKSUM_MISMATCH = "checksum_mismatch"


class ArtifactPreflightError(ExecutionError):
    """Raised when an artifact cannot be safely prepared for execution."""

    def __init__(self, code: PreflightErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _verify_openvino_auxiliary_files(
    artifact: ArtifactSpec, artifact_fd: int
) -> None:
    """Verify declared OpenVINO auxiliary files relative to the open package."""
    expected_checksums = artifact.file_checksums
    filenames = set(artifact.files) | set(expected_checksums)
    if any(not isinstance(path, str) for path in filenames):
        raise ArtifactPreflightError(
            PreflightErrorCode.UNSAFE_ARTIFACT,
            "OpenVINO auxiliary file path is invalid",
        )

    for relative_path in sorted(filenames):
        if (
            not relative_path
            or "\x00" in relative_path
        ):
            raise ArtifactPreflightError(
                PreflightErrorCode.UNSAFE_ARTIFACT,
                "OpenVINO auxiliary file path is invalid",
            )
        components = relative_path.split("/")
        if any(component in {"", ".", ".."} for component in components):
            raise ArtifactPreflightError(
                PreflightErrorCode.UNSAFE_ARTIFACT,
                f"Unsafe OpenVINO auxiliary file path: {relative_path}",
            )

        parent_fd = artifact_fd
        opened_directories: list[int] = []
        try:
            for component in components[:-1]:
                directory_fd = os.open(
                    component,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=parent_fd,
                )
                opened_directories.append(directory_fd)
                parent_fd = directory_fd

            filename = components[-1]
            try:
                path_info = os.stat(
                    filename, dir_fd=parent_fd, follow_symlinks=False
                )
            except FileNotFoundError as error:
                raise ArtifactPreflightError(
                    PreflightErrorCode.MISSING_ARTIFACT,
                    f"OpenVINO auxiliary file is missing: {relative_path}",
                ) from error
            if not stat.S_ISREG(path_info.st_mode):
                raise ArtifactPreflightError(
                    PreflightErrorCode.UNSAFE_ARTIFACT,
                    f"OpenVINO auxiliary file is not regular: {relative_path}",
                )
            try:
                file_fd = os.open(
                    filename,
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=parent_fd,
                )
            except OSError as error:
                if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                    raise ArtifactPreflightError(
                        PreflightErrorCode.UNSAFE_ARTIFACT,
                        f"OpenVINO auxiliary path is unsafe: {relative_path}",
                    ) from error
                raise

            try:
                before = os.fstat(file_fd)
                if (
                    not stat.S_ISREG(before.st_mode)
                    or (before.st_dev, before.st_ino)
                    != (path_info.st_dev, path_info.st_ino)
                ):
                    raise ArtifactPreflightError(
                        PreflightErrorCode.UNSAFE_ARTIFACT,
                        f"OpenVINO auxiliary file changed while opening: {relative_path}",
                    )

                if relative_path in expected_checksums:
                    expected = expected_checksums[relative_path]
                    if not isinstance(expected, str):
                        raise ArtifactPreflightError(
                            PreflightErrorCode.INVALID_ARTIFACT,
                            f"OpenVINO auxiliary checksum is invalid: {relative_path}",
                        )
                    digest = hashlib.sha256()
                    bytes_read = 0
                    with os.fdopen(file_fd, "rb", closefd=False) as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            bytes_read += len(chunk)
                            digest.update(chunk)
                    after = os.fstat(file_fd)
                    if (
                        (
                            before.st_dev,
                            before.st_ino,
                            before.st_mode,
                            before.st_nlink,
                            before.st_size,
                            before.st_mtime_ns,
                            before.st_ctime_ns,
                        )
                        != (
                            after.st_dev,
                            after.st_ino,
                            after.st_mode,
                            after.st_nlink,
                            after.st_size,
                            after.st_mtime_ns,
                            after.st_ctime_ns,
                        )
                        or bytes_read != before.st_size
                    ):
                        raise ArtifactPreflightError(
                            PreflightErrorCode.CHECKSUM_MISMATCH,
                            f"OpenVINO auxiliary file changed during verification: {relative_path}",
                        )
                    if not hmac.compare_digest(
                        digest.hexdigest().lower(), expected.lower()
                    ):
                        raise ArtifactPreflightError(
                            PreflightErrorCode.CHECKSUM_MISMATCH,
                            f"OpenVINO auxiliary file SHA-256 differs: {relative_path}",
                        )
            finally:
                os.close(file_fd)
        except ArtifactPreflightError:
            raise
        except FileNotFoundError as error:
            raise ArtifactPreflightError(
                PreflightErrorCode.MISSING_ARTIFACT,
                f"OpenVINO auxiliary directory is missing: {relative_path}",
            ) from error
        except OSError as error:
            if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise ArtifactPreflightError(
                    PreflightErrorCode.UNSAFE_ARTIFACT,
                    f"OpenVINO auxiliary path is unsafe: {relative_path}",
                ) from error
            raise ArtifactPreflightError(
                PreflightErrorCode.UNSAFE_ARTIFACT,
                f"OpenVINO auxiliary file could not be verified: {relative_path}",
            ) from error
        except ValueError as error:
            raise ArtifactPreflightError(
                PreflightErrorCode.UNSAFE_ARTIFACT,
                f"OpenVINO auxiliary path is invalid: {relative_path}",
            ) from error
        finally:
            for directory_fd in reversed(opened_directories):
                os.close(directory_fd)


class ExecutionErrorCode(str, Enum):
    INVALID_REQUEST = "invalid_request"
    COMPATIBILITY_REJECTED = "compatibility_rejected"
    PREFLIGHT_FAILED = "preflight_failed"
    SELECTION_FAILED = "selection_failed"
    EXECUTABLE_MISSING = "executable_missing"
    PERMISSION_DENIED = "permission_denied"
    ARTIFACT_INVALID = "artifact_invalid"
    LAUNCH_FAILED = "launch_failed"
    TIMEOUT = "timeout"
    PROCESS_FAILED = "process_failed"


@dataclass(frozen=True)
class ExecutionTarget:
    """A selected runtime and backend for an execution.

    ``runtime`` and ``backend`` name the target that the selector chose. The
    optional ``requested_backend`` and ``requested_device_argument`` record
    that choice as it was requested from the runtime. ``runtime_device`` is
    the enumerated reference, while ``required_physical_identity`` is a
    separate caller requirement; neither is proof that the eventual process
    used the hardware. Actual runtime reports and sysfs correlation are kept
    in execution evidence.
    """

    runtime: str
    backend: str
    requested_backend: str | None = None
    requested_device_argument: str | None = None
    runtime_device: RuntimeDevice | None = None
    required_physical_identity: PhysicalDeviceIdentity | None = None


@dataclass(frozen=True)
class ExecutionRequest:
    """Input for a one-shot execution.

    The artifact is resolved by the execution layers from its domain identity;
    this request deliberately carries no filesystem path or subprocess data.
    """

    artifact: ArtifactSpec
    prompt: str
    target: ExecutionTarget | None = None
    timeout_seconds: float | None = None
    # None leaves generation length to the selected runtime's default.
    max_tokens: int | None = None

    def __post_init__(self) -> None:
        validate_max_tokens(self.max_tokens)


@dataclass(frozen=True)
class ExecutionDiagnostics:
    """Measured facts from the controlled subprocess operation.

    ``requested_backend`` and ``requested_device_argument`` are the
    requested-target provenance for this run: the backend CastleArq selected
    and the device argument its capability maps that backend to. They are
    populated by ``LlamaCppRunner`` from the selected target; absent values
    are explicit ``None`` (never a fabricated default). They describe the
    requested target, not verified hardware utilization.
    """

    started_at: datetime
    finished_at: datetime
    elapsed_seconds: float
    stdout_bytes: int
    stderr_bytes: int
    exit_code: int | None
    timed_out: bool
    terminated_normally: bool
    requested_backend: str | None = None
    requested_device_argument: str | None = None


class RuntimeMetricSource(str, Enum):
    """Origin of optional runtime-reported performance metrics."""

    LLAMA_HUMAN_OUTPUT = "llama_human_output"
    LLAMA_SERVER_JSON = "llama_server_json"
    OPENVINO_GENAI = "openvino_genai"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class RuntimeMetrics:
    """Optional metrics reported by an execution runtime."""

    prompt_tokens: int | None = None
    generated_tokens: int | None = None
    prompt_tokens_per_second: float | None = None
    generation_tokens_per_second: float | None = None
    load_time_seconds: float | None = None
    total_time_seconds: float | None = None
    source: RuntimeMetricSource = RuntimeMetricSource.UNAVAILABLE
    generation_time_seconds: float | None = None
    input_tokens: int | None = None
    ttft_seconds: float | None = None
    tpot_seconds: float | None = None
    inference_time_seconds: float | None = None
    request_time_seconds: float | None = None

    def __post_init__(self) -> None:
        _validate_metric_value("prompt_tokens", self.prompt_tokens, int)
        _validate_metric_value("generated_tokens", self.generated_tokens, int)
        _validate_metric_value("input_tokens", self.input_tokens, int)
        for name, value in (
            ("prompt_tokens_per_second", self.prompt_tokens_per_second),
            ("generation_tokens_per_second", self.generation_tokens_per_second),
            ("generation_time_seconds", self.generation_time_seconds),
            ("load_time_seconds", self.load_time_seconds),
            ("total_time_seconds", self.total_time_seconds),
            ("ttft_seconds", self.ttft_seconds),
            ("tpot_seconds", self.tpot_seconds),
            ("inference_time_seconds", self.inference_time_seconds),
            ("request_time_seconds", self.request_time_seconds),
        ):
            _validate_metric_value(name, value, (int, float))
        if not isinstance(self.source, RuntimeMetricSource):
            raise ValueError("source must be a RuntimeMetricSource")


def _validate_metric_value(
    name: str,
    value: int | float | None,
    expected_type: type | tuple[type, ...],
) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, expected_type):
        raise ValueError(f"{name} has an invalid type")
    if value < 0 or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"{name} must be finite and non-negative")


def validate_execution_request(request: ExecutionRequest) -> None:
    """Reject process-affecting request values outside the execution contract."""
    if not isinstance(request, ExecutionRequest):
        raise InvalidExecutionRequestError("Execution request has an invalid type")
    if not isinstance(request.artifact, ArtifactSpec):
        raise InvalidExecutionRequestError("Execution request artifact is invalid")
    if not isinstance(request.prompt, str) or not request.prompt.strip():
        raise InvalidExecutionRequestError("Execution request prompt must not be empty")
    try:
        validate_max_tokens(request.max_tokens)
    except ValueError as error:
        raise InvalidExecutionRequestError(str(error)) from error
    if request.target is not None:
        if (
            not isinstance(request.target, ExecutionTarget)
            or not isinstance(request.target.runtime, str)
            or not request.target.runtime
            or not isinstance(request.target.backend, str)
            or not request.target.backend
        ):
            raise InvalidExecutionRequestError("Execution request target is invalid")
    timeout = request.timeout_seconds
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise InvalidExecutionRequestError(
            "Execution request timeout must be finite and greater than zero"
        )


@dataclass(frozen=True)
class ExecutionErrorInfo:
    """Controlled error information returned by an execution."""

    code: ExecutionErrorCode
    message: str


@dataclass(frozen=True)
class ExecutionResult:
    """Result of a completed or failed one-shot execution."""

    success: bool
    exit_code: int | None
    stdout: str
    stderr: str
    error: ExecutionErrorInfo | None = None
    warnings: tuple[str, ...] = ()
    diagnostics: ExecutionDiagnostics | None = None
    runtime_metrics: RuntimeMetrics | None = None
    offload_evidence: GpuOffloadEvidence | None = None


@dataclass(frozen=True)
class ExecutableArtifact:
    """A final artifact validated for a future runner."""

    artifact: ArtifactSpec
    path: Path
    size_verified: bool
    checksum_verified: bool


class ArtifactExecutionPreflight:
    """Read-only validation of an artifact resolved through ModelStore."""

    def __init__(self, model_store: ModelStore) -> None:
        self.model_store = model_store
        self.inspector = ArtifactFilesystemInspector(model_store)

    def validate(self, artifact: ArtifactSpec) -> ExecutableArtifact:
        if artifact.is_split_gguf:
            raise ArtifactPreflightError(
                PreflightErrorCode.INVALID_ARTIFACT,
                "Split GGUF execution requires verified runtime evidence for the whole set",
            )
        inspection = self.inspector.inspect(artifact)

        errors = {
            ArtifactFilesystemState.CLEAN: (
                PreflightErrorCode.MISSING_ARTIFACT,
                "Final artifact does not exist",
            ),
            ArtifactFilesystemState.PARTIAL: (
                PreflightErrorCode.PARTIAL_ARTIFACT,
                "Partial artifact is not executable",
            ),
            ArtifactFilesystemState.INCONSISTENT: (
                PreflightErrorCode.INCONSISTENT_ARTIFACT,
                "Final and partial artifacts exist simultaneously",
            ),
        }
        if inspection.state in errors:
            code, message = errors[inspection.state]
            raise ArtifactPreflightError(code, message)

        root_fd = model_fd = artifact_fd = final_fd = None
        try:
            root_fd = self.model_store._open_root(create=False)
            model_fd = self.model_store._open_directory(
                root_fd,
                self.model_store._safe_model_id(artifact.model_id),
                create=False,
            )
            artifact_fd = self.model_store._open_directory(
                model_fd, artifact.artifact_id, create=False
            )
            filename = self.model_store._safe_filename(artifact.filename)
            mode = os.lstat(filename, dir_fd=artifact_fd).st_mode
            if stat.S_ISLNK(mode):
                raise ArtifactPreflightError(
                    PreflightErrorCode.UNSAFE_ARTIFACT,
                    "Final artifact is a symlink",
                )
            if not stat.S_ISREG(mode):
                raise ArtifactPreflightError(
                    PreflightErrorCode.INVALID_ARTIFACT,
                    "Final artifact is not a regular file",
                )
            protected = getattr(self.model_store, "protected_gguf", None)
            flags = os.O_RDONLY | os.O_NOFOLLOW
            if isinstance(protected, ProtectedGGUF):
                flags |= os.O_NONBLOCK
            final_fd = os.open(filename, flags, dir_fd=artifact_fd)
            file_info = os.fstat(final_fd)
            actual_size = file_info.st_size
            size_verified = artifact.size_bytes is not None
            if size_verified and actual_size != artifact.size_bytes:
                raise ArtifactPreflightError(
                    PreflightErrorCode.SIZE_MISMATCH,
                    "Final artifact size differs from ArtifactSpec",
                )
            if isinstance(protected, ProtectedGGUF):
                path = self.model_store._artifact_directory(artifact) / filename
                try:
                    protected.check_manifest(artifact)
                    protected.verify_fd(final_fd, path.absolute(), artifact.content_id)
                except VerityError:
                    raise ArtifactPreflightError(
                        PreflightErrorCode.CHECKSUM_MISMATCH, "fs-verity execution preflight rejected"
                    ) from None
                return ExecutableArtifact(artifact, path, size_verified, checksum_verified=True)
            # content_id is the local content identity; sha256 is an
            # independent declaration. Either can verify the observed bytes.
            identifiers_present = []
            if artifact.content_id is not None:
                identifiers_present.append('content_id')
            if artifact.sha256 is not None:
                identifiers_present.append('sha256')

            # Fail-closed: if no verifiable identifiers, reject
            if not identifiers_present:
                raise ArtifactPreflightError(
                    PreflightErrorCode.MISSING_INTEGRITY_IDENTIFIERS,
                    "No integrity identifiers (content_id nor sha256) present in artifact; "
                    "cannot verify integrity for execution",
                )

            # Compute SHA-256 of the file once
            digest = hashlib.sha256()
            bytes_read = 0
            with os.fdopen(final_fd, "rb") as stream:
                final_fd = None
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    bytes_read += len(chunk)
                    digest.update(chunk)
                after_read = os.fstat(stream.fileno())
            if (
                (file_info.st_dev, file_info.st_ino, file_info.st_mode,
                 file_info.st_nlink, file_info.st_size, file_info.st_mtime_ns,
                 file_info.st_ctime_ns)
                !=
                (after_read.st_dev, after_read.st_ino, after_read.st_mode,
                 after_read.st_nlink, after_read.st_size, after_read.st_mtime_ns,
                 after_read.st_ctime_ns)
                or bytes_read != file_info.st_size
            ):
                raise ArtifactPreflightError(
                    PreflightErrorCode.CHECKSUM_MISMATCH,
                    "Final artifact changed while its integrity was being verified",
                )
            digest_lower = digest.hexdigest().lower()

            content_id_ok = True
            sha256_ok = True
            error_messages = []
            is_openvino = artifact.backend == "openvino" or (
                artifact.format or ""
            ).strip().lower() in {"openvino", "openvino ir"}

            # Verify content_id if present
            if 'content_id' in identifiers_present:
                if is_openvino:
                    from .importing import _compute_content_id

                    try:
                        package_id = _compute_content_id(
                            self.model_store._artifact_directory(artifact),
                            exclude_paths=frozenset({"manifest.json"}),
                        )
                    except (OSError, UnsafePathError, ValueError) as error:
                        raise ArtifactPreflightError(
                            PreflightErrorCode.UNSAFE_ARTIFACT,
                            f"OpenVINO package could not be verified safely: {error}",
                        ) from error
                    content_id_ok = package_id.lower() == artifact.content_id.lower()
                else:
                    content_id_ok = digest_lower == artifact.content_id.lower()
                if not content_id_ok:
                    error_messages.append(
                        f"content_id {artifact.content_id} does not match "
                        + (
                            f"package identity {package_id}"
                            if is_openvino
                            else f"file SHA-256 {digest_lower}"
                        )
                    )

            # Verify sha256 if present
            if 'sha256' in identifiers_present:
                sha256_ok = digest_lower == artifact.sha256.lower()
                if not sha256_ok:
                    error_messages.append(
                        f"sha256 {artifact.sha256} does not match file SHA-256 {digest_lower}"
                    )

            if is_openvino:
                _verify_openvino_auxiliary_files(artifact, artifact_fd)

            # Reject if any verification fails
            if not content_id_ok or not sha256_ok:
                if not content_id_ok and not sha256_ok:
                    raise ArtifactPreflightError(
                        PreflightErrorCode.CHECKSUM_MISMATCH,
                        (
                            "Integrity verification failed: content_id mismatched "
                            "OpenVINO package and sha256 mismatched primary file"
                            if is_openvino
                            else "Integrity verification failed: both content_id and sha256 mismatched file"
                        ),
                    )
                elif not content_id_ok:
                    raise ArtifactPreflightError(
                        PreflightErrorCode.CHECKSUM_MISMATCH,
                        (
                            "Integrity verification failed: content_id mismatched "
                            "OpenVINO package identity"
                            if is_openvino
                            else "Integrity verification failed: content_id mismatched file "
                            "(SHA-256 computed from content differs)"
                        ),
                    )
                else:
                    raise ArtifactPreflightError(
                        PreflightErrorCode.CHECKSUM_MISMATCH,
                        f"Integrity verification failed: sha256 mismatched file (computed SHA-256 differs)",
                    )

            checksum_verified = True
            return ExecutableArtifact(
                artifact=artifact,
                path=self.model_store._artifact_directory(artifact) / filename,
                size_verified=size_verified,
                checksum_verified=checksum_verified,
            )
        except FileNotFoundError as error:
            raise ArtifactPreflightError(
                PreflightErrorCode.MISSING_ARTIFACT,
                "Artifact disappeared during preflight",
            ) from error
        finally:
            for fd in (final_fd, artifact_fd, model_fd, root_fd):
                if fd is not None:
                    os.close(fd)
