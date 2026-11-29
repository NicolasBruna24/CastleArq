# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Neutral shared preparation for execution paths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .admission import EvaluationAdmission, _AdmissionProvenance
from .compatibility import (
    CompatibilityConfig,
    CompatibilityResult,
    assess_model,
)
from .execution import (
    ArtifactExecutionPreflight,
    ArtifactPreflightError,
    ExecutableArtifact,
    ExecutionTarget,
)
from .hardware import HardwareSnapshot, detect_hardware
from .model_store import ModelStore
from .models import ArtifactSpec, ModelSpec
from .runtime_devices import PhysicalDeviceIdentity
from .runtimes import (
    BackendStatus,
    RuntimeCapability,
    RuntimeStatus,
    detect_backends,
)
from .selection import RuntimeBackendSelector, RuntimeSelectionError

__all__ = [
    "AdmissionDeniedError",
    "ExecutionPreparation",
    "ExecutionPreparationDependencies",
    "PreparationFailureError",
    "detect_runtime_statuses",
    "prepare_execution",
    "require_evaluation_admission",
    "validate_admission_content_binding",
]


@dataclass(frozen=True)
class ExecutionPreparation:
    """Validated inputs shared by one-shot run and interactive chat."""

    executable_artifact: ExecutableArtifact
    target: ExecutionTarget
    compatibility_warnings: tuple[str, ...]
    selection_warnings: tuple[str, ...]


class AdmissionDeniedError(Exception):
    """The evaluation admission gate denied execution."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class PreparationFailureError(Exception):
    """Compatibility, preflight, or target selection prevented preparation."""

    def __init__(
        self,
        message: str,
        compatibility_warnings: tuple[str, ...] = (),
        selection_warnings: tuple[str, ...] = (),
        failure_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.compatibility_warnings = compatibility_warnings
        self.selection_warnings = selection_warnings
        self.failure_code = failure_code


def detect_runtime_statuses(
    capability: RuntimeCapability,
) -> list[RuntimeStatus]:
    """Project a detected capability into the runtime status consumed by policy."""
    return [
        RuntimeStatus(
            "llama.cpp / llama.app",
            installed=capability.executable_path is not None,
            available=capability.available,
            gpu_backend_detected=False,
            supported_backends=capability.supported_backends,
        )
    ]


def _detect_backends(detected_gpu_backends: set[str]) -> list[BackendStatus]:
    return detect_backends(detected_gpu_backends=detected_gpu_backends)


def _assess_compatibility(
    hardware: HardwareSnapshot,
    runtimes: list[RuntimeStatus],
    backends: list[BackendStatus],
    model: ModelSpec,
) -> CompatibilityResult:
    return assess_model(
        hardware, runtimes, backends, model, config=CompatibilityConfig()
    )


@dataclass(frozen=True)
class ExecutionPreparationDependencies:
    """Typed providers used by :func:`prepare_execution`."""

    hardware_provider: Callable[[], HardwareSnapshot] = detect_hardware
    runtime_status_provider: (
        Callable[[RuntimeCapability], list[RuntimeStatus]]
    ) = detect_runtime_statuses
    backend_provider: Callable[[set[str]], list[BackendStatus]] = _detect_backends
    compatibility_provider: Callable[
        [
            HardwareSnapshot,
            list[RuntimeStatus],
            list[BackendStatus],
            ModelSpec,
        ],
        CompatibilityResult,
    ] = _assess_compatibility
    compatibility_result_provider: (
        Callable[[ModelSpec, RuntimeCapability], CompatibilityResult] | None
    ) = None
    preflight_factory: Callable[
        [ModelStore], ArtifactExecutionPreflight
    ] = ArtifactExecutionPreflight
    selector_factory: Callable[[], RuntimeBackendSelector] = RuntimeBackendSelector


def require_evaluation_admission(
    admission: EvaluationAdmission | None,
) -> None:
    """Reject missing, incomplete, or non-admitting evaluation signals."""
    if admission is None:
        raise AdmissionDeniedError(
            "Execution denied: no evaluation admission was supplied; "
            "deny-by-default applies"
        )
    provenance = (
        admission._admission_provenance if type(admission) is EvaluationAdmission else None
    )
    if (
        type(provenance) is not _AdmissionProvenance
        or not provenance.belongs_to(admission)
    ):
        raise AdmissionDeniedError(
            "Execution denied: admission was not issued by the authorized "
            "evaluation flow; deny-by-default applies"
        )
    if (
        type(admission.status) is not type(provenance.status)
        or admission.status != provenance.status
        or type(admission.verdict) is not type(provenance.verdict)
        or admission.verdict != provenance.verdict
        or type(admission.content_id) is not type(provenance.content_id)
        or admission.content_id != provenance.content_id
    ):
        raise AdmissionDeniedError(
            "Execution denied: admission fields do not match the issued "
            "evaluation decision; deny-by-default applies"
        )
    if admission.status != "evaluated":
        raise AdmissionDeniedError(
            "Execution denied: evaluation did not produce an evaluated "
            f"outcome (status={admission.status!r})"
        )
    if admission.verdict not in ("compatible", "compatible_with_conditions"):
        raise AdmissionDeniedError(
            "Execution denied by evaluation admission; deny-by-default applies "
            f"(verdict={admission.verdict or 'missing'!r})"
        )


def validate_admission_content_binding(
    admission: EvaluationAdmission | None,
    artifact: ArtifactSpec | None,
) -> None:
    """Verify that an admission is bound to the concrete artifact content.

    For GGUF artifacts, an admission must carry a ``content_id`` that matches
    the artifact's ``content_id``. This prevents reusing an admission issued
    for one artifact with a different artifact, even if the other artifact has
    its own valid hash.

    Rules:
    - ``admission.content_id is not None`` and ``artifact.content_id is not None``:
      they must be equal (for GGUF), else the admission is for different content.
    - ``admission.content_id is not None`` and ``artifact.content_id is None``:
      the admission was issued for specific content but the artifact has none;
      binding cannot be verified → deny.
    - ``admission.content_id is None`` and the artifact is GGUF:
      the admission carries no content binding for GGUF → deny.
    - Non-GGUF artifacts: content_id mismatch is not a binding violation
      (existing behavior preserved).
    """
    if admission is None or artifact is None:
        return

    admission_content_id = admission.content_id
    artifact_content_id = getattr(artifact, "content_id", None)
    artifact_format = (getattr(artifact, "format", None) or "").strip().lower()
    is_gguf = artifact_format == "gguf"
    artifact_backend = getattr(artifact, "backend", None)

    if artifact_backend == "gguf" and not is_gguf:
        raise AdmissionDeniedError(
            "GGUF backend requires GGUF format to verify artifact content"
        )

    if admission_content_id is not None:
        if artifact_content_id is None:
            raise AdmissionDeniedError(
                "Admission is bound to content_id "
                f"{admission_content_id!r} but the artifact declares no "
                "content_id: content binding cannot be verified"
            )
        if is_gguf:
            # Consistency check: backend must be "gguf" when format declares
            # GGUF. backend is the execution engine, format is the physical
            # identity. If they disagree, fail closed.
            if artifact_backend is None:
                # backend=None means "unspecified execution engine".
                # A GGUF artifact with no execution backend cannot be
                # physically evaluated, so fail closed.
                raise AdmissionDeniedError(
                    "GGUF content identity declared but backend is unspecified: "
                    "cannot verify artifact content"
                )
            if artifact_backend != "gguf":
                raise AdmissionDeniedError(
                    "GGUF format declared but backend is not 'gguf': "
                    f"backend={artifact_backend!r}, format={artifact_format!r}; "
                    "content binding cannot be verified"
                )
            # Verificar que el content_id del admission coincide con el del
            # artefacto, ya que el formato es GGUF.
            if admission_content_id.lower() != artifact_content_id.lower():
                raise AdmissionDeniedError(
                    "Admission content_id does not match the artifact content_id: "
                    f"admission={admission_content_id!r}, artifact={artifact_content_id!r}"
                )
    elif is_gguf:
        raise AdmissionDeniedError(
            "Admission carries no content_id binding for a GGUF artifact: "
            "content binding cannot be verified"
        )


def prepare_execution(
    model: ModelSpec,
    artifact: ArtifactSpec,
    capability: RuntimeCapability,
    model_store: ModelStore,
    *,
    admission: EvaluationAdmission | None = None,
    requested_backend: str | None = None,
    requested_device_id: str | None = None,
    requested_physical_identity: PhysicalDeviceIdentity | None = None,
    dependencies: ExecutionPreparationDependencies | None = None,
) -> ExecutionPreparation:
    """Admit and prepare an artifact without launching a runtime process."""
    require_evaluation_admission(admission)
    return resolve_execution_target(
        model,
        artifact,
        capability,
        model_store,
        requested_backend=requested_backend,
        requested_device_id=requested_device_id,
        requested_physical_identity=requested_physical_identity,
        dependencies=dependencies,
    )


def resolve_execution_target(
    model: ModelSpec,
    artifact: ArtifactSpec,
    capability: RuntimeCapability,
    model_store: ModelStore,
    *,
    requested_backend: str | None = None,
    requested_device_id: str | None = None,
    requested_physical_identity: PhysicalDeviceIdentity | None = None,
    dependencies: ExecutionPreparationDependencies | None = None,
) -> ExecutionPreparation:
    """Resolve and preflight one target without issuing or requiring admission.

    This is safe before the strict evaluation: it detects/selects a target but
    never launches a runtime process. Callers that execute must pass this same
    preparation through evaluation and into the runner.
    """
    deps = (
        dependencies
        if dependencies is not None
        else ExecutionPreparationDependencies()
    )

    if deps.compatibility_result_provider is None:
        hardware = deps.hardware_provider()
        runtimes = deps.runtime_status_provider(capability)
        detected_gpu_backends = {
            backend for gpu in hardware.gpus for backend in gpu.backends
        }
        backends = deps.backend_provider(detected_gpu_backends)
        compatibility = deps.compatibility_provider(
            hardware, runtimes, backends, model
        )
    else:
        compatibility = deps.compatibility_result_provider(model, capability)

    preflight = deps.preflight_factory(model_store)
    try:
        executable_artifact = preflight.validate(artifact)
    except ArtifactPreflightError as error:
        raise PreparationFailureError(
            error.message, compatibility_warnings=compatibility.warnings
        ) from error

    selector = deps.selector_factory()
    try:
        if requested_backend is None and requested_device_id is None and requested_physical_identity is None:
            selection = selector.select(
                compatibility, capability, executable_artifact
            )
        else:
            selection_options = {}
            if requested_backend is not None:
                selection_options["requested_backend"] = requested_backend
            if requested_device_id is not None:
                selection_options["requested_device_id"] = requested_device_id
            if requested_physical_identity is not None:
                selection_options["requested_physical_identity"] = requested_physical_identity
            selection = selector.select(
                compatibility,
                capability,
                executable_artifact,
                **selection_options,
            )
    except RuntimeSelectionError as error:
        raise PreparationFailureError(
            error.message,
            compatibility_warnings=compatibility.warnings,
            failure_code=error.code.value,
        ) from error

    return ExecutionPreparation(
        executable_artifact=executable_artifact,
        target=selection.target,
        compatibility_warnings=compatibility.warnings,
        selection_warnings=selection.warnings,
    )
