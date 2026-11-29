# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License").

"""Application Use Case: Execute Model.

Thin, stateless coordinator of real execution, implementing the contract
ratified in ``docs/B9.19-execute-application-use-case-specification.md``
and finalized by the B9.78 legacy admission cutover ("
docs/roadmap-register-and-numbering-policy.md", "refactor: complete B9.78
legacy admission cutover"):

    input -> resolve -> fresh capability detection -> mandatory admission
      -> compatibility (selection recommendation only) -> artifact preflight
      -> target selection -> ExecutionRequest + validation -> ModelRunner
      -> ExecutionResult

The use case owns ordering and error mapping only: it implements no domain
rule, runs no subprocess, imports no CLI/HTTP or evaluation machinery, and
never builds an execution target itself (selection stays with
``RuntimeBackendSelector``). The runner is a ``ModelRunner`` abstraction,
injected at the composition root or created by the shared runner factory.
Nothing is cached between invocations: every call re-resolves and
re-validates, so an earlier evaluation is never trusted as an execution
authority. Admission is mandatory and deny-only (B9.78); an absent or
non-evaluated signal is a denial, never authorization (B9.19 section 7 was
advisory only and is superseded).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import os
import stat
from typing import Any, Callable
import weakref

from .admission import EvaluationAdmission
from .compatibility import (
    CompatibilityConfig,
    CompatibilityResult,
    assess_model,
)
from .execution import (
    ArtifactExecutionPreflight,
    ArtifactPreflightError,
    ExecutableArtifact,
    ExecutionRequest,
    ExecutionResult,
    validate_max_tokens,
    validate_execution_request,
)
from .execution_preparation import (
    AdmissionDeniedError,
    ExecutionPreparation,
    ExecutionPreparationDependencies,
    PreparationFailureError,
    resolve_execution_target,
    require_evaluation_admission,
    validate_admission_content_binding,
)
from .hardware import HardwareSnapshot, detect_hardware
from .model_catalog import get_catalog
from .model_store import ModelStore
from .models import ArtifactSpec, ModelSpec
from .resolver import ModelArtifactResolutionError, ModelArtifactResolver
from .runner_factory import (
    ExecutionRunner,
    RunnerFactoryError,
    create_runner,
)
from .runtime_artifact_observer import RuntimeObservationError, VerifiedGGUFLoad
from .runtimes import (
    BackendStatus,
    RuntimeCapability,
    RuntimeStatus,
    detect_backends,
    detect_llama_capability,
)
from .runtime_devices import PhysicalDeviceIdentity, RuntimeDevice
from .resolver import ResolvedModelArtifact
from .selection import RuntimeBackendSelector
from .selection import SelectionErrorCode

__all__ = [
    "DEFAULT_EXECUTION_TIMEOUT_SECONDS",
    "EvaluationAdmission",
    "ExecuteAdmissionDeniedError",
    "ExecuteModelDependencies",
    "ExecutePreparationError",
    "ExecutionDestinationError",
    "ExecutionDestinationErrorCode",
    "PreparedExecuteEvaluation",
    "ResolvedExecutionDestination",
    "execute_model",
    "resolve_execution_destination",
]

#: Default one-shot timeout, mirroring the legacy ``run_once`` default.
DEFAULT_EXECUTION_TIMEOUT_SECONDS = 600.0

# B9.78 removed ``_REJECTING_COMPATIBILITY``: the legacy INCOMPATIBLE/UNKNOWN
# outcomes no longer stop a run. Strict admission is the only admission gate.


class ExecutePreparationError(Exception):
    """Preparation failed; nothing was launched."""

    def __init__(self, message: str, warnings: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.message = message
        self.warnings = tuple(warnings)


class ExecuteAdmissionDeniedError(ExecutePreparationError):
    """The evaluation admission gate denied execution.

    Carries the structured information that originated the denial so HTTP
    handlers can classify the refusal without re-evaluating or re-probing.
    ``capability`` and ``admission`` are optional: call sites that do not have
    them (e.g. direct calls to ``_check_admission`` without a prior
    evaluation) leave them as ``None``.
    """

    def __init__(
        self,
        message: str,
        capability: RuntimeCapability | None = None,
        admission: EvaluationAdmission | None = None,
        warnings: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message, warnings=warnings)
        self.capability = capability
        self.admission = admission


class ExecutionDestinationErrorCode(str, Enum):
    """Stable categories for destination resolution failures."""

    UNAVAILABLE = "destination_unavailable"
    BACKEND_UNSUPPORTED = "backend_unsupported"
    MODEL_NOT_FOUND = "model_not_found"


class ExecutionDestinationError(ExecutePreparationError):
    """The runtime or requested target could not be resolved safely."""

    def __init__(
        self, code: str, message: str, warnings: tuple[str, ...] = ()
    ) -> None:
        super().__init__(message, warnings)
        self.code = code


SUPPORTED_EXECUTION_BACKENDS = ("CPU", "Vulkan", "SYCL")


def validate_execution_backend(value: object | None) -> str | None:
    """Validate an optional backend against the existing execution contract."""
    if value is None:
        return None
    if not isinstance(value, str) or value not in SUPPORTED_EXECUTION_BACKENDS:
        choices = ", ".join(SUPPORTED_EXECUTION_BACKENDS)
        raise ValueError(f"backend must be one of: {choices}")
    return value


def validate_execution_timeout(value: object | None) -> float | None:
    """Validate a positive finite timeout without changing the 600s default."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timeout must be a positive number")
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number")
    return timeout


@dataclass(frozen=True)
class ExecuteModelDependencies:
    """Explicit injectable collaborators for the use case.

    Every field is optional and defaults to an existing contract. A runner can
    be injected by the composition root or constructed for the selected target.
    """

    model_store: ModelStore | None = None
    models: tuple[ModelSpec, ...] | None = None
    capability_provider: Callable[[], RuntimeCapability] | None = None
    compatibility_provider: (
        Callable[[ModelSpec, RuntimeCapability], CompatibilityResult] | None
    ) = None
    preflight_factory: Callable[[ModelStore], Any] | None = None
    selector: Any | None = None
    runner: ExecutionRunner | None = None


@dataclass(frozen=True)
class ResolvedExecutionDestination:
    """One concrete runtime target shared by strict evaluation and execution."""

    requested_model_id: str
    quantization: str | None
    filename: str | None
    model: ModelSpec
    artifact: ArtifactSpec
    executable_artifact: ExecutableArtifact
    capability: RuntimeCapability
    preparation: ExecutionPreparation
    executable_fingerprint: tuple[int, int, int, int, int] | None

    @property
    def runtime(self) -> str:
        return self.preparation.target.runtime

    @property
    def executable_path(self) -> str:
        assert self.capability.executable_path is not None
        return self.capability.executable_path

    @property
    def backend(self) -> str:
        return self.preparation.target.backend

    @property
    def device(self) -> str | None:
        return self.preparation.target.requested_device_argument

    @property
    def runtime_device(self) -> RuntimeDevice | None:
        return self.preparation.target.runtime_device


@dataclass(frozen=True)
class PreparedExecuteEvaluation:
    """Evaluation, admission, and the exact destination evaluated."""

    destination: ResolvedExecutionDestination
    evaluation: Any
    admission: EvaluationAdmission
    policy_diagnostics: Any | None
    dependencies: ExecuteModelDependencies
    _provenance: _PreparedExecutionProvenance | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __copy__(self) -> PreparedExecuteEvaluation:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> PreparedExecuteEvaluation:
        memo[id(self)] = self
        return self


_PREPARED_EXECUTION_ISSUER = object()


@dataclass(frozen=True, slots=True, init=False)
class _PreparedExecutionProvenance:
    _prepared_ref: weakref.ReferenceType[PreparedExecuteEvaluation]
    destination: ResolvedExecutionDestination
    evaluation: Any
    admission: EvaluationAdmission
    dependencies: ExecuteModelDependencies

    def __init__(
        self,
        prepared: PreparedExecuteEvaluation,
        *,
        _issuer: object,
    ) -> None:
        if _issuer is not _PREPARED_EXECUTION_ISSUER:
            raise ValueError("prepared execution provenance is internal")
        object.__setattr__(self, "_prepared_ref", weakref.ref(prepared))
        object.__setattr__(self, "destination", prepared.destination)
        object.__setattr__(self, "evaluation", prepared.evaluation)
        object.__setattr__(self, "admission", prepared.admission)
        object.__setattr__(self, "dependencies", prepared.dependencies)

    def belongs_to(self, prepared: PreparedExecuteEvaluation) -> bool:
        return (
            self._prepared_ref() is prepared
            and self.destination is prepared.destination
            and self.evaluation is prepared.evaluation
            and self.admission is prepared.admission
            and self.dependencies is prepared.dependencies
        )


def _issue_prepared_execute_evaluation(
    *,
    destination: ResolvedExecutionDestination,
    evaluation: Any,
    admission: EvaluationAdmission,
    policy_diagnostics: Any | None,
    dependencies: ExecuteModelDependencies,
) -> PreparedExecuteEvaluation:
    """Mint a non-transferable package for one policy-evaluated destination."""
    prepared = PreparedExecuteEvaluation(
        destination=destination,
        evaluation=evaluation,
        admission=admission,
        policy_diagnostics=policy_diagnostics,
        dependencies=dependencies,
    )
    provenance = _PreparedExecutionProvenance(
        prepared, _issuer=_PREPARED_EXECUTION_ISSUER
    )
    object.__setattr__(prepared, "_provenance", provenance)
    return prepared


def _runtime_status(capability: RuntimeCapability) -> RuntimeStatus:
    """Runtime facts for the transitional legacy gate.

    Mirrors the pure helper the legacy pipeline uses to project one detected
    capability into the runtime list ``assess_model`` consumes.
    """
    return RuntimeStatus(
        "llama.cpp / llama.app",
        installed=capability.executable_path is not None,
        available=capability.available,
        gpu_backend_detected=False,
        supported_backends=capability.supported_backends,
    )


def _check_admission(admission: EvaluationAdmission | None) -> None:
    """Mandatory admission gate (B9.78 — legacy admission cutover).

    B9.19 section 7 made this advisory: ``None`` meant "no evaluation signal",
    so the legacy compatibility gate alone applied. That transitional rule is
    the rule B9.78 completes and replaces, so ``None`` is no longer a way
    through. Admission is now the sole authority for whether execution may
    proceed, and an absent signal is a denial, never authorization.

    The deny-only semantics are unchanged: the signal must be an ``evaluated``
    outcome whose verdict is in the admitting set. ``blocked`` never
    authorizes, and ``insufficient_evidence`` (or anything unknown) denies by
    default.
    """
    try:
        require_evaluation_admission(admission)
    except AdmissionDeniedError as error:
        raise ExecuteAdmissionDeniedError(
            error.message, admission=admission
        ) from error


def _fresh_capability(deps: ExecuteModelDependencies) -> RuntimeCapability:
    provider = deps.capability_provider or detect_llama_capability
    return provider()


def _invocable_capability(capability: RuntimeCapability) -> RuntimeCapability:
    if capability is None:
        raise ExecutePreparationError(
            "Runtime capability is not available for execution"
        )
    if capability.invocable is not True or not capability.executable_path:
        detail = capability.reason or "runtime is not invocable"
        raise ExecutePreparationError(
            "Runtime capability is not available for execution: " + detail
        )
    return capability


def _preflight(deps: ExecuteModelDependencies, store: ModelStore) -> Any:
    factory = deps.preflight_factory or ArtifactExecutionPreflight
    return factory(store)


def _selector(deps: ExecuteModelDependencies) -> Any:
    return deps.selector if deps.selector is not None else RuntimeBackendSelector()


def _detect_backends(detected_gpu_backends: set[str]) -> list[BackendStatus]:
    return detect_backends(detected_gpu_backends=detected_gpu_backends)


def _assess_compatibility(
    hardware: HardwareSnapshot,
    runtimes: list[RuntimeStatus],
    backends: list[BackendStatus],
    model: ModelSpec,
) -> CompatibilityResult:
    return assess_model(
        hardware,
        runtimes,
        backends,
        model,
        config=CompatibilityConfig(),
        # B9.66: imported artifacts with unknown model size proceed as MARGINAL;
        # catalog artifacts keep the existing blocking behavior.
        allow_unknown_memory=model.id is None,
    )


def _preparation_dependencies(
    deps: ExecuteModelDependencies,
) -> ExecutionPreparationDependencies:
    compatibility_provider = deps.compatibility_provider
    return ExecutionPreparationDependencies(
        hardware_provider=detect_hardware,
        runtime_status_provider=lambda capability: [_runtime_status(capability)],
        backend_provider=_detect_backends,
        compatibility_provider=_assess_compatibility,
        compatibility_result_provider=(
            (lambda model, capability: compatibility_provider(model, capability))
            if compatibility_provider
            else None
        ),
        preflight_factory=lambda store: _preflight(deps, store),
        selector_factory=lambda: _selector(deps),
    )


def _executable_fingerprint(capability: RuntimeCapability) -> tuple[int, int, int, int, int]:
    path = capability.executable_path
    if not path or not os.path.isabs(path):
        raise ExecutePreparationError("Runtime executable path must be absolute")
    try:
        info = os.lstat(path)
    except OSError as error:
        raise ExecutePreparationError(
            f"Runtime executable is unavailable: {error}"
        ) from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise ExecutePreparationError(
            "Runtime executable must be a regular non-symlink file"
        )
    if not os.access(path, os.X_OK):
        raise ExecutePreparationError("Runtime executable is not executable")
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def resolve_execution_destination(
    model_id: str,
    *,
    quantization: str | None = None,
    filename: str | None = None,
    artifact_id: str | None = None,
    content_id: str | None = None,
    backend_preference: str | None = None,
    requested_device_id: str | None = None,
    requested_physical_identity: PhysicalDeviceIdentity | None = None,
    verify_executable: bool = True,
    dependencies: ExecuteModelDependencies | None = None,
    resolved_model_artifact: ResolvedModelArtifact | None = None,
) -> ResolvedExecutionDestination:
    """Resolve one executable artifact and concrete destination before evaluation."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ExecutePreparationError("model_id must be a non-empty string")
    try:
        backend_preference = validate_execution_backend(backend_preference)
    except ValueError as error:
        raise ExecutionDestinationError(
            ExecutionDestinationErrorCode.BACKEND_UNSUPPORTED.value, str(error)
        ) from error

    deps = dependencies if dependencies is not None else ExecuteModelDependencies()
    store = deps.model_store if deps.model_store is not None else ModelStore()
    models = deps.models if deps.models is not None else get_catalog()
    resolved = resolved_model_artifact
    if resolved is None:
        resolver = ModelArtifactResolver(store, models=models)
        try:
            resolved = resolver.resolve(
                model_id,
                quantization=quantization,
                filename=filename,
                artifact_id=artifact_id,
                content_id=content_id,
            )
        except ModelArtifactResolutionError as error:
            raise ExecutionDestinationError(
                ExecutionDestinationErrorCode.MODEL_NOT_FOUND.value, str(error)
            ) from error
        except Exception as error:
            raise ExecutePreparationError(str(error)) from error
    else:
        # Validate the pre-resolved artifact against the request. When an
        # explicit artifact_id/content_id was used, the resolved artifact's
        # identifiers take precedence over filename/quantization selectors.
        if model_id not in {resolved.model.model_id, resolved.artifact.model_id}:
            raise ExecutePreparationError(
                "Resolved artifact does not match the requested model"
            )
        if artifact_id is not None and resolved.artifact.artifact_id != artifact_id:
            raise ExecutePreparationError(
                "Resolved artifact does not match the requested artifact_id"
            )
        if content_id is not None and resolved.artifact.content_id != content_id:
            raise ExecutePreparationError(
                "Resolved artifact does not match the requested content_id"
            )
        if (
            filename is not None
            and artifact_id is None
            and content_id is None
            and filename != resolved.artifact.filename
        ):
            raise ExecutePreparationError(
                "Resolved artifact does not match the requested filename"
            )
        if (
            quantization is not None
            and artifact_id is None
            and content_id is None
            and quantization != resolved.artifact.quantization
        ):
            raise ExecutePreparationError(
                "Resolved artifact does not match the requested quantization"
            )

    if resolved.imported and resolved.path is None:
        raise ExecutePreparationError(
            "Imported artifact has no verified managed path in the model store"
        )
    try:
        capability = _invocable_capability(_fresh_capability(deps))
    except ExecutePreparationError as error:
        raise ExecutionDestinationError(
            ExecutionDestinationErrorCode.UNAVAILABLE.value, error.message
        ) from error
    try:
        preparation = resolve_execution_target(
            resolved.model,
            resolved.artifact,
            capability,
            store,
            requested_backend=backend_preference,
            requested_device_id=requested_device_id,
            requested_physical_identity=requested_physical_identity,
            dependencies=_preparation_dependencies(deps),
        )
    except PreparationFailureError as error:
        code = (
            ExecutionDestinationErrorCode.BACKEND_UNSUPPORTED.value
            if error.failure_code == SelectionErrorCode.BACKEND_UNSUPPORTED.value
            else ExecutionDestinationErrorCode.UNAVAILABLE.value
        )
        raise ExecutionDestinationError(
            code,
            error.message,
            warnings=(
                *error.compatibility_warnings,
                *error.selection_warnings,
            ),
        ) from error

    target = preparation.target
    if backend_preference is not None and target.backend != backend_preference:
        raise ExecutionDestinationError(
            ExecutionDestinationErrorCode.BACKEND_UNSUPPORTED.value,
            "Requested backend is not the resolved destination: "
            f"requested={backend_preference!r} selected={target.backend!r}",
            warnings=(
                *preparation.compatibility_warnings,
                *preparation.selection_warnings,
            ),
        )
    if verify_executable and (
        not capability.supports_runtime_name(target.runtime)
        or target.backend not in capability.supported_backends
        or capability.backend_argument(
            target.backend,
            target.runtime_device.identifier if target.runtime_device is not None else None,
        )
        != target.requested_device_argument
        or target.requested_backend != target.backend
    ):
        raise ExecutionDestinationError(
            ExecutionDestinationErrorCode.UNAVAILABLE.value,
            "Resolved execution destination does not match runtime capabilities",
        )
    fingerprint = _executable_fingerprint(capability) if verify_executable else None
    return ResolvedExecutionDestination(
        requested_model_id=model_id,
        quantization=quantization,
        filename=filename,
        model=resolved.model,
        artifact=resolved.artifact,
        executable_artifact=preparation.executable_artifact,
        capability=capability,
        preparation=preparation,
        executable_fingerprint=fingerprint,
    )


def _require_runner(
    deps: ExecuteModelDependencies,
    capability: RuntimeCapability,
    preparation: ExecutionPreparation,
    *,
    require_capability_identity: bool = False,
) -> ExecutionRunner:
    try:
        runner = create_runner(
            capability,
            preparation.target,
            configured_runner=deps.runner,
        )
    except RunnerFactoryError as error:
        raise ExecutePreparationError(str(error)) from error
    if not isinstance(runner, ExecutionRunner):
        raise ExecutePreparationError(
            "ExecuteModel requires an ExecutionRunner implementation"
        )
    runner_capability = getattr(runner, "capability", None)
    if require_capability_identity and runner_capability is not capability:
        raise ExecutePreparationError(
            "Runner does not expose the exact runtime capability used by the "
            "evaluated destination"
        )
    return runner


def _validate_prepared_evaluation(
    prepared: PreparedExecuteEvaluation,
) -> None:
    """Verify that policy admission and strict evaluation match one target."""
    if type(prepared) is not PreparedExecuteEvaluation:
        raise ExecutePreparationError(
            "Prepared execution evaluation has an invalid type"
        )
    provenance = prepared._provenance
    if (
        type(provenance) is not _PreparedExecutionProvenance
        or not provenance.belongs_to(prepared)
    ):
        raise ExecutePreparationError(
            "Prepared execution was not issued by the evaluation flow"
        )
    destination = prepared.destination
    if destination.executable_fingerprint is None:
        raise ExecutePreparationError(
            "Prepared evaluation has no verified runtime executable"
        )
    result = prepared.evaluation
    strict = getattr(result, "evaluation", None)
    if (
        getattr(result, "status", None) != "evaluated"
        or strict is None
        or getattr(result, "artifact", None) != destination.artifact
        or getattr(result, "capability", None) is not destination.capability
    ):
        raise ExecutePreparationError(
            "Strict evaluation does not belong to the resolved destination"
        )
    context = getattr(strict, "context", None)
    runtime_knowledge = getattr(context, "runtime", None)
    expected_backend = destination.backend.lower()
    runtime_names = (
        destination.capability.name,
        *destination.capability.compatibility_names,
    )
    if (
        getattr(context, "backend", None) != expected_backend
        or getattr(runtime_knowledge, "name", None) not in runtime_names
    ):
        raise ExecutePreparationError(
            "Strict evaluation runtime/backend differs from the resolved "
            "destination"
        )
    evidence = getattr(result, "runtime_artifact_evidence", None)
    if (
        evidence is None
        or evidence.runtime_identity != destination.executable_path
        or evidence.runtime_version != destination.capability.version
        or evidence.artifact_reference != destination.artifact.artifact_id
        or evidence.artifact_format != destination.artifact.format
        or evidence.backend != destination.device
    ):
        raise ExecutePreparationError(
            "Runtime artifact observation does not match the resolved "
            "destination"
        )
    expected_device = destination.runtime_device
    if expected_device is not None:
        observed_device = evidence.selected_device
        if (
            observed_device is None
            or observed_device.identifier != expected_device.identifier
            or evidence.backend_initialized is not True
            or (
                expected_device.name is not None
                and observed_device.name != expected_device.name
            )
        ):
            raise ExecutePreparationError(
                "Observed Vulkan device does not match the resolved destination"
            )
        expected_identity = expected_device.physical_identity
        if expected_identity is not None and expected_identity.verified:
            actual_identity = observed_device.physical_identity
            if (
                actual_identity is None
                or not actual_identity.verified
                or not actual_identity.matches(expected_identity)
            ):
                raise ExecutePreparationError(
                    "Observed PCI identity does not match the resolved destination"
                )
        elif (
            expected_identity is not None
            and expected_identity.pci_bdf is not None
            and observed_device.physical_identity is not None
            and observed_device.physical_identity.pci_bdf
            != expected_identity.pci_bdf
        ):
            raise ExecutePreparationError(
                "Observed PCI address does not match the resolved destination"
            )
    required_identity = destination.preparation.target.required_physical_identity
    if required_identity is not None:
        observed_identity = (
            evidence.selected_device.physical_identity
            if evidence.selected_device is not None
            else None
        )
        if observed_identity is None or not observed_identity.matches(required_identity):
            raise ExecutePreparationError(
                "Observed PCI identity does not satisfy the requested physical device"
            )
    diagnostics = prepared.policy_diagnostics
    if diagnostics is not None and diagnostics.evaluation is not strict:
        raise ExecutePreparationError(
            "Policy decision does not refer to the prepared strict evaluation"
        )


def execute_model(
    model_id: str,
    prompt: str,
    *,
    quantization: str | None = None,
    filename: str | None = None,
    timeout_seconds: float | None = None,
    max_tokens: int | None = None,
    backend_preference: str | None = None,
    requested_device_id: str | None = None,
    requested_physical_identity: PhysicalDeviceIdentity | None = None,
    admission: EvaluationAdmission | None = None,
    destination: ResolvedExecutionDestination | None = None,
    prepared_evaluation: PreparedExecuteEvaluation | None = None,
    dependencies: ExecuteModelDependencies | None = None,
) -> ExecutionResult:
    """Execute one prompt for one resolved model artifact.

    Returns the runner's :class:`ExecutionResult` verbatim when preparation emits
    no warnings. Preparation warnings are prepended to runner warnings while all
    other runner result fields are preserved. Raises
    :class:`ExecutePreparationError` when nothing could be launched, and
    :class:`ExecuteAdmissionDeniedError` when the advisory admission gate
    denied execution.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ExecutePreparationError("model_id must be a non-empty string")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ExecutePreparationError("prompt must be a non-empty string")
    try:
        max_tokens = validate_max_tokens(max_tokens)
    except ValueError as error:
        raise ExecutePreparationError(str(error)) from error
    try:
        timeout_seconds = validate_execution_timeout(timeout_seconds)
        backend_preference = validate_execution_backend(backend_preference)
    except ValueError as error:
        raise ExecutePreparationError(str(error)) from error
    deps = dependencies if dependencies is not None else ExecuteModelDependencies()
    timeout = (
        DEFAULT_EXECUTION_TIMEOUT_SECONDS
        if timeout_seconds is None
        else timeout_seconds
    )
    if prepared_evaluation is not None:
        if type(prepared_evaluation) is not PreparedExecuteEvaluation:
            raise ExecutePreparationError(
                "Prepared execution evaluation has an invalid type"
            )
        if admission is not None and admission is not prepared_evaluation.admission:
            raise ExecutePreparationError(
                "Admission does not belong to the prepared evaluation"
            )
        if destination is not None and destination is not prepared_evaluation.destination:
            raise ExecutePreparationError(
                "Destination does not belong to the prepared evaluation"
            )
        admission = prepared_evaluation.admission
        destination = prepared_evaluation.destination
        # Dependency object identity ensures a composed runner/capability
        # cannot be swapped after evaluation.
        if prepared_evaluation.dependencies is not deps:
            raise ExecutePreparationError(
                "Execution dependencies differ from the prepared evaluation"
            )
    try:
        require_evaluation_admission(admission)
    except AdmissionDeniedError as error:
        raise ExecuteAdmissionDeniedError(error.message) from error
    if prepared_evaluation is not None:
        _validate_prepared_evaluation(prepared_evaluation)
    if destination is None:
        destination = resolve_execution_destination(
            model_id,
            quantization=quantization,
            filename=filename,
            backend_preference=backend_preference,
            requested_device_id=requested_device_id,
            requested_physical_identity=requested_physical_identity,
            verify_executable=False,
            dependencies=deps,
        )
    elif (
        destination.requested_model_id != model_id
        or (quantization is not None and destination.quantization != quantization)
        or (filename is not None and destination.filename != filename)
    ):
        raise ExecutePreparationError(
            "Resolved destination does not belong to this model request"
        )
    if backend_preference is not None and destination.backend != backend_preference:
        raise ExecutePreparationError(
            "Requested backend differs from the evaluated destination: "
            f"requested={backend_preference!r} selected={destination.backend!r}"
        )
    if requested_device_id is not None and (
        destination.runtime_device is None
        or destination.runtime_device.identifier != requested_device_id
    ):
        raise ExecutePreparationError(
            "Requested Vulkan device differs from the evaluated destination"
        )
    required_identity = (
        requested_physical_identity
        or destination.preparation.target.required_physical_identity
    )
    if (
        requested_physical_identity is not None
        and destination.preparation.target.required_physical_identity
        != requested_physical_identity
    ):
        raise ExecutePreparationError(
            "Requested physical identity differs from the evaluated destination"
        )
    if required_identity is not None:
        if prepared_evaluation is not None:
            evidence = prepared_evaluation.evaluation.runtime_artifact_evidence
            actual_identity = (
                evidence.selected_device.physical_identity
                if evidence is not None and evidence.selected_device is not None
                else None
            )
        else:
            actual_identity = (
                destination.runtime_device.physical_identity
                if destination.runtime_device is not None
                else None
            )
        if actual_identity is None or not actual_identity.matches(required_identity):
            raise ExecutePreparationError(
                "Requested physical device identity is not verified by the evaluated destination"
            )

    # B9-F5: bind the admission to the concrete artifact content so a GGUF
    # admission cannot be reused with a different artifact, even when the
    # other artifact has its own valid hash.
    validate_admission_content_binding(admission, destination.artifact)

    if prepared_evaluation is not None:
        store = deps.model_store if deps.model_store is not None else ModelStore()
        try:
            current_artifact = _preflight(deps, store).validate(destination.artifact)
        except ArtifactPreflightError as error:
            raise ExecutePreparationError(error.message) from error
        if current_artifact != destination.executable_artifact:
            raise ExecutePreparationError(
                "Artifact preflight differs from the destination used for evaluation"
            )
        current_fingerprint = _executable_fingerprint(destination.capability)
        if current_fingerprint != destination.executable_fingerprint:
            raise ExecutePreparationError(
                "Runtime executable changed after destination evaluation"
            )

    preparation = destination.preparation
    executable_artifact = destination.executable_artifact
    target = preparation.target
    capability = destination.capability
    warnings = (
        *preparation.compatibility_warnings,
        *preparation.selection_warnings,
    )

    request = ExecutionRequest(
        destination.artifact,
        prompt,
        target=target,
        timeout_seconds=timeout,
        max_tokens=max_tokens,
    )
    try:
        validate_execution_request(request)
    except Exception as error:
        raise ExecutePreparationError(str(error), warnings=warnings) from error

    runner = _require_runner(
        deps,
        capability,
        preparation,
        require_capability_identity=prepared_evaluation is not None,
    )
    if capability.is_server:
        evaluation = prepared_evaluation.evaluation if prepared_evaluation is not None else None
        receipt = getattr(evaluation, "verified_load", None)
        if type(receipt) is not VerifiedGGUFLoad:
            raise ExecutePreparationError("Execution requires the server observed during evaluation")
        try:
            evidence = receipt.evidence_for(receipt.target)
        except (RuntimeObservationError, OSError) as error:
            raise ExecutePreparationError(str(error)) from error
        if evidence is not evaluation.runtime_artifact_evidence:
            raise ExecutePreparationError("Observed server evidence does not match the prepared evaluation")
        try:
            result = runner.run_observed_server(executable_artifact, target, request, receipt)
        except RuntimeObservationError as error:
            raise ExecutePreparationError(str(error)) from error
    else:
        result = runner.run(executable_artifact, target, request)
    if not warnings:
        return result
    return ExecutionResult(
        success=result.success,
        exit_code=result.exit_code,
        stdout=result.stdout,
        stderr=result.stderr,
        error=result.error,
        warnings=(*warnings, *result.warnings),
        diagnostics=result.diagnostics,
        runtime_metrics=result.runtime_metrics,
        offload_evidence=result.offload_evidence,
    )
