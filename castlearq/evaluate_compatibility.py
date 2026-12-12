# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License").

"""Application Use Case: Evaluate Model Compatibility.

Coordinates one compatibility evaluation per
``docs/application-use-case-evaluate-model-compatibility.md``:

    capability -> application policy -> model/artifact resolution
    + B9.14 -> IntegrationResult -> B9.15 -> Application Result

Stateless coordinator only: no translation, integration, knowledge
projection, reconciliation, evaluation, decision or execution.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._verity import ProtectedGGUF
from .admission import EvaluationAdmission
from .application_wiring import compose_and_integrate
from .compatibility_knowledge import KnowledgeRegistry, KnowledgeScope
from .evaluation_policy import EvaluationOrigin, EvaluationPolicyConfig
from .evaluation_composition import compose_evaluation
from .evaluation_pipeline import StrictEvaluation
from .gguf_evaluation import GGUEvaluationError, evaluate_gguf_artifact
from .gguf_reader import (
    GGUFArchitectureEvidence,
    GGUFReadError,
    read_architecture_evidence,
)
from .initial_knowledge import INITIAL_KNOWLEDGE_REGISTRY
from .model_catalog import get_catalog
from .model_store import ModelStore
from .models import ArtifactSpec, ModelSpec
from .observation_knowledge import IntegrationResult
from .resolver import ModelArtifactResolutionError, ModelArtifactResolver
from .runtime_artifact_evidence import RuntimeArtifactEvidence
from .runtime_backend_evidence import RuntimeBackendEvidence
from .runtime_artifact_observer import (
    GGUFLoadTarget,
    RuntimeArtifactObserver,
    RuntimeObservationError,
    VerifiedGGUFLoad,
)
from .resolver import ResolvedModelArtifact
from .runtime_devices import RuntimeDevice
from .runtimes import detect_llama_capability

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .runtime_identity import RuntimeIdentity

__all__ = [
    "EvaluateCompatibilityDependencies",
    "EvaluateModelCompatibilityResult",
    "evaluate_model_compatibility",
    "to_admission",
]


@dataclass(frozen=True)
class EvaluateCompatibilityDependencies:
    """Explicit injectable collaborators for the use case."""

    model_store: ModelStore | None = None
    models: tuple[ModelSpec, ...] | None = None
    capability: RuntimeIdentity | None = None
    registry: KnowledgeRegistry | None = None
    integrate_fn: Callable[[], IntegrationResult] | None = None
    evaluate_fn: Callable[..., StrictEvaluation] | None = None
    evidence_reader: Callable[[Path], GGUFArchitectureEvidence] | None = None
    runtime_artifact_evidence_producer: (
        Callable[..., RuntimeArtifactEvidence | VerifiedGGUFLoad | None] | None
    ) = None
    runtime_artifact_device: str | None = None
    runtime_device: RuntimeDevice | None = None
    runtime_backend_evidence: RuntimeBackendEvidence | None = None
    observe_runtime_artifact: bool = True
    # Internal orchestration may pass the already-resolved artifact so target
    # selection and strict evaluation are bound to one resolution.
    resolved_model_artifact: ResolvedModelArtifact | None = None


@dataclass(frozen=True)
class EvaluateModelCompatibilityResult:
    """Application-level outcome of one compatibility evaluation."""

    model_id: str
    artifact: ArtifactSpec | None
    runtime: str | None
    capability: RuntimeIdentity | None
    evaluation: StrictEvaluation | None
    integration: IntegrationResult | None
    status: str
    blocking_outcome: str | None
    # This typed origin is populated from ModelArtifactResolver, never from a
    # public request parameter. It scopes policy without asserting identity.
    origin: EvaluationOrigin = EvaluationOrigin.CATALOG
    runtime_artifact_evidence: RuntimeArtifactEvidence | None = None
    verified_load: VerifiedGGUFLoad | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.origin, EvaluationOrigin):
            raise ValueError("origin must be an EvaluationOrigin")

    @property
    def imported(self) -> bool:
        """Compatibility view for existing reports and API payloads."""
        return self.origin is EvaluationOrigin.LOCAL_IMPORT


def to_admission(
    result: EvaluateModelCompatibilityResult | None,
    *,
    policy: EvaluationPolicyConfig | None = None,
) -> EvaluationAdmission:
    """Return an admission through the authoritative policy decision path.

    This public compatibility wrapper intentionally contains no UNKNOWN
    tolerances. ``apply_policy_to_admission`` owns policy evaluation and mints
    the final admission from its decision.
    """
    from .evaluation_admission import apply_policy_to_admission

    return apply_policy_to_admission(result, policy=policy).admission


def _blocked(
    model_id: str,
    outcome: str,
    *,
    artifact: ArtifactSpec | None = None,
    runtime: str | None = None,
    capability: RuntimeIdentity | None = None,
    integration: IntegrationResult | None = None,
) -> EvaluateModelCompatibilityResult:
    return EvaluateModelCompatibilityResult(
        model_id=model_id,
        artifact=artifact,
        runtime=runtime,
        capability=capability,
        evaluation=None,
        integration=integration,
        status="blocked",
        blocking_outcome=outcome,
        origin=EvaluationOrigin.CATALOG,
    )


def _observe_runtime_artifact(
    deps: EvaluateCompatibilityDependencies,
    capability: RuntimeIdentity,
    artifact: ArtifactSpec,
    artifact_path: Path | None,
    backend: str | None,
    architecture_evidence: GGUFArchitectureEvidence,
) -> RuntimeArtifactEvidence | None:
    if not deps.observe_runtime_artifact:
        return None

    producer = deps.runtime_artifact_evidence_producer
    if producer is None:
        # The built-in observer uses the llama CLI contract, not HTTP.
        if getattr(capability, "is_server", False) is True:
            return None
        producer = RuntimeArtifactObserver().observe

    executable_path = getattr(capability, "executable_path", None)
    device = deps.runtime_artifact_device
    if device is None and backend is not None:
        device = getattr(capability, "backend_argument", lambda _: None)(backend)
    observation_arguments = dict(
        executable_path=executable_path,
        runtime_identity=executable_path or capability.name,
        runtime_version=getattr(capability, "version", None),
        artifact_path=artifact_path,
        artifact_reference=artifact.artifact_id,
        artifact_format=artifact.format,
        artifact_architecture=architecture_evidence.architecture_raw,
        device=device,
    )
    if deps.runtime_device is not None:
        observation_arguments["expected_device"] = deps.runtime_device
    return producer(**observation_arguments)


def _observe_gguf_load(
    deps: EvaluateCompatibilityDependencies,
    capability: RuntimeIdentity,
    target: GGUFLoadTarget,
) -> RuntimeArtifactEvidence | VerifiedGGUFLoad | None:
    if deps.runtime_artifact_evidence_producer is not None:
        return deps.runtime_artifact_evidence_producer(target=target)
    # The built-in observer uses the CLI protocol.
    if getattr(capability, "is_server", False) is True:
        return None
    if target.runtime_family != "llama.cpp" or target.backend not in ("cpu", "vulkan"):
        return None
    if target.backend == "vulkan" and (
        target.requested_device is None
        or target.requested_device.physical_identity is None
        or not target.requested_device.physical_identity.verified
    ):
        return None
    return RuntimeArtifactObserver().observe_verified_gguf(target)


def evaluate_model_compatibility(
    model_id: str,
    *,
    quantization: str | None = None,
    filename: str | None = None,
    backend: str | None = None,
    required_capabilities: tuple[str, ...] = (),
    scope: KnowledgeScope | None = None,
    dependencies: EvaluateCompatibilityDependencies | None = None,
) -> EvaluateModelCompatibilityResult:
    """Evaluate compatibility of one model/artifact with one runtime."""
    if dependencies is not None:
        deps = dependencies
    else:
        deps = EvaluateCompatibilityDependencies()
    if deps.capability is not None:
        capability = deps.capability
    else:
        capability = detect_llama_capability()
    # Application flow policy (spec 3.2/4): unavailable capability stops
    # the use case before B9.15. NOT a domain rule; B9.15 untouched here.
    if getattr(capability, "available", None) is False:
        reason = capability.reason or "unknown"
        return _blocked(
            model_id,
            "Runtime is not available: " + capability.name + ": " + reason,
            runtime=capability.name,
            capability=capability,
        )
    if deps.model_store is not None:
        store = deps.model_store
    else:
        store = ModelStore()
    if deps.models is not None:
        models = deps.models
    else:
        models = get_catalog()
    resolved = deps.resolved_model_artifact
    if resolved is None:
        resolver = ModelArtifactResolver(store, models=models)
        try:
            resolved = resolver.resolve(
                model_id, quantization=quantization, filename=filename
            )
        except ModelArtifactResolutionError as error:
            return _blocked(
                model_id,
                str(error),
                runtime=capability.name,
                capability=capability,
            )
    elif (
        model_id not in {resolved.model.model_id, resolved.artifact.model_id}
        or (filename is not None and filename != resolved.artifact.filename)
        or (
            quantization is not None
            and quantization != resolved.artifact.quantization
        )
    ):
        return _blocked(
            model_id,
            "Resolved artifact does not match the requested model selectors",
            runtime=capability.name,
            capability=capability,
        )
    if deps.registry is not None:
        registry = deps.registry
    else:
        registry = INITIAL_KNOWLEDGE_REGISTRY

    # --- B9-F2: integridad física y evaluación dinámica GGUF antes de B9.10 ---
    # Para artefactos GGUF, se verifica SHA-256 frente a content_id y se lee
    # la evidencia física de arquitectura mediante evaluate_gguf_artifact(),
    # antes de aplicar la política de admisión. Si la integridad no se verifica
    # (falta de content_id, hash incorrecto, archivo ausente o GGUF inválido),
    # se falla de forma cerrada sin llegar a aplicar B9.10.
    # Match the format comparison used by validate_admission_content_binding.
    # Keep the declared format on the artifact for the strict evaluation.
    is_gguf = (resolved.artifact.format or "").strip().lower() == "gguf"
    if is_gguf:
        protected = getattr(store, "protected_gguf", None)
        try:
            gguf_eval = evaluate_gguf_artifact(
                resolved,
                registry,
                capability,
                backend=backend,
                required_capabilities=tuple(required_capabilities),
                scope=scope,
                observe_artifact=partial(_observe_gguf_load, deps, capability)
                if deps.observe_runtime_artifact else None,
                runtime_artifact_device=deps.runtime_artifact_device,
                runtime_device=deps.runtime_device,
                runtime_backend_evidence=deps.runtime_backend_evidence,
                **({"protected": protected} if isinstance(protected, ProtectedGGUF) else {}),
            )
        except (GGUEvaluationError, RuntimeObservationError, OSError) as error:
            return _blocked(
                resolved.model.model_id,
                str(error),
                artifact=resolved.artifact,
                runtime=capability.name,
                capability=capability,
            )
        if not gguf_eval.integrity_verified:
            return _blocked(
                resolved.model.model_id,
                "Integrity verification failed: no content_id or hash mismatch",
                artifact=resolved.artifact,
                runtime=capability.name,
                capability=capability,
            )
        # Ruta GGUF completa: integración, evidencia y devolución anticipada.
        if deps.integrate_fn is not None:
            integrate_fn = deps.integrate_fn
        else:
            integrate_fn = compose_and_integrate
        try:
            integration = integrate_fn()
        except Exception as error:
            return _blocked(
                resolved.model.model_id,
                "Integration failed: " + str(error),
                artifact=resolved.artifact,
                runtime=capability.name,
                capability=capability,
            )
        if type(integration) is not IntegrationResult:
            return _blocked(
                resolved.model.model_id,
                "Integration did not return an IntegrationResult",
                artifact=resolved.artifact,
                runtime=capability.name,
                capability=capability,
            )
        return EvaluateModelCompatibilityResult(
            model_id=resolved.model.model_id,
            artifact=resolved.artifact,
            runtime=capability.name,
            capability=capability,
            evaluation=gguf_eval.evaluation,
            integration=integration,
            status="evaluated",
            blocking_outcome=None,
            origin=(
                EvaluationOrigin.LOCAL_IMPORT
                if resolved.imported
                else EvaluationOrigin.CATALOG
            ),
            runtime_artifact_evidence=gguf_eval.runtime_artifact_evidence,
            verified_load=gguf_eval.verified_load,
        )
    # Ruta no-GGUF: determinar integrate_fn y continuar con el flujo existente.
    if deps.integrate_fn is not None:
        integrate_fn = deps.integrate_fn
    else:
        integrate_fn = compose_and_integrate
    evidence_reader: Any = deps.evidence_reader
    if evidence_reader is None:
        evidence_reader = read_architecture_evidence
    artifact_path: Path | None = None
    try:
        artifact_path = store._artifact_directory(resolved.artifact) / resolved.artifact.filename
        architecture_evidence = evidence_reader(artifact_path)
    except AttributeError:
        architecture_evidence = GGUFArchitectureEvidence(architecture_raw=None)
    except GGUFReadError:
        raise
    # B9.99 findings resolution (B1): ordinary evaluation is read-only
    # w.r.t. the admitted-model store. GGUF architecture evidence is
    # consumed ephemerally by the strict chain below; durable observation
    # capture is an explicit operation (see admitted_commands.observe_command).
    # B9.79: produce ephemeral pre-admission runtime/artifact evidence at the
    # physical observation boundary, next to the GGUF architecture reader. The
    # observer is a separate read-only producer -- never the post-admission
    # runner -- and it returns UNKNOWN without running anything when no concrete
    # device/executable/artifact path was resolved, so absent context is never a
    # positive claim. A producer error propagates; it is never folded into a
    # NEGATIVE observation (B9.79 sections 4 and 7).
    # B9.79 opt-out: read-only callers (e.g. the ``compatibility`` command)
    # may forbid any physical runtime observation. When disabled the observer
    # is neither instantiated nor invoked; the evaluation receives ``None`` --
    # absence of evidence, never a positive claim.
    runtime_artifact_evidence = _observe_runtime_artifact(
        deps, capability, resolved.artifact, artifact_path, backend, architecture_evidence
    )
    try:
        integration = integrate_fn()
    except Exception as error:
        return _blocked(
            resolved.model.model_id,
            "Integration failed: " + str(error),
            artifact=resolved.artifact,
            runtime=capability.name,
            capability=capability,
        )
    if type(integration) is not IntegrationResult:
        return _blocked(
            resolved.model.model_id,
            "Integration did not return an IntegrationResult",
            artifact=resolved.artifact,
            runtime=capability.name,
            capability=capability,
        )
    evaluate_fn: Any = deps.evaluate_fn
    if evaluate_fn is None:
        evaluate_fn = compose_evaluation
    # B9.15 failures propagate: Application never hides them.
    evaluation = evaluate_fn(
        result=integration,
        registry=registry,
        spec=resolved.model,
        artifact=resolved.artifact,
        capability=capability,
        backend=backend,
        required_capabilities=tuple(required_capabilities),
        scope=scope,
        physical_evidence=architecture_evidence,
        runtime_artifact_evidence=runtime_artifact_evidence,
        runtime_backend_evidence=deps.runtime_backend_evidence,
    )
    return EvaluateModelCompatibilityResult(
        model_id=resolved.model.model_id,
        artifact=resolved.artifact,
        runtime=capability.name,
        capability=capability,
        evaluation=evaluation,
        integration=integration,
        status="evaluated",
        blocking_outcome=None,
        origin=(
            EvaluationOrigin.LOCAL_IMPORT
            if resolved.imported
            else EvaluationOrigin.CATALOG
        ),
        runtime_artifact_evidence=runtime_artifact_evidence,
    )
