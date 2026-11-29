# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License").

"""Application coordinator for resolving, evaluating, and admitting one run.

This boundary carries one preselected destination through physical artifact
observation and the policy decision. The execution use case remains unaware of
the evaluation implementation and receives the resulting immutable package.
"""

from __future__ import annotations

from collections.abc import Callable

from .evaluation_admission import apply_policy_to_admission
from .evaluate_compatibility import (
    EvaluateCompatibilityDependencies,
    evaluate_model_compatibility,
)
from .execution import ExecutionTarget
from .execute_model import (
    ExecuteAdmissionDeniedError,
    ExecuteModelDependencies,
    ExecutePreparationError,
    PreparedExecuteEvaluation,
    _issue_prepared_execute_evaluation,
    resolve_execution_destination,
)
from .execution_preparation import AdmissionDeniedError, require_evaluation_admission
from .model_catalog import get_catalog
from .model_store import ModelStore
from .runtime_artifact_observer import VerifiedGGUFLoad
from .runtime_devices import PhysicalDeviceIdentity
from .runtime_backend_evidence import RuntimeBackendEvidence
from .resolver import ResolvedModelArtifact

__all__ = ["prepare_execute_evaluation"]


def prepare_execute_evaluation(
    model_id: str,
    *,
    quantization: str | None = None,
    filename: str | None = None,
    backend_preference: str | None = None,
    requested_device_id: str | None = None,
    requested_physical_identity: PhysicalDeviceIdentity | None = None,
    dependencies: ExecuteModelDependencies | None = None,
    resolved_model_artifact: ResolvedModelArtifact | None = None,
    observed_load_producer: Callable[..., VerifiedGGUFLoad] | None = None,
) -> PreparedExecuteEvaluation:
    """Evaluate compatibility, admit, then resolve and prepare one destination."""
    deps = dependencies if dependencies is not None else ExecuteModelDependencies()

    store = deps.model_store if deps.model_store is not None else ModelStore()
    models = deps.models if deps.models is not None else get_catalog()
    capability = (
        deps.capability_provider()
        if observed_load_producer is not None and deps.capability_provider is not None
        else None
    )
    backend_evidence = None
    if observed_load_producer is not None and backend_preference == "Vulkan":
        device = next(
            (listed for listed in capability.devices if listed.identifier == requested_device_id),
            None,
        ) if capability is not None else None
        if (
            device is None or requested_physical_identity is None
            or device.physical_identity is None or not device.physical_identity.matches(requested_physical_identity)
        ):
            raise ExecutePreparationError("Observed Vulkan requires a selected device with verified PCI identity")
        backend_evidence = RuntimeBackendEvidence.from_target(
            capability, ExecutionTarget(
                runtime=capability.name, backend="Vulkan", requested_backend="Vulkan",
                requested_device_argument=device.identifier, runtime_device=device,
                required_physical_identity=requested_physical_identity,
            ),
        )

    # 1. Evaluar compatibilidad primero (Alternativa B).
    evaluation = evaluate_model_compatibility(
        model_id,
        quantization=quantization,
        filename=filename,
        backend=backend_preference,
        dependencies=EvaluateCompatibilityDependencies(
            model_store=store,
            models=models,
            capability=capability,
            runtime_backend_evidence=backend_evidence,
            runtime_artifact_evidence_producer=observed_load_producer,
            resolved_model_artifact=resolved_model_artifact,
        ),
    )

    # 2. Aplicar políticas y construir la admisión.
    outcome = apply_policy_to_admission(evaluation)
    admission = outcome.admission

    # 3. Validar la admisión (puerta fail-closed) ANTES de resolver el destino.
    try:
        require_evaluation_admission(admission)
    except AdmissionDeniedError as error:
        raise ExecuteAdmissionDeniedError(
            error.message,
            capability=evaluation.capability,
            admission=admission,
        ) from error

    # 4. Resolver el destino DESPUÉS de superar la admisión, reusando la
    #    capacidad detectada durante la evaluación.
    destination = resolve_execution_destination(
        model_id,
        quantization=quantization,
        filename=filename,
        backend_preference=backend_preference,
        requested_device_id=requested_device_id,
        requested_physical_identity=requested_physical_identity,
        verify_executable=True,
        dependencies=ExecuteModelDependencies(
            model_store=deps.model_store,
            models=deps.models,
            capability_provider=lambda: evaluation.capability,
            compatibility_provider=deps.compatibility_provider,
            preflight_factory=deps.preflight_factory,
            selector=deps.selector,
            runner=deps.runner,
        ),
        resolved_model_artifact=resolved_model_artifact,
    )

    # 5. Validaciones cruzadas entre evaluación y destino resuelto.
    if evaluation.artifact != destination.artifact:
        raise ExecutePreparationError(
            "Evaluated artifact does not match the resolved destination"
        )
    if evaluation.capability is not destination.capability:
        raise ExecutePreparationError(
            "Evaluation did not use the resolved runtime capability"
        )

    # Evidencia de backend: solo comparar si la evaluación la produjo.
    evaluation_backend_evidence = evaluation.evaluation.context.runtime_backend_evidence
    if evaluation_backend_evidence is not None:
        expected_backend_evidence = (
            RuntimeBackendEvidence.from_target(
                destination.capability, destination.preparation.target
            )
            if destination.backend in ("CPU", "Vulkan")
            else None
        )
        if evaluation_backend_evidence != expected_backend_evidence:
            raise ExecutePreparationError(
                "Evaluation did not use backend evidence bound to the resolved destination"
            )

    # Identidad física del dispositivo.
    required_identity = destination.preparation.target.required_physical_identity
    if required_identity is not None:
        observed_device = (
            evaluation.runtime_artifact_evidence.selected_device
            if evaluation.runtime_artifact_evidence is not None
            else None
        )
        observed_identity = (
            observed_device.physical_identity
            if observed_device is not None
            else None
        )
        if observed_identity is None or not observed_identity.matches(required_identity):
            raise ExecutePreparationError(
                "Requested physical device identity could not be verified during runtime observation"
            )

    # 6. Emitir el paquete de preparación.
    return _issue_prepared_execute_evaluation(
        destination=destination,
        evaluation=evaluation,
        admission=admission,
        policy_diagnostics=outcome.policy_diagnostics,
        dependencies=deps,
    )
