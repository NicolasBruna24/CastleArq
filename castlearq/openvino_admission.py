"""Decisión y admisión OpenVINO independiente de GGUF.

Reutiliza las garantías transversales de CastleArq:

* ``EvaluationPolicyConfig`` (configuración congelada).
* ``EvaluationAdmission`` (con sello de procedencia).
* ``_issue_evaluation_admission()`` (emisión de admisión con sello).
* ``require_evaluation_admission()`` (puerta fail-closed).

No utiliza ``decide()`` de B9.10 ni construye un ``StrictEvaluation``
artificial. Implementa una decisión OpenVINO pura con precedencia coherente
con B9.10 sobre los checks específicos de OpenVINO.

Reglas compartidas con B9.10 (precedencia):

1. Conflicto o fallo explícito  -> DENY
2. Evidencia insuficiente        -> ESCALATE
3. Todos los requisitos satisfechos -> ALLOW

La admisión nace vinculada a la identidad de contenido del artefacto
evaluado. No existe una ruta pública para combinar una admisión existente
con una identidad diferente. El sello de identidad OpenVINO se emite
únicamente dentro de esta función, en el mismo paso en que se emite la
admisión transversal.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from castlearq.admission import EvaluationAdmission, _issue_evaluation_admission
from castlearq.evaluation_policy import EvaluationPolicyConfig
from castlearq.execution_preparation import require_evaluation_admission
from castlearq.openvino_compatibility import (
    ArtifactObservation,
    OpenVINOCompatibilityResult,
)
from castlearq.openvino_admission_linkage import (
    OpenVINOAdmission,
    OpenVINOAdmissionProvenance,
    OpenVINODecision,
    _issue_openvino_admission_provenance,
    _identity_digest,
)
from castlearq.openvino_resolution import OpenVINOArtifactIdentity


# Stable policy reason codes for OpenVINO decisions.
REASON_OPENVINO_COMPATIBLE_PASS = "OPENVINO_COMPATIBLE_PASS"
REASON_OPENVINO_UNSUPPORTED_CHECK = "OPENVINO_UNSUPPORTED_CHECK"
REASON_OPENVINO_INSUFFICIENT_EVIDENCE = "OPENVINO_INSUFFICIENT_EVIDENCE"
REASON_OPENVINO_BLOCKED_BY_CONFLICT = "OPENVINO_BLOCKED_BY_CONFLICT"


_EMPTY_IDENTITY = OpenVINOArtifactIdentity(
    model_id="",
    artifact_id="",
    content_id=None,
    sha256=None,
    format="Unknown",
    backend="openvino",
    filename="",
    manifest_path=Path(""),
    artifact_path=Path(""),
    files=(),
    file_checksums={},
    content_fingerprint=None,
)


def decide_openvino(
    result: OpenVINOCompatibilityResult,
    policy: EvaluationPolicyConfig | None = None,
) -> OpenVINODecision:
    """Decisión pura para compatibilidad OpenVINO.

    Aplica una precedencia coherente con B9.10 sobre los checks específicos
    de OpenVINO:

        1. Conflicto o fallo explícito  -> DENY
        2. Evidencia insuficiente        -> ESCALATE
        3. Todos los requisitos satisfechos -> ALLOW

    No construye ``StrictEvaluation`` ni llama a ``decide()`` de B9.10.
    """
    if policy is None:
        policy = EvaluationPolicyConfig()

    reasons: list[str] = []

    # 1. Explicit failure or conflict -> DENY.
    if result.status != "evaluated":
        reasons.append(
            REASON_OPENVINO_BLOCKED_BY_CONFLICT
            if result.blocking_outcome
            and "ambiguous" in str(result.blocking_outcome).lower()
            else REASON_OPENVINO_UNSUPPORTED_CHECK
        )
        return OpenVINODecision(
            verdict="deny",
            reasons=tuple(reasons),
            policy_id=policy.policy_id,
        )

    # Individual failed conditions -> DENY.
    if not result.integrity_verified:
        reasons.append(REASON_OPENVINO_UNSUPPORTED_CHECK)
        return OpenVINODecision(
            verdict="deny",
            reasons=tuple(reasons),
            policy_id=policy.policy_id,
        )

    if not result.format_compatible:
        reasons.append(REASON_OPENVINO_UNSUPPORTED_CHECK)
        return OpenVINODecision(
            verdict="deny",
            reasons=tuple(reasons),
            policy_id=policy.policy_id,
        )

    if not result.device_available:
        reasons.append(REASON_OPENVINO_UNSUPPORTED_CHECK)
        return OpenVINODecision(
            verdict="deny",
            reasons=tuple(reasons),
            policy_id=policy.policy_id,
        )

    # 2. Insufficient evidence -> ESCALATE.
    if (
        result.artifact_evidence is None
        or result.artifact_evidence.observation is not ArtifactObservation.POSITIVE
    ):
        reasons.append(REASON_OPENVINO_INSUFFICIENT_EVIDENCE)
        return OpenVINODecision(
            verdict="escalate",
            reasons=tuple(reasons),
            policy_id=policy.policy_id,
        )

    if (
        result.compile_evidence is None
        or result.compile_evidence.observation is not ArtifactObservation.POSITIVE
    ):
        reasons.append(REASON_OPENVINO_INSUFFICIENT_EVIDENCE)
        return OpenVINODecision(
            verdict="escalate",
            reasons=tuple(reasons),
            policy_id=policy.policy_id,
        )

    # 3. All checks passed -> ALLOW.
    reasons.append(REASON_OPENVINO_COMPATIBLE_PASS)
    return OpenVINODecision(
        verdict="allow",
        reasons=tuple(reasons),
        policy_id=policy.policy_id,
    )


def apply_openvino_policy_to_admission(
    result: OpenVINOCompatibilityResult | None,
    policy: EvaluationPolicyConfig | None = None,
) -> OpenVINOAdmission:
    """Aplica la política de decisión OpenVINO y emite la admisión vinculada.

    La admisión nace vinculada a la identidad de contenido del
    ``OpenVINOCompatibilityResult`` que se está evaluando. No existe una
    ruta pública para combinar una admisión existente con una identidad
    diferente: el sello de identidad OpenVINO se emite únicamente aquí,
    en el mismo paso en que se emite la admisión transversal.

    Si ``result`` es ``None`` (no hubo evaluación), se emite una admisión
    bloqueada sin identidad verificable.
    """
    if result is None:
        admission = _issue_evaluation_admission("blocked", None)
        return OpenVINOAdmission(
            admission=admission,
            identity=_EMPTY_IDENTITY,
            decision=OpenVINODecision(
                verdict="deny",
                reasons=("no_evaluation_result",),
                policy_id=(
                    policy.policy_id if policy else "openvino-strict-v1"
                ),
            ),
            provenance=None,
        )

    decision = decide_openvino(result, policy)

    if decision.verdict == "allow":
        final_verdict = "compatible"
    elif decision.verdict == "deny":
        final_verdict = "blocked"
    else:  # "escalate"
        final_verdict = "insufficient_evidence"

    admission = _issue_evaluation_admission("evaluated", final_verdict)
    device = None
    if result.artifact_evidence is not None and result.compile_evidence is not None:
        compile_device = result.compile_evidence.backend
        if compile_device == result.artifact_evidence.backend:
            device = compile_device
    provenance = _issue_openvino_admission_provenance(
        admission, result.identity, device=device
    )

    return OpenVINOAdmission(
        admission=admission,
        identity=result.identity,
        decision=decision,
        provenance=provenance,
    )


def to_openvino_admission(
    result: OpenVINOCompatibilityResult | None,
    *,
    policy: EvaluationPolicyConfig | None = None,
) -> OpenVINOAdmission:
    """Devuelve la admisión OpenVINO vinculada a su identidad de contenido."""
    return apply_openvino_policy_to_admission(result, policy=policy)
