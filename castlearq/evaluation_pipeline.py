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

"""B9.9: strict evaluation pipeline -- pure composition, no interpretation.

Composes the already-ratified blocks into one deterministic call:

    B9.8 adapter (ModelSpec/ArtifactSpec/RuntimeCapability → strict domain)
        + D-1 canonical format table
    B9.7 bridge (KnowledgeRegistry → KnowledgeProjection/RuntimeKnowledge)
    B9.3 evaluator (evaluate(model, artifact, context))

and returns a frozen :class:`StrictEvaluation` carrying the adapted inputs,
the evaluation context, the full ``KnowledgeProjection`` traceability and the
strict B9.3 ``CompatibilityResult``.

B9.9 adds NO knowledge and NO interpretation: it never derives capabilities
from ``task`` or model names, never derives precision/quantization/identity
from labels, never converts UNKNOWN or absence into UNSUPPORTED, never
resolves conflicts and never produces legacy recommendations. Production
wiring and decision policy belong to a future block (B9.10).

Purity: this module imports neither ``castlearq.runtimes`` in runtime (the
runtime identity arrives as an already-built value object; ``TYPE_CHECKING``
for the hint, same pattern as B9.8) nor any I/O, process, network or
environment facility. Same inputs always yield an equal output; inputs are
never mutated.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .compatibility_evaluator import (
    ARCHITECTURE_CHECK_NAME,
    BACKEND_CHECK_NAME,
    CAPABILITY_CHECK_PREFIX,
    FORMAT_CHECK_NAME,
    IDENTITY_CHECK_NAME,
    RUNTIME_ARTIFACT_CHECK_NAME,
    STRICT_BASE_CHECK_NAMES,
    CheckStatus,
    CompatibilityCheck,
    CompatibilityResult,
    EvaluationContext,
    evaluate,
)
from .compatibility_domain import CompatibilityStatus
from .compatibility_knowledge import KnowledgeConflict, KnowledgeRegistry, KnowledgeScope
from .evaluation_adapter import build_evaluation_context, to_artifact, to_model
from .knowledge_bridge import KnowledgeProjection
from .model_domain import Model, ModelArtifact
from .models import ArtifactSpec, ModelSpec
from .runtime_artifact_evidence import RuntimeArtifactEvidence
from .runtime_backend_evidence import RuntimeBackendEvidence, BackendEvidenceState

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from .runtime_identity import RuntimeIdentity

#: Ratified decision D-1: closed declarative canonical format table.
#: Exact identity mapping only; it must never become a generic normalizer.
CANONICAL_FORMATS: tuple[tuple[str, str], ...] = (
    ("GGUF", "gguf"),
)

_CANONICAL_FORMAT_MAP = dict(CANONICAL_FORMATS)


@dataclass(frozen=True)
class StrictEvaluation:
    """Frozen result of one strict evaluation, with full traceability.

    ``projection`` keeps the untouched B9.7 ``KnowledgeProjection`` (original
    assertions with provenance, excluded UNKNOWN rows, unrepresentable
    relations and conflicts). ``result`` is the strict B9.3
    ``CompatibilityResult``; B9.9 never translates it into legacy
    recommendations.
    """

    model: Model
    artifact: ModelArtifact
    context: EvaluationContext
    projection: KnowledgeProjection
    result: CompatibilityResult


def has_complete_strict_checks(evaluation: object) -> bool:
    """Return whether ``evaluation`` matches the strict evaluator contract.

    B9.3 emits five fixed checks plus one check for each explicitly required
    capability. Admission must not treat a missing check as a pass, so this
    validates concrete domain types, exact check membership, uniqueness, and
    aggregate status consistency before policy can authorize execution.
    """
    if type(evaluation) is not StrictEvaluation:
        return False
    if (
        type(evaluation.model) is not Model
        or type(evaluation.artifact) is not ModelArtifact
        or type(evaluation.context) is not EvaluationContext
        or type(evaluation.projection) is not KnowledgeProjection
        or type(evaluation.result) is not CompatibilityResult
    ):
        return False

    context = evaluation.context
    projection = evaluation.projection
    result = evaluation.result
    if (
        type(context.required_capabilities) is not tuple
        or type(projection.conflicts) is not tuple
        or any(type(conflict) is not KnowledgeConflict for conflict in projection.conflicts)
        # Runtime-artifact observation is ephemeral evidence layered onto the
        # context after the declarative knowledge projection. All other runtime
        # fields must still match the projection exactly.
        or replace(
            context.runtime,
            supports_artifact=projection.runtime_knowledge.supports_artifact,
        )
        != projection.runtime_knowledge
        or type(result.checks) is not tuple
        or any(type(check) is not CompatibilityCheck for check in result.checks)
    ):
        return False
    backend_evidence = context.runtime_backend_evidence
    if backend_evidence is not None and type(backend_evidence) is not RuntimeBackendEvidence:
        return False

    expected_names = (*STRICT_BASE_CHECK_NAMES, *(
        f"{CAPABILITY_CHECK_PREFIX}{capability}"
        for capability in context.required_capabilities
    ))
    if len(set(expected_names)) != len(expected_names):
        return False

    names = tuple(check.name for check in result.checks)
    if len(names) != len(set(names)) or set(names) != set(expected_names):
        return False

    failed = any(check.status is CheckStatus.FAILED for check in result.checks)
    insufficient = any(
        check.status is CheckStatus.UNKNOWN
        and check.name != RUNTIME_ARTIFACT_CHECK_NAME
        for check in result.checks
    )
    if failed:
        return result.status is CompatibilityStatus.INCOMPATIBLE
    if result.status is CompatibilityStatus.INCOMPATIBLE:
        return False
    if insufficient:
        return result.status is CompatibilityStatus.INSUFFICIENT_EVIDENCE
    return result.status in {
        CompatibilityStatus.COMPATIBLE,
        CompatibilityStatus.COMPATIBLE_WITH_CONDITIONS,
    }


def canonical_format(format_value: str | None) -> str | None:
    """Exact D-1 lookup; unlisted values pass through unchanged."""
    if format_value is None:
        return None
    return _CANONICAL_FORMAT_MAP.get(format_value, format_value)


def evaluate_strict(
    registry: KnowledgeRegistry,
    spec: ModelSpec,
    artifact: ArtifactSpec,
    capability: RuntimeIdentity,
    backend: str | None = None,
    required_capabilities: tuple[str, ...] = (),
    scope: KnowledgeScope | None = None,
    physical_evidence: object | None = None,
    runtime_artifact_evidence: RuntimeArtifactEvidence | None = None,
    runtime_backend_evidence: RuntimeBackendEvidence | None = None,
) -> StrictEvaluation:
    """Run the strict B9.8 → B9.7 → B9.3 chain deterministically.

    Pure: adapts the execution-domain inputs with B9.8, applies the closed
    D-1 format table to the adapted artifact, assembles the evaluation
    context (which embeds the B9.7 projection) and evaluates with B9.3. The
    result is never interpreted, never translated to the legacy model and
    never used to decide execution.

    ``runtime_artifact_evidence`` (B9.79) is ephemeral, pre-admission evidence
    supplied by the application physical-observation boundary. When present it
    is projected onto the strict check's tri-state input
    (``RuntimeKnowledge.supports_artifact``) without touching the declarative
    B9.7 projection: ``POSITIVE -> True``, ``NEGATIVE -> False``,
    ``UNKNOWN -> None`` (B9.46.23 §11). Absence stays ``UNKNOWN``; it is never
    promoted to a positive claim.
    """
    model = to_model(spec)
    if physical_evidence is not None and physical_evidence.architecture_raw is not None:
        model = replace(
            model,
            architecture=replace(
                model.architecture,
                architecture=physical_evidence.architecture_raw,
            ),
        )
    adapted_artifact = to_artifact(artifact)
    adapted_artifact = replace(
        adapted_artifact,
        format=canonical_format(adapted_artifact.format),
    )
    context, projection = build_evaluation_context(
        registry,
        capability,
        backend=backend,
        required_capabilities=required_capabilities,
        scope=scope,
    )
    if runtime_backend_evidence is not None:
        if type(runtime_backend_evidence) is not RuntimeBackendEvidence:
            raise ValueError("runtime_backend_evidence has an invalid type")
        if not runtime_backend_evidence.is_valid_for(
            capability, projection.runtime.canonical_id, context.backend
        ):
            runtime_backend_evidence = replace(
                runtime_backend_evidence, state=BackendEvidenceState.INVALID
            )
        context = replace(context, runtime_backend_evidence=runtime_backend_evidence)
    if runtime_artifact_evidence is not None:
        context = replace(
            context,
            runtime=replace(
                context.runtime,
                supports_artifact=runtime_artifact_evidence.supports_artifact,
            ),
        )
    result = evaluate(model, adapted_artifact, context)
    return StrictEvaluation(
        model=model,
        artifact=adapted_artifact,
        context=context,
        projection=projection,
        result=result,
    )
