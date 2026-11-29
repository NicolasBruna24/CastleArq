"""Shared complete strict-evaluation fixtures for admission-boundary tests."""

from __future__ import annotations

from dataclasses import replace
import struct
from subprocess import CompletedProcess

from castlearq.compatibility_domain import (
    CheckStatus,
    CompatibilityCheck,
    CompatibilityResult,
    CompatibilityStatus,
)
from castlearq.compatibility_evaluator import EvaluationContext, RuntimeKnowledge, evaluate
from castlearq.compatibility_knowledge import (
    KnowledgeConflict,
    KnowledgeKind,
    KnowledgeScope,
    KnowledgeSubject,
)
from castlearq.evaluation_pipeline import StrictEvaluation
from castlearq.knowledge_bridge import KnowledgeProjection
from castlearq.model_domain import (
    Model,
    ModelArchitecture,
    ModelArtifact,
    ModelCapabilities,
    ModelIdentity,
    ModelPrecision,
    ModelQuantization,
    QuantizationStatus,
)
from castlearq.runtime_artifact_observer import RuntimeArtifactObserver


def gguf_header(*architectures):
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(architectures)) + b"".join(
        string("general.architecture") + struct.pack("<I", 8) + string(arch)
        for arch in architectures
    )


def controlled_gguf_load(*, log: str = "model loaded", returncode: int = 0):
    """Use the production issuer with a simulated CLI process result."""
    def run(argv, **kwargs):
        return CompletedProcess(argv, returncode, b"", log.encode())

    return RuntimeArtifactObserver(run_process=run).observe_verified_gguf


def strict_evaluation(
    *,
    check_overrides: dict[str, CheckStatus] | None = None,
    conflicts: tuple[KnowledgeConflict, ...] = (),
    conditions: tuple = (),
    required_capabilities: tuple[str, ...] = (),
    status_override: CompatibilityStatus | None = None,
) -> StrictEvaluation:
    """Start with real evaluator output, then alter only the requested facts."""
    model = Model(
        identity=ModelIdentity(name="Demo", model_id="demo"),
        architecture=ModelArchitecture(architecture="Transformer"),
        capabilities=ModelCapabilities(
            **{name: True for name in required_capabilities}
        ),
    )
    artifact = ModelArtifact(
        identifier="demo",
        format="gguf",
        precision=ModelPrecision(),
        quantization=ModelQuantization(QuantizationStatus.UNKNOWN),
    )
    runtime = RuntimeKnowledge(
        name="llama.cpp",
        supports_artifact=True,
        supported_formats=("gguf",),
        supported_architectures=("Transformer",),
        supported_backends=("cpu",),
    )
    context = EvaluationContext(
        runtime=runtime,
        backend="cpu",
        required_capabilities=required_capabilities,
    )
    factual = evaluate(model, artifact, context)
    overrides = check_overrides or {}
    checks: list[CompatibilityCheck] = []
    for check in factual.checks:
        status = overrides.get(check.name, check.status)
        if status is CheckStatus.PASSED:
            checks.append(replace(check, status=status))
        else:
            checks.append(
                replace(check, status=status, expected=None, observed=None)
            )

    if any(check.status is CheckStatus.FAILED for check in checks):
        status = CompatibilityStatus.INCOMPATIBLE
    elif any(
        check.status is CheckStatus.UNKNOWN
        and check.name != "runtime artifact support"
        for check in checks
    ):
        status = CompatibilityStatus.INSUFFICIENT_EVIDENCE
    elif conditions:
        status = CompatibilityStatus.COMPATIBLE_WITH_CONDITIONS
    else:
        status = CompatibilityStatus.COMPATIBLE
    if status_override is not None:
        status = status_override

    result = CompatibilityResult(
        status=status,
        checks=tuple(checks),
        conditions=conditions,
    )
    projection = KnowledgeProjection(
        runtime=KnowledgeSubject(
            kind=KnowledgeKind.RUNTIME, canonical_id="llama.cpp"
        ),
        scope=KnowledgeScope(),
        runtime_knowledge=runtime,
        conflicts=conflicts,
    )
    return StrictEvaluation(
        model=model,
        artifact=artifact,
        context=context,
        projection=projection,
        result=result,
    )


def evaluated_result(
    model_id: str = "demo",
    *,
    check_overrides: dict[str, CheckStatus] | None = None,
    conditions: tuple = (),
    origin=None,
    artifact=None,
):
    """Build the application result consumed by the real policy/admission path."""
    from castlearq.evaluate_compatibility import EvaluateModelCompatibilityResult
    from castlearq.evaluation_policy import EvaluationOrigin

    return EvaluateModelCompatibilityResult(
        model_id=model_id,
        artifact=artifact,
        runtime="llama.cpp CLI",
        capability=None,
        evaluation=strict_evaluation(
            check_overrides=check_overrides,
            conditions=conditions,
        ),
        integration=None,
        status="evaluated",
        blocking_outcome=None,
        origin=origin if origin is not None else EvaluationOrigin.CATALOG,
    )
