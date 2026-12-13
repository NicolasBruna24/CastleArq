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

"""B9-F2: dynamic GGUF artifact evaluation.

Thin adapter that reads physical GGUF evidence from a resolved artifact,
verifies its integrity, and feeds it to the existing strict evaluation
pipeline (``evaluate_strict``, B9.9).

Produces technical evidence only; never authorizes execution. The admission
gate (B9.19/B9.78) and the execution flow (F4) remain untouched.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ._verity import ProtectedGGUF
from .compatibility_knowledge import (
    KnowledgeAssertion,
    KnowledgeKind,
    KnowledgePredicate,
    KnowledgeProvenance,
    KnowledgeRegistry,
    KnowledgeScope,
    KnowledgeState,
    KnowledgeSubject,
)
from .evaluation_adapter import canonize_backend, resolve_runtime
from .evaluation_pipeline import StrictEvaluation, evaluate_strict
from .gguf_reader import (
    GGUFArchitectureEvidence,
    GGUFReadError,
    read_architecture_evidence,
)
from .models import ArtifactSpec, ModelSpec
from .resolver import ModelArtifactResolver, ResolvedModelArtifact
from .initial_knowledge import LLAMACPP
from .runtime_artifact_evidence import ArtifactObservation, RuntimeArtifactEvidence
from .runtime_artifact_observer import GGUFLoadTarget, VerifiedGGUFLoad
from .runtime_backend_evidence import RuntimeBackendEvidence
from .runtime_devices import RuntimeDevice

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from .runtime_identity import RuntimeIdentity

_QWEN35_LLAMA_SERVER_SHA256 = "94befc7795b2b13aefe1d266c7fd7957f8cf20e99f2fedd77c5d344be4e92769"
_QWEN35_VULKAN_ARCHITECTURE = KnowledgeAssertion(
    subject=LLAMACPP,
    predicate=KnowledgePredicate.SUPPORTS,
    object=KnowledgeSubject(kind=KnowledgeKind.ARCHITECTURE, canonical_id="qwen35"),
    state=KnowledgeState.SUPPORTED,
    provenance=KnowledgeProvenance(
        source="llama.cpp 4e97ac86e: qwen35 architecture registry and model implementation",
        source_type="official project source file",
        reference="https://github.com/ggml-org/llama.cpp/blob/4e97ac86e/src/llama-arch.cpp",
    ),
)


class GGUEvaluationError(Exception):
    """Raised when a GGUF artifact cannot be evaluated.

    Fail-closed: a corrupted, unreadable or integrity-mismatched artifact
    never produces a compatibility verdict.
    """


def _sha256_file(path: Path) -> str:
    """SHA-256 of a physical file (1 MiB chunks).

    Same algorithm as ``model_store._sha256`` and ``importing._content_digest``:
    the content identity CastleArq computes for imported artifacts.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class GGUFEvaluation:
    """Result of one GGUF artifact evaluation.

    ``evaluation`` is the strict B9.9 ``StrictEvaluation`` (compatibilidad,
    incompatibilidad o evidencia insuficiente). It is technical evidence
    only: it never authorizes execution.

    ``physical_evidence`` is the architecture observed from the physical
    GGUF file (``general.architecture``). ``integrity_verified`` records
    whether the file's bytes matched the declared ``content_id`` / ``sha256``.
    """

    evaluation: StrictEvaluation
    physical_evidence: GGUFArchitectureEvidence
    integrity_verified: bool
    runtime_artifact_evidence: RuntimeArtifactEvidence | None = None
    verified_load: VerifiedGGUFLoad | None = None


def evaluate_gguf_artifact(
    resolved: ResolvedModelArtifact,
    registry: KnowledgeRegistry,
    capability: RuntimeIdentity,
    *,
    backend: str | None = None,
    required_capabilities: tuple[str, ...] = (),
    scope: KnowledgeScope | None = None,
    observe_artifact: (
        Callable[[GGUFLoadTarget], RuntimeArtifactEvidence | VerifiedGGUFLoad | None] | None
    ) = None,
    runtime_artifact_device: str | None = None,
    runtime_device: RuntimeDevice | None = None,
    runtime_backend_evidence: RuntimeBackendEvidence | None = None,
    protected: ProtectedGGUF | None = None,
) -> GGUFEvaluation:
    """Evaluate a resolved GGUF artifact against the strict pipeline.

    Steps:

    1. Confirm the resolved artifact has a usable physical path.
    2. Verify the file's integrity against its declared ``content_id``
       (SHA-256 of the physical bytes). A mismatch is fail-closed.
    3. Read the physical GGUF architecture with
       ``read_architecture_evidence()``.
    4. If integrity is verified and an observer is supplied, collect its
       runtime observation separately from the GGUF metadata.
    5. Delegate to ``evaluate_strict()`` (B9.9) which adapts
       ``ModelSpec``/``ArtifactSpec`` (B9.8), projects knowledge (B9.7) and
       evaluates (B9.3).

    Returns a :class:`GGUFEvaluation`. The contained ``StrictEvaluation``
    carries the compatibility verdict (compatible / incompatible /
    insufficient_evidence) and never implies execution authorization.
    """
    if resolved.path is None:
        raise GGUEvaluationError(
            "resolved artifact has no physical path: cannot inspect GGUF file"
        )

    physical_path: Path = resolved.path
    artifact: ArtifactSpec = resolved.artifact
    spec: ModelSpec = resolved.model
    if artifact.is_split_gguf:
        raise GGUEvaluationError("Split GGUF execution requires verified runtime evidence for the whole set")

    # --- Integrity verification ---------------------------------------
    # Verify the physical bytes against the declared content_id before
    # trusting any evidence read from the file. Fail-closed: a mismatch
    # means the artifact is not the one we think it is.
    integrity_verified = False
    if protected is not None:
        protected.check_manifest(artifact)
        with protected.open(physical_path, artifact.content_id) as (fd, _):
            try:
                physical_evidence = read_architecture_evidence(Path(f"/proc/self/fd/{fd}"))
            except GGUFReadError:
                raise GGUEvaluationError("Protected GGUF metadata could not be read") from None
        actual_hash = protected.content_id
        integrity_verified = True
    elif artifact.content_id is not None:
        actual_hash = _sha256_file(physical_path)
        if actual_hash.lower() != artifact.content_id.lower():
            raise GGUEvaluationError(
                "content_id mismatch: "
                f"expected {artifact.content_id}, "
                f"computed {actual_hash} for {physical_path}"
            )
        integrity_verified = True

    # --- Physical evidence -------------------------------------------
    # Read only what the GGUF reader can justify: general.architecture.
    if protected is None:
        try:
            physical_evidence = read_architecture_evidence(physical_path)
        except GGUFReadError as error:
            raise GGUEvaluationError(
                f"cannot read GGUF evidence from {physical_path}: {error}"
            ) from error

    runtime_artifact_evidence = None
    verified_load = None
    if integrity_verified and observe_artifact is not None:
        executable = getattr(capability, "executable_path", None)
        device = runtime_artifact_device
        if device is None and backend is not None:
            device = getattr(capability, "backend_argument", lambda _: None)(backend)
        canonical_backend = canonize_backend(backend)
        if executable and device and canonical_backend:
            if canonical_backend == "vulkan" and runtime_device is None:
                runtime_device = next(
                    (item for item in getattr(capability, "devices", ()) if item.identifier == device),
                    None,
                )
            target = GGUFLoadTarget(
                artifact_path=physical_path,
                content_id=actual_hash,
                artifact_reference=artifact.artifact_id,
                artifact_format=artifact.format,
                artifact_architecture=physical_evidence.architecture_raw,
                executable_path=executable,
                runtime_name=capability.name,
                runtime_family=resolve_runtime(registry, capability).canonical_id,
                runtime_version=getattr(capability, "version", None),
                backend=canonical_backend,
                device=device,
                requested_device=runtime_device,
                protected=protected,
            )
            observation = observe_artifact(target)
            if observation is not None:
                if type(observation) is not VerifiedGGUFLoad:
                    raise GGUEvaluationError("GGUF load observation has no verified provenance")
                runtime_artifact_evidence = observation.evidence_for(target)
                verified_load = observation

    # Supplement the default projection for this evaluation only. The pinned
    # build's architecture declaration is independent of the load evidence.
    if (
        scope in (None, KnowledgeScope())
        and verified_load is not None
        and verified_load.executable_sha256 == _QWEN35_LLAMA_SERVER_SHA256
        and verified_load.target.runtime_family == LLAMACPP.canonical_id
        and verified_load.target.backend == "vulkan"
        and physical_evidence.architecture_raw == _QWEN35_VULKAN_ARCHITECTURE.object.canonical_id
        and runtime_artifact_evidence is not None
        and runtime_artifact_evidence.observation is ArtifactObservation.POSITIVE
        and runtime_artifact_evidence.backend_initialized is True
        and registry.state_for(LLAMACPP, _QWEN35_VULKAN_ARCHITECTURE.object) is KnowledgeState.UNKNOWN
    ):
        registry = registry.add(_QWEN35_VULKAN_ARCHITECTURE)

    # --- Strict evaluation -------------------------------------------
    # Delegate to the existing B9.9 pipeline. physical_evidence overrides
    # the declared model architecture when present; runtime_artifact_evidence
    # projects onto supports_artifact. No authorization decision is made
    # here: that belongs to the admission gate (F4).
    evaluation = evaluate_strict(
        registry,
        spec,
        artifact,
        capability,
        backend=backend,
        required_capabilities=required_capabilities,
        scope=scope,
        physical_evidence=physical_evidence,
        runtime_artifact_evidence=runtime_artifact_evidence,
        runtime_backend_evidence=runtime_backend_evidence,
    )

    return GGUFEvaluation(
        evaluation=evaluation,
        physical_evidence=physical_evidence,
        integrity_verified=integrity_verified,
        runtime_artifact_evidence=runtime_artifact_evidence,
        verified_load=verified_load,
    )
