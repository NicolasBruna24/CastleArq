"""Evaluación de compatibilidad OpenVINO independiente de GGUF.

Proporciona el primer contrato funcional de evaluación OpenVINO, independiente
de los contratos GGUF (sin ``StrictEvaluation``, sin ``decide()`` de B9.10,
sin ``GGUFArchitectureEvidence``, sin ``LlamaCppRunner``).

Reutiliza las estructuras de evidencia existentes
(``RuntimeArtifactEvidence``, ``observe_openvino_read``,
``observe_openvino_compile``) cuando sus contratos son adecuados.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from castlearq.model_store import ModelStore
from castlearq.models import ArtifactSpec
from castlearq.openvino_resolution import (
    OpenVINOArtifactIdentity,
    OpenVINOResolutionError,
    resolve_openvino_artifact,
)
from castlearq.runtime_artifact_evidence import (
    ArtifactObservation,
    RuntimeArtifactEvidence,
)
from castlearq.runtime_artifact_evidence_openvino import (
    OpenVINORuntimeObservationError,
    observe_openvino_compile,
    observe_openvino_read,
)


@dataclass(frozen=True)
class OpenVINORuntimeCapability:
    """Capacidades detectadas del runtime OpenVINO."""

    name: str = "OpenVINO Runtime"
    available: bool = False
    version: str | None = None
    supported_devices: tuple[str, ...] = ()
    device_enumeration_status: str = "unknown"
    genai_available: bool = False
    genai_version: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class OpenVINOCompatibilityResult:
    """Resultado de la evaluación de compatibilidad OpenVINO.

    ``status`` es ``"evaluated"`` cuando se completaron todas las comprobaciones
    obligatorias, o ``"blocked"`` cuando alguna falló o produjo evidencia
    insuficiente. ``blocking_outcome`` describe el motivo del bloqueo.
    """

    model_id: str
    artifact: ArtifactSpec
    identity: OpenVINOArtifactIdentity
    manifest_path: Path
    runtime: OpenVINORuntimeCapability
    artifact_evidence: RuntimeArtifactEvidence | None
    compile_evidence: RuntimeArtifactEvidence | None
    integrity_verified: bool
    device_available: bool
    format_compatible: bool
    status: str
    blocking_outcome: str | None


class OpenVINOEvaluationError(Exception):
    """Error durante la evaluación de compatibilidad OpenVINO."""


def _detect_openvino_runtime() -> OpenVINORuntimeCapability:
    """Detecta la disponibilidad de OpenVINO Runtime y OpenVINO GenAI.

    No lanza excepciones: devuelve una capacidad con ``available=False`` y un
    ``reason`` descriptivo cuando el runtime o GenAI no están disponibles.
    """
    try:
        ov = importlib.import_module("openvino")
    except ImportError as error:
        return OpenVINORuntimeCapability(
            available=False,
            reason=f"OpenVINO library is unavailable: {error}",
        )

    try:
        core = ov.Core()
    except Exception as error:
        return OpenVINORuntimeCapability(
            available=False,
            reason=f"Failed to create ov.Core: {error}",
        )

    version = getattr(ov, "__version__", None)

    try:
        devices = tuple(str(d) for d in core.available_devices)
    except Exception:
        devices = ()
        device_enumeration_status = "failed"
    else:
        device_enumeration_status = "available" if devices else "no_devices"

    genai_available = False
    genai_version = None
    try:
        ov_genai = importlib.import_module("openvino_genai")
        genai_available = True
        genai_version = getattr(ov_genai, "__version__", None)
    except ImportError:
        pass

    return OpenVINORuntimeCapability(
        name="OpenVINO Runtime",
        available=True,
        version=version,
        supported_devices=devices,
        device_enumeration_status=device_enumeration_status,
        genai_available=genai_available,
        genai_version=genai_version,
    )


def _is_device_available(
    runtime: OpenVINORuntimeCapability,
    device: str,
) -> bool:
    """Comprueba si el dispositivo solicitado está disponible en OpenVINO.

    No se asume disponibilidad de CPU sin evidencia: el dispositivo debe
    estar enumerado en ``supported_devices`` (proveniente de
    ``core.available_devices``).
    """
    if not runtime.available:
        return False
    return device in runtime.supported_devices


def evaluate_openvino_compatibility(
    model_id: str,
    *,
    device: str = "CPU",
    model_store: ModelStore | None = None,
    artifact_id: str | None = None,
    content_id: str | None = None,
) -> OpenVINOCompatibilityResult:
    """Evalúa la compatibilidad de un artefacto OpenVINO.

    Comprueba, en orden:

    1. Resolución e identidad del artefacto (verificación de integridad).
    2. Disponibilidad del runtime OpenVINO (``ov.Core``).
    3. Disponibilidad de OpenVINO GenAI (``openvino_genai``).
    4. Disponibilidad del dispositivo solicitado.
    5. Lectura del modelo IR mediante ``observe_openvino_read``.
    6. Compilación del IR para el dispositivo mediante
       ``observe_openvino_compile`` (evidencia independiente de la ejecución
       GenAI posterior).
    7. Compatibilidad de formato y estructura del artefacto.

    Nunca construye un ``StrictEvaluation`` ni llama a ``decide()`` de B9.10.
    Cualquier estado que no permita demostrar compatibilidad devuelve
    ``status="blocked"``.
    """
    if model_store is None:
        model_store = ModelStore()

    # 1. Resolución e identidad del artefacto (incluye verificación de integridad).
    try:
        identity, artifact, manifest_path = resolve_openvino_artifact(
            model_id, model_store, artifact_id=artifact_id, content_id=content_id
        )
    except OpenVINOResolutionError as error:
        return OpenVINOCompatibilityResult(
            model_id=model_id,
            artifact=ArtifactSpec(
                model_id=model_id,
                source=None,
                repository=None,
                filename="",
                format="Unknown",
            ),
            identity=OpenVINOArtifactIdentity(
                model_id=model_id,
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
            ),
            manifest_path=Path(""),
            runtime=OpenVINORuntimeCapability(available=False, reason=str(error)),
            artifact_evidence=None,
            compile_evidence=None,
            integrity_verified=False,
            device_available=False,
            format_compatible=False,
            status="blocked",
            blocking_outcome=str(error),
        )

    integrity_verified = True

    # 2. Disponibilidad del runtime OpenVINO.
    runtime = _detect_openvino_runtime()
    if not runtime.available:
        return OpenVINOCompatibilityResult(
            model_id=model_id,
            artifact=artifact,
            identity=identity,
            manifest_path=manifest_path,
            runtime=runtime,
            artifact_evidence=None,
            compile_evidence=None,
            integrity_verified=integrity_verified,
            device_available=False,
            format_compatible=True,
            status="blocked",
            blocking_outcome=(
                f"OpenVINO runtime is not available: {runtime.reason}"
                if runtime.reason
                else "OpenVINO runtime is not available"
            ),
        )

    # 3. Disponibilidad de OpenVINO GenAI.
    if not runtime.genai_available:
        return OpenVINOCompatibilityResult(
            model_id=model_id,
            artifact=artifact,
            identity=identity,
            manifest_path=manifest_path,
            runtime=runtime,
            artifact_evidence=None,
            compile_evidence=None,
            integrity_verified=integrity_verified,
            device_available=False,
            format_compatible=True,
            status="blocked",
            blocking_outcome="OpenVINO GenAI (openvino_genai) is not available",
        )

    # 4. Disponibilidad del dispositivo solicitado.
    device_available = _is_device_available(runtime, device)
    if not device_available:
        return OpenVINOCompatibilityResult(
            model_id=model_id,
            artifact=artifact,
            identity=identity,
            manifest_path=manifest_path,
            runtime=runtime,
            artifact_evidence=None,
            compile_evidence=None,
            integrity_verified=integrity_verified,
            device_available=False,
            format_compatible=True,
            status="blocked",
            blocking_outcome=(
                f"OpenVINO device '{device}' is not available. "
                f"Detected devices: "
                f"{', '.join(runtime.supported_devices) or 'none'}"
            ),
        )

    # 5. Lectura del modelo IR mediante evidencia OpenVINO existente.
    artifact_path = identity.artifact_path
    artifact_reference = identity.artifact_id
    artifact_format = identity.format
    try:
        artifact_evidence = observe_openvino_read(
            artifact_path=artifact_path,
            artifact_reference=artifact_reference,
            artifact_format=artifact_format,
            device=device,
        )
    except OpenVINORuntimeObservationError as error:
        return OpenVINOCompatibilityResult(
            model_id=model_id,
            artifact=artifact,
            identity=identity,
            manifest_path=manifest_path,
            runtime=runtime,
            artifact_evidence=None,
            compile_evidence=None,
            integrity_verified=integrity_verified,
            device_available=device_available,
            format_compatible=True,
            status="blocked",
            blocking_outcome=f"OpenVINO artifact read failed: {error}",
        )

    if artifact_evidence.observation is not ArtifactObservation.POSITIVE:
        return OpenVINOCompatibilityResult(
            model_id=model_id,
            artifact=artifact,
            identity=identity,
            manifest_path=manifest_path,
            runtime=runtime,
            artifact_evidence=artifact_evidence,
            compile_evidence=None,
            integrity_verified=integrity_verified,
            device_available=device_available,
            format_compatible=True,
            status="blocked",
            blocking_outcome=(
                f"OpenVINO artifact read did not produce a positive observation "
                f"(observed: {artifact_evidence.observation.value})"
            ),
        )

    # 6. Compilación del IR para el dispositivo solicitado.
    try:
        compile_evidence = observe_openvino_compile(
            artifact_path=artifact_path,
            artifact_reference=artifact_reference,
            artifact_format=artifact_format,
            device=device,
            identity=identity,
            model_store=model_store,
        )
    except OpenVINORuntimeObservationError as error:
        return OpenVINOCompatibilityResult(
            model_id=model_id,
            artifact=artifact,
            identity=identity,
            manifest_path=manifest_path,
            runtime=runtime,
            artifact_evidence=artifact_evidence,
            compile_evidence=None,
            integrity_verified=integrity_verified,
            device_available=device_available,
            format_compatible=True,
            status="blocked",
            blocking_outcome=f"OpenVINO artifact compilation failed: {error}",
        )

    if compile_evidence.observation is not ArtifactObservation.POSITIVE:
        return OpenVINOCompatibilityResult(
            model_id=model_id,
            artifact=artifact,
            identity=identity,
            manifest_path=manifest_path,
            runtime=runtime,
            artifact_evidence=artifact_evidence,
            compile_evidence=compile_evidence,
            integrity_verified=integrity_verified,
            device_available=device_available,
            format_compatible=True,
            status="blocked",
            blocking_outcome=(
                f"OpenVINO artifact compilation did not produce a positive "
                f"observation (observed: {compile_evidence.observation.value})"
            ),
        )

    # 7. Compatibilidad de formato y estructura.
    format_compatible = (
        artifact.backend == "openvino"
        and (artifact.format or "").strip().lower()
        in {"openvino", "openvino ir"}
    )
    if not format_compatible:
        return OpenVINOCompatibilityResult(
            model_id=model_id,
            artifact=artifact,
            identity=identity,
            manifest_path=manifest_path,
            runtime=runtime,
            artifact_evidence=artifact_evidence,
            compile_evidence=compile_evidence,
            integrity_verified=integrity_verified,
            device_available=device_available,
            format_compatible=False,
            status="blocked",
            blocking_outcome=(
                f"Artifact format/backend is not OpenVINO: "
                f"format={artifact.format!r}, backend={artifact.backend!r}"
            ),
        )

    # All checks passed.
    return OpenVINOCompatibilityResult(
        model_id=model_id,
        artifact=artifact,
        identity=identity,
        manifest_path=manifest_path,
        runtime=runtime,
        artifact_evidence=artifact_evidence,
        compile_evidence=compile_evidence,
        integrity_verified=integrity_verified,
        device_available=device_available,
        format_compatible=format_compatible,
        status="evaluated",
        blocking_outcome=None,
    )
