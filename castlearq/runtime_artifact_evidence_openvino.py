"""B9.XX: productor de evidencia OpenVINO (pre-admission).

Productor independiente de RuntimeArtifactEvidence para OpenVINO.
Separado de ``RuntimeArtifactObserver`` de llama.cpp por diseño:
este observador pertenece al *pre-admission* physical observation boundary
y debe nunca ser el post-admission execution path.

Proporciona operaciones de lectura y compilación usando ``ov.Core()``.

--- NOTA IMPORTANTE ---
No reutilizar ``RuntimeArtifactObserver`` de llama.cpp.
Este productor tiene su propia lógica usando ``ov.Core()``.
--- /NOTA IMPORTANTE ---
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from castlearq.model_store import ModelStore
    from castlearq.openvino_resolution import OpenVINOArtifactIdentity

from castlearq.runtime_artifact_evidence import (
    ArtifactObservation,
    RuntimeArtifactEvidence,
)

__all__ = [
    "OpenVINOArtifactRejectedError",
    "OpenVINORuntimeObservationError",
    "observe_openvino_read",
    "observe_openvino_compile",
]


class OpenVINOArtifactRejectedError(Exception):
    """Typed signal for a runtime-confirmed artifact rejection.

    Use only when an upstream runtime API provides an explicit rejection
    result. File and integrity errors are not instances of this type.
    """


#: Excepcion lanzada cuando el productor OpenVINO no puede realizar la operacion.
#: Se eleva y debe propagarse; nunca se convierte silenciosamente en NEGATIVO.
class OpenVINORuntimeObservationError(RuntimeError):
    """The OpenVINO observation could not be produced (producer/infrastructure error).

    Producer failures are propagated, never projected as evidence. ``stage``
    identifies which requested operation failed; ``provenance`` records it.
    """

    def __init__(self, message: str, *, operation: str, stage: str):
        super().__init__(message)
        self.operation = operation
        self.stage = stage
        self.provenance = f"OpenVINO:{operation} [failed at {stage}]"


def _create_core(*, operation: str):
    """Import OpenVINO and create Core; either failure is a producer error."""
    try:
        ov = importlib.import_module("openvino")
    except ImportError as error:
        raise OpenVINORuntimeObservationError(
            "OpenVINO library is unavailable",
            operation=operation,
            stage="dependency_import",
        ) from error
    try:
        return ov.Core()
    except Exception as error:
        raise OpenVINORuntimeObservationError(
            f"Failed to create ov.Core instance: {error}",
            operation=operation,
            stage="core_creation",
        ) from error


def _evidence(*, reference, artifact_format, backend, observation, provenance):
    return RuntimeArtifactEvidence(
        runtime_identity="openvino",
        runtime_version=None,
        artifact_reference=reference,
        artifact_format=artifact_format,
        artifact_architecture=None,
        backend=backend,
        observation=observation,
        provenance=provenance,
    )


def observe_openvino_read(
    *,
    artifact_path: Path | None = None,
    artifact_reference: str = "",
    artifact_format: str = "openvino ir",
    device: str | None = None,
) -> RuntimeArtifactEvidence:
    """Etapa A: Lectura del artefacto OpenVINO.

    Utiliza ``ov.Core().read_model()`` para verificar que el modelo IR
    (archivos XML y BIN) existe y es válido.

    Una lectura exitosa produce ``ArtifactObservation.POSITIVE``. Solo la señal
    tipada ``OpenVINOArtifactRejectedError``, reservada para un rechazo explícito
    informado por el runtime, produce ``NEGATIVE``. Errores de resolución,
    integridad, dependencia e infraestructura se propagan según B9.79 §15.5.

    Principio clave: una lectura exitosa **no** debe registrarse como compilación
    exitosa. Cada etapa tiene su propia evidencia.

    :param artifact_path: Ruta al directorio o archivo del modelo OpenVINO.
    :param artifact_reference: ID/referencia del artefacto.
    :param artifact_format: Formato del artefacto (debe ser "openvino ir").
    :param device: Dispositivo solicitado (ej. "CPU", "GPU").
    :return: ``RuntimeArtifactEvidence`` con la observación correspondiente.
    """
    base_backend = device or "cpu"

    provenance_parts = ["OpenVINO:read_model"]
    if device:
        provenance_parts.append(f"device={device}")
    provenance = " ".join(provenance_parts)

    if artifact_path is None:
        # No hay ruta de artefacto -> UNKNOWN (no hay qué leer)
        return _evidence(
            reference=artifact_reference,
            artifact_format=artifact_format,
            backend=base_backend,
            observation=ArtifactObservation.UNKNOWN,
            provenance=provenance + " [no artifact path]",
        )

    core = _create_core(operation="read_model")
    try:
        core.read_model(str(artifact_path))
    except OpenVINOArtifactRejectedError as error:
        return _evidence(
            reference=artifact_reference,
            artifact_format=artifact_format,
            backend=base_backend,
            observation=ArtifactObservation.NEGATIVE,
            provenance=f"{provenance}: {type(error).__name__} {error} [explicit runtime rejection]",
        )
    except Exception as error:
        raise OpenVINORuntimeObservationError(
            f"OpenVINO read_model failed: {error}",
            operation="read_model",
            stage="read_model",
        ) from error
    return _evidence(
        reference=artifact_reference,
        artifact_format=artifact_format,
        backend=base_backend,
        observation=ArtifactObservation.POSITIVE,
        provenance=provenance,
    )


def observe_openvino_compile(
    *,
    artifact_path: Path | None = None,
    artifact_reference: str = "",
    artifact_format: str = "openvino ir",
    device: str | None = None,
    identity: OpenVINOArtifactIdentity | None = None,
    model_store: ModelStore | None = None,
) -> RuntimeArtifactEvidence:
    """Etapa B: Compilación del modelo OpenVINO.

    Utiliza ``ov.Core().compile_model()`` para compilar el modelo leído
    para el dispositivo solicitado.

    Una compilación exitosa produce ``ArtifactObservation.POSITIVE``.
    La ausencia de ruta produce ``UNKNOWN``. Los errores durante la lectura o
    compilación se propagan como errores del productor; OpenVINO no ofrece aquí
    una clasificación fiable que permita inferir ``NEGATIVE``.

    Principio clave: una compilación exitosa **no** debe registrarse como
    inferencia exitosa. Cada etapa tiene su propia evidencia.

    :param artifact_path: Ruta al modelo OpenVINO (debe leerse antes de compilar).
    :param artifact_reference: ID/referencia del artefacto.
    :param artifact_format: Formato del artefacto (debe ser "openvino ir").
    :param device: Dispositivo solicitado (ej. "CPU", "GPU", "AUTO"). No
        demuestra por sí mismo el dispositivo efectivo.
    :return: ``RuntimeArtifactEvidence`` con la observación correspondiente.
    """
    base_backend = device or "cpu"

    provenance_parts = ["OpenVINO:compile_model"]
    if device:
        provenance_parts.append(f"device={device}")
    provenance = " ".join(provenance_parts)

    if artifact_path is None:
        # No hay modelo para compilar -> UNKNOWN
        return _evidence(
            reference=artifact_reference,
            artifact_format=artifact_format,
            backend=base_backend,
            observation=ArtifactObservation.UNKNOWN,
            provenance=provenance + " [no artifact path]",
        )

    if device not in (None, "CPU", "GPU"):
        raise OpenVINORuntimeObservationError(
            "OpenVINO compilation requires CPU or GPU",
            operation="compile_model", stage="device_unavailable",
        )
    if device == "GPU":
        if (
            identity is None or model_store is None
            or identity.artifact_path != artifact_path
            or identity.artifact_id != artifact_reference
            or identity.format != artifact_format
        ):
            raise OpenVINORuntimeObservationError(
                "GPU compilation requires the exact resolved artifact identity",
                operation="compile_model", stage="identity_mismatch",
            )
        from .openvino_compile_check import check_gpu_compilation

        observation = check_gpu_compilation(identity, model_store)
    else:
        observation, _ = _compile_openvino(artifact_path, device or "CPU")

    if observation is ArtifactObservation.NEGATIVE:
        provenance_parts.append("[rejected at read_model]")
    return _evidence(
        reference=artifact_reference,
        artifact_format=artifact_format,
        backend=base_backend,
        observation=observation,
        provenance=" ".join(provenance_parts),
    )


def _compile_openvino(
    artifact_path: Path, device: str, *, verify_gpu: bool = False,
) -> tuple[ArtifactObservation, list[str]]:
    """Compile the real IR. The GPU caller runs this function in a fresh child."""
    core = _create_core(operation="compile_model")
    if verify_gpu:
        try:
            devices = core.available_devices
        except Exception as error:
            raise OpenVINORuntimeObservationError(
                "OpenVINO GPU enumeration failed", operation="compile_model",
                stage="initialization_failed",
            ) from error
        if device not in devices:
            raise OpenVINORuntimeObservationError(
                "OpenVINO GPU unavailable in compile process", operation="compile_model",
                stage="device_unavailable",
            )
    try:
        model = core.read_model(str(artifact_path))
    except OpenVINOArtifactRejectedError:
        return ArtifactObservation.NEGATIVE, []
    except Exception as error:
        raise OpenVINORuntimeObservationError(
            f"Compilation could not proceed: read_model failed: {error}",
            operation="compile_model", stage="read_model",
        ) from error
    try:
        compiled = core.compile_model(model, device_name=device)
        execution_devices = list(compiled.get_property("EXECUTION_DEVICES")) if verify_gpu else []
    except Exception as error:
        raise OpenVINORuntimeObservationError(
            f"OpenVINO compile_model failed: {error}",
            operation="compile_model", stage="compile_model",
        ) from error
    return ArtifactObservation.POSITIVE, execution_devices
