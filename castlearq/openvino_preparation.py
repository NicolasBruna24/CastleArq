"""Preparación de ejecución OpenVINO vinculada a una admisión válida.

Proporciona la preparación de ejecución para artefactos OpenVINO, garantizando
que:

1. La admisión se valida mediante ``require_openvino_admission()``.
2. La identidad del artefacto se re-verifica antes de la ejecución (TOCTOU
   mitigación parcial: se detectan cambios entre admisión y ejecución).
3. No se confía únicamente en ``manifest_path``, ``artifact_id`` ni
   ``model_id`` como identidad del contenido.

Este módulo es independiente de GGUF y no reutiliza contratos de llama.cpp.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from castlearq.execution_preparation import AdmissionDeniedError
from castlearq.model_store import ModelStore
from castlearq.models import ArtifactSpec
from castlearq.openvino_admission import OpenVINOAdmission
from castlearq.openvino_admission_linkage import (
    require_openvino_admission,
    _identity_digest,
)
from castlearq.openvino_resolution import (
    OpenVINOArtifactIdentity,
    OpenVINOResolutionError,
    resolve_openvino_artifact,
)


class OpenVINOPreparationError(Exception):
    """Error durante la preparación de ejecución OpenVINO."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class OpenVINOExecutionPreparation:
    """Resultado de la preparación de ejecución OpenVINO.

    Contiene la ruta al artefacto verificado, la identidad admitida y la
    admisión vinculada. Toda esta información se re-valida antes de la
    ejecución para garantizar que el artefacto ejecutado es el mismo que fue
    admitido.
    """

    admission: OpenVINOAdmission
    identity: OpenVINOArtifactIdentity
    artifact: ArtifactSpec
    manifest_path: Path
    artifact_path: Path
    device: str


def prepare_openvino_execution(
    admission: OpenVINOAdmission,
    expected_identity: OpenVINOArtifactIdentity,
    device: str,
    model_store: ModelStore | None = None,
) -> OpenVINOExecutionPreparation:
    """Prepara la ejecución de un artefacto OpenVINO vinculado a una admisión.

    Secuencia:

    1. Valida la admisión mediante ``require_openvino_admission()``.
    2. Re-resuelve el artefacto mediante ``resolve_openvino_artifact()``.
    3. Compara la identidad re-resuelta con la identidad admitida.
    4. Rechaza si existe cualquier discrepancia.

    No lanza el proceso de runtime; solo valida y prepara los recursos
    necesarios para la ejecución.

    Raises:
        AdmissionDeniedError: si la admisión no es válida o no coincide con
            la identidad esperada.
        OpenVINOPreparationError: si el artefacto no puede resolverse o
            verificar su integridad.
    """
    if model_store is None:
        model_store = ModelStore()

    # 1. Validar la admisión vinculada.
    if device not in {"CPU", "GPU"} or expected_identity is None:
        raise AdmissionDeniedError("OpenVINO execution requires an identity and CPU or GPU")
    require_openvino_admission(admission, expected_identity, device=device)

    # 2. Re-resolver el artefacto para verificar que sigue existiendo y
    #    tiene integridad verificada.
    try:
        current_identity, current_artifact, manifest_path = (
            resolve_openvino_artifact(
                expected_identity.model_id,
                model_store,
                artifact_id=expected_identity.artifact_id,
                content_id=expected_identity.content_id,
                manifest_path=expected_identity.manifest_path,
            )
        )
    except OpenVINOResolutionError as error:
        raise OpenVINOPreparationError(str(error)) from error

    # 3. Comparar el contenido y el destino administrado con el sello.
    if _identity_digest(current_identity) != _identity_digest(expected_identity):
        raise OpenVINOPreparationError(
            "Artifact identity mismatch: the artifact resolved at execution "
            "time differs from the artifact that was admitted."
        )

    artifact_path = manifest_path.parent / current_artifact.filename

    return OpenVINOExecutionPreparation(
        admission=admission,
        identity=current_identity,
        artifact=current_artifact,
        manifest_path=manifest_path,
        artifact_path=artifact_path,
        device=device,
    )
