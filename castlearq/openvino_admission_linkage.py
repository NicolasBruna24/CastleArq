"""Vinculación de identidad y admisión OpenVINO.

Proporciona las estructuras de datos y validación para la admisión OpenVINO
vinculada a una identidad de contenido concreta.

La emisión del sello de identidad OpenVINO ocurre únicamente dentro de
``castlearq.openvino_admission.apply_openvino_policy_to_admission()``, en
el mismo paso en que se emite la admisión transversal. No existe una ruta
pública para combinar una admisión existente con una identidad diferente.

Reutiliza:

* ``require_evaluation_admission()`` para validar la procedencia transversal.
* ``require_openvino_admission()`` para validar la procedencia OpenVINO y la
  identidad esperada.

No modifica ``admission.py`` ni ``evaluation_admission.py``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
import weakref

from castlearq.admission import EvaluationAdmission, _issue_evaluation_admission
from castlearq.execution_preparation import AdmissionDeniedError, require_evaluation_admission
from castlearq.openvino_resolution import OpenVINOArtifactIdentity


_OPENVINO_PROVENANCE_ISSUER: object = object()


# Stable policy reason codes for OpenVINO decisions.
REASON_OPENVINO_COMPATIBLE_PASS = "OPENVINO_COMPATIBLE_PASS"
REASON_OPENVINO_UNSUPPORTED_CHECK = "OPENVINO_UNSUPPORTED_CHECK"
REASON_OPENVINO_INSUFFICIENT_EVIDENCE = "OPENVINO_INSUFFICIENT_EVIDENCE"
REASON_OPENVINO_BLOCKED_BY_CONFLICT = "OPENVINO_BLOCKED_BY_CONFLICT"


@dataclass(frozen=True)
class OpenVINODecision:
    """Decisión operativa pura para artefactos OpenVINO.

    ``verdict`` es ``"allow"``, ``"deny"`` o ``"escalate"``.
    """

    verdict: str
    reasons: tuple[str, ...]
    policy_id: str


def _identity_digest(identity: OpenVINOArtifactIdentity) -> str:
    """Devuelve un resumen canónico e inmutable de la identidad de contenido.

    Prioriza ``content_id`` cuando está disponible (representa el paquete
    completo calculado por ``_compute_content_id``). Cuando no existe,
    utiliza ``content_fingerprint``. Incluye ``sha256`` cuando está
    declarado, para reforzar la vinculación.

    Vincula el contenido a sus selectores y rutas administradas.
    """
    hasher = hashlib.sha256()
    if identity.content_id:
        hasher.update(b"content_id\0")
        hasher.update(identity.content_id.encode("utf-8"))
        hasher.update(b"\0")
    elif identity.content_fingerprint:
        hasher.update(b"content_fingerprint\0")
        hasher.update(identity.content_fingerprint.encode("utf-8"))
        hasher.update(b"\0")
    else:
        hasher.update(b"unverifiable\0")
    if identity.sha256:
        hasher.update(b"sha256\0")
        hasher.update(identity.sha256.encode("utf-8"))
        hasher.update(b"\0")
    # Bind the verified content to the specific managed artifact.
    for value in (
        identity.model_id, identity.artifact_id, identity.format, identity.backend,
        identity.filename, str(identity.manifest_path), str(identity.artifact_path),
    ):
        hasher.update(value.encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()


@dataclass(frozen=True, slots=True, init=False)
class OpenVINOAdmissionProvenance:
    """Sello que vincula una ``EvaluationAdmission`` a una identidad OpenVINO.

    Es un marcador de integridad en-proceso, no un límite criptográfico
    contra código Python arbitrario. Vincula la instancia exacta de la
    admisión con el resumen de la identidad de contenido admitida.

    Este sello solo puede ser emitido por
    ``_issue_openvino_admission_provenance()``, que a su vez solo es llamado
    desde ``castlearq.openvino_admission.apply_openvino_policy_to_admission()``
    durante la emisión original de la admisión.
    """

    identity_digest: str
    device: str | None
    _admission_ref: weakref.ReferenceType[EvaluationAdmission]

    def __init__(
        self,
        admission: EvaluationAdmission,
        identity: OpenVINOArtifactIdentity,
        *,
        _issuer: object,
        device: str | None = None,
    ) -> None:
        if _issuer is not _OPENVINO_PROVENANCE_ISSUER:
            raise ValueError(
                "openvino admission provenance can only be issued internally"
            )
        object.__setattr__(self, "_admission_ref", weakref.ref(admission))
        object.__setattr__(self, "identity_digest", _identity_digest(identity))
        object.__setattr__(self, "device", device)

    def belongs_to(
        self, admission: EvaluationAdmission, identity: OpenVINOArtifactIdentity
    ) -> bool:
        """Devuelve True si el sello fue emitido para esta admisión e identidad."""
        return (
            self._admission_ref() is admission
            and self.identity_digest == _identity_digest(identity)
        )


def _issue_openvino_admission_provenance(
    admission: EvaluationAdmission,
    identity: OpenVINOArtifactIdentity,
    *,
    device: str | None = None,
) -> OpenVINOAdmissionProvenance:
    """Crea un sello de identidad OpenVINO vinculado a la admisión.

    Esta función es de uso interno: solo debe ser llamada durante la emisión
    original de la admisión en
    ``castlearq.openvino_admission.apply_openvino_policy_to_admission()``.
    No existe una ruta pública para emitir un sello para una admisión existente
    y una identidad arbitraria.
    """
    return OpenVINOAdmissionProvenance(
        admission,
        identity,
        _issuer=_OPENVINO_PROVENANCE_ISSUER,
        device=device,
    )


@dataclass(frozen=True)
class OpenVINOAdmission:
    """Admisión OpenVINO vinculada a una identidad de artefacto concreta.

    Combina la admisión transversal (con sello ``_AdmissionProvenance``),
    la identidad de contenido admitida, la decisión de política y el sello
    de identidad OpenVINO.

    Solo puede ser construida por
    ``castlearq.openvino_admission.apply_openvino_policy_to_admission()``,
    que garantiza que la identidad es la del resultado efectivamente evaluado.
    """

    admission: EvaluationAdmission
    identity: OpenVINOArtifactIdentity
    decision: OpenVINODecision
    provenance: OpenVINOAdmissionProvenance | None


def require_openvino_admission(
    openvino_admission: OpenVINOAdmission | None,
    expected_identity: OpenVINOArtifactIdentity,
    *,
    device: str | None = None,
) -> None:
    """Valida que la admisión OpenVINO es válida y corresponde a la identidad esperada.

    Rechaza:

    * Admisiones sin procedencia transversal válida.
    * Admisiones sin sello OpenVINO válido.
    * Admisiones asociadas a una identidad diferente.
    * Admisiones cuyo resultado no sea admisible.
    * Objetos construidos manualmente que imiten una admisión legítima.
    * Identidades incompletas o no verificables.

    No lanza nada cuando la admisión es válida y coincide con la identidad.
    """
    if not isinstance(openvino_admission, OpenVINOAdmission):
        raise AdmissionDeniedError(
            "OpenVINO admission denied: no admission was supplied; "
            "deny-by-default applies"
        )

    # 1. Garantía transversal: la admisión debe tener sello válido y ser admisible.
    require_evaluation_admission(openvino_admission.admission)

    # 2. El sello de identidad OpenVINO debe existir y ser del tipo correcto.
    provenance = getattr(openvino_admission, "provenance", None)
    if type(provenance) is not OpenVINOAdmissionProvenance:
        raise AdmissionDeniedError(
            "OpenVINO admission denied: admission was not issued by the "
            "authorized OpenVINO evaluation flow; deny-by-default applies"
        )
    if device is not None and provenance.device != device:
        raise AdmissionDeniedError(
            "OpenVINO admission denied: requested device does not match the admitted device"
        )

    # 3. El sello debe vincular esta admisión con su identidad declarada.
    if not provenance.belongs_to(
        openvino_admission.admission, openvino_admission.identity
    ):
        raise AdmissionDeniedError(
            "OpenVINO admission denied: admission fields do not match the "
            "issued OpenVINO identity binding; deny-by-default applies"
        )

    # 4. La identidad presentada debe coincidir con la identidad admitida.
    if _identity_digest(expected_identity) != provenance.identity_digest:
        raise AdmissionDeniedError(
            "OpenVINO admission denied: presented artifact identity does not "
            "match the admitted artifact identity; deny-by-default applies"
        )

    # 5. La identidad no debe ser incompleta o no verificable.
    if (
        openvino_admission.identity.content_id is None
        and openvino_admission.identity.content_fingerprint is None
    ):
        raise AdmissionDeniedError(
            "OpenVINO admission denied: admitted artifact identity has no "
            "verifiable content identity; deny-by-default applies"
        )
