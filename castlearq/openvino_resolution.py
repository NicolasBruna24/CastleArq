"""Resolución e identidad de contenido para artefactos OpenVINO.

Proporciona resolución específica de artefactos OpenVINO independiente de GGUF,
con identidad de contenido basada en ``content_id`` (huella del paquete completo
calculada por ``_compute_content_id``) y una huella de contenido alternativa
cuando ``content_id`` no está disponible.

No utiliza ``artifact_id`` como única garantía de identidad.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from castlearq.importing import _compute_content_id
from castlearq.model_store import ModelStore, StoredArtifact, UnsafePathError
from castlearq.models import ArtifactSpec, ArtifactState


@dataclass(frozen=True)
class OpenVINOArtifactIdentity:
    """Inmutable identidad de contenido de un artefacto OpenVINO.

    ``content_id`` es la identidad preferida cuando está disponible, pues para
    OpenVINO representa el SHA-256 de todos los ficheros del paquete
    (excluyendo ``manifest.json``), calculado por ``_compute_content_id``.
    Cuando no hay ``content_id``, ``content_fingerprint`` construye una huella
    desde los ficheros relevantes (.xml, .bin, tokenizer, auxiliares) más
    backend y formato.

    ``artifact_id`` se conserva como referencia pero nunca se utiliza como
    única garantía de identidad.
    """

    model_id: str
    artifact_id: str
    content_id: str | None
    sha256: str | None
    format: str
    backend: str
    filename: str
    manifest_path: Path
    artifact_path: Path
    files: tuple[str, ...]
    file_checksums: dict[str, str]
    content_fingerprint: str | None


class OpenVINOResolutionError(Exception):
    """Error al resolver un artefacto OpenVINO."""


def _is_openvino_artifact(artifact: ArtifactSpec) -> bool:
    """Devuelve True si el artefacto tiene formato/backend OpenVINO."""
    return (
        artifact.backend == "openvino"
        or (artifact.format or "").strip().lower() in {"openvino", "openvino ir"}
    )


def _compute_content_fingerprint(
    manifest_path: Path,
    artifact: ArtifactSpec,
) -> str:
    """Bind legacy manifests to the observed bytes of the entire package."""
    hasher = hashlib.sha256()
    hasher.update(manifest_path.read_bytes())
    hasher.update(b"\0")
    hasher.update(artifact.backend.encode() if artifact.backend else b"")
    hasher.update(b"\0")
    hasher.update(artifact.format.encode())
    hasher.update(b"\0")
    package_digest = _compute_content_id(
        manifest_path.parent, exclude_paths=frozenset({"manifest.json"}),
    )
    hasher.update(package_digest.encode("ascii"))
    return hasher.hexdigest()


def resolve_openvino_artifact(
    model_id: str,
    model_store: ModelStore,
    *,
    artifact_id: str | None = None,
    content_id: str | None = None,
    manifest_path: Path | None = None,
) -> tuple[OpenVINOArtifactIdentity, ArtifactSpec, Path]:
    """Resuelve un artefacto OpenVINO por ``model_id`` con verificación de integridad.

    Devuelve ``(identidad, artefacto, ruta_manifest)``. Una ruta administrada
    ya vinculada limita la inspección a ese manifiesto.

    Rechaza:

    * Artefacto no encontrado (el ``model_id`` no existe en el store).
    * Artefacto que no es OpenVINO (backend/formato incorrectos).
    * Estado de integridad desconocido o fallido (solo se acepta ``VERIFIED``).
    * Resultados ambiguos (varios artefactos VERIFIED para el mismo ``model_id``
      tras aplicar los filtros de identificador).
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise OpenVINOResolutionError("model_id must be a non-empty string")

    if manifest_path is None:
        entries = model_store.list_artifacts(verify=True)
    else:
        try:
            relative = manifest_path.absolute().relative_to(model_store.root.absolute())
        except ValueError as error:
            raise OpenVINOResolutionError("OpenVINO manifest is outside ModelStore") from error
        if len(relative.parts) != 3 or ".." in relative.parts or relative.name != "manifest.json":
            raise OpenVINOResolutionError("Invalid managed OpenVINO manifest path")
        entries = (model_store.inspect_manifest(manifest_path, verify=True),)

    matches: list[tuple[StoredArtifact, ArtifactSpec, Path]] = []
    for stored in entries:
        artifact = stored.artifact
        if artifact is None:
            continue
        if artifact.model_id != model_id:
            continue
        if not _is_openvino_artifact(artifact):
            continue
        if stored.state != ArtifactState.VERIFIED:
            continue
        if artifact_id is not None and artifact.artifact_id != artifact_id:
            continue
        if content_id is not None and artifact.content_id != content_id:
            continue
        matches.append((stored, artifact, stored.manifest_path))

    if not matches:
        if manifest_path is None and not any(
            stored.artifact is not None and stored.artifact.model_id == model_id
            for stored in entries
        ):
            raise OpenVINOResolutionError(
                f"Model not found in the local catalog: {model_id}"
            )
        raise OpenVINOResolutionError(
            f"No verified OpenVINO artifact available for model: {model_id}"
        )

    if len(matches) > 1:
        filenames = ", ".join(str(m[1].filename) for m in matches)
        raise OpenVINOResolutionError(
            f"Ambiguous OpenVINO artifact resolution for model {model_id}: "
            f"multiple verified artifacts ({filenames}); "
            "specify a unique selector"
        )

    stored, artifact, manifest_path = matches[0]

    content_id = artifact.content_id
    sha256 = artifact.sha256

    artifact_path = manifest_path.parent / artifact.filename

    content_fingerprint: str | None = None
    if content_id is None:
        try:
            content_fingerprint = _compute_content_fingerprint(manifest_path, artifact)
        except (OSError, UnsafePathError) as error:
            raise OpenVINOResolutionError("OpenVINO package fingerprint could not be verified") from error

    identity = OpenVINOArtifactIdentity(
        model_id=model_id,
        artifact_id=artifact.artifact_id,
        content_id=content_id,
        sha256=sha256,
        format=artifact.format,
        backend=artifact.backend or "openvino",
        filename=artifact.filename,
        manifest_path=manifest_path,
        artifact_path=artifact_path,
        files=artifact.files,
        file_checksums=dict(artifact.file_checksums),
        content_fingerprint=content_fingerprint,
    )

    return identity, artifact, manifest_path
