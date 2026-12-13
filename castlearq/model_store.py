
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

"""Local model artifact manifests and safe storage inspection.

Manifests persist declared metadata plus an acquisition record; the local
artifact state is never persisted — it is always derived by inspecting the
filesystem against the manifest's expectations (B9.41).

This module intentionally does not perform network access or model downloads.
"""

from __future__ import annotations

import hashlib
import fcntl
import json
import os
import re
import stat
import errno
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from ._verity import ProtectedGGUF
from .compatibility import default_config_path
from .gguf_reader import GGUFReadError, read_architecture_evidence
from .models import ArtifactSpec, ArtifactState, GGUFPart, MAX_GGUF_SPLIT_FILES


class ModelStoreError(Exception):
    """Base error for local model store operations."""


class UnsafePathError(ModelStoreError):
    """Raised when an identifier or path escapes the model store."""


@dataclass(frozen=True)
class StoredArtifact:
    artifact: ArtifactSpec | None
    state: ArtifactState
    manifest_path: Path
    message: str | None = None


_LEGACY_MODELS_DIRECTORY = "~/.local/share/localai-hub/models"
_DEFAULT_MODELS_DIRECTORY = "~/.local/share/castlearq/models"
LEGACY_MODELS_DIRECTORY = _LEGACY_MODELS_DIRECTORY
DEFAULT_MODELS_DIRECTORY = _DEFAULT_MODELS_DIRECTORY

#: B9.74: the ratified model-store selection sources. ``source`` names the
#: INTENTION that selected the store, so an explicit selection is never
#: confused with the compatibility fallback.
STORE_SOURCE_CLI = "cli"
STORE_SOURCE_CONFIG = "config"
STORE_SOURCE_XDG = "xdg"
STORE_SOURCE_DEFAULT = "default"
STORE_SOURCE_LEGACY = "legacy-compatibility"


def _expand(path: str) -> Path:
    return Path(os.path.expanduser(path))


@dataclass(frozen=True)
class ModelStoreResolution:
    """The single authoritative outcome of model-store selection (B9.74).

    ``path`` is the store that must be used, ``source`` is the intention that
    selected it (``cli`` / ``config`` / ``xdg`` / ``default`` /
    ``legacy-compatibility``), ``legacy_detected`` reports whether the legacy
    predecessor store exists on this machine at all, and ``legacy_used``
    reports whether it is the store actually selected. Resolution is
    read-only: it never creates the directory it names.
    """

    path: Path
    source: str
    legacy_detected: bool
    legacy_used: bool


def _models_directory_from_config(config_path: Path) -> str | None:
    """Read ``[models] directory`` from a config file, or ``None``.

    The minimal line parser is the pre-existing one, unchanged: B9.74 restores
    its use in production, it does not introduce a new configuration system,
    format or key.
    """
    value: str | None = None
    try:
        in_models = False
        for line in config_path.read_text(encoding="utf-8").splitlines():
            stripped = line.split("#", 1)[0].strip()
            if stripped.startswith("["):
                in_models = stripped == "[models]"
            elif in_models and stripped.startswith("directory") and "=" in stripped:
                candidate = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                if candidate:
                    value = candidate
    except OSError:
        pass
    return value


def resolve_model_store(
    cli_path: str | Path | None = None,
    *,
    config_path: Path | None = None,
) -> ModelStoreResolution:
    """Select the model store for one invocation (B9.74, single source of truth).

    Precedence, highest authority first:

    ```text
    1. --model-store PATH                     explicit CLI selection
    2. config.toml [models] directory         explicit configuration
    3. $XDG_DATA_HOME/castlearq/models        explicit environment selection
    4. ~/.local/share/castlearq/models        CastleArq default
    5. ~/.local/share/localai-hub/models      legacy compatibility fallback
    ```

    Selection follows the user's declared intention, never the filesystem: an
    explicit source wins even when its directory does not exist, is empty, has
    no artifact yet, or sits next to an existing legacy store. The legacy
    store is selected only when no explicit source was declared at all, the
    CastleArq default does not exist, and the legacy store does.

    ``config_path`` names the configuration file to read; when omitted, the
    user configuration path (``$XDG_CONFIG_HOME/castlearq/config.toml``,
    falling back to ``~/.config/castlearq/config.toml``) is read. Neither this
    function nor the value it returns creates, moves or deletes anything.
    """
    legacy = _expand(LEGACY_MODELS_DIRECTORY)
    legacy_detected = legacy.exists()

    def resolution(path: Path, source: str) -> ModelStoreResolution:
        return ModelStoreResolution(
            path=path,
            source=source,
            legacy_detected=legacy_detected,
            legacy_used=source == STORE_SOURCE_LEGACY,
        )

    if cli_path is not None:
        requested = str(cli_path).strip()
        if not requested:
            raise ValueError("--model-store requires a non-empty path")
        return resolution(_expand(requested), STORE_SOURCE_CLI)

    declared = _models_directory_from_config(
        default_config_path() if config_path is None else config_path
    )
    if declared is not None:
        return resolution(_expand(declared), STORE_SOURCE_CONFIG)

    data_home = os.environ.get("XDG_DATA_HOME")
    if data_home:
        return resolution(
            _expand(os.path.join(data_home, "castlearq", "models")), STORE_SOURCE_XDG
        )

    castlearq_default = _expand(DEFAULT_MODELS_DIRECTORY)
    if not castlearq_default.exists() and legacy_detected:
        return resolution(legacy, STORE_SOURCE_LEGACY)
    return resolution(castlearq_default, STORE_SOURCE_DEFAULT)


def default_models_directory(config_path: Path | None = None) -> Path:
    """Resolve the model store root without creating filesystem entries.

    A thin wrapper over :func:`resolve_model_store`, so the root a ``ModelStore``
    defaults to and the store ``castlearq store`` reports can never diverge.
    """
    return resolve_model_store(config_path=config_path).path


def legacy_store_notice(resolution: ModelStoreResolution) -> str | None:
    """The stderr notice for a legacy-compatibility selection, or ``None``.

    Returned rather than printed so resolution stays free of presentation and
    of persistent state: the caller decides whether and where to show it, and
    nothing remembers that it was shown. ``None`` covers every case where the
    legacy store was not the selected store -- including the case where it was
    detected but the user selected something else.
    """
    if not resolution.legacy_used:
        return None
    return (
        "Notice: no explicit model store was selected (no --model-store, no "
        "[models] directory in config.toml, no XDG_DATA_HOME), so CastleArq is "
        "using the legacy predecessor store:\n"
        f"  {resolution.path}\n"
        "Artifacts are used where they already are: nothing is moved, copied "
        "or deleted. Select a different store with --model-store PATH, "
        "config.toml [models] directory, or XDG_DATA_HOME."
    )


class ModelStore:
    def __init__(self, root: Path | None = None, *, protected_gguf: ProtectedGGUF | None = None) -> None:
        self.root = (root or default_models_directory()).expanduser()
        self.protected_gguf = protected_gguf

    def list_artifacts(self, *, verify: bool = False) -> list[StoredArtifact]:
        if not self.root.exists():
            return []
        entries: list[StoredArtifact] = []
        manifests = (
            (self.protected_gguf.path.with_name("manifest.json"),)
            if self.protected_gguf is not None
            else sorted(self.root.glob("*/*/manifest.json"))
        )
        for manifest_path in manifests:
            entries.append(self.inspect_manifest(manifest_path, verify=verify))
        return entries

    def list_models(self, *, verify: bool = False) -> list[str]:
        """Devuelve los ``model_id`` disponibles en el store, sin duplicados.

        Agrupa los resultados de :meth:`list_artifacts` por ``model_id`` y
        devuelve cada identidad lógica una sola vez, en orden determinista.
        Las entradas cuyo manifest no se pudo interpretar (``artifact`` es
        ``None``) se ignoran.

        No modifica manifests ni el filesystem.
        """
        model_ids: set[str] = set()
        for stored in self.list_artifacts(verify=verify):
            artifact = stored.artifact
            if artifact is not None and artifact.model_id:
                model_ids.add(artifact.model_id)
        return sorted(model_ids)

    def get_model_artifacts(
        self,
        model_id: str,
        *,
        verify: bool = False,
    ) -> list[StoredArtifact]:
        """Devuelve los artefactos pertenecientes a ``model_id``.

        Admite varios artefactos bajo el mismo modelo (GGUF, OpenVINO u otros
        backends). Cada resultado conserva la información de ``ArtifactSpec``
        y el estado de integridad derivado por :meth:`inspect_manifest`.

        Devuelve una lista vacía cuando el modelo no existe o ninguno de sus
        artefactos pudo interpretarse.
        """
        if not isinstance(model_id, str) or not model_id.strip():
            return []
        return [
            stored
            for stored in self.list_artifacts(verify=verify)
            if stored.artifact is not None
            and stored.artifact.model_id == model_id
        ]

    def find_artifacts(
        self,
        *,
        model_id: str | None = None,
        backend: str | None = None,
        format: str | None = None,
        verify: bool = False,
    ) -> list[StoredArtifact]:
        """Devuelve artefactos filtrando por modelo, backend y/o formato.

        Los filtros se aplican de forma acumulativa (AND). Cuando no se
        proporciona ningún filtro, el comportamiento equivale a
        :meth:`list_artifacts`.

        Los valores de ``backend`` y ``format`` se comparan tal cual se
        declaran en ``ArtifactSpec`` (sin aliases ni normalizaciones nuevas).
        """
        results: list[StoredArtifact] = []
        for stored in self.list_artifacts(verify=verify):
            artifact = stored.artifact
            if artifact is None:
                continue
            if model_id is not None and artifact.model_id != model_id:
                continue
            if backend is not None and artifact.backend != backend:
                continue
            if format is not None and artifact.format != format:
                continue
            results.append(stored)
        return results

    def find_artifact(
        self,
        *,
        model_id: str,
        artifact_id: str | None = None,
        content_id: str | None = None,
        backend: str | None = None,
        format: str | None = None,
        verify: bool = False,
    ) -> StoredArtifact | None:
        """Localiza un único artefacto mediante identificadores y filtros.

        Los criterios se aplican de forma acumulativa (AND): ``model_id``,
        ``artifact_id``, ``content_id``, ``backend`` y ``format``. ``artifact_id``
        identifica el artefacto almacenado (nombre del directorio);
        ``content_id`` identifica el contenido según el contrato existente.
        No se asume que sean intercambiables.

        Devuelve:

        * el ``StoredArtifact`` cuando hay exactamente un candidato;
        * ``None`` cuando no hay candidatos;
        * lanza :exc:`ModelStoreError` cuando hay varios candidatos
          (ambigüedad), para no ocultarla devolviendo ``None``.

        ``verify`` se reenvía a :meth:`list_artifacts` y, por tanto, a
        :meth:`inspect_manifest`; no se introduce una verificación paralela.
        """
        results = self.find_artifacts(
            model_id=model_id,
            backend=backend,
            format=format,
            verify=verify,
        )
        filtered: list[StoredArtifact] = []
        for stored in results:
            artifact = stored.artifact
            if artifact is None:
                continue
            if artifact_id is not None and artifact.artifact_id != artifact_id:
                continue
            if content_id is not None and artifact.content_id != content_id:
                continue
            filtered.append(stored)

        if len(filtered) == 0:
            return None
        if len(filtered) > 1:
            raise ModelStoreError(
                "Ambiguous artifact resolution: multiple candidates match "
                f"the requested identifiers for model {model_id!r}; "
                "provide additional criteria to disambiguate"
            )
        return filtered[0]

    def save_manifest(self, artifact: ArtifactSpec) -> Path:
        """Persist declared artifact metadata plus an acquisition record.

        The manifest records identity, provenance, declared metadata, the
        integrity expectations (size/sha256) and the acquisition timestamp
        ``downloaded_at`` (conceptually ``registered_at``: the physical field
        name is kept to avoid an extra migration; it is registration metadata,
        never an authority of state).

        No derived state is computed or stored here: ``state`` and ``verified``
        are not written, and ``ArtifactSpec.state`` is only an in-memory
        discovery default — not a source of truth and never persisted in new
        manifests. Nothing is inspected or verified in this operation; the
        local artifact state is always derived by :meth:`inspect_manifest`
        from manifest expectations plus filesystem facts. Legacy manifests
        that still carry ``state``/``verified`` remain readable; their values
        are tolerated for compatibility and never authoritative.
        """
        self._safe_filename(artifact.filename)
        root_fd = self._open_root(create=True)
        try:
            model_fd = self._open_directory(
                root_fd, self._safe_model_id(artifact.model_id), create=True
            )
            try:
                artifact_fd = self._open_directory(
                    model_fd, artifact.artifact_id, create=True
                )
                try:
                    return self._write_manifest(artifact, artifact_fd)
                finally:
                    os.close(artifact_fd)
            finally:
                os.close(model_fd)
        finally:
            os.close(root_fd)

    def find_by_content_id(self, content_id: str) -> StoredArtifact | None:
        """Return the managed artifact whose content digest is ``content_id``.

        B9.67: this is how the importer recognises content it already manages,
        so the same bytes are never stored twice under two filenames or
        labels. The lookup is by *content*, never by filename or label, so it
        finds an identical artifact regardless of how it was named on arrival.

        Only fully published artifacts are reported. A `.part` left by an
        interrupted import is not a stored artifact and is never reused as if
        it were complete, so an interrupted import stays recoverable and can
        never be mistaken for a successful one.
        """
        for stored in self.list_artifacts(verify=True):
            artifact = stored.artifact
            if artifact is None or artifact.content_id != content_id:
                continue
            if stored.state in {ArtifactState.DOWNLOADED, ArtifactState.VERIFIED}:
                return stored
        return None

    def artifact_directory(self, artifact: ArtifactSpec) -> Path:
        """The managed directory for ``artifact`` (``<label>/<artifact_id>``).

        B9.67: public so the importer publishes into exactly the same layout
        the manifest writer uses, instead of inventing a second store root or
        a parallel addressing scheme.
        """
        return self._artifact_directory(artifact)

    def staging_directory(self, key: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", key):
            raise UnsafePathError("Invalid acquisition staging key")
        path = self.root / ".acquisition" / "sets" / key
        self._reject_symlink_components(path)
        return path

    @contextmanager
    def open_staging(self, key: str, *, create: bool = True):
        """Open a private directory below the library's manifest scan depth."""
        self.staging_directory(key)
        with ExitStack() as stack:
            fd = self._open_root(create=create)
            stack.callback(os.close, fd)
            for name in (".acquisition", "sets"):
                fd = self._open_directory(fd, name, create=create)
                stack.callback(os.close, fd)
            stage = self._open_directory(fd, key, create=create)
            stack.callback(os.close, stage)
            yield fd, stage

    @contextmanager
    def lock_staging(self, key: str):
        with self.open_staging(key) as (parent, stage):
            fcntl.flock(stage, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not os.path.samestat(os.fstat(stage), os.stat(key, dir_fd=parent, follow_symlinks=False)):
                raise UnsafePathError("Acquisition staging directory changed")
            yield parent, stage

    def publish_staged(self, key: str, staging: tuple[int, int], artifact: ArtifactSpec) -> Path:
        """Publish the complete directory and manifest as one library entry."""
        parent, stage = staging
        root = self._open_root(create=True)
        try:
            model = self._open_directory(root, self._safe_model_id(artifact.model_id), create=True)
            try:
                try:
                    os.stat(artifact.artifact_id, dir_fd=model, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    raise FileExistsError("Managed acquisition destination already exists")
                # A killed writer may leave only its own manifest temporary file.
                try:
                    pending = os.stat("manifest.json.part", dir_fd=stage, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    if not stat.S_ISREG(pending.st_mode):
                        raise UnsafePathError("Unsafe staging manifest")
                    os.unlink("manifest.json.part", dir_fd=stage)
                manifest = self._write_manifest(artifact, stage)
                os.rename(key, artifact.artifact_id, src_dir_fd=parent, dst_dir_fd=model)
                os.fsync(model)
                os.fsync(parent)
                return manifest
            finally:
                os.close(model)
        finally:
            os.close(root)

    def _write_manifest(self, artifact: ArtifactSpec, directory_fd: int) -> Path:
        manifest_path = self._artifact_directory(artifact) / "manifest.json"
        for name in ("manifest.json", "manifest.json.part"):
            try:
                mode = os.lstat(name, dir_fd=directory_fd).st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(mode):
                raise UnsafePathError(f"Symlink is not allowed: {name}")
        payload = {
            "model_id": artifact.model_id,
            "source": artifact.source,
            "repository": artifact.repository,
            "filename": artifact.filename,
            "format": artifact.format,
            "backend": artifact.backend,
            "quantization": artifact.quantization,
            "download_url": artifact.download_url,
            "size_bytes": artifact.size_bytes,
            "sha256": artifact.sha256,
            # B9.83: the optional declared upstream revision, persisted as
            # declared provenance metadata only. It is not part of artifact
            # identity (OD-1, roadmap register 19.7), it is never a verified
            # claim, and it is not derived state. An absent revision is stored
            # as null rather than being fabricated or defaulted to "main".
            # B9.41 still applies: `state` and `verified` remain derived and
            # are never persisted here.
            "revision": artifact.revision,
            "content_id": artifact.content_id,
            # B126: optional related (auxiliary) files belonging to the same
            # artifact. Persisted so bundles round-trip. Empty tuple when absent.
            "files": list(artifact.files),
            "files_sha256": dict(artifact.file_checksums) if artifact.file_checksums else None,
            # B9.41: `state` and `verified` are deliberately NOT persisted —
            # the local artifact state is derived by `inspect_manifest()` from
            # manifest expectations plus filesystem facts, never read back
            # from the manifest. `downloaded_at` stays as the acquisition /
            # registration timestamp (conceptually `registered_at`); the
            # physical name is kept to avoid an extra migration.
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
        }
        if artifact.provenance_addressed:
            payload["provenance_addressed"] = True
        if artifact.gguf_parts:
            payload["gguf_parts"] = [asdict(part) for part in artifact.gguf_parts]
        temporary_name = "manifest.json.part"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        fd = os.open(temporary_name, flags, 0o600, dir_fd=directory_fd)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(json.dumps(payload, indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        except Exception:
            try:
                os.unlink(temporary_name, dir_fd=directory_fd)
            except OSError:
                pass
            raise
        os.replace(temporary_name, "manifest.json", src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
        os.fsync(directory_fd)
        return manifest_path

    def inspect_manifest(self, manifest_path: Path, *, verify: bool = True, checkpoint=None) -> StoredArtifact:
        try:
            safe_manifest = self._safe_existing_path(manifest_path)
            self._reject_symlink_components(safe_manifest)
            payload = (
                self.protected_gguf.manifest(safe_manifest)
                if self.protected_gguf is not None
                else json.loads(safe_manifest.read_text(encoding="utf-8"))
            )
            artifact = _artifact_from_payload(payload)
            file_path = self._safe_existing_path(
                safe_manifest.parent / self._safe_filename(artifact.filename)
            )
            partial_path = file_path.with_name(file_path.name + ".part")
            if partial_path.exists():
                if partial_path.is_symlink():
                    raise UnsafePathError("Artifact partial file is a symlink")
                return StoredArtifact(artifact, ArtifactState.DOWNLOADING, safe_manifest)
            if file_path.is_symlink():
                raise UnsafePathError("Artifact file is a symlink")
            if not file_path.exists():
                return StoredArtifact(artifact, ArtifactState.NOT_DOWNLOADED, safe_manifest)
            actual_size = file_path.stat().st_size
            if artifact.size_bytes is not None and actual_size != artifact.size_bytes:
                return StoredArtifact(
                    artifact, ArtifactState.FAILED, safe_manifest, "File size differs from manifest"
                )
            declared_gguf = artifact.format.strip().lower() == "gguf"
            if (declared_gguf and artifact.backend not in (None, "gguf")) or (
                artifact.backend == "gguf" and not declared_gguf
            ):
                return StoredArtifact(
                    artifact, ArtifactState.FAILED, safe_manifest, "GGUF format and backend disagree"
                )
            if artifact.is_split_gguf:
                if self.protected_gguf is not None:
                    return StoredArtifact(
                        artifact, ArtifactState.FAILED, safe_manifest, "Protected GGUF requires a single file"
                    )
                if not artifact.gguf_parts:
                    return StoredArtifact(
                        artifact, ArtifactState.FAILED, safe_manifest, "GGUF split manifest is incomplete"
                    )
                for part in artifact.gguf_parts:
                    if checkpoint is not None:
                        checkpoint()
                    part_path = self._safe_existing_path(safe_manifest.parent / part.filename)
                    try:
                        info = part_path.lstat()
                    except FileNotFoundError:
                        return StoredArtifact(
                            artifact, ArtifactState.NOT_DOWNLOADED, safe_manifest, "GGUF fragment is missing"
                        )
                    if not stat.S_ISREG(info.st_mode) or info.st_size != part.size_bytes:
                        return StoredArtifact(
                            artifact, ArtifactState.FAILED, safe_manifest, "Invalid GGUF fragment size or path"
                        )
                    if verify and not _matches_split_file(part_path, part, info, checkpoint):
                        return StoredArtifact(
                            artifact, ArtifactState.FAILED, safe_manifest, "GGUF fragment checksum differs"
                        )
                return StoredArtifact(
                    artifact, ArtifactState.VERIFIED if verify else ArtifactState.DOWNLOADED, safe_manifest
                )
            if verify and self.protected_gguf is not None:
                if self._artifact_directory(artifact).absolute() / artifact.filename != file_path:
                    raise UnsafePathError("fs-verity artifact is outside its managed location")
                self.protected_gguf.verify_manifest(file_path, artifact)
                return StoredArtifact(artifact, ArtifactState.VERIFIED, safe_manifest)
            association_problem = None
            if declared_gguf and artifact.backend is None:
                # Older imports recorded a content ID, while older downloads
                # could record a SHA-256 without recording a backend.
                declared_digest = (
                    artifact.content_id if artifact.content_id is not None else artifact.sha256
                )
                if (
                    artifact.is_bundle or artifact.file_checksums or not file_path.is_file()
                    or not re.fullmatch(r"[0-9a-fA-F]{64}", declared_digest or "")
                ):
                    association_problem = "Legacy GGUF needs a single regular file and a content digest"
                else:
                    try:
                        architecture = read_architecture_evidence(file_path).architecture_raw
                    except GGUFReadError:
                        architecture = None
                    if architecture and architecture.strip():
                        artifact = replace(artifact, backend="gguf")
                    else:
                        association_problem = "Legacy GGUF header is unconfirmed"
            if verify:
                # Determine which integrity identifiers are present
                identifiers_present = []
                if artifact.content_id is not None:
                    identifiers_present.append('content_id')
                if artifact.sha256 is not None:
                    identifiers_present.append('sha256')

                # content_id is a locally computed content identity, while
                # sha256 is an independent checksum declaration. Either can
                # verify the observed bytes. With neither, integrity remains
                # unknown (DOWNLOADED); execution preflight fails closed.
                if not identifiers_present:
                    if not artifact.is_bundle:
                        # Non-bundle artifact: integrity unknown, keep DOWNLOADED.
                        return StoredArtifact(artifact, ArtifactState.DOWNLOADED, safe_manifest, association_problem)
                    # Bundle artifact: no identifier verification. The filesystem
                    # bundle checks below still run (missing aux, symlinks,
                    # checksums...). State is decided there.

                content_id_ok = True
                sha256_ok = True
                verification_messages = []

                is_openvino = artifact.backend == "openvino" or (
                    artifact.format or ""
                ).strip().lower() in {"openvino", "openvino ir"}
                if is_openvino:
                    if "content_id" in identifiers_present:
                        from .importing import _compute_content_id

                        package_id = _compute_content_id(
                            safe_manifest.parent,
                            exclude_paths=frozenset({"manifest.json"}),
                        )
                        content_id_ok = package_id.lower() == artifact.content_id.lower()
                        if not content_id_ok:
                            verification_messages.append(
                                f"content_id {artifact.content_id} does not match package identity {package_id}"
                            )
                    if "sha256" in identifiers_present:
                        digest_lower = (
                            _sha256(file_path, checkpoint=checkpoint) if checkpoint else _sha256(file_path)
                        ).lower()
                        sha256_ok = digest_lower == artifact.sha256.lower()
                        if not sha256_ok:
                            verification_messages.append(
                                f"sha256 {artifact.sha256} does not match file SHA-256 {digest_lower}"
                            )
                else:
                    # GGUF and other single-file artifacts retain their
                    # existing contract: both identifiers refer to file bytes.
                    digest_lower = (
                        _sha256(file_path, checkpoint=checkpoint) if checkpoint else _sha256(file_path)
                    ).lower()
                    if "content_id" in identifiers_present:
                        content_id_ok = digest_lower == artifact.content_id.lower()
                    if "sha256" in identifiers_present:
                        sha256_ok = digest_lower == artifact.sha256.lower()

                # Verify content_id independently for non-OpenVINO artifacts.
                if not is_openvino and "content_id" in identifiers_present:
                    if not content_id_ok:
                        verification_messages.append(
                            f"content_id {artifact.content_id} does not match file SHA-256 {digest_lower}"
                        )
                if not is_openvino and "sha256" in identifiers_present:
                    if not sha256_ok:
                        verification_messages.append(
                            f"sha256 {artifact.sha256} does not match file SHA-256 {digest_lower}"
                        )

                # A matching identifier verifies content consistency, not
                # authenticity or provenance. Bundles without identifiers
                # remain unverified while their filesystem checks still run.
                if not identifiers_present and artifact.is_bundle:
                    # Bundle without identifiers: skip identifier
                    # verification, go straight to the filesystem bundle
                    # checks which decide the state.
                    state = None
                    message = None
                elif content_id_ok and sha256_ok:
                    state = ArtifactState.VERIFIED
                    message = None
                else:
                    state = ArtifactState.FAILED
                    message = (
                        "; ".join(verification_messages)
                        if verification_messages
                        else "Integrity verification failed"
                    )
            else:
                # verify=False: no integrity verification performed.
                state = ArtifactState.DOWNLOADED
                message = None

            # Bundle filesystem checks. These run for bundle artifacts
            # when verify=True (i.e. when integrity identifiers are checked).
            # They are skipped when verify=False, matching the previous
            # behaviour where verify=False omitted these checks entirely.
            if verify and artifact.is_bundle:
                for aux in artifact.files:
                    try:
                        aux_path = self._safe_existing_path(
                            safe_manifest.parent / self._safe_filename(aux)
                        )
                    except (UnsafePathError, ValueError):
                        return StoredArtifact(
                            artifact, ArtifactState.FAILED, safe_manifest,
                            "Unsafe auxiliary file path"
                        )
                    if aux_path.is_symlink():
                        raise UnsafePathError("Auxiliary file is a symlink")
                    if not aux_path.exists():
                        if state is not ArtifactState.FAILED:
                            state = ArtifactState.NOT_DOWNLOADED
                            message = "Auxiliary file is missing"
                        break
                    expected = artifact.file_checksums.get(aux)
                    if expected is not None:
                        if _sha256(aux_path) != expected.lower():
                            state = ArtifactState.FAILED
                            message = "SHA-256 differs from manifest"
                            break

            if state is None:
                # Bundle without identifiers (and verify=False): state is DOWNLOADED.
                state = ArtifactState.DOWNLOADED
                message = None
            return StoredArtifact(artifact, state, safe_manifest, message or association_problem)
        except (OSError, ValueError, KeyError, TypeError, UnsafePathError) as error:
            return StoredArtifact(None, ArtifactState.FAILED, manifest_path, str(error))

    def _open_root(self, create: bool) -> int:
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        try:
            return os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as error:
            if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise UnsafePathError("Model store root must not be a symlink") from error
            raise

    def _open_directory(
        self,
        parent_fd: int,
        name: str,
        *,
        create: bool,
    ) -> int:
        try:
            return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        except FileNotFoundError:
            if not create:
                raise
            os.mkdir(name, 0o700, dir_fd=parent_fd)
            return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        except OSError as error:
            if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                try:
                    if stat.S_ISLNK(os.lstat(name, dir_fd=parent_fd).st_mode):
                        raise UnsafePathError(f"Symlink is not allowed: {name}") from error
                except FileNotFoundError:
                    pass
            if error.errno == errno.ELOOP:
                raise UnsafePathError(f"Symlink is not allowed: {name}") from error
            raise

    def _artifact_directory(self, artifact: ArtifactSpec) -> Path:
        model_dir = self._safe_child(self.root, self._safe_model_id(artifact.model_id))
        return self._safe_child(model_dir, artifact.artifact_id)

    def _safe_child(self, parent: Path, value: str) -> Path:
        return parent / self._safe_component(value)

    def _safe_existing_path(self, path: Path) -> Path:
        self._reject_symlink_components(path)
        root = self.root.absolute()
        candidate = path.absolute()
        if root != candidate and root not in candidate.parents:
            raise UnsafePathError("Path escapes model store")
        return candidate

    def _reject_symlink_components(self, path: Path) -> None:
        try:
            if self.root.is_symlink():
                raise UnsafePathError("Model store root is a symlink")
        except OSError as error:
            raise UnsafePathError(f"Cannot inspect model store root: {error}") from error
        root = self.root.absolute()
        current = root
        try:
            relative = path.absolute().relative_to(root)
        except ValueError as error:
            raise UnsafePathError("Path escapes model store") from error
        for component in relative.parts:
            current /= component
            try:
                if current.is_symlink():
                    raise UnsafePathError(f"Symlink is not allowed: {current}")
            except OSError as error:
                raise UnsafePathError(f"Cannot inspect path component: {current}") from error

    @staticmethod
    def _safe_component(value: str) -> str:
        if not value or value in {".", ".."} or Path(value).is_absolute():
            raise UnsafePathError("Unsafe path component")
        if "/" in value or "\\" in value or ".." in value:
            raise UnsafePathError("Unsafe path component")
        sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", value)
        if not sanitized or sanitized in {".", ".."}:
            raise UnsafePathError("Unsafe path component")
        return sanitized

    @staticmethod
    def _safe_model_id(value: str) -> str:
        if not value or Path(value).is_absolute() or any(
            part in {".", ".."} for part in Path(value).parts
        ):
            raise UnsafePathError("Unsafe model identifier")
        sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.replace("/", "__").replace("\\", "__"))
        if not sanitized or sanitized in {".", ".."}:
            raise UnsafePathError("Unsafe model identifier")
        return sanitized

    @staticmethod
    def _safe_local_model_path(value, allowed_root):
        from pathlib import Path
        path=Path(value)
        if not path.exists() or not path.is_dir():
            raise UnsafePathError("Local model path must be an existing directory")
        resolved=path.resolve()
        root=Path(allowed_root).resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            raise UnsafePathError("Local model path is outside the allowed root")
        if any(p.is_symlink() for p in [resolved]+list(resolved.rglob("*"))):
            raise UnsafePathError("Symlinks are not allowed in the local model path")
    def _safe_filename(self, filename: str) -> str:
        return self._safe_component(filename)


def _optional_str(payload: dict[str, object], key: str) -> str | None:
    """Read an optional non-empty string field, or ``None`` when absent."""
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid manifest field: {key}")
    return value


def _artifact_from_payload(payload: dict[str, object]) -> ArtifactSpec:
    # B9.67: `source` and `repository` were both mandatory. An imported local
    # artifact has no honest provenance, and fabricating a repository to fill
    # them is forbidden. They are therefore optional, but still type-validated
    # when present, so every manifest written before this change keeps loading
    # with exactly the same behaviour.
    for key in ("model_id", "filename"):
        if not isinstance(payload.get(key), str) or not payload[key]:
            raise ValueError(f"Invalid manifest field: {key}")
    # Legacy manifests (pre-B9.41) persisted `state`; new manifests never do.
    # The value is validated only so legacy manifests keep loading (read
    # tolerance). It is never used to derive the current local state — that
    # authority belongs exclusively to `ModelStore.inspect_manifest()`.
    state_value = payload.get("state", ArtifactState.NOT_DOWNLOADED.value)
    try:
        state = ArtifactState(str(state_value))
    except ValueError as error:
        raise ValueError("Invalid manifest state") from error
    size = payload.get("size_bytes")
    if size is not None and (not isinstance(size, int) or size < 0):
        raise ValueError("Invalid manifest size_bytes")
    sha256 = payload.get("sha256")
    if sha256 is not None and (
        not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256)
    ):
        raise ValueError("Invalid manifest sha256")
    # B9.83: `revision` is declared provenance metadata, read back only when
    # present. A manifest written before B9.83 has no such key and still
    # loads with exactly the same behavior, reconstructing `revision=None`.
    # It is never defaulted to "main" and never invented.
    revision = payload.get("revision")
    if revision is not None and (
        not isinstance(revision, str) or not revision.strip()
    ):
        raise ValueError("Invalid manifest revision")
    files_value = payload.get("files", [])
    if files_value is None:
        files_value = []
    if not isinstance(files_value, list) or not all(isinstance(x, str) and x for x in files_value):
        raise ValueError("Invalid manifest field: files")
    files_tuple = tuple(files_value)
    checksums_value = payload.get("files_sha256")
    if checksums_value is None:
        checksums_value = {}
    if not isinstance(checksums_value, dict) or not all(isinstance(k,str) and k and isinstance(v,str) and v for k,v in checksums_value.items()):
        raise ValueError("Invalid manifest field: files_sha256")
    # validate hex
    for v in checksums_value.values():
        if not re.fullmatch(r"[0-9a-fA-F]{64}", v):
            raise ValueError("Invalid manifest field: files_sha256")
    file_checksums = dict(checksums_value)
    provenance_addressed = payload.get("provenance_addressed", False)
    if type(provenance_addressed) is not bool:
        raise ValueError("Invalid manifest field: provenance_addressed")
    parts = payload.get("gguf_parts", [])
    if not isinstance(parts, list) or len(parts) > MAX_GGUF_SPLIT_FILES:
        raise ValueError("Invalid GGUF split manifest")
    return ArtifactSpec(
        model_id=str(payload["model_id"]),
        source=_optional_str(payload, "source"),
        repository=_optional_str(payload, "repository"),
        filename=str(payload["filename"]),
        format=str(payload.get("format", "Unknown")),
        backend=_optional_str(payload, "backend"),
        quantization=str(payload.get("quantization", "Unknown")),
        download_url=payload.get("download_url") if isinstance(payload.get("download_url"), str) else None,
        size_bytes=size,
        sha256=sha256,
        state=state,
        content_id=_optional_str(payload, "content_id"),
        revision=revision,
        files=files_tuple,
        file_checksums=file_checksums,
        provenance_addressed=provenance_addressed,
        gguf_parts=tuple(GGUFPart(**part) for part in parts),
    )


def _sha256(path: Path, *, checkpoint=None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            if checkpoint is not None:
                checkpoint()
            digest.update(chunk)
    return digest.hexdigest()


def _matches_split_file(path: Path, part: GGUFPart, before: os.stat_result, checkpoint) -> bool:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        initial = os.fstat(stream.fileno())
        if not os.path.samestat(before, initial) or not stat.S_ISREG(initial.st_mode):
            return False
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            if checkpoint is not None:
                checkpoint()
            digest.update(chunk)
        updated = os.fstat(stream.fileno())
        return (
            initial.st_size == updated.st_size == part.size_bytes
            and initial.st_ctime_ns == updated.st_ctime_ns
            and initial.st_mtime_ns == updated.st_mtime_ns
            and os.path.samestat(updated, path.lstat())
            and digest.hexdigest() == part.content_id
        )
