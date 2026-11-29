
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

"""Pruebas de resolución no ambigua de artefactos multi-backend.

Cubren: ModelStore.find_artifact(), la extensión de
ModelArtifactResolver.resolve() y de resolve_openvino_artifact() con
criterios artifact_id / content_id, y el aislamiento GGUF / OpenVINO.

No se modifican manifests ni bundles existentes; se usan directorios
temporales.
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from castlearq.model_store import (
    ModelStore,
    ModelStoreError,
    StoredArtifact,
)
from castlearq.models import ArtifactSpec, ArtifactState
from castlearq.resolver import (
    ModelArtifactResolver,
    ModelArtifactResolutionError,
)
from castlearq.openvino_resolution import (
    OpenVINOResolutionError,
    resolve_openvino_artifact,
)
from castlearq.importing import _compute_content_id


def _checksum(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _artifact(
    model_id: str = "qwen",
    source: str = "huggingface",
    repository: str = "owner/repository",
    filename: str = "model-q4.gguf",
    format: str = "GGUF",
    backend: str = "gguf",
    quantization: str = "Q4_K_M",
    size_bytes: int | None = None,
    sha256: str | None = None,
    content_id: str | None = None,
    files: tuple[str, ...] = (),
    file_checksums: dict[str, str] | None = None,
    **kwargs,
) -> ArtifactSpec:
    values = {
        "model_id": model_id,
        "source": source,
        "repository": repository,
        "filename": filename,
        "format": format,
        "backend": backend,
        "quantization": quantization,
        "size_bytes": size_bytes,
        "sha256": sha256,
        "content_id": content_id,
        "files": files,
        "file_checksums": file_checksums if file_checksums is not None else {},
    }
    values.update(kwargs)
    return ArtifactSpec(**values)


def _publish(store: ModelStore, spec: ArtifactSpec, content: bytes = b"model") -> Path:
    artifact_dir = store.artifact_directory(spec)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    target = artifact_dir / spec.filename
    target.write_bytes(content)
    return target


def _save_and_publish(
    store: ModelStore, spec: ArtifactSpec, content: bytes = b"model"
) -> Path:
    store.save_manifest(spec)
    return _publish(store, spec, content)


class ModelStoreFindArtifactTests(unittest.TestCase):
    # -- 1. Modelo con un único artefacto --------------------------------

    def test_single_artifact_by_model_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec = _artifact(model_id="qwen", filename="model-q4.gguf")
            _save_and_publish(store, spec)

            result = store.find_artifact(model_id="qwen")
            self.assertIsInstance(result, StoredArtifact)
            self.assertEqual(result.artifact.model_id, "qwen")
            self.assertEqual(result.artifact.filename, "model-q4.gguf")

    # -- 2. Modelo con varios artefactos GGUF ----------------------------

    def test_multiple_gguf_artifacts_ambiguous_without_selector(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="qwen-q4.gguf",
                    quantization="Q4_K_M",
                ),
            )
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="qwen-q8.gguf",
                    quantization="Q8_0",
                ),
            )

            # Sin selectores adicionales, ambigüedad.
            with self.assertRaises(ModelStoreError):
                store.find_artifact(model_id="qwen")

    def test_multiple_gguf_artifacts_by_artifact_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec_q4 = _artifact(
                model_id="qwen", filename="qwen-q4.gguf", quantization="Q4_K_M"
            )
            spec_q8 = _artifact(
                model_id="qwen", filename="qwen-q8.gguf", quantization="Q8_0"
            )
            _save_and_publish(store, spec_q4)
            _save_and_publish(store, spec_q8)

            result = store.find_artifact(
                model_id="qwen", artifact_id=spec_q4.artifact_id
            )
            self.assertIsNotNone(result)
            self.assertEqual(result.artifact.artifact_id, spec_q4.artifact_id)
            self.assertEqual(result.artifact.filename, "qwen-q4.gguf")

    # -- 3. Modelo con varios artefactos OpenVINO ------------------------

    def test_multiple_openvino_artifacts_by_artifact_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec_int4 = _artifact(
                model_id="qwen",
                filename="openvino_model_int4.xml",
                format="OpenVINO IR",
                backend="openvino",
                quantization="INT4",
                files=("config.json",),
                file_checksums={"config.json": _checksum(b'{"x":1}')},
            )
            spec_int8 = _artifact(
                model_id="qwen",
                filename="openvino_model_int8.xml",
                format="OpenVINO IR",
                backend="openvino",
                quantization="INT8",
            )
            _save_and_publish(store, spec_int4)
            _save_and_publish(store, spec_int8)

            result = store.find_artifact(
                model_id="qwen",
                artifact_id=spec_int4.artifact_id,
                backend="openvino",
            )
            self.assertIsNotNone(result)
            self.assertEqual(result.artifact.artifact_id, spec_int4.artifact_id)
            self.assertEqual(result.artifact.backend, "openvino")

    # -- 4. Modelo con GGUF y OpenVINO ----------------------------------

    def test_mixed_backends_filter_by_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="qwen-q4.gguf",
                    backend="gguf",
                    format="GGUF",
                ),
            )
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="openvino_model.xml",
                    backend="openvino",
                    format="OpenVINO IR",
                ),
            )

            gguf = store.find_artifact(model_id="qwen", backend="gguf")
            self.assertIsNotNone(gguf)
            self.assertEqual(gguf.artifact.backend, "gguf")

            ov = store.find_artifact(model_id="qwen", backend="openvino")
            self.assertIsNotNone(ov)
            self.assertEqual(ov.artifact.backend, "openvino")

    # -- 5. Selección por artifact_id ------------------------------------

    def test_selection_by_artifact_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec = _artifact(model_id="qwen", filename="model-q4.gguf")
            _save_and_publish(store, spec)

            result = store.find_artifact(
                model_id="qwen", artifact_id=spec.artifact_id
            )
            self.assertIsNotNone(result)
            self.assertEqual(result.artifact.artifact_id, spec.artifact_id)

    # -- 6. Selección por content_id -------------------------------------

    def test_selection_by_content_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content_id = "abc123def456"
            spec = _artifact(
                model_id="qwen",
                filename="model-q4.gguf",
                content_id=content_id,
            )
            _save_and_publish(store, spec)

            result = store.find_artifact(
                model_id="qwen", content_id=content_id
            )
            self.assertIsNotNone(result)
            self.assertEqual(result.artifact.content_id, content_id)

    # -- 7. Selección combinada con backend ------------------------------

    def test_selection_by_model_and_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="qwen.gguf",
                    backend="gguf",
                    format="GGUF",
                ),
            )
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="ov.xml",
                    backend="openvino",
                    format="OpenVINO IR",
                ),
            )

            result = store.find_artifact(model_id="qwen", backend="gguf")
            self.assertIsNotNone(result)
            self.assertEqual(result.artifact.backend, "gguf")
            self.assertEqual(result.artifact.format, "GGUF")

    # -- 8. Selección combinada con formato ------------------------------

    def test_selection_by_model_and_format(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="qwen.gguf",
                    format="GGUF",
                    backend="gguf",
                ),
            )
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="ov.xml",
                    format="OpenVINO IR",
                    backend="openvino",
                ),
            )

            result = store.find_artifact(model_id="qwen", format="OpenVINO IR")
            self.assertIsNotNone(result)
            self.assertEqual(result.artifact.format, "OpenVINO IR")

    # -- 9. Identificador inexistente ------------------------------------

    def test_nonexistent_artifact_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(store, _artifact(model_id="qwen"))

            result = store.find_artifact(model_id="qwen", artifact_id="nonexistent-id")
            self.assertIsNone(result)

    def test_nonexistent_content_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(store, _artifact(model_id="qwen"))

            result = store.find_artifact(
                model_id="qwen", content_id="nonexistent-content-id"
            )
            self.assertIsNone(result)

    def test_nonexistent_model(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(store, _artifact(model_id="qwen"))

            result = store.find_artifact(model_id="inexistente")
            self.assertIsNone(result)

    # -- 10. Identificadores contradictorios -----------------------------

    def test_contradictory_identifiers(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec = _artifact(model_id="qwen", filename="model-q4.gguf")
            _save_and_publish(store, spec)

            # artifact_id y content_id que no corresponden al mismo artefacto.
            result = store.find_artifact(
                model_id="qwen",
                artifact_id=spec.artifact_id,
                content_id="different-content-id",
            )
            self.assertIsNone(result)

    # -- 11. Ambigüedad sin selectores suficientes -----------------------

    def test_ambiguity_without_selectors(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(
                store, _artifact(model_id="qwen", filename="qwen-a.gguf")
            )
            _save_and_publish(
                store, _artifact(model_id="qwen", filename="qwen-b.gguf")
            )

            with self.assertRaises(ModelStoreError):
                store.find_artifact(model_id="qwen")

    # -- 12. Manifiestos incompletos o corruptos -------------------------

    def test_corrupt_manifest_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bad_dir = root / "bad_model" / "bad_artifact"
            bad_dir.mkdir(parents=True)
            (bad_dir / "manifest.json").write_text("{invalid", encoding="utf-8")

            store = ModelStore(root)
            # El manifest corrupto no devuelve artefacto válido.
            result = store.find_artifact(model_id="bad_model")
            self.assertIsNone(result)

    def test_incomplete_artifact_not_downloaded(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec = _artifact(model_id="qwen", size_bytes=5)
            store.save_manifest(spec)
            # Sin fichero primario publicado.

            result = store.find_artifact(model_id="qwen", verify=False)
            self.assertIsNotNone(result)
            self.assertEqual(result.state, ArtifactState.NOT_DOWNLOADED)

    # -- 13. verify=False y verify=True ----------------------------------

    def test_verify_false_reports_downloaded(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content = b"model"
            spec = _artifact(
                model_id="qwen",
                size_bytes=len(content),
                sha256=_checksum(content),
            )
            _save_and_publish(store, spec, content)

            result = store.find_artifact(model_id="qwen", verify=False)
            self.assertIsNotNone(result)
            self.assertEqual(result.state, ArtifactState.DOWNLOADED)

    def test_verify_true_reports_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content = b"model"
            spec = _artifact(
                model_id="qwen",
                size_bytes=len(content),
                sha256=_checksum(content),
            )
            _save_and_publish(store, spec, content)

            result = store.find_artifact(model_id="qwen", verify=True)
            self.assertIsNotNone(result)
            self.assertEqual(result.state, ArtifactState.VERIFIED)

    def test_verify_true_failed_on_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec = _artifact(
                model_id="qwen",
                size_bytes=5,
                sha256="0" * 64,
            )
            _save_and_publish(store, spec, b"model")

            result = store.find_artifact(model_id="qwen", verify=True)
            self.assertIsNotNone(result)
            self.assertEqual(result.state, ArtifactState.FAILED)


class ResolverGGUFTests(unittest.TestCase):
    """Pruebas del resolver GGUF (ModelArtifactResolver)."""

    # -- Compatibilidad con llamadas antiguas ----------------------------

    def test_legacy_call_without_new_params(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content = b"model"
            content_id = _checksum(content)
            spec = _artifact(
                model_id="qwen",
                filename="qwen-q4.gguf",
                format="GGUF",
                backend="gguf",
                quantization="Q4_K_M",
                size_bytes=len(content),
                sha256=_checksum(content),
                content_id=content_id,
            )
            _save_and_publish(store, spec, content)
            resolver = ModelArtifactResolver(store)
            resolved = resolver.resolve("qwen")
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.artifact.model_id, "qwen")
            self.assertEqual(resolved.artifact.backend, "gguf")

    def test_legacy_call_with_quantization(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content = b"model"
            content_id = _checksum(content)
            spec = _artifact(
                model_id="qwen",
                filename="qwen-q4.gguf",
                format="GGUF",
                backend="gguf",
                quantization="Q4_K_M",
                size_bytes=len(content),
                sha256=_checksum(content),
                content_id=content_id,
            )
            _save_and_publish(store, spec, content)
            resolver = ModelArtifactResolver(store)
            resolved = resolver.resolve("qwen", quantization="Q4_K_M")
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.artifact.quantization, "Q4_K_M")

    # -- Selección por artifact_id ---------------------------------------

    def test_resolve_by_artifact_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content = b"model"
            content_id = _checksum(content)
            spec = _artifact(
                model_id="qwen",
                filename="qwen-q4.gguf",
                format="GGUF",
                backend="gguf",
                quantization="Q4_K_M",
                size_bytes=len(content),
                sha256=_checksum(content),
                content_id=content_id,
            )
            _save_and_publish(store, spec, content)
            resolver = ModelArtifactResolver(store)
            resolved = resolver.resolve("qwen", artifact_id=spec.artifact_id)
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.artifact.artifact_id, spec.artifact_id)

    # -- Selección por content_id ----------------------------------------

    def test_resolve_by_content_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content = b"model"
            content_id = _checksum(content)
            spec = _artifact(
                model_id="qwen",
                filename="qwen-q4.gguf",
                format="GGUF",
                backend="gguf",
                quantization="Q4_K_M",
                size_bytes=len(content),
                sha256=_checksum(content),
                content_id=content_id,
            )
            _save_and_publish(store, spec, content)
            resolver = ModelArtifactResolver(store)
            resolved = resolver.resolve("qwen", content_id=content_id)
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.artifact.content_id, content_id)

    # -- Selección combinada con cuantización ----------------------------

    def test_resolve_combined_selectors(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content_q4 = b"model-q4"
            content_q8 = b"model-q8"
            spec_q4 = _artifact(
                model_id="qwen",
                filename="qwen-q4.gguf",
                format="GGUF",
                backend="gguf",
                quantization="Q4_K_M",
                size_bytes=len(content_q4),
                sha256=_checksum(content_q4),
                content_id=_checksum(content_q4),
            )
            spec_q8 = _artifact(
                model_id="qwen",
                filename="qwen-q8.gguf",
                format="GGUF",
                backend="gguf",
                quantization="Q8_0",
                size_bytes=len(content_q8),
                sha256=_checksum(content_q8),
                content_id=_checksum(content_q8),
            )
            _save_and_publish(store, spec_q4, content_q4)
            _save_and_publish(store, spec_q8, content_q8)
            resolver = ModelArtifactResolver(store)
            resolved = resolver.resolve(
                "qwen", quantization="Q4_K_M", artifact_id=spec_q4.artifact_id,
            )
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.artifact.quantization, "Q4_K_M")

    # -- Exclusión de OpenVINO -------------------------------------------

    def test_excludes_openvino_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content = b"model"
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="qwen-q4.gguf",
                    format="GGUF",
                    backend="gguf",
                    quantization="Q4_K_M",
                    size_bytes=len(content),
                    sha256=_checksum(content),
                    content_id=_checksum(content),
                ),
                content,
            )
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="openvino_model.xml",
                    format="OpenVINO IR",
                    backend="openvino",
                    quantization="INT4",
                    size_bytes=len(content),
                    sha256=_checksum(content),
                    content_id="exclude-cid-ov",
                ),
                content,
            )
            resolver = ModelArtifactResolver(store)
            # El resolver GGUF filtra internamente por backend == "gguf",
            # por lo que no devuelve el artefacto OpenVINO.
            resolved = resolver.resolve("qwen")
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.artifact.backend, "gguf")

    # -- Ausencia de candidatos ------------------------------------------

    def test_no_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            resolver = ModelArtifactResolver(store)
            with self.assertRaises(ModelArtifactResolutionError):
                resolver.resolve("inexistente")

    def test_no_candidates_by_artifact_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content = b"model"
            content_id = "no-cand-cid"
            spec = _artifact(
                model_id="qwen",
                filename="qwen-q4.gguf",
                format="GGUF",
                backend="gguf",
                quantization="Q4_K_M",
                size_bytes=len(content),
                sha256=_checksum(content),
                content_id=content_id,
            )
            _save_and_publish(store, spec, content)
            resolver = ModelArtifactResolver(store)
            with self.assertRaises(ModelArtifactResolutionError):
                resolver.resolve("qwen", artifact_id="nonexistent-id")

    # -- Ambigüedad ------------------------------------------------------

    def test_ambiguity_without_selector(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content_a = b"model-a"
            content_b = b"model-b"
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="qwen-a.gguf",
                    format="GGUF",
                    backend="gguf",
                    quantization="Q4_K_M",
                    size_bytes=len(content_a),
                    sha256=_checksum(content_a),
                    content_id="amb-cid-a",
                ),
                content_a,
            )
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="qwen-b.gguf",
                    format="GGUF",
                    backend="gguf",
                    quantization="Q4_K_M",
                    size_bytes=len(content_b),
                    sha256=_checksum(content_b),
                    content_id="amb-cid-b",
                ),
                content_b,
            )
            resolver = ModelArtifactResolver(store)
            with self.assertRaises(ModelArtifactResolutionError):
                resolver.resolve("qwen")


class ResolverOpenVINOTests(unittest.TestCase):
    """Pruebas del resolver OpenVINO (resolve_openvino_artifact)."""

    def _make_openvino_store(
        self,
        directory,
        model_id="qwen",
        filename="openvino_model.xml",
        content_id=None,
        quantization="INT4",
        with_files=True,
    ):
        """Crea un artefacto OpenVINO verificable.

        Para que inspect_manifest(verify=True) devuelva VERIFIED en OpenVINO,
        basta con que sha256 coincida con el fichero primario. Cuando
        content_id se proporciona, debe coincidir con el hash del paquete
        completo (excluyendo manifest.json); si se omite, solo se verifica
        sha256 y content_id queda como None.
        """
        store = ModelStore(Path(directory))
        files = ("config.json",)
        file_checksums = {"config.json": _checksum(b'{"x":1}')} if with_files else {}

        spec = _artifact(
            model_id=model_id,
            filename=filename,
            format="OpenVINO IR",
            backend="openvino",
            quantization=quantization,
            size_bytes=len(b"<model/>"),
            sha256=_checksum(b"<model/>"),
            content_id=content_id,
            files=files,
            file_checksums=file_checksums,
        )
        _save_and_publish(store, spec, b"<model/>")
        if with_files:
            manifest_parent = store.artifact_directory(spec)
            (manifest_parent / "config.json").write_bytes(b'{"x":1}')
        return store, spec

    # -- Compatibilidad con llamadas antiguas ----------------------------

    def test_legacy_call_without_new_params(self):
        with tempfile.TemporaryDirectory() as directory:
            store, spec = self._make_openvino_store(directory)
            identity, artifact, manifest_path = resolve_openvino_artifact(
                "qwen", store
            )
            self.assertIsNotNone(identity)
            self.assertEqual(artifact.model_id, "qwen")
            self.assertEqual(artifact.backend, "openvino")

    # -- Selección por artifact_id ---------------------------------------

    def test_resolve_by_artifact_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store, spec = self._make_openvino_store(directory)
            identity, artifact, manifest_path = resolve_openvino_artifact(
                "qwen", store, artifact_id=spec.artifact_id
            )
            self.assertIsNotNone(identity)
            self.assertEqual(artifact.artifact_id, spec.artifact_id)

    # -- Selección por content_id ----------------------------------------

    def test_resolve_by_content_id(self):
        with tempfile.TemporaryDirectory() as directory:
            # Publicar ficheros en un directorio temporal para calcular
            # el content_id real del paquete.
            tmp_dir = Path(directory) / "_tmp"
            tmp_dir.mkdir()
            (tmp_dir / "openvino_model.xml").write_bytes(b"<model/>")
            (tmp_dir / "config.json").write_bytes(b'{"x":1}')
            real_cid = _compute_content_id(
                tmp_dir, exclude_paths=frozenset({"manifest.json"})
            )

            store = ModelStore(Path(directory))
            spec = ArtifactSpec(
                model_id="qwen",
                source="huggingface",
                repository="owner/repository",
                filename="openvino_model.xml",
                format="OpenVINO IR",
                backend="openvino",
                quantization="INT4",
                size_bytes=len(b"<model/>"),
                sha256=_checksum(b"<model/>"),
                content_id=real_cid,
                files=("config.json",),
                file_checksums={"config.json": _checksum(b'{"x":1}')},
            )
            # Guardar manifiesto (crea directorio basado en content_id real)
            # y publicar ficheros en el mismo directorio.
            store.save_manifest(spec)
            artifact_dir = store.artifact_directory(spec)
            (artifact_dir / "openvino_model.xml").write_bytes(b"<model/>")
            (artifact_dir / "config.json").write_bytes(b'{"x":1}')

            identity, artifact, manifest_path = resolve_openvino_artifact(
                "qwen", store, content_id=real_cid
            )
            self.assertIsNotNone(identity)
            self.assertEqual(artifact.content_id, real_cid)

    # -- Varios bundles OpenVINO -----------------------------------------

    def test_multiple_openvino_bundles_ambiguous(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec_a = _artifact(
                model_id="qwen",
                filename="openvino_model_a.xml",
                format="OpenVINO IR",
                backend="openvino",
                quantization="INT4",
                content_id="multi-cid-a",
                sha256=_checksum(b"<model-a/>"),
            )
            spec_b = _artifact(
                model_id="qwen",
                filename="openvino_model_b.xml",
                format="OpenVINO IR",
                backend="openvino",
                quantization="INT8",
                content_id="multi-cid-b",
                sha256=_checksum(b"<model-b/>"),
            )
            _save_and_publish(store, spec_a, b"<model-a/>")
            _save_and_publish(store, spec_b, b"<model-b/>")

            # Sin identificador adicional, ambigüedad.
            with self.assertRaises(OpenVINOResolutionError):
                resolve_openvino_artifact("qwen", store)

    def test_multiple_openvino_bundles_by_artifact_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec_a = _artifact(
                model_id="qwen",
                filename="openvino_model_a.xml",
                format="OpenVINO IR",
                backend="openvino",
                quantization="INT4",
                sha256=_checksum(b"<model-a/>"),
            )
            spec_b = _artifact(
                model_id="qwen",
                filename="openvino_model_b.xml",
                format="OpenVINO IR",
                backend="openvino",
                quantization="INT8",
                sha256=_checksum(b"<model-b/>"),
            )
            _save_and_publish(store, spec_a, b"<model-a/>")
            _save_and_publish(store, spec_b, b"<model-b/>")

            identity, artifact, manifest_path = resolve_openvino_artifact(
                "qwen", store, artifact_id=spec_a.artifact_id
            )
            self.assertIsNotNone(identity)
            self.assertEqual(artifact.artifact_id, spec_a.artifact_id)
            self.assertEqual(artifact.filename, "openvino_model_a.xml")

    # -- Exclusión de GGUF -----------------------------------------------

    def test_excludes_gguf_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    filename="qwen-q4.gguf",
                    format="GGUF",
                    backend="gguf",
                    quantization="Q4_K_M",
                    size_bytes=5,
                    sha256=_checksum(b"model"),
                ),
                b"model",
            )
            # No hay artefacto OpenVINO.
            with self.assertRaises(OpenVINOResolutionError):
                resolve_openvino_artifact("qwen", store)

    # -- Ausencia de candidatos ------------------------------------------

    def test_no_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            with self.assertRaises(OpenVINOResolutionError):
                resolve_openvino_artifact("inexistente", store)

    def test_no_verified_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            # Artefacto OpenVINO pero sin verificar (no hay fichero publicado).
            spec = _artifact(
                model_id="qwen",
                filename="openvino_model.xml",
                format="OpenVINO IR",
                backend="openvino",
                quantization="INT4",
                content_id=None,
                sha256=_checksum(b"<model/>"),
            )
            store.save_manifest(spec)
            # No hay fichero publicado -> NOT_DOWNLOADED, no VERIFIED.
            with self.assertRaises(OpenVINOResolutionError):
                resolve_openvino_artifact("qwen", store)

    # -- Ambigüedad ------------------------------------------------------

    def test_ambiguity_without_selector(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec_a = _artifact(
                model_id="qwen",
                filename="openvino_model_a.xml",
                format="OpenVINO IR",
                backend="openvino",
                quantization="INT4",
                content_id="amb-ov-cid-a",
                sha256=_checksum(b"<model-a/>"),
            )
            spec_b = _artifact(
                model_id="qwen",
                filename="openvino_model_b.xml",
                format="OpenVINO IR",
                backend="openvino",
                quantization="INT4",
                content_id="amb-ov-cid-b",
                sha256=_checksum(b"<model-b/>"),
            )
            _save_and_publish(store, spec_a, b"<model-a/>")
            _save_and_publish(store, spec_b, b"<model-b/>")

            with self.assertRaises(OpenVINOResolutionError):
                resolve_openvino_artifact("qwen", store)

    # -- Integridad insuficiente -----------------------------------------

    def test_insufficient_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            # content_id incorrecto -> no supera verificación.
            spec = _artifact(
                model_id="qwen",
                filename="openvino_model.xml",
                format="OpenVINO IR",
                backend="openvino",
                quantization="INT4",
                content_id="wrong-content-id",
                sha256=_checksum(b"<model/>"),
            )
            _save_and_publish(store, spec, b"<model/>")

            # content_id no coincide -> inspect_manifest devuelve FAILED.
            # resolve_openvino_artifact solo acepta VERIFIED.
            with self.assertRaises(OpenVINOResolutionError):
                resolve_openvino_artifact("qwen", store)


if __name__ == "__main__":
    unittest.main()
