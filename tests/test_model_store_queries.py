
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

"""Pruebas de las operaciones de consulta unificada multi-backend de ModelStore.

Cubren: listado de modelos, consulta de artefactos por modelo, filtro por
backend y formato, filtros combinados, estado de integridad, modelos
inexistentes, artefactos corruptos/incompletos, verificación con y sin
``verify``, orden determinista y ausencia de duplicados de ``model_id``.

No se modifican manifests ni bundles existentes; se usan directorios
temporales.
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from castlearq.model_store import ModelStore, StoredArtifact
from castlearq.models import ArtifactSpec, ArtifactState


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
    """Escribe el fichero primario del artefacto en su directorio gestionado."""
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


class ModelStoreQueriesTests(unittest.TestCase):
    # -- 1. ModelStore vacío -----------------------------------------------

    def test_empty_store_list_models(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            self.assertEqual(store.list_models(), [])
            self.assertEqual(store.list_models(verify=True), [])

    def test_empty_store_get_model_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            self.assertEqual(store.get_model_artifacts("qwen"), [])

    def test_empty_store_find_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            self.assertEqual(store.find_artifacts(), [])
            self.assertEqual(store.find_artifacts(backend="gguf"), [])
            self.assertEqual(store.find_artifacts(format="GGUF"), [])

    # -- 2. Un modelo con un artefacto -------------------------------------

    def test_single_model_single_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec = _artifact(model_id="qwen", filename="model-q4.gguf")
            _save_and_publish(store, spec)

            models = store.list_models()
            self.assertEqual(models, ["qwen"])

            artifacts = store.get_model_artifacts("qwen")
            self.assertEqual(len(artifacts), 1)
            self.assertIsInstance(artifacts[0], StoredArtifact)
            self.assertEqual(artifacts[0].artifact.model_id, "qwen")
            self.assertEqual(artifacts[0].artifact.filename, "model-q4.gguf")

    # -- 3. Un modelo con varios artefactos GGUF ---------------------------

    def test_model_with_multiple_gguf_artifacts(self):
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

            artifacts = store.get_model_artifacts("qwen")
            self.assertEqual(len(artifacts), 2)
            quantizations = sorted(
                a.artifact.quantization for a in artifacts if a.artifact
            )
            self.assertEqual(quantizations, ["Q4_K_M", "Q8_0"])

    # -- 4. Un modelo con varios artefactos OpenVINO -----------------------

    def test_model_with_multiple_openvino_artifacts(self):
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

            artifacts = store.get_model_artifacts("qwen")
            self.assertEqual(len(artifacts), 2)
            backends = sorted(
                a.artifact.backend for a in artifacts if a.artifact
            )
            self.assertEqual(backends, ["openvino", "openvino"])
            formats = sorted(
                a.artifact.format for a in artifacts if a.artifact
            )
            self.assertEqual(formats, ["OpenVINO IR", "OpenVINO IR"])

    # -- 5. Un modelo con artefactos GGUF y OpenVINO -----------------------

    def test_model_with_gguf_and_openvino(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec_gguf = _artifact(
                model_id="qwen",
                filename="qwen-q4.gguf",
                format="GGUF",
                backend="gguf",
                quantization="Q4_K_M",
            )
            spec_ov = _artifact(
                model_id="qwen",
                filename="openvino_model.xml",
                format="OpenVINO IR",
                backend="openvino",
                quantization="INT4",
            )
            _save_and_publish(store, spec_gguf)
            _save_and_publish(store, spec_ov)

            artifacts = store.get_model_artifacts("qwen")
            self.assertEqual(len(artifacts), 2)
            backends = sorted(
                a.artifact.backend for a in artifacts if a.artifact
            )
            self.assertEqual(backends, ["gguf", "openvino"])

    # -- 6. Varios modelos independientes ----------------------------------

    def test_multiple_independent_models(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(store, _artifact(model_id="qwen"))
            _save_and_publish(store, _artifact(model_id="llama"))
            _save_and_publish(store, _artifact(model_id="tinyllama"))

            models = store.list_models()
            self.assertEqual(models, ["llama", "qwen", "tinyllama"])

    # -- 7. Filtro por backend ---------------------------------------------

    def test_filter_by_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(
                store,
                _artifact(model_id="qwen", backend="gguf", format="GGUF"),
            )
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    backend="openvino",
                    format="OpenVINO IR",
                    filename="openvino_model.xml",
                ),
            )

            gguf = store.find_artifacts(backend="gguf")
            self.assertEqual(len(gguf), 1)
            self.assertEqual(gguf[0].artifact.backend, "gguf")

            openvino = store.find_artifacts(backend="openvino")
            self.assertEqual(len(openvino), 1)
            self.assertEqual(openvino[0].artifact.backend, "openvino")

    # -- 8. Filtro por formato ---------------------------------------------

    def test_filter_by_format(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(store, _artifact(format="GGUF", backend="gguf"))
            _save_and_publish(
                store,
                _artifact(
                    format="OpenVINO IR",
                    backend="openvino",
                    filename="openvino_model.xml",
                ),
            )

            gguf = store.find_artifacts(format="GGUF")
            self.assertEqual(len(gguf), 1)
            self.assertEqual(gguf[0].artifact.format, "GGUF")

            ov = store.find_artifacts(format="OpenVINO IR")
            self.assertEqual(len(ov), 1)
            self.assertEqual(ov[0].artifact.format, "OpenVINO IR")

    # -- 9. Filtros combinados ---------------------------------------------

    def test_combined_filters(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(
                store,
                _artifact(model_id="qwen", backend="gguf", format="GGUF"),
            )
            _save_and_publish(
                store,
                _artifact(
                    model_id="llama",
                    backend="gguf",
                    format="GGUF",
                    filename="llama-q4.gguf",
                ),
            )
            _save_and_publish(
                store,
                _artifact(
                    model_id="qwen",
                    backend="openvino",
                    format="OpenVINO IR",
                    filename="openvino_model.xml",
                ),
            )

            # modelo + backend
            result = store.find_artifacts(model_id="qwen", backend="gguf")
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].artifact.model_id, "qwen")
            self.assertEqual(result[0].artifact.backend, "gguf")

            # modelo + formato
            result = store.find_artifacts(model_id="qwen", format="OpenVINO IR")
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].artifact.format, "OpenVINO IR")

            # backend + formato (sin modelo)
            result = store.find_artifacts(backend="gguf", format="GGUF")
            self.assertEqual(len(result), 2)

            # modelo + backend + formato
            result = store.find_artifacts(
                model_id="qwen", backend="openvino", format="OpenVINO IR"
            )
            self.assertEqual(len(result), 1)

    # -- 10. Modelo inexistente --------------------------------------------

    def test_nonexistent_model(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            _save_and_publish(store, _artifact(model_id="qwen"))

            self.assertEqual(store.get_model_artifacts("inexistente"), [])
            self.assertEqual(
                store.find_artifacts(model_id="inexistente"), []
            )

    # -- 11. Artefactos incompletos o corruptos ----------------------------

    def test_incomplete_artifact_not_downloaded(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            # Sin fichero primario publicado: estado NOT_DOWNLOADED.
            spec = _artifact(model_id="qwen", size_bytes=5)
            store.save_manifest(spec)

            artifacts = store.get_model_artifacts("qwen", verify=False)
            self.assertEqual(len(artifacts), 1)
            self.assertEqual(artifacts[0].state, ArtifactState.NOT_DOWNLOADED)

    def test_corrupt_manifest_ignored_in_list_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Manifiesto corrupto directamente en el filesystem.
            bad_dir = root / "bad_model" / "bad_artifact"
            bad_dir.mkdir(parents=True)
            (bad_dir / "manifest.json").write_text("{invalid", encoding="utf-8")

            store = ModelStore(root)
            # El manifest corrupto no aporta un model_id valido.
            self.assertEqual(store.list_models(), [])

            # Un modelo valido sigue siendo listable.
            _save_and_publish(store, _artifact(model_id="qwen"))
            self.assertEqual(store.list_models(), ["qwen"])

    # -- 12. Con y sin verificacion de integridad --------------------------

    def test_without_verify_reports_downloaded(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content = b"model"
            spec = _artifact(
                model_id="qwen",
                size_bytes=len(content),
                sha256=_checksum(content),
            )
            _save_and_publish(store, spec, content)

            entry = store.get_model_artifacts("qwen", verify=False)[0]
            self.assertEqual(entry.state, ArtifactState.DOWNLOADED)

    def test_with_verify_reports_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            content = b"model"
            spec = _artifact(
                model_id="qwen",
                size_bytes=len(content),
                sha256=_checksum(content),
            )
            _save_and_publish(store, spec, content)

            entry = store.get_model_artifacts("qwen", verify=True)[0]
            self.assertEqual(entry.state, ArtifactState.VERIFIED)

    def test_verify_failed_on_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec = _artifact(
                model_id="qwen",
                size_bytes=5,
                sha256="0" * 64,
            )
            _save_and_publish(store, spec, b"model")

            entry = store.get_model_artifacts("qwen", verify=True)[0]
            self.assertEqual(entry.state, ArtifactState.FAILED)

    # -- 13. Orden determinista --------------------------------------------

    def test_list_models_deterministic_order(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            for model_id in ("zebra", "alpha", "mid"):
                _save_and_publish(store, _artifact(model_id=model_id))

            first = store.list_models()
            second = store.list_models()
            self.assertEqual(first, second)
            self.assertEqual(first, ["alpha", "mid", "zebra"])

    def test_get_model_artifacts_deterministic_order(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            # Guardados en orden no alfabetico por artifact_id.
            _save_and_publish(
                store, _artifact(model_id="qwen", filename="b.gguf")
            )
            _save_and_publish(
                store, _artifact(model_id="qwen", filename="a.gguf")
            )

            first = store.get_model_artifacts("qwen")
            second = store.get_model_artifacts("qwen")
            self.assertEqual(
                [a.artifact.filename for a in first],
                [a.artifact.filename for a in second],
            )

    # -- 14. Ausencia de duplicacion de model_id ---------------------------

    def test_list_models_no_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            # Varios artefactos del mismo modelo.
            _save_and_publish(
                store, _artifact(model_id="qwen", filename="qwen-q4.gguf")
            )
            _save_and_publish(
                store, _artifact(model_id="qwen", filename="qwen-q8.gguf")
            )
            _save_and_publish(
                store, _artifact(model_id="qwen", filename="qwen-q8.gguf")
            )

            models = store.list_models()
            self.assertEqual(models, ["qwen"])
            self.assertEqual(len(models), len(set(models)))

    # -- Compatibilidad: list_artifacts original sigue funcionando --------

    def test_list_artifacts_original_behavior_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec = _artifact(model_id="qwen")
            _save_and_publish(store, spec)

            entries = store.list_artifacts()
            self.assertEqual(len(entries), 1)
            self.assertIsInstance(entries[0], StoredArtifact)
            self.assertEqual(entries[0].artifact.model_id, "qwen")

    # -- Resultado de consulta conserva ArtifactSpec -----------------------

    def test_query_result_preserves_artifact_spec_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ModelStore(Path(directory))
            spec = _artifact(
                model_id="qwen",
                source="huggingface",
                repository="owner/qwen",
                filename="qwen-q4.gguf",
                format="GGUF",
                backend="gguf",
                quantization="Q4_K_M",
                size_bytes=100,
                sha256=_checksum(b"x" * 100),
            )
            _save_and_publish(store, spec, b"x" * 100)

            entry = store.get_model_artifacts("qwen", verify=True)[0]
            art = entry.artifact
            self.assertIsNotNone(art)
            self.assertEqual(art.model_id, "qwen")
            self.assertEqual(art.format, "GGUF")
            self.assertEqual(art.backend, "gguf")
            self.assertEqual(art.quantization, "Q4_K_M")
            self.assertEqual(art.size_bytes, 100)
            self.assertEqual(art.sha256, _checksum(b"x" * 100))
            self.assertEqual(art.filename, "qwen-q4.gguf")
            self.assertIsNotNone(art.content_id or art.artifact_id)


if __name__ == "__main__":
    unittest.main()
