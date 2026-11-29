import hashlib
import json

import pytest

from castlearq.api import list_artifact_dtos
from castlearq.model_catalog import get_catalog
from castlearq.model_store import ModelStore
from castlearq.models import ArtifactState
from castlearq.resolver import ModelArtifactResolutionError, ModelArtifactResolver
from tests.evaluation_fixtures import gguf_header


def install(store, *, model_id="legacy-gguf", backend=None, format="GGUF", data=None, **overrides):
    data = gguf_header("llama") if data is None else data
    digest = hashlib.sha256(data).hexdigest()
    manifest = store.root / model_id / digest / "manifest.json"
    manifest.parent.mkdir(parents=True)
    payload = {"model_id": model_id, "filename": "model.gguf", "content_id": digest, "format": format}
    if backend is not None:
        payload["backend"] = backend
    payload.update(overrides)
    manifest.write_text(json.dumps(payload))
    (manifest.parent / payload["filename"]).write_bytes(data)
    return manifest, digest


@pytest.mark.parametrize("backend_fields", [{}, {"backend": None}, {"backend": "gguf"}])
def test_resolve_exact_identity_and_agree_with_inventory(tmp_path, backend_fields):
    store = ModelStore(tmp_path)
    manifest, digest = install(store)
    if backend_fields:
        payload = json.loads(manifest.read_bytes())
        payload.update(backend_fields)
        manifest.write_text(json.dumps(payload))
    original = manifest.read_bytes()
    entry = store.inspect_manifest(manifest)
    assert entry.state is ArtifactState.VERIFIED
    assert entry.artifact.backend == "gguf"
    dto, = list_artifact_dtos(store)
    assert (dto.backend, dto.artifact_id, dto.content_id) == ("gguf", digest, digest)
    resolved = ModelArtifactResolver(store).resolve("legacy-gguf", artifact_id=digest, content_id=digest)
    assert resolved.artifact == entry.artifact
    assert resolved.path == manifest.parent / "model.gguf"
    assert manifest.read_bytes() == original
    for conflicting in (
        {"artifact_id": "wrong"}, {"content_id": "wrong"},
        {"artifact_id": digest, "filename": "wrong.gguf"},
        {"content_id": digest, "quantization": "Q4_K_M"},
    ):
        with pytest.raises(ModelArtifactResolutionError):
            ModelArtifactResolver(store).resolve("legacy-gguf", **conflicting)


@pytest.mark.parametrize("options", [
    {"format": "Unknown"}, {"backend": "openvino"}, {"backend": "gguf", "format": "ONNX"},
    {"content_id": None}, {"content_id": "not-a-digest"}, {"files": ["other.bin"]},
    {"data": b"not GGUF"}, {"data": gguf_header()}, {"data": gguf_header("llama", "qwen2")},
])
def test_ambiguous_or_contradictory_legacy_metadata_never_resolves(tmp_path, options):
    store = ModelStore(tmp_path)
    manifest, digest = install(store, **options)
    with pytest.raises(ModelArtifactResolutionError):
        ModelArtifactResolver(store).resolve("legacy-gguf", artifact_id=digest)
    inspected = store.inspect_manifest(manifest, verify=False)
    if options.get("format") != "Unknown":
        assert inspected.message is not None
        assert inspected.state is ArtifactState.FAILED or inspected.artifact.backend is None


@pytest.mark.parametrize("model_id", ["legacy-gguf", get_catalog()[0].model_id])
def test_select_exact_content_with_another_corrupt_artifact_of_the_same_model(tmp_path, model_id):
    store = ModelStore(tmp_path)
    first, digest = install(store, model_id=model_id)
    second, altered = install(store, model_id=model_id, data=gguf_header("qwen2"), filename="other.gguf")
    resolver = ModelArtifactResolver(store)
    assert resolver.resolve(model_id, artifact_id=altered).path == second.parent / "other.gguf"
    (second.parent / "other.gguf").write_bytes(gguf_header("llama"))
    assert resolver.resolve(model_id, artifact_id=digest).path == first.parent / "model.gguf"
    with pytest.raises(ModelArtifactResolutionError):
        resolver.resolve(model_id, artifact_id=altered)


def test_openvino_bundle_remains_openvino(tmp_path):
    store = ModelStore(tmp_path)
    folder = tmp_path / "ov"
    folder.mkdir()
    (folder / "model.xml").write_text("<net/>")
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({
        "model_id": "ov", "filename": "model.xml", "format": "OpenVINO IR", "backend": "openvino",
    }))
    entry = store.inspect_manifest(manifest)
    assert entry.artifact.backend == "openvino" and entry.state is ArtifactState.DOWNLOADED
