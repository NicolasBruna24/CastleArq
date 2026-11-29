"""Pruebas unitarias para el contrato base de evaluación OpenVINO.

Cubre: resolución e identidad, integridad, runtime, dispositivo,
decisión de política y admisión. Usa mocks para OpenVINO; no ejecuta
infierencias ni depende de hardware real.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from castlearq.admission import EvaluationAdmission
from castlearq.evaluation_policy import EvaluationPolicyConfig
from castlearq.execution_preparation import (
    AdmissionDeniedError,
    require_evaluation_admission,
)
from castlearq.importing import _compute_content_id
from castlearq.model_store import ModelStore, StoredArtifact
from castlearq.models import ArtifactSpec, ArtifactState
from castlearq.openvino_admission import (
    OpenVINODecision,
    apply_openvino_policy_to_admission,
    decide_openvino,
    to_openvino_admission,
    _EMPTY_IDENTITY,
)
from castlearq.openvino_compatibility import (
    OpenVINOCompatibilityResult,
    OpenVINORuntimeCapability,
    evaluate_openvino_compatibility,
)
from castlearq.openvino_resolution import (
    OpenVINOArtifactIdentity,
    OpenVINOResolutionError,
    resolve_openvino_artifact,
)
from castlearq.openvino_admission_linkage import (
    OpenVINOAdmission,
    OpenVINOAdmissionProvenance,
    require_openvino_admission,
    _issue_openvino_admission_provenance,
    _identity_digest,
)
from castlearq.runtime_artifact_evidence import (
    ArtifactObservation,
    RuntimeArtifactEvidence,
)
from castlearq.runtime_artifact_evidence_openvino import (
    OpenVINORuntimeObservationError,
)


def _make_artifact_spec(
    model_id: str = "ov-model",
    filename: str = "openvino_model.xml",
    fmt: str = "OpenVINO IR",
    backend: str = "openvino",
    content_id: str | None = None,
    sha256: str | None = None,
    files: tuple[str, ...] = (),
    file_checksums: dict[str, str] | None = None,
) -> ArtifactSpec:
    return ArtifactSpec(
        model_id=model_id,
        source=None,
        repository=None,
        filename=filename,
        format=fmt,
        backend=backend,
        quantization="FP16",
        size_bytes=1024,
        sha256=sha256,
        state=ArtifactState.VERIFIED,
        content_id=content_id,
        files=files,
        file_checksums=file_checksums or {},
    )


def _make_stored_artifact(
    artifact: ArtifactSpec,
    state: ArtifactState = ArtifactState.VERIFIED,
    manifest_path: Path | None = None,
) -> StoredArtifact:
    if manifest_path is None:
        manifest_path = Path("/tmp/store") / model_safe_id(artifact.model_id) / artifact.artifact_id / "manifest.json"
    return StoredArtifact(
        artifact=artifact,
        state=state,
        manifest_path=manifest_path,
    )


def model_safe_id(model_id: str) -> str:
    return __import__("re").sub(r"[^A-Za-z0-9._-]+", "_", model_id.replace("/", "__").replace("\\", "__"))


def _make_runtime_capability(
    available: bool = True,
    devices: tuple[str, ...] = ("CPU", "GPU"),
    genai_available: bool = True,
    reason: str | None = None,
) -> OpenVINORuntimeCapability:
    return OpenVINORuntimeCapability(
        name="OpenVINO Runtime",
        available=available,
        version="2025.0.0",
        supported_devices=devices,
        device_enumeration_status="available" if devices else "no_devices",
        genai_available=genai_available,
        genai_version="2025.0.0",
        reason=reason,
    )


def _make_evidence(observation: ArtifactObservation = ArtifactObservation.POSITIVE) -> RuntimeArtifactEvidence:
    return RuntimeArtifactEvidence(
        runtime_identity="openvino",
        runtime_version="2025.0.0",
        artifact_reference="ref-123",
        artifact_format="openvino ir",
        artifact_architecture=None,
        backend="CPU",
        observation=observation,
        provenance="OpenVINO:read_model device=CPU",
    )


class TestOpenVINOResolution(unittest.TestCase):
    """Pruebas de resolución e identidad de contenido OpenVINO."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = ModelStore(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def _create_manifest_dir(
        self,
        model_id: str,
        artifact_id: str,
        filename: str = "openvino_model.xml",
        content: str = "<xml/>",
        bin_content: bytes = b"\x00",
        manifest_payload: dict | None = None,
        include_content_id: bool = True,
        include_sha256: bool = True,
    ) -> Path:
        model_dir = self.root / model_safe_id(model_id) / artifact_id
        model_dir.mkdir(parents=True)
        (model_dir / filename).write_text(content)
        (model_dir / "openvino_model.bin").write_bytes(bin_content)

        content_bytes = content.encode("utf-8")
        payload = {
            "model_id": model_id,
            "source": None,
            "repository": None,
            "filename": filename,
            "format": "OpenVINO IR",
            "backend": "openvino",
            "quantization": "FP16",
            "size_bytes": len(content_bytes),
        }
        if include_sha256:
            payload["sha256"] = hashlib.sha256(content_bytes).hexdigest()
        if include_content_id:
            # Compute content_id over package dir excluding manifest.json
            payload["content_id"] = _compute_content_id(
                model_dir, exclude_paths=frozenset({"manifest.json"})
            )
        payload["files"] = []
        payload["files_sha256"] = None
        if manifest_payload:
            payload.update(manifest_payload)
        (model_dir / "manifest.json").write_text(json.dumps(payload))
        return model_dir / "manifest.json"

    def test_valid_openvino_artifact_resolution(self):
        manifest_path = self._create_manifest_dir("ov-model", "art-1")
        identity, artifact, resolved_path = resolve_openvino_artifact(
            "ov-model", self.store
        )
        self.assertEqual(resolved_path, manifest_path)
        self.assertEqual(identity.model_id, "ov-model")
        self.assertEqual(artifact.backend, "openvino")
        self.assertEqual(artifact.format, "OpenVINO IR")
        self.assertIsNotNone(identity.content_id)
        self.assertEqual(identity.artifact_id, identity.content_id)

    def test_format_not_openvino(self):
        manifest_path = self._create_manifest_dir(
            "gguf-model", "art-1", filename="model.gguf",
            content="fake", manifest_payload={"format": "GGUF", "backend": None},
            include_content_id=False,
            include_sha256=False,
        )
        with self.assertRaises(OpenVINOResolutionError):
            resolve_openvino_artifact("gguf-model", self.store)

    def test_model_not_found(self):
        with self.assertRaises(OpenVINOResolutionError):
            resolve_openvino_artifact("nonexistent", self.store)

    def test_ambiguous_resolution(self):
        self._create_manifest_dir("ov-model", "art-1")
        self._create_manifest_dir("ov-model", "art-2")
        with self.assertRaises(OpenVINOResolutionError) as ctx:
            resolve_openvino_artifact("ov-model", self.store)
        self.assertIn("ambiguous", str(ctx.exception).lower())

    def test_identity_includes_content_components(self):
        manifest_path = self._create_manifest_dir("ov-model", "art-1")
        identity, artifact, _ = resolve_openvino_artifact("ov-model", self.store)
        self.assertIsNotNone(identity.content_id)
        self.assertIsNotNone(identity.content_fingerprint or identity.content_id)
        self.assertEqual(identity.backend, "openvino")
        self.assertEqual(identity.format, "OpenVINO IR")
        self.assertEqual(identity.filename, "openvino_model.xml")

    def test_content_fingerprint_when_no_content_id(self):
        # Manifest with sha256 but no content_id -> VERIFIED via sha256, fingerprint computed
        model_dir = self.root / model_safe_id("ov-model") / "art-no-id"
        model_dir.mkdir(parents=True)
        xml_content = "<xml/>"
        (model_dir / "openvino_model.xml").write_text(xml_content)
        (model_dir / "openvino_model.bin").write_bytes(b"\x00")
        payload = {
            "model_id": "ov-model",
            "source": None,
            "repository": None,
            "filename": "openvino_model.xml",
            "format": "OpenVINO IR",
            "backend": "openvino",
            "quantization": "FP16",
            "size_bytes": len(xml_content),
            "sha256": hashlib.sha256(xml_content.encode()).hexdigest(),
            "files": [],
            "files_sha256": None,
            # No content_id
        }
        (model_dir / "manifest.json").write_text(json.dumps(payload))
        manifest_path = model_dir / "manifest.json"

        identity, _, _ = resolve_openvino_artifact("ov-model", self.store)
        # content_id is None (not in manifest), so fingerprint should be computed
        self.assertIsNone(identity.content_id)
        self.assertIsNotNone(identity.content_fingerprint)

    def test_invalid_manifest_json(self):
        model_dir = self.root / model_safe_id("bad-model") / "art-1"
        model_dir.mkdir(parents=True)
        (model_dir / "manifest.json").write_text("{not valid json")
        with self.assertRaises(OpenVINOResolutionError):
            resolve_openvino_artifact("bad-model", self.store)


class TestOpenVINOCompatibility(unittest.TestCase):
    """Pruebas del evaluador de compatibilidad OpenVINO."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = ModelStore(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def _create_verified_store(self, model_id: str = "ov-model") -> Path:
        model_dir = self.root / model_safe_id(model_id) / "art-1"
        model_dir.mkdir(parents=True)
        xml_content = "<xml/>"
        (model_dir / "openvino_model.xml").write_text(xml_content)
        (model_dir / "openvino_model.bin").write_bytes(b"\x00")
        payload = {
            "model_id": model_id,
            "source": None,
            "repository": None,
            "filename": "openvino_model.xml",
            "format": "OpenVINO IR",
            "backend": "openvino",
            "quantization": "FP16",
            "size_bytes": len(xml_content),
            "sha256": hashlib.sha256(xml_content.encode()).hexdigest(),
            "files": [],
            "files_sha256": None,
        }
        payload["content_id"] = _compute_content_id(
            model_dir, exclude_paths=frozenset({"manifest.json"})
        )
        (model_dir / "manifest.json").write_text(json.dumps(payload))
        return model_dir / "manifest.json"

    def _make_openvino_mock(self, devices=("CPU", "GPU")):
        openvino_mock = mock.MagicMock()
        openvino_mock.__version__ = "2025.0.0"
        core_mock = mock.MagicMock()
        core_mock.available_devices = devices
        openvino_mock.Core.return_value = core_mock
        return openvino_mock, core_mock

    def _patch_runtime_and_genai(self, available=True, devices=("CPU", "GPU"), genai=True):
        """Mock importlib.import_module for openvino and openvino_genai only."""
        openvino_mock, core_mock = self._make_openvino_mock(devices)

        genai_mock = mock.MagicMock()
        genai_mock.__version__ = "2025.0.0"

        real_import = importlib.import_module

        def fake_import(name, *args, **kwargs):
            if name == "openvino":
                return openvino_mock
            if name == "openvino_genai":
                return genai_mock
            return real_import(name, *args, **kwargs)

        return mock.patch(
            "castlearq.openvino_compatibility.importlib.import_module",
            side_effect=fake_import,
        )

    def test_valid_artifact_evaluated(self):
        self._create_verified_store()
        with self._patch_runtime_and_genai():
            with mock.patch(
                "castlearq.openvino_compatibility.observe_openvino_read",
                return_value=_make_evidence(ArtifactObservation.POSITIVE),
            ), mock.patch(
                "castlearq.openvino_compatibility.observe_openvino_compile",
                return_value=_make_evidence(ArtifactObservation.POSITIVE),
            ):
                result = evaluate_openvino_compatibility(
                    "ov-model", device="CPU", model_store=self.store
                )
        self.assertEqual(result.status, "evaluated")
        self.assertIsNone(result.blocking_outcome)
        self.assertTrue(result.integrity_verified)
        self.assertTrue(result.device_available)
        self.assertTrue(result.format_compatible)
        self.assertIsNotNone(result.artifact_evidence)
        self.assertIsNotNone(result.compile_evidence)

    def test_incorrect_backend(self):
        model_dir = self.root / model_safe_id("ov-model") / "art-1"
        model_dir.mkdir(parents=True)
        (model_dir / "openvino_model.xml").write_text("<xml/>")
        payload = {
            "model_id": "ov-model",
            "source": None,
            "repository": None,
            "filename": "openvino_model.xml",
            "format": "GGUF",
            "backend": "gguf",
            "quantization": "Q4",
            "size_bytes": 5,
            "sha256": hashlib.sha256(b"<xml/>").hexdigest(),
            "files": [],
            "files_sha256": None,
        }
        payload["content_id"] = _compute_content_id(
            model_dir, exclude_paths=frozenset({"manifest.json"})
        )
        (model_dir / "manifest.json").write_text(json.dumps(payload))
        # Non-OpenVINO artifact should not be resolved by OpenVINO resolver
        result = evaluate_openvino_compatibility("ov-model", model_store=self.store)
        self.assertEqual(result.status, "blocked")
        self.assertIsNotNone(result.blocking_outcome)

    def test_model_not_found(self):
        result = evaluate_openvino_compatibility(
            "nonexistent", model_store=self.store
        )
        self.assertEqual(result.status, "blocked")
        self.assertIsNotNone(result.blocking_outcome)

    def test_ambiguous_resolution(self):
        self._create_verified_store("ov-model")
        # Second artifact with same model_id but different artifact_id
        model_dir = self.root / model_safe_id("ov-model") / "art-2"
        model_dir.mkdir(parents=True)
        xml_content = "<xml/>"
        (model_dir / "openvino_model.xml").write_text(xml_content)
        (model_dir / "openvino_model.bin").write_bytes(b"\x00")
        payload = {
            "model_id": "ov-model",
            "source": None,
            "repository": None,
            "filename": "openvino_model.xml",
            "format": "OpenVINO IR",
            "backend": "openvino",
            "quantization": "FP16",
            "size_bytes": len(xml_content),
            "sha256": hashlib.sha256(xml_content.encode()).hexdigest(),
            "files": [],
            "files_sha256": None,
        }
        payload["content_id"] = _compute_content_id(
            model_dir, exclude_paths=frozenset({"manifest.json"})
        )
        (model_dir / "manifest.json").write_text(json.dumps(payload))
        result = evaluate_openvino_compatibility("ov-model", model_store=self.store)
        self.assertEqual(result.status, "blocked")
        self.assertIsNotNone(result.blocking_outcome)

    def test_missing_xml_file(self):
        model_dir = self.root / model_safe_id("ov-model") / "art-1"
        model_dir.mkdir(parents=True)
        (model_dir / "openvino_model.bin").write_bytes(b"\x00")
        payload = {
            "model_id": "ov-model",
            "source": None,
            "repository": None,
            "filename": "openvino_model.xml",
            "format": "OpenVINO IR",
            "backend": "openvino",
            "quantization": "FP16",
            "size_bytes": 5,
            "sha256": hashlib.sha256(b"<xml/>").hexdigest(),
            "files": [],
            "files_sha256": None,
        }
        # Compute content_id even though xml is missing (content_id covers .bin only)
        payload["content_id"] = _compute_content_id(
            model_dir, exclude_paths=frozenset({"manifest.json"})
        )
        (model_dir / "manifest.json").write_text(json.dumps(payload))
        result = evaluate_openvino_compatibility("ov-model", model_store=self.store)
        self.assertEqual(result.status, "blocked")

    def test_missing_bin_file(self):
        model_dir = self.root / model_safe_id("ov-model") / "art-1"
        model_dir.mkdir(parents=True)
        (model_dir / "openvino_model.xml").write_text("<xml/>")
        payload = {
            "model_id": "ov-model",
            "source": None,
            "repository": None,
            "filename": "openvino_model.xml",
            "format": "OpenVINO IR",
            "backend": "openvino",
            "quantization": "FP16",
            "size_bytes": 5,
            "sha256": hashlib.sha256(b"<xml/>").hexdigest(),
            "files": [],
            "files_sha256": None,
        }
        payload["content_id"] = _compute_content_id(
            model_dir, exclude_paths=frozenset({"manifest.json"})
        )
        (model_dir / "manifest.json").write_text(json.dumps(payload))
        result = evaluate_openvino_compatibility("ov-model", model_store=self.store)
        self.assertEqual(result.status, "blocked")

    def test_runtime_unavailable(self):
        self._create_verified_store()
        with mock.patch(
            "castlearq.openvino_compatibility.importlib.import_module",
            side_effect=ImportError("No module named openvino"),
        ):
            result = evaluate_openvino_compatibility(
                "ov-model", model_store=self.store
            )
        self.assertEqual(result.status, "blocked")
        self.assertFalse(result.runtime.available)

    def test_genai_unavailable(self):
        self._create_verified_store()
        openvino_mock, core_mock = self._make_openvino_mock()
        real_import = importlib.import_module

        def fake_import(name, *args, **kwargs):
            if name == "openvino":
                return openvino_mock
            if name == "openvino_genai":
                raise ImportError("No module named openvino_genai")
            return real_import(name, *args, **kwargs)

        with mock.patch(
            "castlearq.openvino_compatibility.importlib.import_module",
            side_effect=fake_import,
        ):
            result = evaluate_openvino_compatibility(
                "ov-model", model_store=self.store
            )
        self.assertEqual(result.status, "blocked")
        self.assertFalse(result.runtime.genai_available)

    def test_device_not_available(self):
        self._create_verified_store()
        with self._patch_runtime_and_genai(devices=("CPU",)):
            result = evaluate_openvino_compatibility(
                "ov-model", device="GPU", model_store=self.store
            )
        self.assertEqual(result.status, "blocked")
        self.assertFalse(result.device_available)

    def test_read_failure(self):
        self._create_verified_store()
        with self._patch_runtime_and_genai():
            with mock.patch(
                "castlearq.openvino_compatibility.observe_openvino_read",
                side_effect=OpenVINORuntimeObservationError(
                    "read failed", operation="read_model", stage="read_model"
                ),
            ):
                result = evaluate_openvino_compatibility(
                    "ov-model", model_store=self.store
                )
        self.assertEqual(result.status, "blocked")
        self.assertIsNotNone(result.blocking_outcome)

    def test_compile_failure(self):
        self._create_verified_store()
        with self._patch_runtime_and_genai():
            with mock.patch(
                "castlearq.openvino_compatibility.observe_openvino_read",
                return_value=_make_evidence(ArtifactObservation.POSITIVE),
            ), mock.patch(
                "castlearq.openvino_compatibility.observe_openvino_compile",
                side_effect=OpenVINORuntimeObservationError(
                    "compile failed", operation="compile_model", stage="compile_model"
                ),
            ):
                result = evaluate_openvino_compatibility(
                    "ov-model", model_store=self.store
                )
        self.assertEqual(result.status, "blocked")
        self.assertIsNotNone(result.blocking_outcome)

    def test_read_evidence_not_positive(self):
        self._create_verified_store()
        with self._patch_runtime_and_genai():
            with mock.patch(
                "castlearq.openvino_compatibility.observe_openvino_read",
                return_value=_make_evidence(ArtifactObservation.UNKNOWN),
            ):
                result = evaluate_openvino_compatibility(
                    "ov-model", model_store=self.store
                )
        self.assertEqual(result.status, "blocked")
        self.assertIsNotNone(result.blocking_outcome)

    def test_compile_evidence_not_positive(self):
        self._create_verified_store()
        with self._patch_runtime_and_genai():
            with mock.patch(
                "castlearq.openvino_compatibility.observe_openvino_read",
                return_value=_make_evidence(ArtifactObservation.POSITIVE),
            ), mock.patch(
                "castlearq.openvino_compatibility.observe_openvino_compile",
                return_value=_make_evidence(ArtifactObservation.UNKNOWN),
            ):
                result = evaluate_openvino_compatibility(
                    "ov-model", model_store=self.store
                )
        self.assertEqual(result.status, "blocked")
        self.assertIsNotNone(result.blocking_outcome)


class TestOpenVINOAdmission(unittest.TestCase):
    """Pruebas de decisión y admisión OpenVINO."""

    def _make_result(
        self,
        status: str = "evaluated",
        blocking_outcome: str | None = None,
        integrity_verified: bool = True,
        format_compatible: bool = True,
        device_available: bool = True,
        artifact_evidence: RuntimeArtifactEvidence | None = None,
        compile_evidence: RuntimeArtifactEvidence | None = None,
    ) -> OpenVINOCompatibilityResult:
        return OpenVINOCompatibilityResult(
            model_id="ov-model",
            artifact=_make_artifact_spec(),
            identity=OpenVINOArtifactIdentity(
                model_id="ov-model",
                artifact_id="cid-123",
                content_id="cid-123",
                sha256="sha-123",
                format="OpenVINO IR",
                backend="openvino",
                filename="openvino_model.xml",
                manifest_path=Path("/tmp/m/manifest.json"),
                artifact_path=Path("/tmp/m/openvino_model.xml"),
                files=(),
                file_checksums={},
                content_fingerprint=None,
            ),
            manifest_path=Path("/tmp/m/manifest.json"),
            runtime=_make_runtime_capability(),
            artifact_evidence=artifact_evidence or _make_evidence(ArtifactObservation.POSITIVE),
            compile_evidence=compile_evidence or _make_evidence(ArtifactObservation.POSITIVE),
            integrity_verified=integrity_verified,
            device_available=device_available,
            format_compatible=format_compatible,
            status=status,
            blocking_outcome=blocking_outcome,
        )

    def test_decide_allow(self):
        result = self._make_result(status="evaluated")
        decision = decide_openvino(result)
        self.assertEqual(decision.verdict, "allow")
        self.assertIn("OPENVINO_COMPATIBLE_PASS", decision.reasons)

    def test_decide_deny_integrity(self):
        result = self._make_result(integrity_verified=False)
        decision = decide_openvino(result)
        self.assertEqual(decision.verdict, "deny")

    def test_decide_deny_format(self):
        result = self._make_result(format_compatible=False)
        decision = decide_openvino(result)
        self.assertEqual(decision.verdict, "deny")

    def test_decide_deny_device(self):
        result = self._make_result(device_available=False)
        decision = decide_openvino(result)
        self.assertEqual(decision.verdict, "deny")

    def test_decide_escalate_insufficient_read_evidence(self):
        result = self._make_result(
            artifact_evidence=_make_evidence(ArtifactObservation.UNKNOWN)
        )
        decision = decide_openvino(result)
        self.assertEqual(decision.verdict, "escalate")

    def test_decide_escalate_insufficient_compile_evidence(self):
        result = self._make_result(
            compile_evidence=_make_evidence(ArtifactObservation.UNKNOWN)
        )
        decision = decide_openvino(result)
        self.assertEqual(decision.verdict, "escalate")

    def test_decide_deny_blocked_status(self):
        result = self._make_result(
            status="blocked",
            blocking_outcome="OpenVINO runtime is not available",
        )
        decision = decide_openvino(result)
        self.assertEqual(decision.verdict, "deny")

    def test_apply_admission_allow(self):
        result = self._make_result(status="evaluated")
        outcome = apply_openvino_policy_to_admission(result)
        self.assertIsInstance(outcome, OpenVINOAdmission)
        self.assertEqual(outcome.admission.status, "evaluated")
        self.assertEqual(outcome.admission.verdict, "compatible")
        self.assertIs(outcome.identity, result.identity)

    def test_apply_admission_deny(self):
        result = self._make_result(integrity_verified=False)
        outcome = apply_openvino_policy_to_admission(result)
        self.assertEqual(outcome.admission.status, "evaluated")
        self.assertEqual(outcome.admission.verdict, "blocked")

    def test_apply_admission_none_result(self):
        outcome = apply_openvino_policy_to_admission(None)
        self.assertEqual(outcome.admission.status, "blocked")
        self.assertEqual(outcome.admission.verdict, None)
        self.assertIs(outcome.identity, _EMPTY_IDENTITY)

    def test_to_openvino_admission(self):
        result = self._make_result(status="evaluated")
        admission = to_openvino_admission(result)
        self.assertIsInstance(admission, OpenVINOAdmission)
        self.assertIsInstance(admission.admission, EvaluationAdmission)
        self.assertEqual(admission.admission.status, "evaluated")
        self.assertEqual(admission.admission.verdict, "compatible")

    def test_require_evaluation_admission_accepts_valid(self):
        result = self._make_result(status="evaluated")
        outcome = apply_openvino_policy_to_admission(result)
        # Should not raise
        require_evaluation_admission(outcome.admission)

    def test_require_evaluation_admission_rejects_invalid(self):
        # An admission without a valid seal should be rejected
        bad_admission = EvaluationAdmission(status="evaluated", verdict="compatible")
        with self.assertRaises(Exception):
            require_evaluation_admission(bad_admission)

    def test_admission_seal_belongs_to_instance(self):
        result = self._make_result(status="evaluated")
        outcome = apply_openvino_policy_to_admission(result)
        admission = outcome.admission
        provenance = getattr(admission, "_admission_provenance", None)
        self.assertIsNotNone(provenance)
        self.assertTrue(provenance.belongs_to(admission))

    def test_admission_links_to_artifact_identity(self):
        result = self._make_result(status="evaluated")
        outcome = apply_openvino_policy_to_admission(result)
        self.assertIs(outcome.identity, result.identity)
        self.assertEqual(outcome.identity.model_id, "ov-model")
        self.assertEqual(outcome.identity.content_id, "cid-123")

    def test_policy_reasons_structured(self):
        result = self._make_result(status="evaluated")
        decision = decide_openvino(result)
        self.assertIsInstance(decision.reasons, tuple)
        for reason in decision.reasons:
            self.assertIsInstance(reason, str)
            self.assertTrue(len(reason) > 0)

    def test_different_artifact_identity_not_confused(self):
        """Two different artifacts should produce different identities."""
        manifest_path1 = Path("/tmp/store/a/art-1/manifest.json")
        manifest_path2 = Path("/tmp/store/a/art-2/manifest.json")
        identity1 = OpenVINOArtifactIdentity(
            model_id="ov-model",
            artifact_id="cid-a",
            content_id="cid-a",
            sha256="sha-a",
            format="OpenVINO IR",
            backend="openvino",
            filename="openvino_model.xml",
            manifest_path=manifest_path1,
            artifact_path=Path("/tmp/store/a/art-1/openvino_model.xml"),
            files=(),
            file_checksums={},
            content_fingerprint=None,
        )
        identity2 = OpenVINOArtifactIdentity(
            model_id="ov-model",
            artifact_id="cid-b",
            content_id="cid-b",
            sha256="sha-b",
            format="OpenVINO IR",
            backend="openvino",
            filename="openvino_model.xml",
            manifest_path=manifest_path2,
            artifact_path=Path("/tmp/store/a/art-2/openvino_model.xml"),
            files=(),
            file_checksums={},
            content_fingerprint=None,
        )
        self.assertNotEqual(identity1, identity2)
        self.assertNotEqual(identity1.content_id, identity2.content_id)


class TestOpenVINOAdmissionLinkage(unittest.TestCase):
    """Pruebas de vinculación de identidad y admisión OpenVINO."""

    def _make_outcome(
        self,
        status: str = "evaluated",
        blocking_outcome: str | None = None,
        integrity_verified: bool = True,
        format_compatible: bool = True,
        device_available: bool = True,
        verdict: str = "compatible",
    ) -> OpenVINOAdmission:
        """Crea una OpenVINOAdmission vinculada a su identidad."""
        result = OpenVINOCompatibilityResult(
            model_id="ov-model",
            artifact=_make_artifact_spec(),
            identity=OpenVINOArtifactIdentity(
                model_id="ov-model",
                artifact_id="cid-123",
                content_id="cid-123",
                sha256="sha-123",
                format="OpenVINO IR",
                backend="openvino",
                filename="openvino_model.xml",
                manifest_path=Path("/tmp/m/manifest.json"),
                artifact_path=Path("/tmp/m/openvino_model.xml"),
                files=(),
                file_checksums={},
                content_fingerprint=None,
            ),
            manifest_path=Path("/tmp/m/manifest.json"),
            runtime=_make_runtime_capability(),
            artifact_evidence=_make_evidence(ArtifactObservation.POSITIVE),
            compile_evidence=_make_evidence(ArtifactObservation.POSITIVE),
            integrity_verified=integrity_verified,
            device_available=device_available,
            format_compatible=format_compatible,
            status=status,
            blocking_outcome=blocking_outcome,
        )
        return apply_openvino_policy_to_admission(result)

    def _make_different_identity(self) -> OpenVINOArtifactIdentity:
        return OpenVINOArtifactIdentity(
            model_id="ov-model",
            artifact_id="cid-999",
            content_id="cid-999",
            sha256="sha-999",
            format="OpenVINO IR",
            backend="openvino",
            filename="openvino_model.xml",
            manifest_path=Path("/tmp/m2/manifest.json"),
            artifact_path=Path("/tmp/m2/openvino_model.xml"),
            files=(),
            file_checksums={},
            content_fingerprint=None,
        )

    # --- Tests de admisión válida con identidad original ---

    def test_valid_admission_with_original_identity(self):
        """Una admisión válida con su identidad original pasa la validación."""
        outcome = self._make_outcome()
        bound = outcome
        expected = outcome.identity
        # Should not raise
        require_openvino_admission(bound, expected)

    def test_bound_admission_has_provenance_seal(self):
        """La admisión vinculada tiene sello de procedencia OpenVINO."""
        outcome = self._make_outcome()
        bound = outcome
        self.assertIsInstance(bound.provenance, OpenVINOAdmissionProvenance)
        self.assertTrue(
            bound.provenance.belongs_to(bound.admission, bound.identity)
        )

    def test_bound_admission_has_transversal_seal(self):
        """La admisión vinculada tiene sello transversal válido."""
        outcome = self._make_outcome()
        bound = outcome
        # require_evaluation_admission should not raise
        require_evaluation_admission(bound.admission)

    # --- Tests de reutilización con identidad diferente ---

    def test_reuse_admission_with_different_content_id(self):
        """Una admisión válida para el artefacto A no autoriza el artefacto B."""
        outcome = self._make_outcome()
        bound = outcome
        different = self._make_different_identity()
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(bound, different)

    def test_reuse_admission_with_different_content_fingerprint(self):
        """Reutilización con diferente content_fingerprint es rechazada."""
        outcome = self._make_outcome()
        bound = outcome

        # Same model_id and artifact_id, different fingerprint
        different_fp = OpenVINOArtifactIdentity(
            model_id="ov-model",
            artifact_id="cid-123",
            content_id=None,
            sha256="sha-123",
            format="OpenVINO IR",
            backend="openvino",
            filename="openvino_model.xml",
            manifest_path=Path("/tmp/m/manifest.json"),
            artifact_path=Path("/tmp/m/openvino_model.xml"),
            files=(),
            file_checksums={},
            content_fingerprint="different-fingerprint-xyz",
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(bound, different_fp)

    def test_same_model_id_artifact_id_different_content(self):
        """Mismo model_id y artifact_id pero contenido diferente es rechazado."""
        outcome = self._make_outcome()
        bound = outcome

        # Same model_id and artifact_id, different content_id
        same_meta_diff_content = OpenVINOArtifactIdentity(
            model_id="ov-model",
            artifact_id="cid-123",
            content_id="different-content-id",
            sha256="sha-123",
            format="OpenVINO IR",
            backend="openvino",
            filename="openvino_model.xml",
            manifest_path=Path("/tmp/m/manifest.json"),
            artifact_path=Path("/tmp/m/openvino_model.xml"),
            files=(),
            file_checksums={},
            content_fingerprint=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(bound, same_meta_diff_content)

    def test_changed_sha256_primary_file(self):
        """Cambio de SHA-256 del artefacto principal es rechazado."""
        outcome = self._make_outcome()
        bound = outcome

        different_sha = OpenVINOArtifactIdentity(
            model_id="ov-model",
            artifact_id="cid-123",
            content_id="cid-123",
            sha256="different-sha-256-hash",
            format="OpenVINO IR",
            backend="openvino",
            filename="openvino_model.xml",
            manifest_path=Path("/tmp/m/manifest.json"),
            artifact_path=Path("/tmp/m/openvino_model.xml"),
            files=(),
            file_checksums={},
            content_fingerprint=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(bound, different_sha)

    # --- Tests de identidad incompleta ---

    def test_incomplete_identity_rejected(self):
        """Identidad sin content_id ni content_fingerprint es rechazada."""
        outcome = self._make_outcome()
        bound = outcome

        incomplete = OpenVINOArtifactIdentity(
            model_id="ov-model",
            artifact_id="cid-123",
            content_id=None,
            sha256=None,
            format="OpenVINO IR",
            backend="openvino",
            filename="openvino_model.xml",
            manifest_path=Path("/tmp/m/manifest.json"),
            artifact_path=Path("/tmp/m/openvino_model.xml"),
            files=(),
            file_checksums={},
            content_fingerprint=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(bound, incomplete)

    # --- Tests de admisión sin sello válido ---

    def test_admission_without_openvino_seal_rejected(self):
        """Admisión sin sello OpenVINO es rechazada."""
        outcome = self._make_outcome()
        # Create OpenVINOAdmission without provenance (manually constructed)
        bare = OpenVINOAdmission(
            admission=outcome.admission,
            identity=outcome.identity,
            decision=outcome.decision,
            provenance=None,
        )
        expected = outcome.identity
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(bare, expected)

    def test_admission_without_valid_transversal_seal_rejected(self):
        """Admisión sin sello transversal válido es rechazada."""
        outcome = self._make_outcome()
        bound = outcome

        # Build an admission without transversal seal
        from castlearq.admission import EvaluationAdmission as _EA

        bare_admission = _EA(status="evaluated", verdict="compatible")
        # Manually create an OpenVINOAdmission with bad transversal seal
        provenance = _issue_openvino_admission_provenance(
            bare_admission, bound.identity
        )
        bad_bound = OpenVINOAdmission(
            admission=bare_admission,
            identity=bound.identity,
            decision=bound.decision,
            provenance=provenance,
        )
        expected = bound.identity
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(bad_bound, expected)

    def test_manually_constructed_admission_rejected(self):
        """Objeto construido manualmente que imita admisión legítima es rechazado."""
        from castlearq.admission import EvaluationAdmission as _EA

        manually_built = _EA(status="evaluated", verdict="compatible")
        identity = OpenVINOArtifactIdentity(
            model_id="ov-model",
            artifact_id="cid-123",
            content_id="cid-123",
            sha256="sha-123",
            format="OpenVINO IR",
            backend="openvino",
            filename="openvino_model.xml",
            manifest_path=Path("/tmp/m/manifest.json"),
            artifact_path=Path("/tmp/m/openvino_model.xml"),
            files=(),
            file_checksums={},
            content_fingerprint=None,
        )
        # No provenance seal at all
        fake_bound = OpenVINOAdmission(
            admission=manually_built,
            identity=identity,
            decision=OpenVINODecision(
                verdict="allow",
                reasons=("OPENVINO_COMPATIBLE_PASS",),
                policy_id="openvino-strict-v1",
            ),
            provenance=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(fake_bound, identity)

    # --- Tests de admisión bloqueada/insuficiente ---

    def test_blocked_admission_not_authorized(self):
        """Admisión bloqueada no se utiliza como autorización."""
        blocked_result = OpenVINOCompatibilityResult(
            model_id="ov-model",
            artifact=_make_artifact_spec(),
            identity=OpenVINOArtifactIdentity(
                model_id="ov-model",
                artifact_id="cid-123",
                content_id="cid-123",
                sha256="sha-123",
                format="OpenVINO IR",
                backend="openvino",
                filename="openvino_model.xml",
                manifest_path=Path("/tmp/m/manifest.json"),
                artifact_path=Path("/tmp/m/openvino_model.xml"),
                files=(),
                file_checksums={},
                content_fingerprint=None,
            ),
            manifest_path=Path("/tmp/m/manifest.json"),
            runtime=_make_runtime_capability(),
            artifact_evidence=None,
            compile_evidence=None,
            integrity_verified=False,
            device_available=False,
            format_compatible=False,
            status="blocked",
            blocking_outcome="runtime unavailable",
        )
        blocked_outcome = apply_openvino_policy_to_admission(blocked_result)
        blocked_bound = blocked_outcome
        expected = blocked_bound.identity
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(blocked_bound, expected)

    def test_insufficient_evidence_admission_not_authorized(self):
        """Admisión insuficiente no se utiliza como autorización."""
        insufficient_result = OpenVINOCompatibilityResult(
            model_id="ov-model",
            artifact=_make_artifact_spec(),
            identity=OpenVINOArtifactIdentity(
                model_id="ov-model",
                artifact_id="cid-123",
                content_id="cid-123",
                sha256="sha-123",
                format="OpenVINO IR",
                backend="openvino",
                filename="openvino_model.xml",
                manifest_path=Path("/tmp/m/manifest.json"),
                artifact_path=Path("/tmp/m/openvino_model.xml"),
                files=(),
                file_checksums={},
                content_fingerprint=None,
            ),
            manifest_path=Path("/tmp/m/manifest.json"),
            runtime=_make_runtime_capability(),
            artifact_evidence=_make_evidence(ArtifactObservation.UNKNOWN),
            compile_evidence=None,
            integrity_verified=True,
            device_available=True,
            format_compatible=True,
            status="evaluated",
            blocking_outcome="insufficient evidence",
        )
        insufficient_outcome = apply_openvino_policy_to_admission(insufficient_result)
        insufficient_bound = insufficient_outcome
        expected = insufficient_bound.identity
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(insufficient_bound, expected)

    # --- Tests de alteración de identidad después de emitir ---

    def test_altered_identity_after_admission_rejected(self):
        """Alteración del objeto de identidad después de emitir es rechazada."""
        outcome = self._make_outcome()
        bound = outcome

        # Create a mutated copy with different content_id
        mutated = OpenVINOArtifactIdentity(
            model_id=bound.identity.model_id,
            artifact_id=bound.identity.artifact_id,
            content_id="mutated-content-id",
            sha256=bound.identity.sha256,
            format=bound.identity.format,
            backend=bound.identity.backend,
            filename=bound.identity.filename,
            manifest_path=bound.identity.manifest_path,
            artifact_path=bound.identity.artifact_path,
            files=bound.identity.files,
            file_checksums=bound.identity.file_checksums,
            content_fingerprint=bound.identity.content_fingerprint,
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(bound, mutated)

    # --- Tests de admisiones independientes ---

    def test_two_independent_admissions_for_different_identities(self):
        """Dos admisiones independientes son válidas para sus propias identidades."""
        outcome1 = self._make_outcome()
        bound1 = outcome1

        # Second outcome with a different identity (different content_id)
        result2 = OpenVINOCompatibilityResult(
            model_id="ov-model-2",
            artifact=_make_artifact_spec(model_id="ov-model-2"),
            identity=OpenVINOArtifactIdentity(
                model_id="ov-model-2",
                artifact_id="cid-456",
                content_id="cid-456",
                sha256="sha-456",
                format="OpenVINO IR",
                backend="openvino",
                filename="openvino_model.xml",
                manifest_path=Path("/tmp/m2/manifest.json"),
                artifact_path=Path("/tmp/m2/openvino_model.xml"),
                files=(),
                file_checksums={},
                content_fingerprint=None,
            ),
            manifest_path=Path("/tmp/m2/manifest.json"),
            runtime=_make_runtime_capability(),
            artifact_evidence=_make_evidence(ArtifactObservation.POSITIVE),
            compile_evidence=_make_evidence(ArtifactObservation.POSITIVE),
            integrity_verified=True,
            device_available=True,
            format_compatible=True,
            status="evaluated",
            blocking_outcome=None,
        )
        outcome2 = apply_openvino_policy_to_admission(result2)
        bound2 = outcome2

        # Each admission is valid for its own identity
        require_openvino_admission(bound1, bound1.identity)
        require_openvino_admission(bound2, bound2.identity)

        # But not cross-authorized
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(bound1, bound2.identity)
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(bound2, bound1.identity)

    def test_none_admission_rejected(self):
        """None como admisión es rechazada."""
        identity = OpenVINOArtifactIdentity(
            model_id="ov-model",
            artifact_id="cid-123",
            content_id="cid-123",
            sha256="sha-123",
            format="OpenVINO IR",
            backend="openvino",
            filename="openvino_model.xml",
            manifest_path=Path("/tmp/m/manifest.json"),
            artifact_path=Path("/tmp/m/openvino_model.xml"),
            files=(),
            file_checksums={},
            content_fingerprint=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(None, identity)

    def test_provenance_digest_matches_expected(self):
        """El resumen del sello coincide con el resumen de la identidad esperada."""
        outcome = self._make_outcome()
        bound = outcome
        expected = outcome.identity
        expected_digest = _identity_digest(expected)
        self.assertEqual(bound.provenance.identity_digest, expected_digest)


class TestOpenVINOAdmissionAdversarial(unittest.TestCase):
    """Pruebas adversariales que reproducen el ataque de D1-A.

    Verifica que no existe una ruta pública para tomar una admisión legítima
    de un artefacto A y emitir una nueva vinculación para un artefacto B.
    """

    def _make_result_a(self) -> OpenVINOCompatibilityResult:
        """Resultado legítimo para el artefacto A."""
        return OpenVINOCompatibilityResult(
            model_id="model-a",
            artifact=_make_artifact_spec(model_id="model-a"),
            identity=OpenVINOArtifactIdentity(
                model_id="model-a",
                artifact_id="cid-a",
                content_id="cid-a",
                sha256="sha-a",
                format="OpenVINO IR",
                backend="openvino",
                filename="model-a.xml",
                manifest_path=Path("/tmp/a/manifest.json"),
                artifact_path=Path("/tmp/a/model-a.xml"),
                files=(),
                file_checksums={},
                content_fingerprint=None,
            ),
            manifest_path=Path("/tmp/a/manifest.json"),
            runtime=_make_runtime_capability(),
            artifact_evidence=_make_evidence(ArtifactObservation.POSITIVE),
            compile_evidence=_make_evidence(ArtifactObservation.POSITIVE),
            integrity_verified=True,
            device_available=True,
            format_compatible=True,
            status="evaluated",
            blocking_outcome=None,
        )

    def _make_result_b(self) -> OpenVINOCompatibilityResult:
        """Resultado alternativo para el artefacto B."""
        return OpenVINOCompatibilityResult(
            model_id="model-b",
            artifact=_make_artifact_spec(model_id="model-b"),
            identity=OpenVINOArtifactIdentity(
                model_id="model-b",
                artifact_id="cid-b",
                content_id="cid-b",
                sha256="sha-b",
                format="OpenVINO IR",
                backend="openvino",
                filename="model-b.xml",
                manifest_path=Path("/tmp/b/manifest.json"),
                artifact_path=Path("/tmp/b/model-b.xml"),
                files=(),
                file_checksums={},
                content_fingerprint=None,
            ),
            manifest_path=Path("/tmp/b/manifest.json"),
            runtime=_make_runtime_capability(),
            artifact_evidence=_make_evidence(ArtifactObservation.POSITIVE),
            compile_evidence=_make_evidence(ArtifactObservation.POSITIVE),
            integrity_verified=True,
            device_available=True,
            format_compatible=True,
            status="evaluated",
            blocking_outcome=None,
        )

    def test_no_public_api_to_bind_admission_a_to_identity_b(self):
        """No existe una API pública para vincular admisión de A con identidad B.

        Reproduce el ataque de D1-A:
        1. Crear resultado legítimo A.
        2. Obtener admisión válida A.
        3. Crear resultado alternativo B.
        4. Intentar reutilizar la admisión A con B.
        5. Comprobar que no existe una API pública que permita emitir esa vinculación.
        """
        outcome_a = apply_openvino_policy_to_admission(self._make_result_a())
        admission_a = outcome_a.admission
        identity_b = self._make_result_b().identity

        # Verificar que la admisión A es válida para su propia identidad
        require_openvino_admission(outcome_a, outcome_a.identity)

        # Verificar que no hay función pública bind_openvino_admission_to_identity
        # (fue eliminada). El único modo de crear un sello es
        # _issue_openvino_admission_provenance (módulo privado, prefijo guion
        # bajo), que no debe usarse desde fuera del módulo de emisión.
        import castlearq.openvino_admission_linkage as linkage_mod

        self.assertFalse(
            hasattr(linkage_mod, "bind_openvino_admission_to_identity"),
            "bind_openvino_admission_to_identity debe haber sido eliminada",
        )

        # Intentar construir manualmente un OpenVINOAdmission con admisión A
        # e identidad B: debe fallar porque no hay sello que vincule A con B.
        from castlearq.admission import EvaluationAdmission as _EA

        # No podemos crear un sello válido para (admission_a, identity_b) porque
        # _issue_openvino_admission_provenance es interna y solo se llama desde
        # apply_openvino_policy_to_admission durante la emisión original.
        # Construir manualmente sin sello:
        fake_bound = OpenVINOAdmission(
            admission=admission_a,
            identity=identity_b,
            decision=outcome_a.decision,
            provenance=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(fake_bound, identity_b)

    def test_admission_a_cannot_authorize_b(self):
        """Una admisión válida para A no autoriza B aunque compartan metadatos."""
        outcome_a = apply_openvino_policy_to_admission(self._make_result_a())
        outcome_b = apply_openvino_policy_to_admission(self._make_result_b())

        # Cada admisión es válida para su propia identidad
        require_openvino_admission(outcome_a, outcome_a.identity)
        require_openvino_admission(outcome_b, outcome_b.identity)

        # Pero no cruzadas
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(outcome_a, outcome_b.identity)
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(outcome_b, outcome_a.identity)

    def test_same_metadata_different_content_rejected(self):
        """Mismo model_id y artifact_id, contenido diferente: rechazado."""
        outcome_a = apply_openvino_policy_to_admission(self._make_result_a())

        # Misma metadata pero contenido diferente
        diff_content = OpenVINOArtifactIdentity(
            model_id="model-a",
            artifact_id="cid-a",
            content_id="different-content-id",
            sha256="sha-a",
            format="OpenVINO IR",
            backend="openvino",
            filename="model-a.xml",
            manifest_path=Path("/tmp/a/manifest.json"),
            artifact_path=Path("/tmp/a/model-a.xml"),
            files=(),
            file_checksums={},
            content_fingerprint=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(outcome_a, diff_content)

    def test_manual_admission_without_provenance_rejected(self):
        """Admisión construida manualmente sin sello OpenVINO es rechazada."""
        from castlearq.admission import EvaluationAdmission as _EA

        manual_admission = _EA(status="evaluated", verdict="compatible")
        identity = self._make_result_a().identity
        fake = OpenVINOAdmission(
            admission=manual_admission,
            identity=identity,
            decision=OpenVINODecision(
                verdict="allow",
                reasons=("OPENVINO_COMPATIBLE_PASS",),
                policy_id="openvino-strict-v1",
            ),
            provenance=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(fake, identity)

    def test_dataclasses_replace_on_identity_rejected(self):
        """Sustitución de identidad mediante dataclasses.replace es rechazada."""
        outcome_a = apply_openvino_policy_to_admission(self._make_result_a())
        from dataclasses import replace

        mutated = replace(
            outcome_a.identity,
            content_id="mutated-content-id",
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(outcome_a, mutated)

    def test_substitute_transversal_admission_rejected(self):
        """Sustitución de admisión transversal es rechazada."""
        from castlearq.admission import EvaluationAdmission as _EA

        outcome_a = apply_openvino_policy_to_admission(self._make_result_a())

        # Crear admisión transversal falsa (sin sello)
        fake_admission = _EA(status="evaluated", verdict="compatible")
        fake_bound = OpenVINOAdmission(
            admission=fake_admission,
            identity=outcome_a.identity,
            decision=outcome_a.decision,
            provenance=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(fake_bound, outcome_a.identity)

    def test_substitute_provenance_rejected(self):
        """Sustitución de procedencia OpenVINO es rechazada."""
        outcome_a = apply_openvino_policy_to_admission(self._make_result_a())
        outcome_b = apply_openvino_policy_to_admission(self._make_result_b())

        # Intentar usar la procedencia de B con la admisión de A
        mixed = OpenVINOAdmission(
            admission=outcome_a.admission,
            identity=outcome_a.identity,
            decision=outcome_a.decision,
            provenance=outcome_b.provenance,
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(mixed, outcome_a.identity)

    def test_blocked_admission_not_authorized(self):
        """Admisión bloqueada no se utiliza como autorización."""
        blocked_result = self._make_result_a()
        blocked_result = OpenVINOCompatibilityResult(
            model_id="model-a",
            artifact=blocked_result.artifact,
            identity=blocked_result.identity,
            manifest_path=blocked_result.manifest_path,
            runtime=blocked_result.runtime,
            artifact_evidence=None,
            compile_evidence=None,
            integrity_verified=False,
            device_available=False,
            format_compatible=False,
            status="blocked",
            blocking_outcome="runtime unavailable",
        )
        blocked_admission = apply_openvino_policy_to_admission(blocked_result)
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(blocked_admission, blocked_admission.identity)

    def test_insufficient_evidence_admission_not_authorized(self):
        """Admisión insuficiente no se utiliza como autorización."""
        insufficient_result = self._make_result_a()
        insufficient_result = OpenVINOCompatibilityResult(
            model_id="model-a",
            artifact=insufficient_result.artifact,
            identity=insufficient_result.identity,
            manifest_path=insufficient_result.manifest_path,
            runtime=insufficient_result.runtime,
            artifact_evidence=_make_evidence(ArtifactObservation.UNKNOWN),
            compile_evidence=None,
            integrity_verified=True,
            device_available=True,
            format_compatible=True,
            status="evaluated",
            blocking_outcome="insufficient evidence",
        )
        insufficient_admission = apply_openvino_policy_to_admission(
            insufficient_result
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(
                insufficient_admission, insufficient_admission.identity
            )

    def test_incomplete_identity_rejected(self):
        """Identidad sin content_id ni content_fingerprint es rechazada."""
        outcome_a = apply_openvino_policy_to_admission(self._make_result_a())
        incomplete = OpenVINOArtifactIdentity(
            model_id="model-a",
            artifact_id="cid-a",
            content_id=None,
            sha256=None,
            format="OpenVINO IR",
            backend="openvino",
            filename="model-a.xml",
            manifest_path=Path("/tmp/a/manifest.json"),
            artifact_path=Path("/tmp/a/model-a.xml"),
            files=(),
            file_checksums={},
            content_fingerprint=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(outcome_a, incomplete)

    def test_none_admission_rejected(self):
        """None como admisión es rechazada."""
        identity = self._make_result_a().identity
        with self.assertRaises(AdmissionDeniedError):
            require_openvino_admission(None, identity)


if __name__ == "__main__":
    unittest.main()
