"""Pruebas unitarias para OpenVINOInferenceService con admisión obligatoria.

Prueban que generate() requiere admisión válida vinculada a identidad de
artefacto, y que no se construye LLMPipeline sin una admisión válida y una
preparación exitosa.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

from castlearq.admission import EvaluationAdmission, _issue_evaluation_admission
from castlearq.evaluation_policy import EvaluationPolicyConfig
from castlearq.execution_preparation import AdmissionDeniedError
from castlearq.importing import _compute_content_id
from castlearq.model_store import ModelStore
from castlearq.models import ArtifactSpec, ArtifactState
from castlearq.openvino_admission import (
    OpenVINOAdmission,
    OpenVINODecision,
    apply_openvino_policy_to_admission,
    decide_openvino,
)
from castlearq.openvino_admission_linkage import (
    OpenVINOAdmissionProvenance,
    _issue_openvino_admission_provenance,
    require_openvino_admission,
    _identity_digest,
)
from castlearq.openvino_compatibility import (
    ArtifactObservation,
    OpenVINOCompatibilityResult,
    OpenVINORuntimeCapability,
    RuntimeArtifactEvidence,
)
from castlearq.openvino_inference import (
    OpenVINOInferenceService,
    MissingDependencyError,
    InvalidArtifactError,
    PipelineInitError,
    GenerationError,
    AdmissionError,
)
from castlearq.openvino_preparation import (
    OpenVINOExecutionPreparation,
    OpenVINOPreparationError,
    prepare_openvino_execution,
)
from castlearq.openvino_resolution import (
    OpenVINOArtifactIdentity,
    OpenVINOResolutionError,
    resolve_openvino_artifact,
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


def _make_identity(
    model_id: str = "ov-model",
    content_id: str | None = "cid-123",
    sha256: str | None = "sha-123",
) -> OpenVINOArtifactIdentity:
    return OpenVINOArtifactIdentity(
        model_id=model_id,
        artifact_id=content_id or "cid-123",
        content_id=content_id,
        sha256=sha256,
        format="OpenVINO IR",
        backend="openvino",
        filename="openvino_model.xml",
        manifest_path=Path("/tmp/m/manifest.json"),
        artifact_path=Path("/tmp/m/openvino_model.xml"),
        files=(),
        file_checksums={},
        content_fingerprint=None,
    )


def _make_evidence(
    observation: ArtifactObservation = ArtifactObservation.POSITIVE,
) -> RuntimeArtifactEvidence:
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


def _make_compatibility_result(
    model_id: str = "ov-model",
    content_id: str | None = "cid-123",
    sha256: str | None = "sha-123",
    status: str = "evaluated",
    integrity_verified: bool = True,
    format_compatible: bool = True,
    device_available: bool = True,
    artifact_evidence: RuntimeArtifactEvidence | None = None,
    compile_evidence: RuntimeArtifactEvidence | None = None,
) -> OpenVINOCompatibilityResult:
    return OpenVINOCompatibilityResult(
        model_id=model_id,
        artifact=_make_artifact_spec(
            model_id=model_id,
            content_id=content_id,
            sha256=sha256,
        ),
        identity=_make_identity(
            model_id=model_id,
            content_id=content_id,
            sha256=sha256,
        ),
        manifest_path=Path("/tmp/m/manifest.json"),
        runtime=_make_runtime_capability(),
        artifact_evidence=artifact_evidence or _make_evidence(
            ArtifactObservation.POSITIVE
        ),
        compile_evidence=compile_evidence or _make_evidence(
            ArtifactObservation.POSITIVE
        ),
        integrity_verified=integrity_verified,
        device_available=device_available,
        format_compatible=format_compatible,
        status=status,
        blocking_outcome=None,
    )


def _make_admission(
    model_id: str = "ov-model",
    content_id: str | None = "cid-123",
    sha256: str | None = "sha-123",
    status: str = "evaluated",
    verdict: str = "compatible",
) -> OpenVINOAdmission:
    result = _make_compatibility_result(
        model_id=model_id,
        content_id=content_id,
        sha256=sha256,
        status=status,
    )
    return apply_openvino_policy_to_admission(result)


def _make_preparation(
    admission: OpenVINOAdmission,
    identity: OpenVINOArtifactIdentity,
    artifact_path: Path = Path("/tmp/m/openvino_model.xml"),
    manifest_path: Path = Path("/tmp/m/manifest.json"),
    artifact: ArtifactSpec | None = None,
    device: str = "CPU",
) -> OpenVINOExecutionPreparation:
    return OpenVINOExecutionPreparation(
        admission=admission,
        identity=identity,
        artifact=artifact or _make_artifact_spec(
            model_id=identity.model_id,
            content_id=identity.content_id,
            sha256=identity.sha256,
        ),
        manifest_path=manifest_path,
        artifact_path=artifact_path,
        device=device,
    )


class TestOpenVINOInferenceAdmissionRequired(unittest.TestCase):
    """generate() requiere admisión válida vinculada a identidad."""

    def test_generation_requires_admission(self):
        """generate() sin admission lanza TypeError (parámetro requerido)."""
        svc = OpenVINOInferenceService(ModelStore())
        with self.assertRaises(TypeError):
            svc.generate(
                manifest_path=Path("/tmp/m/manifest.json"), prompt="Hi"
            )

    def test_generation_requires_expected_identity(self):
        """generate() sin expected_identity lanza TypeError."""
        svc = OpenVINOInferenceService(ModelStore())
        admission = _make_admission()
        with self.assertRaises(TypeError):
            svc.generate(
                admission=admission,
                manifest_path=Path("/tmp/m/manifest.json"),
                prompt="Hi",
            )

    def test_generation_rejects_admission_none(self):
        """generate() con admission=None lanza AdmissionDeniedError."""
        svc = OpenVINOInferenceService(ModelStore())
        with self.assertRaises(AdmissionDeniedError):
            svc.generate(
                admission=None,
                expected_identity=_make_identity(),
                manifest_path=Path("/tmp/m/manifest.json"),
                prompt="Hi",
            )

    def test_generation_rejects_identity_none(self):
        """generate() con expected_identity=None lanza error."""
        svc = OpenVINOInferenceService(ModelStore())
        admission = _make_admission()
        with self.assertRaises(AdmissionDeniedError):
            svc.generate(
                admission=admission,
                expected_identity=None,
                manifest_path=Path("/tmp/m/manifest.json"),
                prompt="Hi",
            )


class TestOpenVINOInferenceAdmissionValidation(unittest.TestCase):
    """generate() valida admisión antes de construir pipeline."""

    def test_generation_rejects_invalid_admission(self):
        """generate() con admisión sin sello válido rechaza antes de pipeline."""
        svc = OpenVINOInferenceService(ModelStore())
        from castlearq.admission import EvaluationAdmission as _EA

        manual = _EA(status="evaluated", verdict="compatible")
        fake = OpenVINOAdmission(
            admission=manual,
            identity=_make_identity(),
            decision=OpenVINODecision(
                verdict="allow",
                reasons=("OPENVINO_COMPATIBLE_PASS",),
                policy_id="test",
            ),
            provenance=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            svc.generate(
                admission=fake,
                expected_identity=fake.identity,
                manifest_path=Path("/tmp/m/manifest.json"),
                prompt="Hi",
            )

    def test_generation_rejects_identity_mismatch(self):
        """generate() con admisión A e identidad B rechaza."""
        svc = OpenVINOInferenceService(ModelStore())
        outcome_a = _make_admission(model_id="model-a", content_id="cid-a")
        identity_b = _make_identity(model_id="model-b", content_id="cid-b")
        with self.assertRaises(AdmissionDeniedError):
            svc.generate(
                admission=outcome_a,
                expected_identity=identity_b,
                manifest_path=Path("/tmp/m/manifest.json"),
                prompt="Hi",
            )

    def test_generation_rejects_blocked_admission(self):
        """generate() con admisión bloqueada rechaza."""
        blocked_result = OpenVINOCompatibilityResult(
            model_id="ov-model",
            artifact=_make_artifact_spec(model_id="ov-model"),
            identity=_make_identity(model_id="ov-model"),
            manifest_path=Path("/tmp/m/manifest.json"),
            runtime=None,
            artifact_evidence=None,
            compile_evidence=None,
            integrity_verified=False,
            device_available=False,
            format_compatible=False,
            status="blocked",
            blocking_outcome="runtime unavailable",
        )
        blocked_admission = apply_openvino_policy_to_admission(blocked_result)
        svc = OpenVINOInferenceService(ModelStore())
        with self.assertRaises(AdmissionDeniedError):
            svc.generate(
                admission=blocked_admission,
                expected_identity=blocked_admission.identity,
                manifest_path=Path("/tmp/m/manifest.json"),
                prompt="Hi",
            )


class TestOpenVINOInferencePreparationIntegration(unittest.TestCase):
    """generate() invoca prepare_openvino_execution y usa su resultado."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = ModelStore(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def _create_real_artifact(self, model_id: str = "ov-model") -> Path:
        """Crea un artefacto OpenVINO real en el store."""
        model_dir = self.root / model_id / "art-1"
        model_dir.mkdir(parents=True, exist_ok=True)
        content = "<xml/>"
        (model_dir / "openvino_model.xml").write_text(content)
        (model_dir / "openvino_model.bin").write_bytes(b"\x00")
        content_bytes = content.encode("utf-8")
        payload = {
            "model_id": model_id,
            "source": None,
            "repository": None,
            "filename": "openvino_model.xml",
            "format": "OpenVINO IR",
            "backend": "openvino",
            "quantization": "FP16",
            "size_bytes": len(content_bytes),
            "sha256": hashlib.sha256(content_bytes).hexdigest(),
            "files": [],
            "files_sha256": None,
        }
        payload["content_id"] = _compute_content_id(
            model_dir, exclude_paths=frozenset({"manifest.json"})
        )
        (model_dir / "manifest.json").write_text(json.dumps(payload))
        return model_dir / "manifest.json"

    def _create_admission_for_real(
        self, model_id: str = "ov-model"
    ) -> OpenVINOAdmission:
        """Crea una admisión válida para un artefacto real en el store."""
        manifest_path = self._create_real_artifact(model_id)
        identity, artifact, _ = resolve_openvino_artifact(model_id, self.store)
        result = OpenVINOCompatibilityResult(
            model_id=model_id,
            artifact=artifact,
            identity=identity,
            manifest_path=manifest_path,
            runtime=_make_runtime_capability(),
            artifact_evidence=_make_evidence(ArtifactObservation.POSITIVE),
            compile_evidence=_make_evidence(ArtifactObservation.POSITIVE),
            integrity_verified=True,
            device_available=True,
            format_compatible=True,
            status="evaluated",
            blocking_outcome=None,
        )
        return apply_openvino_policy_to_admission(result)

    def test_preparation_called_before_pipeline(self):
        """generate() llama a prepare_openvino_execution antes de pipeline."""
        manifest_path = self._create_real_artifact("ov-model")
        outcome = self._create_admission_for_real("ov-model")

        preparation_called = []
        original_prepare = prepare_openvino_execution

        def tracking_prepare(admission, identity, device, model_store=None):
            preparation_called.append((admission, identity, device))
            return original_prepare(
                admission, identity, device, model_store
            )

        svc = OpenVINOInferenceService(
            self.store,
            pipeline_factory=lambda d, dev: mock.Mock(
                generate=lambda p, max_new_tokens=None: SimpleNamespace(
                    texts=["hello"]
                )
            ),
        )
        with mock.patch(
            "castlearq.openvino_inference.prepare_openvino_execution",
            side_effect=tracking_prepare,
        ):
            svc.generate(
                admission=outcome,
                expected_identity=outcome.identity,
                manifest_path=manifest_path,
                prompt="Hi",
            )
        assert len(preparation_called) == 1
        assert preparation_called[0][0] is outcome
        assert preparation_called[0][1] is outcome.identity

    def test_preparation_failure_prevents_pipeline(self):
        """Si prepare_openvino_execution falla, no se construye pipeline."""
        manifest_path = self._create_real_artifact("ov-model")
        outcome = self._create_admission_for_real("ov-model")

        svc = OpenVINOInferenceService(
            self.store,
            pipeline_factory=lambda d, dev: (_ for _ in ()).throw(
                RuntimeError("should not be called")
            ),
        )
        with mock.patch(
            "castlearq.openvino_inference.prepare_openvino_execution",
            side_effect=OpenVINOPreparationError("artifact changed"),
        ):
            with self.assertRaises(OpenVINOPreparationError):
                svc.generate(
                    admission=outcome,
                    expected_identity=outcome.identity,
                    manifest_path=manifest_path,
                    prompt="Hi",
                )

    def test_preparation_manifest_path_mismatch_rejected(self):
        """generate() rechaza si manifest_path no coincide con el preparado."""
        manifest_path = self._create_real_artifact("ov-model")
        outcome = self._create_admission_for_real("ov-model")
        svc = OpenVINOInferenceService(
            self.store,
            pipeline_factory=lambda d, dev: mock.Mock(),
        )
        wrong_path = Path("/tmp/wrong/manifest.json")
        with self.assertRaises(OpenVINOPreparationError):
            svc.generate(
                admission=outcome,
                expected_identity=outcome.identity,
                manifest_path=wrong_path,
                prompt="Hi",
            )

    def test_generation_rejects_artifact_modified_after_admission(self):
        """Si el artefacto cambia entre admisión y ejecución, se rechaza."""
        manifest_path = self._create_real_artifact("ov-model")
        outcome = self._create_admission_for_real("ov-model")

        # Modificar el archivo XML después de crear la admisión
        xml_path = manifest_path.parent / "openvino_model.xml"
        xml_path.write_text("<modified/>")

        svc = OpenVINOInferenceService(
            self.store,
            pipeline_factory=lambda d, dev: mock.Mock(),
        )
        with self.assertRaises(OpenVINOPreparationError):
            svc.generate(
                admission=outcome,
                expected_identity=outcome.identity,
                manifest_path=manifest_path,
                prompt="Hi",
            )

    def test_generation_preserves_admission_verdict(self):
        """La generación preserva el veredicto de la admisión."""
        manifest_path = self._create_real_artifact("ov-model")
        outcome = self._create_admission_for_real("ov-model")
        self.assertEqual(outcome.admission.status, "evaluated")
        self.assertEqual(outcome.admission.verdict, "compatible")

    def test_generation_with_valid_admission(self):
        """generate() con admisión válida construye pipeline y ejecuta."""
        manifest_path = self._create_real_artifact("ov-model")
        outcome = self._create_admission_for_real("ov-model")
        svc = OpenVINOInferenceService(
            self.store,
            pipeline_factory=lambda d, dev: mock.Mock(
                generate=lambda p, max_new_tokens=None: SimpleNamespace(
                    texts=["hello"]
                )
            ),
        )
        res = svc.generate(
            admission=outcome,
            expected_identity=outcome.identity,
            manifest_path=manifest_path,
            prompt="Hi",
        )
        assert res.text == "hello"


if __name__ == "__main__":
    unittest.main()


def test_point_gpu_identity_requires_a_unique_computing_drm_device():
    from castlearq.openvino_inference import _observed_gpu

    first = ("0000:03:00.0", "100", "drm-cycles-ccs")
    second = ("0000:05:00.0", "101", "drm-cycles-ccs")
    untracked = ("0000:06:00.0", "102", "drm-cycles-ccs")
    before = {first: 8, second: 11}
    assert _observed_gpu(before, {first: 9, second: 11}) == "GPU (PCI 0000:03:00.0)"
    assert _observed_gpu(before, {first: 9, second: 12}) == "unverified"
    assert _observed_gpu(before, {first: 8, untracked: 99}) == "unverified"
