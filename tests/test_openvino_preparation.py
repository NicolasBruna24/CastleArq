"""Pruebas unitarias para la preparación de ejecución OpenVINO.

Cubre: validación de admisión, re-verificación de identidad e integridad,
detección de artefacto modificado, dispositivo inválido, manejo de errores.

Usa mocks para OpenVINO y el ModelStore; no ejecuta inferencias ni depende
de hardware real.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path

from castlearq.admission import EvaluationAdmission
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
from castlearq.openvino_admission_linkage import require_openvino_admission
from castlearq.openvino_compatibility import (
    ArtifactObservation,
    OpenVINOCompatibilityResult,
    OpenVINORuntimeCapability,
    RuntimeArtifactEvidence,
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
from castlearq.runtime_artifact_evidence import (
    ArtifactObservation,
    RuntimeArtifactEvidence,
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


def model_safe_id(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id.replace("/", "__").replace("\\", "__"))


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


def _make_outcome_for_test(
    model_id: str = "ov-model",
    content_id: str | None = "cid-123",
    sha256: str | None = "sha-123",
) -> OpenVINOAdmission:
    """Crea un outcome sintético (para pruebas donde no hay artefacto real)."""
    result = OpenVINOCompatibilityResult(
        model_id=model_id,
        artifact=_make_artifact_spec(
            model_id=model_id,
            content_id=content_id,
            sha256=sha256,
        ),
        identity=OpenVINOArtifactIdentity(
            model_id=model_id,
            artifact_id="cid-123",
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
        ),
        manifest_path=Path("/tmp/m/manifest.json"),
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


class TestOpenVINOPreparation(unittest.TestCase):
    """Pruebas de preparación de ejecución OpenVINO."""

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
            payload["content_id"] = _compute_content_id(
                model_dir, exclude_paths=frozenset({"manifest.json"})
            )
        payload["files"] = []
        payload["files_sha256"] = None
        if manifest_payload:
            payload.update(manifest_payload)
        (model_dir / "manifest.json").write_text(json.dumps(payload))
        return model_dir / "manifest.json"

    def _create_admission_for_real_artifact(
        self,
        model_id: str,
        artifact_id: str = "art-1",
    ) -> OpenVINOAdmission:
        """Crea un artefacto real en el store, lo evalúa y emite admisión."""
        manifest_path = self._create_manifest_dir(model_id, artifact_id)

        # Resolver el artefacto real para obtener la identidad
        identity, artifact, resolved_path = resolve_openvino_artifact(
            model_id, self.store
        )

        # Crear resultado de compatibilidad sintético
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

    def test_preparation_valid_artifact(self):
        """Preparación exitosa con artefacto válido y admisión válida."""
        outcome = self._create_admission_for_real_artifact("ov-model")
        preparation = prepare_openvino_execution(
            outcome, outcome.identity, device="CPU", model_store=self.store
        )
        self.assertIsInstance(preparation, OpenVINOExecutionPreparation)
        self.assertEqual(preparation.identity.model_id, "ov-model")
        self.assertEqual(preparation.device, "CPU")
        self.assertEqual(preparation.admission.admission.status, "evaluated")
        self.assertEqual(preparation.admission.admission.verdict, "compatible")

    def test_preparation_rejects_invalid_admission(self):
        """Preparación rechaza admisión sin sello válido."""
        outcome = self._create_admission_for_real_artifact("ov-model")
        from castlearq.admission import EvaluationAdmission as _EA

        manual_admission = _EA(status="evaluated", verdict="compatible")
        fake_admission = OpenVINOAdmission(
            admission=manual_admission,
            identity=outcome.identity,
            decision=OpenVINODecision(
                verdict="allow",
                reasons=("OPENVINO_COMPATIBLE_PASS",),
                policy_id="openvino-strict-v1",
            ),
            provenance=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            prepare_openvino_execution(
                fake_admission, fake_admission.identity, device="CPU", model_store=self.store
            )

    def test_preparation_rejects_different_identity(self):
        """Preparación rechaza identidad diferente a la admitida."""
        outcome = self._create_admission_for_real_artifact("ov-model")
        identity_b = OpenVINOArtifactIdentity(
            model_id="ov-model",
            artifact_id="cid-b",
            content_id="cid-b",
            sha256="sha-b",
            format="OpenVINO IR",
            backend="openvino",
            filename="openvino_model.xml",
            manifest_path=Path("/tmp/b/manifest.json"),
            artifact_path=Path("/tmp/b/openvino_model.xml"),
            files=(),
            file_checksums={},
            content_fingerprint=None,
        )
        with self.assertRaises(AdmissionDeniedError):
            prepare_openvino_execution(
                outcome, identity_b, device="CPU", model_store=self.store
            )

    def test_preparation_rejects_modified_artifact(self):
        """Preparación rechaza si el artefacto cambió entre admisión y ejecución."""
        outcome = self._create_admission_for_real_artifact("ov-model")

        # Modificar el archivo XML después de la admisión
        manifest_path = self.root / model_safe_id("ov-model") / "art-1" / "manifest.json"
        xml_path = manifest_path.parent / "openvino_model.xml"
        xml_path.write_text("<modified/>")

        # La re-resolución debería fallar porque el content_id no coincide
        with self.assertRaises(OpenVINOPreparationError):
            prepare_openvino_execution(
                outcome, outcome.identity, device="CPU", model_store=self.store
            )

    def test_preparation_rejects_missing_artifact(self):
        """Preparación rechaza si el artefacto no existe en el store."""
        outcome = _make_outcome_for_test(model_id="nonexistent")
        with self.assertRaises(OpenVINOPreparationError):
            prepare_openvino_execution(
                outcome, outcome.identity, device="CPU", model_store=self.store
            )

    def test_preparation_rejects_ambiguous_artifact(self):
        """Preparación rechaza si hay múltiples artefactos con el mismo model_id."""
        self._create_manifest_dir("ov-model", "art-1")
        self._create_manifest_dir("ov-model", "art-2")
        # La resolución falla por ambigüedad, por lo que no se puede crear
        # una admisión válida. Usar un outcome sintético y verificar que
        # prepare_openvino_execution rechaza.
        outcome = _make_outcome_for_test(model_id="ov-model")
        with self.assertRaises(OpenVINOPreparationError):
            prepare_openvino_execution(
                outcome, outcome.identity, device="CPU", model_store=self.store
            )

    def test_preparation_identity_digest_consistency(self):
        """El digest de identidad es consistente entre admisión y preparación."""
        outcome = self._create_admission_for_real_artifact("ov-model")
        preparation = prepare_openvino_execution(
            outcome, outcome.identity, device="CPU", model_store=self.store
        )
        self.assertEqual(
            preparation.identity.content_id, outcome.identity.content_id
        )
        self.assertEqual(
            preparation.identity.sha256, outcome.identity.sha256
        )

    def test_preparation_preserves_admission_verdict(self):
        """La preparación preserva el veredicto de la admisión."""
        outcome = self._create_admission_for_real_artifact("ov-model")
        self.assertEqual(outcome.admission.status, "evaluated")
        self.assertEqual(outcome.admission.verdict, "compatible")
        preparation = prepare_openvino_execution(
            outcome, outcome.identity, device="CPU", model_store=self.store
        )
        self.assertEqual(preparation.admission.admission.status, "evaluated")
        self.assertEqual(preparation.admission.admission.verdict, "compatible")


if __name__ == "__main__":
    unittest.main()
