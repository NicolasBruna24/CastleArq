import tempfile
import unittest
from pathlib import Path
from unittest import mock

from castlearq.conversion import OpenVINOConversionService
from castlearq.model_store import ModelStore
from castlearq.openvino_admission import apply_openvino_policy_to_admission
from castlearq.openvino_compatibility import (
    ArtifactObservation,
    OpenVINORuntimeCapability,
    RuntimeArtifactEvidence,
    evaluate_openvino_compatibility,
)
from castlearq.openvino_inference import OpenVINOInferenceService
from castlearq.openvino_resolution import OpenVINOResolutionError, resolve_openvino_artifact


class OpenVINOIntegrationContractsTests(unittest.TestCase):
    def test_conversion_store_inference_contract(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            store = ModelStore(root)
            dest = root / "dest"

            def fake_run(argv, **kw):
                (dest / "openvino_model.xml").write_bytes(b"<xml/>")
                (dest / "weights.bin").write_bytes(b"weights")
                return mock.Mock(returncode=0, stdout="", stderr="")

            svc = OpenVINOConversionService(store, run_process=fake_run)
            with mock.patch("castlearq.conversion.shutil.which", return_value="/bin/optimum-cli"):
                result = svc.convert("org/model", destination=dest, precision="fp16")
            self.assertTrue(result.success, result.message)
            self.assertIsNotNone(result.manifest_path)

            runtime = OpenVINORuntimeCapability(
                name="OpenVINO Runtime", available=True, version="test",
                supported_devices=("CPU",), device_enumeration_status="available",
                genai_available=True, genai_version="test",
            )

            def evidence(**kwargs):
                return RuntimeArtifactEvidence(
                    runtime_identity="openvino", runtime_version="test",
                    artifact_reference=kwargs["artifact_reference"],
                    artifact_format="openvino ir", artifact_architecture=None,
                    backend=kwargs["device"], observation=ArtifactObservation.POSITIVE,
                    provenance="simulated native observation",
                )

            target = "castlearq.openvino_compatibility"
            with (
                mock.patch(f"{target}._detect_openvino_runtime", return_value=runtime),
                mock.patch(f"{target}.observe_openvino_read", side_effect=evidence) as read,
                mock.patch(f"{target}.observe_openvino_compile", side_effect=evidence) as compile_ir,
            ):
                evaluation = evaluate_openvino_compatibility(
                    "org/model", model_store=store, artifact_id=result.artifact.artifact_id,
                )
            self.assertEqual(evaluation.status, "evaluated", evaluation.blocking_outcome)
            self.assertEqual(evaluation.manifest_path, result.manifest_path)
            read.assert_called_once()
            compile_ir.assert_called_once()
            admission = apply_openvino_policy_to_admission(evaluation)

            def fake_pipeline(model_dir, device):
                return mock.Mock(generate=lambda prompt, max_new_tokens=8: "hello")

            inf = OpenVINOInferenceService(store, pipeline_factory=fake_pipeline)
            gen = inf.generate(
                admission, evaluation.identity, result.manifest_path, "hi",
                device="CPU", max_new_tokens=4,
            )
            self.assertEqual(gen.text, "hello")
            self.assertEqual(gen.effective_device, "unverified")
            evaluation.identity.artifact_path.write_bytes(b"<alt/>")
            with self.assertRaises(OpenVINOResolutionError):
                resolve_openvino_artifact(
                    "org/model", store, artifact_id=result.artifact.artifact_id,
                )


if __name__ == "__main__":
    unittest.main()
