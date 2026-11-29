
# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0.

"""B9.79: unit tests for the RuntimeArtifactEvidence contract (B9.46.23)."""

from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from castlearq.runtime_artifact_evidence import (
    ArtifactObservation,
    RuntimeArtifactEvidence,
)

FIELDS = [
    "runtime_identity",
    "runtime_version",
    "artifact_reference",
    "artifact_format",
    "artifact_architecture",
    "backend",
    "observation",
    "provenance",
    "requested_device",
    "backend_initialized",
    "selected_device",
    "offload_evidence",
]


def evidence(**overrides):
    base = {
        "runtime_identity": "/usr/local/bin/llama",
        "runtime_version": "llama.cpp 0.4.0-dev",
        "artifact_reference": "abc123",
        "artifact_format": "GGUF",
        "artifact_architecture": "qwen2",
        "backend": "Vulkan",
        "observation": ArtifactObservation.POSITIVE,
        "provenance": "RuntimeArtifactObserver: llama cli -n 0",
    }
    base.update(overrides)
    return RuntimeArtifactEvidence(**base)


class ContractShapeTests(unittest.TestCase):
    def test_exact_field_set(self):
        self.assertEqual(list(RuntimeArtifactEvidence.__dataclass_fields__), FIELDS)

    def test_excludes_non_contract_concepts(self):
        for excluded in (
            "model_id",
            "identifier",
            "manifest",
            "generated_text",
            "execution_result",
            "content_id",
        ):
            self.assertNotIn(excluded, RuntimeArtifactEvidence.__dataclass_fields__)

    def test_is_frozen_and_ephemeral(self):
        item = evidence()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.observation = ArtifactObservation.NEGATIVE  # type: ignore[misc]

    def test_optional_context_may_be_absent(self):
        item = evidence(
            runtime_version=None, artifact_architecture=None, backend=None
        )
        self.assertIsNone(item.runtime_version)
        self.assertIsNone(item.artifact_architecture)
        self.assertIsNone(item.backend)

    def test_observation_values_are_the_contract_tristate(self):
        self.assertEqual(ArtifactObservation.POSITIVE.value, "positive")
        self.assertEqual(ArtifactObservation.NEGATIVE.value, "negative")
        self.assertEqual(ArtifactObservation.UNKNOWN.value, "unknown")


class ProjectionTests(unittest.TestCase):
    def test_positive_projects_true(self):
        self.assertIs(evidence(observation=ArtifactObservation.POSITIVE).supports_artifact, True)

    def test_negative_projects_false(self):
        self.assertIs(evidence(observation=ArtifactObservation.NEGATIVE).supports_artifact, False)

    def test_unknown_projects_none(self):
        self.assertIs(evidence(observation=ArtifactObservation.UNKNOWN).supports_artifact, None)

    def test_artifact_load_does_not_claim_backend_or_physical_identity(self):
        item = evidence(observation=ArtifactObservation.POSITIVE)
        self.assertIs(item.supports_artifact, True)
        self.assertIsNone(item.backend_initialized)
        self.assertIsNone(item.selected_device)
        self.assertIsNone(item.offload_evidence)


class ValidationTests(unittest.TestCase):
    def test_required_strings_must_be_non_empty(self):
        for field in (
            "runtime_identity",
            "artifact_reference",
            "artifact_format",
            "provenance",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evidence(**{field: ""})

    def test_observation_must_be_the_enum(self):
        with self.assertRaises(ValueError):
            evidence(observation="positive")

    def test_optional_strings_reject_blank_but_allow_none(self):
        for field in ("runtime_version", "artifact_architecture", "backend"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evidence(**{field: "   "})
            self.assertIsNone(getattr(evidence(**{field: None}), field))

    def test_missing_required_argument_is_rejected(self):
        with self.assertRaises(TypeError):
            RuntimeArtifactEvidence(
                runtime_identity="x",
                runtime_version=None,
                artifact_reference="a",
                artifact_format="GGUF",
                artifact_architecture=None,
                backend=None,
                observation=ArtifactObservation.UNKNOWN,
            )



# ---- OpenVINO Evidence Tests (B4.2.1) -------------------------------------------------------------


def _openvino_evidence(**overrides):
    base = {
        "runtime_identity": "openvino",
        "runtime_version": None,
        "artifact_reference": "ov-model-001",
        "artifact_format": "openvino ir",
        "artifact_architecture": None,
        "backend": "cpu",
        "observation": ArtifactObservation.POSITIVE,
        "provenance": "OpenVINO:test",
    }
    base.update(overrides)
    return RuntimeArtifactEvidence(**base)


class OpenVINOEvidenceTests(unittest.TestCase):
    path = Path("model.xml")

    def _install_openvino(self, core):
        module = SimpleNamespace(Core=Mock(return_value=core))
        self.openvino_module_patch = patch.dict(sys.modules, {"openvino": module})
        self.openvino_module_patch.start()
        self.addCleanup(self.openvino_module_patch.stop)

    def test_positive_reading(self):
        from castlearq.runtime_artifact_evidence_openvino import observe_openvino_read
        core = Mock()
        core.read_model.return_value = object()
        self._install_openvino(core)
        result = observe_openvino_read(artifact_path=self.path, artifact_reference="ov-model-001")
        self.assertIs(result.observation, ArtifactObservation.POSITIVE)
        core.read_model.assert_called_once_with(str(self.path))

    def test_positive_compilation(self):
        from castlearq.runtime_artifact_evidence_openvino import observe_openvino_compile
        core = Mock()
        core.read_model.return_value = "model"
        self._install_openvino(core)
        result = observe_openvino_compile(artifact_path=self.path, artifact_reference="ov-model-001", device="CPU")
        self.assertIs(result.observation, ArtifactObservation.POSITIVE)
        core.compile_model.assert_called_once_with("model", device_name="CPU")

    def test_reading_compilation_independence(self):
        from castlearq.runtime_artifact_evidence_openvino import observe_openvino_compile, observe_openvino_read
        read_core, compile_core = Mock(), Mock()
        read_core.read_model.return_value = "read model"
        compile_core.read_model.return_value = "compile model"
        self._install_openvino(read_core)
        read_result = observe_openvino_read(artifact_path=self.path, artifact_reference="ov-model-001")
        self.openvino_module_patch.stop()
        self._install_openvino(compile_core)
        compile_result = observe_openvino_compile(artifact_path=self.path, artifact_reference="ov-model-001")
        self.assertIs(read_result.observation, ArtifactObservation.POSITIVE)
        self.assertIs(compile_result.observation, ArtifactObservation.POSITIVE)
        read_core.compile_model.assert_not_called()
        compile_core.compile_model.assert_called_once()

    def test_explicit_rejection_negative(self):
        from castlearq.runtime_artifact_evidence_openvino import OpenVINOArtifactRejectedError, observe_openvino_read
        core = Mock()
        core.read_model.side_effect = OpenVINOArtifactRejectedError("runtime explicitly rejected artifact")
        self._install_openvino(core)
        result = observe_openvino_read(artifact_path=self.path, artifact_reference="ov-model-001")
        self.assertIs(result.observation, ArtifactObservation.NEGATIVE)
        self.assertIn("explicit runtime rejection", result.provenance)

    def test_missing_xml_propagates_without_negative_evidence(self):
        from castlearq.runtime_artifact_evidence_openvino import OpenVINORuntimeObservationError, observe_openvino_read
        core = Mock()
        missing_xml = FileNotFoundError(2, "No such file", "model.xml")
        core.read_model.side_effect = missing_xml
        self._install_openvino(core)
        with self.assertRaises(OpenVINORuntimeObservationError) as caught:
            observe_openvino_read(artifact_path=Path("model.xml"), artifact_reference="ov-model-001")
        self.assertIs(caught.exception.__cause__, missing_xml)
        self.assertEqual(caught.exception.operation, "read_model")
        self.assertEqual(caught.exception.stage, "read_model")

    def test_missing_auxiliary_bin_propagates_without_negative_evidence(self):
        from castlearq.runtime_artifact_evidence_openvino import OpenVINORuntimeObservationError, observe_openvino_read
        core = Mock()
        missing_bin = FileNotFoundError(2, "No such file", "weights.bin")
        core.read_model.side_effect = missing_bin
        self._install_openvino(core)
        with self.assertRaises(OpenVINORuntimeObservationError) as caught:
            observe_openvino_read(artifact_path=Path("model.xml"), artifact_reference="ov-model-001")
        self.assertIs(caught.exception.__cause__, missing_bin)
        self.assertEqual(caught.exception.stage, "read_model")

    def test_file_not_found_during_read_preserves_cause(self):
        from castlearq.runtime_artifact_evidence_openvino import OpenVINORuntimeObservationError, observe_openvino_read
        core = Mock()
        original = FileNotFoundError("read failed")
        core.read_model.side_effect = original
        self._install_openvino(core)
        with self.assertRaises(OpenVINORuntimeObservationError) as caught:
            observe_openvino_read(artifact_path=self.path, artifact_reference="ov-model-001")
        self.assertIs(caught.exception.__cause__, original)
        self.assertIsNotNone(caught.exception.provenance)

    def test_file_not_found_during_compile_read_preserves_compile_context_and_cause(self):
        from castlearq.runtime_artifact_evidence_openvino import OpenVINORuntimeObservationError, observe_openvino_compile
        core = Mock()
        original = FileNotFoundError("auxiliary file absent")
        core.read_model.side_effect = original
        self._install_openvino(core)
        with self.assertRaises(OpenVINORuntimeObservationError) as caught:
            observe_openvino_compile(artifact_path=self.path, artifact_reference="ov-model-001")
        self.assertIs(caught.exception.__cause__, original)
        self.assertEqual(caught.exception.operation, "compile_model")
        self.assertEqual(caught.exception.stage, "read_model")
        self.assertIn("OpenVINO:compile_model", caught.exception.provenance)
        core.compile_model.assert_not_called()

    def test_missing_dependency_propagates_producer_error(self):
        from castlearq.runtime_artifact_evidence_openvino import OpenVINORuntimeObservationError, observe_openvino_read
        with patch.dict(sys.modules, {"openvino": None}):
            with self.assertRaises(OpenVINORuntimeObservationError) as caught:
                observe_openvino_read(artifact_path=self.path, artifact_reference="ov-model-001")
        self.assertEqual(caught.exception.stage, "dependency_import")

    def test_unknown_exception_propagates(self):
        from castlearq.runtime_artifact_evidence_openvino import OpenVINORuntimeObservationError, observe_openvino_read
        core = Mock()
        core.read_model.side_effect = RuntimeError("invalid-looking but unclassified")
        self._install_openvino(core)
        with self.assertRaises(OpenVINORuntimeObservationError) as caught:
            observe_openvino_read(artifact_path=self.path, artifact_reference="ov-model-001")
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)
        self.assertEqual(caught.exception.stage, "read_model")

    def test_infrastructure_error_propagates(self):
        from castlearq.runtime_artifact_evidence_openvino import OpenVINORuntimeObservationError, observe_openvino_read
        module = SimpleNamespace(Core=Mock(side_effect=RuntimeError("core init")))
        with patch.dict(sys.modules, {"openvino": module}):
            with self.assertRaises(OpenVINORuntimeObservationError) as caught:
                observe_openvino_read(artifact_path=self.path, artifact_reference="ov-model-001")
        self.assertEqual(caught.exception.stage, "core_creation")

    def test_architecture_remains_unknown(self):
        from castlearq.runtime_artifact_evidence_openvino import observe_openvino_read, observe_openvino_compile
        core = Mock()
        core.read_model.return_value = "model"
        self._install_openvino(core)
        read_result = observe_openvino_read(artifact_path=self.path, artifact_reference="ov-model-001")
        compile_result = observe_openvino_compile(artifact_path=self.path, artifact_reference="ov-model-001")
        self.assertIsNone(read_result.artifact_architecture)
        self.assertIsNone(compile_result.artifact_architecture)

    def test_device_requested_is_not_claimed_as_effective(self):
        from castlearq.runtime_artifact_evidence_openvino import observe_openvino_compile
        core = Mock()
        core.read_model.return_value = "model"
        self._install_openvino(core)
        result = observe_openvino_compile(artifact_path=self.path, artifact_reference="ov-model-001", device="CPU")
        self.assertEqual(result.backend, "CPU")
        self.assertIn("device=CPU", result.provenance)
        self.assertNotIn("effective", result.provenance)
        core.compile_model.assert_called_once_with("model", device_name="CPU")

    def test_provenance_records_each_operation(self):
        from castlearq.runtime_artifact_evidence_openvino import observe_openvino_compile, observe_openvino_read
        core = Mock()
        core.read_model.return_value = "model"
        self._install_openvino(core)
        read_result = observe_openvino_read(artifact_path=self.path, artifact_reference="ov-model-001", device="CPU")
        compile_result = observe_openvino_compile(artifact_path=self.path, artifact_reference="ov-model-001", device="CPU")
        self.assertTrue(read_result.provenance.startswith("OpenVINO:read_model"))
        self.assertTrue(compile_result.provenance.startswith("OpenVINO:compile_model"))
        self.assertIn("device=CPU", read_result.provenance)
        self.assertIn("device=CPU", compile_result.provenance)

    def test_compile_read_failure_keeps_compile_context_and_stage(self):
        from castlearq.runtime_artifact_evidence_openvino import OpenVINORuntimeObservationError, observe_openvino_compile
        core = Mock()
        core.read_model.side_effect = ValueError("xml parse failure")
        self._install_openvino(core)
        with self.assertRaises(OpenVINORuntimeObservationError) as caught:
            observe_openvino_compile(artifact_path=self.path, artifact_reference="ov-model-001")
        self.assertEqual(caught.exception.operation, "compile_model")
        self.assertEqual(caught.exception.stage, "read_model")
        self.assertIn("OpenVINO:compile_model", caught.exception.provenance)
        core.compile_model.assert_not_called()

    def test_compile_failure_propagates_as_compile_producer_error(self):
        from castlearq.runtime_artifact_evidence_openvino import OpenVINORuntimeObservationError, observe_openvino_compile
        core = Mock()
        core.read_model.return_value = "model"
        core.compile_model.side_effect = RuntimeError("device unsupported")
        self._install_openvino(core)
        with self.assertRaises(OpenVINORuntimeObservationError) as caught:
            observe_openvino_compile(artifact_path=self.path, artifact_reference="ov-model-001")
        self.assertEqual(caught.exception.operation, "compile_model")
        self.assertEqual(caught.exception.stage, "compile_model")

    def test_no_artifact_path_is_unknown_without_claiming_success(self):
        from castlearq.runtime_artifact_evidence_openvino import observe_openvino_compile
        result = observe_openvino_compile(artifact_path=None, artifact_reference="ov-model-001")
        self.assertIs(result.observation, ArtifactObservation.UNKNOWN)
        self.assertIn("no artifact path", result.provenance)


if __name__ == "__main__":
    unittest.main()
