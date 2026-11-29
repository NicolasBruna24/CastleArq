"""Dynamic backend evidence remains target-bound and tri-state."""

from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace

from castlearq.compatibility_domain import CheckStatus, CompatibilityStatus
from castlearq.compatibility_evaluator import (
    BACKEND_CHECK_NAME,
    EvaluationContext,
    RuntimeKnowledge,
    evaluate,
)
from castlearq.evaluation_pipeline import evaluate_strict
from castlearq.evaluation_admission import apply_policy_to_admission
from castlearq.evaluate_compatibility import EvaluateModelCompatibilityResult
from castlearq.execution_preparation import (
    AdmissionDeniedError, require_evaluation_admission,
)
from castlearq.initial_knowledge import INITIAL_KNOWLEDGE_REGISTRY
from castlearq.model_domain import (
    Model, ModelArchitecture, ModelArtifact, ModelIdentity, ModelPrecision,
    ModelQuantization, QuantizationStatus,
)
from castlearq.models import ArtifactSpec, ModelSpec
from castlearq.runtime_artifact_evidence import (
    ArtifactObservation, RuntimeArtifactEvidence,
)
from castlearq.runtime_backend_evidence import (
    BackendEvidenceState, RuntimeBackendEvidence,
)
from castlearq.runtime_devices import DeviceEnumerationStatus, RuntimeDevice
from castlearq.runtime_devices import (
    DeviceIdentityStatus, PhysicalDeviceIdentity,
)
from castlearq.offload_evidence import (
    GpuOffloadEvidence, OffloadPlacement, OffloadStatus,
)
from castlearq.execution import ExecutionTarget
from castlearq.runtimes import (
    PromptInputMode, RuntimeCapability,
    RuntimeProbeResult, detect_llama_capability,
)
from castlearq.selection import RuntimeBackendSelector


def _capability(*, status=DeviceEnumerationStatus.AVAILABLE, devices=None,
                backends=("CPU", "Vulkan")):
    return RuntimeCapability(
        name="llama.cpp CLI",
        executable_path="/opt/llama/bin/llama",
        version="0.9.0-dev (commit cd959ba)",
        supported_formats=("GGUF",),
        supported_backends=backends,
        prompt_input_modes=(PromptInputMode.ARGUMENT,),
        supports_one_shot=True,
        available=True,
        compatibility_names=("llama.cpp",),
        backend_arguments=(("CPU", "none"), ("Vulkan", "Vulkan0")),
        devices=(RuntimeDevice("Vulkan0", "Vulkan", "Intel BMG G31"),)
        if devices is None else devices,
        device_enumeration_status=status,
    )


def _target(capability, *, backend="Vulkan", device="Vulkan0"):
    selected = next((item for item in capability.devices
                     if item.identifier == device), None)
    return ExecutionTarget(
        runtime=capability.name,
        backend=backend,
        requested_backend=backend,
        requested_device_argument=device,
        runtime_device=selected,
    )


def _backend_check(result):
    return next(check for check in result.checks if check.name == BACKEND_CHECK_NAME)


def _domain_artifact():
    return ModelArtifact(
        format="gguf", precision=ModelPrecision(),
        quantization=ModelQuantization(QuantizationStatus.UNKNOWN),
    )


class DynamicBackendEvidenceTests(unittest.TestCase):
    def test_announced_vulkan_device_resolves_global_scope_unknown(self):
        def probe(command):
            if command[-1] == "--version":
                return RuntimeProbeResult(0, "llama.cpp 0.9.0-dev", "")
            if command[-1] == "--help":
                return RuntimeProbeResult(
                    0, "--model PATH --prompt TEXT --list-devices", ""
                )
            return RuntimeProbeResult(
                0, "Available devices:\n  Vulkan0: Intel BMG G31", ""
            )

        capability = detect_llama_capability(
            which=lambda _name: "/opt/llama/bin/llama", run=probe
        )
        selected = RuntimeBackendSelector().select(
            SimpleNamespace(
                recommended_runtime="llama.cpp",
                recommended_backend="Vulkan",
                status=CompatibilityStatus.COMPATIBLE,
            ),
            capability,
            SimpleNamespace(artifact=ArtifactSpec(
                model_id="demo", source="test", repository="local",
                filename="demo.gguf", format="GGUF",
            )),
            requested_backend="Vulkan",
        )
        target = selected.target
        evidence = RuntimeBackendEvidence.from_target(
            capability, target
        )
        evaluation = evaluate_strict(
            INITIAL_KNOWLEDGE_REGISTRY,
            ModelSpec(id="demo", name="Demo", architecture="llama"),
            ArtifactSpec(model_id="demo", source="test", repository="local",
                         filename="demo.gguf", format="GGUF"),
            capability,
            backend="Vulkan",
            runtime_artifact_evidence=RuntimeArtifactEvidence(
                runtime_identity=capability.executable_path,
                runtime_version=capability.version,
                artifact_reference="demo.gguf",
                artifact_format="GGUF",
                artifact_architecture="llama",
                backend="Vulkan0",
                observation=ArtifactObservation.POSITIVE,
                provenance="unit-test-observation",
            ),
            runtime_backend_evidence=evidence,
        )
        self.assertEqual(evaluation.projection.scope.platform, None)
        self.assertIs(_backend_check(evaluation.result).status, CheckStatus.PASSED)
        self.assertIs(evaluation.result.status, CompatibilityStatus.COMPATIBLE)
        outcome = apply_policy_to_admission(EvaluateModelCompatibilityResult(
            model_id="demo", artifact=None, runtime=capability.name,
            capability=capability, evaluation=evaluation, integration=None,
            status="evaluated", blocking_outcome=None,
        ))
        self.assertIs(outcome.policy_diagnostics.evaluation.result.status,
                      CompatibilityStatus.COMPATIBLE)
        self.assertEqual(outcome.admission.verdict, "compatible")

    def test_missing_backend_evidence_keeps_global_scope_unknown(self):
        context = EvaluationContext(
            runtime=RuntimeKnowledge(name="llama.cpp"), backend="vulkan"
        )
        result = evaluate(
            Model(ModelIdentity(name="Demo"), architecture=ModelArchitecture("llama")),
            _domain_artifact(), context,
        )
        self.assertIs(_backend_check(result).status, CheckStatus.UNKNOWN)

    def test_enumeration_outcomes_are_distinguished(self):
        cases = (
            (DeviceEnumerationStatus.FAILED, BackendEvidenceState.ENUMERATION_FAILED),
            (DeviceEnumerationStatus.UNKNOWN, BackendEvidenceState.ENUMERATION_UNKNOWN),
            (DeviceEnumerationStatus.NO_DEVICES, BackendEvidenceState.NOT_ANNOUNCED),
        )
        for status, expected in cases:
            with self.subTest(status=status):
                cap = _capability(status=status, devices=(), backends=("CPU",))
                evidence = RuntimeBackendEvidence.from_target(cap, _target(cap))
                self.assertIs(evidence.state, expected)

    def test_successful_enumeration_without_vulkan_is_a_negative_check(self):
        cap = _capability(
            status=DeviceEnumerationStatus.NO_DEVICES,
            devices=(),
            backends=("CPU",),
        )
        evidence = RuntimeBackendEvidence.from_target(cap, _target(cap))
        context = EvaluationContext(
            runtime=RuntimeKnowledge(name="llama.cpp"),
            backend="vulkan",
            runtime_backend_evidence=evidence,
        )
        result = evaluate(
            Model(ModelIdentity(name="Demo"), architecture=ModelArchitecture("llama")),
            _domain_artifact(), context,
        )
        self.assertIs(evidence.state, BackendEvidenceState.NOT_ANNOUNCED)
        self.assertIs(_backend_check(result).status, CheckStatus.FAILED)

    def test_cpu_backend_evidence_is_supported_without_vulkan_device(self):
        cap = _capability(
            status=DeviceEnumerationStatus.FAILED,
            devices=(),
            backends=("CPU",),
        )
        target = ExecutionTarget(
            runtime=cap.name, backend="CPU", requested_backend="CPU",
            requested_device_argument="none",
        )
        evidence = RuntimeBackendEvidence.from_target(cap, target)
        context = EvaluationContext(
            runtime=RuntimeKnowledge(name="llama.cpp"),
            backend="cpu",
            runtime_backend_evidence=evidence,
        )
        result = evaluate(
            Model(ModelIdentity(name="Demo"), architecture=ModelArchitecture("llama")),
            _domain_artifact(), context,
        )
        self.assertIs(evidence.state, BackendEvidenceState.ANNOUNCED)
        self.assertIs(_backend_check(result).status, CheckStatus.PASSED)

    def test_pci_initialization_and_offload_do_not_replace_backend_evidence(self):
        cap = _capability()
        device = RuntimeDevice(
            "Vulkan0", "Vulkan", "Device",
            physical_identity=PhysicalDeviceIdentity(
                pci_bdf="0000:03:00.0", vendor_id="0x8086", device_id="0xe223",
                status=DeviceIdentityStatus.VERIFIED, source="linux-sysfs",
            ),
        )
        physical_only = RuntimeArtifactEvidence(
            runtime_identity=cap.executable_path,
            runtime_version=cap.version,
            artifact_reference="demo.gguf",
            artifact_format="GGUF",
            artifact_architecture="llama",
            backend="Vulkan0",
            observation=ArtifactObservation.POSITIVE,
            provenance="runtime-observation",
            backend_initialized=True,
            selected_device=device,
            offload_evidence=GpuOffloadEvidence(
                status=OffloadStatus.CONFIRMED,
                evidence_category="final_count",
                offloaded_layers=1,
                total_layers=1,
                runtime_version=cap.version,
                backend="Vulkan",
                placement=OffloadPlacement.COMPLETE,
            ),
        )
        no_dynamic = evaluate_strict(
            INITIAL_KNOWLEDGE_REGISTRY,
            ModelSpec(id="demo", name="Demo", architecture="llama"),
            ArtifactSpec(model_id="demo", source="test", repository="local",
                         filename="demo.gguf", format="GGUF"),
            cap,
            backend="Vulkan",
            runtime_artifact_evidence=physical_only,
        )
        self.assertIs(_backend_check(no_dynamic.result).status, CheckStatus.UNKNOWN)
        self.assertIs(no_dynamic.result.checks[3].status, CheckStatus.PASSED)

        backend_evidence = RuntimeBackendEvidence.from_target(cap, _target(cap))
        for status, placement in (
            (OffloadStatus.CONFIRMED, OffloadPlacement.COMPLETE),
            (OffloadStatus.CONFIRMED, OffloadPlacement.PARTIAL),
            (OffloadStatus.NOT_CONFIRMED, OffloadPlacement.NONE),
            (OffloadStatus.UNKNOWN, OffloadPlacement.UNKNOWN),
        ):
            with self.subTest(status=status, placement=placement):
                artifact_evidence = replace(
                    physical_only,
                    offload_evidence=GpuOffloadEvidence(
                        status=status, evidence_category="test",
                        runtime_version=cap.version, backend="Vulkan",
                        placement=placement,
                    ),
                )
                evaluation = evaluate_strict(
                    INITIAL_KNOWLEDGE_REGISTRY,
                    ModelSpec(id="demo", name="Demo", architecture="llama"),
                    ArtifactSpec(model_id="demo", source="test", repository="local",
                                 filename="demo.gguf", format="GGUF"),
                    cap,
                    backend="Vulkan",
                    runtime_artifact_evidence=artifact_evidence,
                    runtime_backend_evidence=backend_evidence,
                )
                self.assertIs(
                    _backend_check(evaluation.result).status, CheckStatus.PASSED
                )

    def test_invalid_target_evidence_cannot_create_backend_pass(self):
        cap = _capability()
        invalid = RuntimeBackendEvidence.from_target(
            cap, _target(cap, device="Vulkan9")
        )
        evaluation = evaluate_strict(
            INITIAL_KNOWLEDGE_REGISTRY,
            ModelSpec(id="demo", name="Demo", architecture="llama"),
            ArtifactSpec(model_id="demo", source="test", repository="local",
                         filename="demo.gguf", format="GGUF"),
            cap,
            backend="Vulkan",
            runtime_backend_evidence=invalid,
        )
        self.assertIs(
            evaluation.context.runtime_backend_evidence.state,
            BackendEvidenceState.INVALID,
        )
        self.assertIs(_backend_check(evaluation.result).status, CheckStatus.UNKNOWN)
        outcome = apply_policy_to_admission(EvaluateModelCompatibilityResult(
            model_id="demo", artifact=None, runtime=cap.name,
            capability=cap, evaluation=evaluation, integration=None,
            status="evaluated", blocking_outcome=None,
        ))
        self.assertEqual(outcome.admission.verdict, "insufficient_evidence")
        with self.assertRaises(AdmissionDeniedError):
            require_evaluation_admission(outcome.admission)

    def test_mismatched_selected_device_is_invalid_and_not_positive(self):
        cap = _capability()
        target = _target(cap, device="Vulkan1")
        evidence = RuntimeBackendEvidence.from_target(cap, target)
        self.assertIs(evidence.state, BackendEvidenceState.INVALID)
        self.assertFalse(evidence.is_valid_for(cap, "llama.cpp", "vulkan"))

    def test_evidence_is_bound_to_runtime_version_backend_and_device(self):
        cap = _capability()
        evidence = RuntimeBackendEvidence.from_target(cap, _target(cap))
        self.assertFalse(
            evidence.is_valid_for(replace(cap, version="0.9.1"), "llama.cpp", "vulkan")
        )
        self.assertFalse(evidence.is_valid_for(cap, "other-runtime", "vulkan"))
        self.assertFalse(evidence.is_valid_for(cap, "llama.cpp", "cpu"))
        self.assertFalse(evidence.matches_evaluation("different-runtime", "vulkan"))
        self.assertFalse(evidence.matches_evaluation("llama.cpp", "cpu"))
        changed_device = replace(evidence, requested_device="Vulkan9")
        self.assertFalse(changed_device.is_valid_for(cap, "llama.cpp", "vulkan"))

    def test_contract_does_not_expand_to_sycl(self):
        cap = _capability(backends=("CPU", "Vulkan", "SYCL"))
        target = ExecutionTarget(
            runtime=cap.name, backend="SYCL", requested_backend="SYCL",
            requested_device_argument="SYCL0",
        )
        evidence = RuntimeBackendEvidence.from_target(cap, target)
        self.assertIs(evidence.state, BackendEvidenceState.INVALID)
        self.assertFalse(evidence.is_valid_for(cap, "llama.cpp", "sycl"))

    def test_enumerated_device_does_not_validate_inconsistent_backend_claim(self):
        device = RuntimeDevice("Vulkan0", "Vulkan", "Intel BMG G31")
        cap = _capability(devices=(device,), backends=("CPU",))
        evidence = RuntimeBackendEvidence.from_target(cap, _target(cap))
        self.assertIs(evidence.state, BackendEvidenceState.NOT_ANNOUNCED)
        self.assertFalse(evidence.is_valid_for(cap, "llama.cpp", "vulkan"))

    def test_dynamic_positive_does_not_override_static_unsupported(self):
        cap = _capability()
        evidence = RuntimeBackendEvidence.from_target(cap, _target(cap))
        context = EvaluationContext(
            runtime=RuntimeKnowledge(
                name="llama.cpp", unsupported_backends=("vulkan",)
            ),
            backend="vulkan",
            runtime_backend_evidence=evidence,
        )
        result = evaluate(
            Model(ModelIdentity(name="Demo"), architecture=ModelArchitecture("llama")),
            _domain_artifact(), context,
        )
        self.assertIs(_backend_check(result).status, CheckStatus.FAILED)

    def test_dynamic_negative_conflicts_with_static_supported_knowledge(self):
        cap = _capability(
            status=DeviceEnumerationStatus.NO_DEVICES,
            devices=(),
            backends=("CPU",),
        )
        evidence = RuntimeBackendEvidence.from_target(cap, _target(cap))
        context = EvaluationContext(
            runtime=RuntimeKnowledge(
                name="llama.cpp", supported_backends=("vulkan",)
            ),
            backend="vulkan",
            runtime_backend_evidence=evidence,
        )
        result = evaluate(
            Model(ModelIdentity(name="Demo"), architecture=ModelArchitecture("llama")),
            _domain_artifact(), context,
        )
        check = _backend_check(result)
        self.assertIs(check.status, CheckStatus.FAILED)
        relation = next(
            item.value for item in check.evidence
            if item.source == "runtime.backend_evidence_relation"
        )
        self.assertEqual(relation, "conflict")


if __name__ == "__main__":
    unittest.main()
