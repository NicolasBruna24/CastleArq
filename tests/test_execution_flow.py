"""Contract tests for resolve -> evaluate -> admit -> reuse destination."""

from __future__ import annotations

import dataclasses
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from castlearq.compatibility import CompatibilityResult, CompatibilityStatus
from castlearq.compatibility_evaluator import evaluate as evaluate_strict_facts
from castlearq.evaluate_compatibility import EvaluateModelCompatibilityResult, to_admission
from castlearq.execute_model import (
    ExecuteAdmissionDeniedError,
    ExecuteModelDependencies,
    ExecutionDestinationError,
    ExecutionDestinationErrorCode,
    ExecutePreparationError,
    _issue_prepared_execute_evaluation,
    execute_model,
)
from castlearq.execution import (
    ExecutableArtifact,
    ExecutionRequest,
    ExecutionResult,
    ExecutionTarget,
)
from castlearq.execution_flow import prepare_execute_evaluation
from castlearq.models import ArtifactSpec, ModelSpec
from castlearq.resolver import ResolvedModelArtifact
from castlearq.runner import ModelRunner
from castlearq.runtime_artifact_evidence import (
    ArtifactObservation,
    RuntimeArtifactEvidence,
)
from castlearq.runtimes import PromptInputMode, RuntimeCapability, RuntimeAvailability
from castlearq.runtime_devices import (
    DeviceIdentityStatus,
    PhysicalDeviceIdentity,
    RuntimeDevice,
)
from castlearq.selection import RuntimeSelection
from tests.evaluation_fixtures import strict_evaluation


class _Selector:
    def __init__(self, target):
        self.target = target
        self.calls = []

    def select(self, compatibility, capability, executable, *, requested_backend=None):
        self.calls.append((compatibility, capability, executable, requested_backend))
        return RuntimeSelection(self.target)


class _Preflight:
    def __init__(self, executable):
        self.executable = executable
        self.calls = []

    def validate(self, artifact):
        self.calls.append(artifact)
        return self.executable


class _Runner(ModelRunner):
    def __init__(self, capability):
        self.capability = capability
        self.calls = []

    def run(self, executable_artifact, target, request):
        self.calls.append((executable_artifact, target, request))
        return ExecutionResult(True, 0, "stubbed", "")


class ExecutionFlowTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelSpec(id="demo", name="Demo")
        self.artifact = ArtifactSpec(
            model_id="demo", source="hf", repository="demo/model",
            filename="demo.gguf", format="GGUF", backend="gguf", content_id="a" * 64,
        )
        self.capability = RuntimeCapability(
            name="llama.cpp CLI",
            executable_path="/usr/bin/python3.14",
            version="0.9.0-dev",
            supported_formats=("GGUF",),
            supported_backends=("CPU",),
            prompt_input_modes=(PromptInputMode.ARGUMENT,),
            supports_one_shot=True,
            available=True,
            compatibility_names=("llama.cpp / llama.app", "llama.cpp"),
            backend_arguments=(("CPU", "none"),),
        )
        self.target = ExecutionTarget(
            runtime=self.capability.name,
            backend="CPU",
            requested_backend="CPU",
            requested_device_argument="none",
        )
        self.executable_artifact = ExecutableArtifact(
            artifact=self.artifact,
            path=Path("/tmp/demo.gguf"),
            size_verified=True,
            checksum_verified=False,
        )
        self.preflight = _Preflight(self.executable_artifact)
        self.selector = _Selector(self.target)
        self.runner = _Runner(self.capability)
        self.store = mock.Mock()
        self.deps = ExecuteModelDependencies(
            model_store=self.store,
            models=(self.model,),
            capability_provider=lambda: self.capability,
            compatibility_provider=lambda model, capability: CompatibilityResult(
                model=model,
                status=CompatibilityStatus.COMPATIBLE,
                score=100,
                reasons=(),
                warnings=(),
                estimated_memory_bytes=None,
                memory_is_estimate=True,
                recommended_quantization=None,
                recommended_runtime="llama.cpp / llama.app",
                recommended_backend="CPU",
            ),
            preflight_factory=lambda store: self.preflight,
            selector=self.selector,
            runner=self.runner,
        )
        self.resolver = mock.Mock()
        self.resolver.resolve.return_value = ResolvedModelArtifact(
            model=self.model, artifact=self.artifact
        )
        self.strict = strict_evaluation()
        self.evidence = RuntimeArtifactEvidence(
            runtime_identity=self.capability.executable_path,
            runtime_version=self.capability.version,
            artifact_reference=self.artifact.artifact_id,
            artifact_format=self.artifact.format,
            artifact_architecture="llama",
            backend="none",
            observation=ArtifactObservation.POSITIVE,
            provenance="controlled-test-double",
        )
        self.eval_calls = []

        def evaluate(model_id, **kwargs):
            self.eval_calls.append((model_id, kwargs))
            backend_evidence = kwargs["dependencies"].runtime_backend_evidence
            evaluated_context = dataclasses.replace(
                self.strict.context,
                runtime_backend_evidence=backend_evidence,
            )
            evaluated = dataclasses.replace(
                self.strict,
                context=evaluated_context,
                result=evaluate_strict_facts(
                    self.strict.model, self.strict.artifact, evaluated_context
                ),
            )
            return EvaluateModelCompatibilityResult(
                model_id=model_id,
                artifact=self.artifact,
                runtime=self.capability.name,
                capability=self.capability,
                evaluation=evaluated,
                integration=None,
                status="evaluated",
                blocking_outcome=None,
                runtime_artifact_evidence=self.evidence,
            )

        self.evaluate = evaluate
        self.patches = [
            mock.patch("castlearq.execute_model.ModelArtifactResolver",
                       return_value=self.resolver),
            mock.patch("castlearq.execution_flow.evaluate_model_compatibility",
                       side_effect=evaluate),
        ]
        for patcher in self.patches:
            patcher.start()
        self.addCleanup(self._stop_patches)

    def _stop_patches(self):
        for patcher in reversed(self.patches):
            patcher.stop()

    def test_cpu_destination_reaches_evaluator_and_is_reused_by_runner(self):
        prepared = prepare_execute_evaluation(
            "demo", backend_preference="CPU", dependencies=self.deps
        )
        self.assertEqual(prepared.destination.backend, "CPU")
        self.assertEqual(prepared.destination.device, "none")
        self.assertEqual(self.eval_calls[0][1]["backend"], "CPU")
        self.assertIs(
            prepared.destination.capability, self.capability
        )
        self.assertIs(
            prepared.evaluation.capability, self.capability
        )

        result = execute_model(
            "demo", "hello", backend_preference="CPU", timeout_seconds=33,
            max_tokens=42,
            prepared_evaluation=prepared, dependencies=self.deps,
        )
        self.assertTrue(result.success)
        self.assertEqual(len(self.runner.calls), 1)
        _, actual_target, request = self.runner.calls[0]
        self.assertIs(actual_target, prepared.destination.preparation.target)
        self.assertEqual(actual_target.backend, "CPU")
        self.assertEqual(actual_target.requested_device_argument, "none")
        self.assertIs(request.target, actual_target)
        self.assertEqual(request.timeout_seconds, 33)
        self.assertEqual(request.max_tokens, 42)
        self.assertEqual(self.preflight.calls, [self.artifact, self.artifact])

        # Chat consumes the sealed destination directly; it cannot make a
        # second resolver or selector decision after admission.
        from castlearq.run_service import ChatDependencies, open_chat_session

        launched = []
        opened = open_chat_session(
            "demo",
            device="CPU",
            prepared_evaluation=prepared,
            dependencies=ChatDependencies(
                session_factory=lambda capability, executable, target: (
                    launched.append((capability, executable, target)) or object()
                )
            ),
        )
        self.assertEqual(opened.model_id, "demo")
        self.assertIs(launched[0][0], self.capability)
        self.assertIs(launched[0][1], prepared.destination.preparation.executable_artifact)
        self.assertIs(launched[0][2], prepared.destination.preparation.target)
        self.resolver.resolve.assert_called_once()

    def test_pre_resolved_artifact_is_shared_with_destination_and_evaluator(self):
        resolved = self.resolver.resolve.return_value
        prepared = prepare_execute_evaluation(
            "demo",
            backend_preference="CPU",
            dependencies=self.deps,
            resolved_model_artifact=resolved,
        )
        self.resolver.resolve.assert_not_called()
        self.assertIs(prepared.destination.model, resolved.model)
        self.assertIs(prepared.destination.artifact, resolved.artifact)
        self.assertIs(
            self.eval_calls[-1][1]["dependencies"].resolved_model_artifact,
            resolved,
        )

    def test_chat_rejects_prepared_package_for_different_request(self):
        from castlearq.run_service import (
            ChatDependencies,
            RunPreparationFailedError,
            open_chat_session,
        )

        prepared = prepare_execute_evaluation(
            "demo", backend_preference="CPU", dependencies=self.deps
        )
        launcher = mock.Mock()
        with self.assertRaisesRegex(
            RunPreparationFailedError, "does not match the requested model selectors"
        ):
            open_chat_session(
                "another-model",
                device="CPU",
                prepared_evaluation=prepared,
                dependencies=ChatDependencies(session_factory=launcher),
            )
        launcher.assert_not_called()

    def test_chat_rejects_prepared_package_with_admission_for_other_content(self):
        from castlearq.run_service import ChatDependencies, open_chat_session

        prepared = prepare_execute_evaluation(
            "demo", backend_preference="CPU", dependencies=self.deps
        )
        # Keep the prepared destination and its evidence intact. Issue the
        # admission from an evaluation of different bytes for the same model.
        other_artifact = dataclasses.replace(self.artifact, content_id="b" * 64)
        other_evaluation = dataclasses.replace(prepared.evaluation, artifact=other_artifact)
        other_admission = to_admission(other_evaluation)
        self.assertEqual(other_admission.verdict, "compatible")
        mismatched = _issue_prepared_execute_evaluation(
            destination=prepared.destination,
            evaluation=prepared.evaluation,
            admission=other_admission,
            policy_diagnostics=prepared.policy_diagnostics,
            dependencies=self.deps,
        )
        launcher = mock.Mock()
        with self.assertRaisesRegex(ExecuteAdmissionDeniedError, "does not match"):
            open_chat_session(
                "demo", prepared_evaluation=mismatched,
                dependencies=ChatDependencies(session_factory=launcher),
            )
        launcher.assert_not_called()

    def test_vulkan_device_reference_is_shared_with_observer_and_runner(self):
        device = RuntimeDevice("Vulkan0", "Vulkan", "Intel Graphics (BMG G31)")
        capability = dataclasses.replace(
            self.capability,
            supported_backends=("CPU", "Vulkan"),
            backend_arguments=(("CPU", "none"), ("Vulkan", "Vulkan0")),
            devices=(device,),
        )
        target = ExecutionTarget(
            runtime=capability.name,
            backend="Vulkan",
            requested_backend="Vulkan",
            requested_device_argument="Vulkan0",
            runtime_device=device,
        )
        deps = dataclasses.replace(
            self.deps,
            capability_provider=lambda: capability,
            selector=_Selector(target),
            runner=_Runner(capability),
        )
        self.capability = capability
        self.target = target
        self.evidence = dataclasses.replace(
            self.evidence,
            backend="Vulkan0",
            backend_initialized=True,
            selected_device=device,
        )
        runtime_knowledge = dataclasses.replace(
            self.strict.context.runtime,
            supported_backends=("cpu", "vulkan"),
        )
        self.strict = dataclasses.replace(
            self.strict,
            context=dataclasses.replace(
                self.strict.context,
                runtime=runtime_knowledge,
                backend="vulkan",
            ),
            projection=dataclasses.replace(
                self.strict.projection,
                runtime_knowledge=runtime_knowledge,
            ),
        )
        self.strict = dataclasses.replace(
            self.strict,
            result=evaluate_strict_facts(
                self.strict.model, self.strict.artifact, self.strict.context
            ),
        )
        prepared = prepare_execute_evaluation(
            "demo", backend_preference="Vulkan", dependencies=deps
        )
        self.assertIs(prepared.destination.runtime_device, device)
        self.assertIs(prepared.evaluation.capability, capability)
        result = execute_model(
            "demo", "hello", backend_preference="Vulkan",
            prepared_evaluation=prepared, dependencies=deps,
        )
        self.assertTrue(result.success)
        self.assertIs(deps.runner.calls[-1][1].runtime_device, device)
        self.evidence = dataclasses.replace(
            self.evidence,
            selected_device=RuntimeDevice("Vulkan1", "Vulkan", "Other GPU"),
        )
        mismatched = prepare_execute_evaluation(
            "demo", backend_preference="Vulkan", dependencies=deps
        )
        with self.assertRaises(ExecutePreparationError):
            execute_model(
                "demo", "hello", backend_preference="Vulkan",
                prepared_evaluation=mismatched, dependencies=deps,
            )
        self.assertEqual(len(deps.runner.calls), 1)

    def test_physical_identity_request_requires_observer_sysfs_verification(self):
        identity = PhysicalDeviceIdentity(vendor_id="0x8086", device_id="0xe223")
        device = RuntimeDevice("Vulkan0", "Vulkan", "Intel Graphics (BMG G31)")
        capability = dataclasses.replace(
            self.capability,
            supported_backends=("CPU", "Vulkan"),
            backend_arguments=(("CPU", "none"), ("Vulkan", "Vulkan0")),
            devices=(device,),
        )
        runtime_knowledge = dataclasses.replace(
            self.strict.context.runtime,
            supported_backends=("cpu", "vulkan"),
        )
        context = dataclasses.replace(
            self.strict.context, runtime=runtime_knowledge, backend="vulkan"
        )
        strict = dataclasses.replace(
            self.strict,
            context=context,
            projection=dataclasses.replace(
                self.strict.projection, runtime_knowledge=runtime_knowledge
            ),
            result=evaluate_strict_facts(
                self.strict.model, self.strict.artifact, context
            ),
        )
        self.strict = strict
        self.capability = capability
        self.evidence = dataclasses.replace(
            self.evidence,
            backend="Vulkan0",
            backend_initialized=True,
            selected_device=device,
        )
        deps = dataclasses.replace(
            self.deps,
            capability_provider=lambda: capability,
            selector=None,
            runner=_Runner(capability),
        )
        with self.assertRaises(ExecutePreparationError):
            prepare_execute_evaluation(
                "demo", backend_preference="Vulkan",
                requested_device_id="Vulkan0",
                requested_physical_identity=identity,
                dependencies=deps,
            )

        verified_device = dataclasses.replace(
            device,
            physical_identity=PhysicalDeviceIdentity(
                pci_bdf="0000:03:00.0",
                vendor_id="0x8086",
                device_id="0xe223",
                status=DeviceIdentityStatus.VERIFIED,
                source="linux-sysfs",
            ),
        )
        self.evidence = dataclasses.replace(
            self.evidence, selected_device=verified_device
        )
        prepared = prepare_execute_evaluation(
            "demo", backend_preference="Vulkan",
            requested_device_id="Vulkan0",
            requested_physical_identity=identity,
            dependencies=deps,
        )
        self.assertIs(
            prepared.destination.preparation.target.required_physical_identity,
            identity,
        )
        self.assertEqual(prepared.admission.verdict, "compatible")
        result = execute_model(
            "demo", "hello", backend_preference="Vulkan",
            prepared_evaluation=prepared, dependencies=deps,
        )
        self.assertTrue(result.success)
        self.assertIs(deps.runner.calls[-1][1].runtime_device, device)

    def test_explicit_unsupported_backend_fails_without_fallback(self):
        with self.assertRaises(ExecutionDestinationError) as caught:
            prepare_execute_evaluation(
                "demo", backend_preference="Vulkan", dependencies=self.deps
            )
        self.assertEqual(
            caught.exception.code,
            ExecutionDestinationErrorCode.BACKEND_UNSUPPORTED.value,
        )
        self.assertEqual(len(self.eval_calls), 1)
        self.assertEqual(self.eval_calls[0][1]["backend"], "Vulkan")
        self.assertEqual(self.runner.calls, [])

    def test_unavailable_runtime_is_reported_before_evaluation(self):
        unavailable = dataclasses.replace(
            self.capability, available=False, executable_path=None,
            reason="not installed",
        )
        deps = dataclasses.replace(
            self.deps,
            capability_provider=lambda: unavailable,
        )

        def evaluate_blocked(model_id, **kwargs):
            self.eval_calls.append((model_id, kwargs))
            return EvaluateModelCompatibilityResult(
                model_id=model_id,
                artifact=self.artifact,
                runtime=unavailable.name,
                capability=unavailable,
                evaluation=None,
                integration=None,
                status="blocked",
                blocking_outcome="runtime_unavailable",
                runtime_artifact_evidence=None,
            )

        with mock.patch(
            "castlearq.execution_flow.evaluate_model_compatibility",
            side_effect=evaluate_blocked,
        ):
            with self.assertRaises(ExecutePreparationError):
                prepare_execute_evaluation("demo", dependencies=deps)
        self.assertEqual(len(self.eval_calls), 1)
        self.assertEqual(self.runner.calls, [])

    def test_inconsistent_runtime_artifact_evidence_blocks_execution(self):
        self.evidence = dataclasses.replace(self.evidence, backend="CPU")
        prepared = prepare_execute_evaluation("demo", dependencies=self.deps)
        with self.assertRaises(ExecutePreparationError):
            execute_model(
                "demo", "hello", prepared_evaluation=prepared,
                dependencies=self.deps,
            )
        self.assertEqual(self.runner.calls, [])

    def test_fabricated_prepared_package_is_rejected(self):
        prepared = prepare_execute_evaluation("demo", dependencies=self.deps)
        fabricated = dataclasses.replace(prepared)
        with self.assertRaises(ExecutePreparationError):
            execute_model(
                "demo", "hello", prepared_evaluation=fabricated,
                dependencies=self.deps,
            )
        self.assertEqual(self.runner.calls, [])


if __name__ == "__main__":
    unittest.main()
