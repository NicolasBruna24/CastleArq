
# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0.

"""B9.79: RuntimeArtifactEvidence -> evaluation -> admission integration."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from castlearq import compatibility_evaluator as ce
from castlearq import evaluate_compatibility as uc
from castlearq import evaluation_pipeline as ep
from castlearq import initial_knowledge as ik
from castlearq.compatibility_domain import CheckStatus, CompatibilityStatus
from castlearq.model_domain import (
    Model,
    ModelArchitecture,
    ModelArtifact,
    ModelCapabilities,
    ModelIdentity,
    ModelPrecision,
    ModelQuantization,
    QuantizationStatus,
)
from castlearq.model_store import StoredArtifact
from castlearq.models import ArtifactSpec, ArtifactState, ModelSpec
from castlearq.observation_knowledge import IntegrationResult
from castlearq.runtime_artifact_evidence import (
    ArtifactObservation,
    RuntimeArtifactEvidence,
)
from castlearq.runtime_artifact_observer import RuntimeObservationError
from castlearq.runtimes import PromptInputMode, RuntimeCapability
from castlearq.evaluation_policy import EvaluationOrigin
from tests.evaluation_fixtures import strict_evaluation


def _evidence(observation):
    return RuntimeArtifactEvidence(
        runtime_identity="/usr/bin/llama",
        runtime_version="v1",
        artifact_reference="abc",
        artifact_format="GGUF",
        artifact_architecture="qwen2",
        backend="Vulkan0",
        observation=observation,
        provenance="test",
    )


def _capability():
    return RuntimeCapability(
        name="llama.cpp CLI",
        executable_path="/usr/bin/fake",
        version="v1",
        supported_formats=("GGUF",),
        supported_backends=("CPU", "Vulkan"),
        prompt_input_modes=(PromptInputMode.ARGUMENT,),
        supports_one_shot=True,
        available=True,
        compatibility_names=("llama.cpp",),
        backend_arguments=(("CPU", "none"), ("Vulkan", "Vulkan0")),
    )


def _spec(**overrides):
    base = {
        "name": "Qwen3 Demo", "provider": "Unknown", "family": "Qwen3",
        "size_bytes": 1234, "format": "GGUF", "id": None, "parameter_count_b": 7.6,
        "task": "coding", "architecture": "Unknown",
        "supported_runtimes": ("llama.cpp / llama.app",),
        "supported_backends": ("Vulkan", "CPU"), "context_length": 4096,
    }
    base.update(overrides)
    return ModelSpec(**base)


def _artifact(**overrides):
    base = {"model_id": "Qwen3 Demo", "source": "test", "repository": "repo",
            "filename": "model.gguf", "format": "GGUF",
            "quantization": "Q4_K_M", "size_bytes": 1234,
            "state": ArtifactState.DOWNLOADED}
    base.update(overrides)
    return ArtifactSpec(**base)


def _status(evaluation, name):
    return {check.name: check.status for check in evaluation.result.checks}[name]


class ProjectionTests(unittest.TestCase):
    """evaluate_strict projects evidence onto the strict tri-state."""

    def _evaluate(self, evidence):
        return ep.evaluate_strict(
            ik.INITIAL_KNOWLEDGE_REGISTRY, _spec(), _artifact(), _capability(),
            runtime_artifact_evidence=evidence,
        )

    def test_positive_projects_true_and_passed(self):
        evaluation = self._evaluate(_evidence(ArtifactObservation.POSITIVE))
        self.assertIs(evaluation.context.runtime.supports_artifact, True)
        self.assertIs(_status(evaluation, "runtime artifact support"), CheckStatus.PASSED)

    def test_negative_projects_false_and_failed(self):
        evaluation = self._evaluate(_evidence(ArtifactObservation.NEGATIVE))
        self.assertIs(evaluation.context.runtime.supports_artifact, False)
        self.assertIs(_status(evaluation, "runtime artifact support"), CheckStatus.FAILED)

    def test_unknown_projects_none_and_unknown(self):
        evaluation = self._evaluate(_evidence(ArtifactObservation.UNKNOWN))
        self.assertIsNone(evaluation.context.runtime.supports_artifact)
        self.assertIs(_status(evaluation, "runtime artifact support"), CheckStatus.UNKNOWN)

    def test_absence_keeps_unknown(self):
        evaluation = ep.evaluate_strict(
            ik.INITIAL_KNOWLEDGE_REGISTRY, _spec(), _artifact(), _capability(),
        )
        self.assertIsNone(evaluation.context.runtime.supports_artifact)
        self.assertIs(_status(evaluation, "runtime artifact support"), CheckStatus.UNKNOWN)

    def test_declarative_projection_is_never_fabricated(self):
        evaluation = self._evaluate(_evidence(ArtifactObservation.POSITIVE))
        self.assertIsNone(evaluation.projection.runtime_knowledge.supports_artifact)


def _model(**overrides):
    fields = {
        "identity": ModelIdentity(name="Qwen3", model_id="qwen3-coder"),
        "architecture": ModelArchitecture(architecture="Transformer", model_type="MoE"),
        "capabilities": ModelCapabilities(text_generation=True),
    }
    fields.update(overrides)
    return Model(**fields)


def _model_artifact():
    return ModelArtifact(
        precision=ModelPrecision(),
        quantization=ModelQuantization(QuantizationStatus.QUANTIZED, "Q4_K_M", 4),
        identifier="qwen3-coder",
        format="GGUF",
    )


def _knowledge(supports_artifact):
    return ce.RuntimeKnowledge(
        name="llama.cpp",
        supports_artifact=supports_artifact,
        supported_formats=("GGUF",),
        supported_architectures=("Transformer",),
        supported_model_types=("MoE",),
        supported_backends=("Vulkan",),
    )


def _verdict_value(admission):
    return getattr(admission.verdict, "value", admission.verdict)


class AdmissionTests(unittest.TestCase):
    """The projected tri-state keeps the existing admission contract."""

    def _admission(self, observation):
        evidence = _evidence(observation)
        check_status = {
            ArtifactObservation.POSITIVE: CheckStatus.PASSED,
            ArtifactObservation.NEGATIVE: CheckStatus.FAILED,
            ArtifactObservation.UNKNOWN: CheckStatus.UNKNOWN,
        }[observation]
        evaluation = strict_evaluation(
            check_overrides={"runtime artifact support": check_status}
        )
        compat = evaluation.result
        result = uc.EvaluateModelCompatibilityResult(
            model_id="qwen3-coder", artifact=None, runtime="llama.cpp CLI",
            capability=None,
            evaluation=evaluation,
            integration=None, status="evaluated", blocking_outcome=None,
            origin=EvaluationOrigin.CATALOG,
        )
        return uc.to_admission(result), compat

    def test_negative_failed_denies(self):
        admission, compat = self._admission(ArtifactObservation.NEGATIVE)
        self.assertIs(compat.status, CompatibilityStatus.INCOMPATIBLE)
        self.assertEqual(_verdict_value(admission), "blocked")

    def test_unknown_is_non_blocking(self):
        admission, compat = self._admission(ArtifactObservation.UNKNOWN)
        self.assertIs(compat.status, CompatibilityStatus.COMPATIBLE)
        self.assertEqual(_verdict_value(admission), "insufficient_evidence")

    def test_positive_has_no_regression(self):
        admission, compat = self._admission(ArtifactObservation.POSITIVE)
        self.assertIs(compat.status, CompatibilityStatus.COMPATIBLE)
        self.assertEqual(admission.status, "evaluated")
        self.assertEqual(_verdict_value(admission), "compatible")


class _FakeStore:
    def __init__(self, entries):
        self._entries = entries

    def list_artifacts(self, *, verify: bool = False):
        return self._entries


def _deps(**overrides):
    artifact = _artifact(model_id="qwen2.5-coder-7b-instruct")
    base = {
        "model_store": _FakeStore([
            StoredArtifact(artifact=artifact, state=artifact.state,
                           manifest_path=Path("/tmp/manifest.json"))
        ]),
        "models": (_spec(id="qwen2.5-coder-7b-instruct"),),
        "capability": _capability(),
        "registry": ik.INITIAL_KNOWLEDGE_REGISTRY,
        "integrate_fn": lambda: IntegrationResult(),
        "evaluate_fn": mock.Mock(return_value="EVAL-SENTINEL"),
    }
    base.update(overrides)
    return uc.EvaluateCompatibilityDependencies(**base)


class WiringTests(unittest.TestCase):
    """evaluate_model_compatibility produces and transports the evidence."""

    def test_evidence_is_produced_and_forwarded_to_evaluation(self):
        sentinel = _evidence(ArtifactObservation.POSITIVE)
        observer = mock.Mock(return_value=sentinel)
        captured = {}

        def evaluate_fn(**kwargs):
            captured.update(kwargs)
            return "EVAL-SENTINEL"

        result = uc.evaluate_model_compatibility(
            "qwen2.5-coder-7b-instruct",
            dependencies=_deps(runtime_artifact_evidence_producer=observer,
                               evaluate_fn=evaluate_fn),
        )
        observer.assert_called_once()
        self.assertIs(captured["runtime_artifact_evidence"], sentinel)
        self.assertEqual(result.status, "evaluated")

    def test_observer_receives_resolved_context(self):
        observer = mock.Mock(return_value=_evidence(ArtifactObservation.UNKNOWN))
        uc.evaluate_model_compatibility(
            "qwen2.5-coder-7b-instruct",
            dependencies=_deps(runtime_artifact_evidence_producer=observer),
        )
        kwargs = observer.call_args.kwargs
        self.assertEqual(kwargs["executable_path"], "/usr/bin/fake")
        self.assertEqual(kwargs["artifact_format"], "GGUF")
        # No declared backend -> no concrete device could be determined.
        self.assertIsNone(kwargs["device"])

    def test_no_concrete_backend_yields_unknown_observation(self):
        captured = {}

        def evaluate_fn(**kwargs):
            captured.update(kwargs)
            return "EVAL-SENTINEL"

        uc.evaluate_model_compatibility(
            "qwen2.5-coder-7b-instruct", dependencies=_deps(evaluate_fn=evaluate_fn),
        )
        # The real default observer runs no subprocess without a device.
        self.assertIsNotNone(captured["runtime_artifact_evidence"])
        self.assertIs(
            captured["runtime_artifact_evidence"].observation,
            ArtifactObservation.UNKNOWN,
        )

    def test_producer_error_propagates_as_evaluation_error(self):
        def observer(**kwargs):
            raise RuntimeObservationError("could not launch")

        with self.assertRaises(RuntimeObservationError):
            uc.evaluate_model_compatibility(
                "qwen2.5-coder-7b-instruct",
                dependencies=_deps(runtime_artifact_evidence_producer=observer),
            )

    def test_observation_disabled_skips_observer_and_sends_none(self):
        """Opt-out: no physical runtime observation happens at all."""
        observer = mock.Mock(return_value=_evidence(ArtifactObservation.POSITIVE))
        captured = {}

        def evaluate_fn(**kwargs):
            captured.update(kwargs)
            return "EVAL-SENTINEL"

        result = uc.evaluate_model_compatibility(
            "qwen2.5-coder-7b-instruct",
            dependencies=_deps(
                runtime_artifact_evidence_producer=observer,
                observe_runtime_artifact=False,
                evaluate_fn=evaluate_fn,
            ),
        )
        observer.assert_not_called()
        self.assertIsNone(captured["runtime_artifact_evidence"])
        self.assertEqual(result.status, "evaluated")


class BackendSelectionTests(unittest.TestCase):
    """Explicit backend selection: declared knowledge only, no assumptions."""

    def _evaluate(self, backend):
        observer = mock.Mock()
        result = uc.evaluate_model_compatibility(
            "qwen2.5-coder-7b-instruct",
            backend=backend,
            dependencies=_deps(
                evaluate_fn=None,
                runtime_artifact_evidence_producer=observer,
                observe_runtime_artifact=False,
            ),
        )
        return result, observer

    def test_explicit_backend_projects_declared_knowledge(self):
        result, observer = self._evaluate("CPU")
        self.assertEqual(result.status, "evaluated")
        # N-4 canonization: "CPU" -> "cpu", then exact membership against the
        # declared (empty-scope) llama.cpp backend knowledge.
        self.assertEqual(result.evaluation.context.backend, "cpu")
        self.assertIs(
            _status(result.evaluation, "runtime backend support"),
            CheckStatus.PASSED,
        )
        # No physical observation happened; the runtime-artifact check stays
        # UNKNOWN with no observed value.
        observer.assert_not_called()
        self.assertIs(
            _status(result.evaluation, "runtime artifact support"),
            CheckStatus.UNKNOWN,
        )
        artifact_check = next(
            check for check in result.evaluation.result.checks
            if check.name == "runtime artifact support"
        )
        self.assertIsNone(artifact_check.observed)
        # Selecting a backend does not convert the honest unknowns of this
        # evaluation (no physical GGUF evidence here -> architecture UNKNOWN):
        # the aggregation rules are untouched.
        self.assertIs(
            result.evaluation.result.status,
            CompatibilityStatus.INSUFFICIENT_EVIDENCE,
        )

    def test_unlisted_backend_is_unknown_never_failed(self):
        result, _ = self._evaluate("Metal")
        # Outside the N-4 table -> None -> UNKNOWN; never FAILED, never PASSED.
        self.assertIsNone(result.evaluation.context.backend)
        self.assertIs(
            _status(result.evaluation, "runtime backend support"),
            CheckStatus.UNKNOWN,
        )


class DeviceSelectionTests(unittest.TestCase):
    """Explicit runtime_artifact_device selection for evidence producers."""

    def _capture_device(self, backend=None, **deps_overrides):
        captured = {}

        def producer(**kwargs):
            captured.update(kwargs)
            return _evidence(ArtifactObservation.POSITIVE)

        def evaluate_fn(**kwargs):
            return "EVAL-SENTINEL"

        result = uc.evaluate_model_compatibility(
            "qwen2.5-coder-7b-instruct",
            backend=backend,
            dependencies=_deps(
                runtime_artifact_evidence_producer=producer,
                evaluate_fn=evaluate_fn,
                **deps_overrides,
            ),
        )
        return captured, result

    def test_explicit_device_gpu_is_passed_to_producer(self):
        captured, result = self._capture_device(
            runtime_artifact_device="GPU",
        )
        self.assertEqual(captured["device"], "GPU")
        self.assertEqual(result.status, "evaluated")

    def test_explicit_device_cpu_is_passed_to_producer(self):
        captured, result = self._capture_device(
            runtime_artifact_device="CPU",
        )
        self.assertEqual(captured["device"], "CPU")
        self.assertEqual(result.status, "evaluated")

    def test_no_device_with_runtimeidentity_no_backend_argument_is_none(self):
        from types import SimpleNamespace

        identity = SimpleNamespace(name="openvino", compatibility_names=())

        captured, result = self._capture_device(
            capability=identity,
        )
        self.assertIsNone(captured["device"])
        self.assertEqual(result.status, "evaluated")

    def test_llama_cpp_gpu_preserves_backend_argument_when_no_explicit_device(self):
        capability = RuntimeCapability(
            name="llama.cpp CLI",
            executable_path="/usr/bin/fake",
            version="v1",
            supported_formats=("GGUF",),
            supported_backends=("CPU", "GPU"),
            prompt_input_modes=(PromptInputMode.ARGUMENT,),
            supports_one_shot=True,
            available=True,
            compatibility_names=("llama.cpp",),
            backend_arguments=(("GPU", "GPU0"),),
        )

        captured, result = self._capture_device(
            capability=capability,
            backend="GPU",
        )
        # backend_argument("GPU") returns "GPU0"
        self.assertEqual(captured["device"], "GPU0")

    def test_llama_cpp_cpu_preserves_backend_argument_when_no_explicit_device(self):
        capability = RuntimeCapability(
            name="llama.cpp CLI",
            executable_path="/usr/bin/fake",
            version="v1",
            supported_formats=("GGUF",),
            supported_backends=("CPU",),
            prompt_input_modes=(PromptInputMode.ARGUMENT,),
            supports_one_shot=True,
            available=True,
            compatibility_names=("llama.cpp",),
            backend_arguments=(("CPU", "none"),),
        )

        captured, result = self._capture_device(
            capability=capability,
            backend="CPU",
        )
        # backend_argument("CPU") returns "none"
        self.assertEqual(captured["device"], "none")

    def test_explicit_device_takes_priority_over_backend_argument(self):
        capability = RuntimeCapability(
            name="llama.cpp CLI",
            executable_path="/usr/bin/fake",
            version="v1",
            supported_formats=("GGUF",),
            supported_backends=("CPU", "GPU"),
            prompt_input_modes=(PromptInputMode.ARGUMENT,),
            supports_one_shot=True,
            available=True,
            compatibility_names=("llama.cpp",),
            backend_arguments=(("GPU", "GPU0"),),
        )

        captured, result = self._capture_device(
            capability=capability,
            backend="GPU",
            runtime_artifact_device="Vulkan0",
        )
        # Explicit device wins over backend_argument("GPU") -> "GPU0"
        self.assertEqual(captured["device"], "Vulkan0")

    def test_evidence_reaches_evaluation_with_explicit_device(self):
        """The evidence object reaches evaluate_fn unchanged when explicit device is set."""
        sentinel = _evidence(ArtifactObservation.POSITIVE)
        captured = {}

        producer = mock.Mock(return_value=sentinel)

        def evaluate_fn(**kwargs):
            captured["runtime_artifact_evidence"] = kwargs[
                "runtime_artifact_evidence"
            ]
            return "EVAL-SENTINEL"

        result = uc.evaluate_model_compatibility(
            "qwen2.5-coder-7b-instruct",
            dependencies=_deps(
                runtime_artifact_evidence_producer=producer,
                evaluate_fn=evaluate_fn,
                runtime_artifact_device="GPU",
            ),
        )
        producer.assert_called_once()
        self.assertEqual(producer.call_args.kwargs["device"], "GPU")
        evidence = captured["runtime_artifact_evidence"]
        self.assertIsNotNone(evidence)
        self.assertIs(evidence, sentinel)
        self.assertEqual(result.status, "evaluated")


if __name__ == "__main__":
    unittest.main()
