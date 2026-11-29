"""End-to-end test: imported GGUF artifact through resolution, evaluation,
admission, and execution up to a simulated runner."""

import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from castlearq.compatibility_domain import (
    CheckStatus,
    CompatibilityStatus,
)
from castlearq.evaluate_compatibility import (
    EvaluateCompatibilityDependencies,
    EvaluateModelCompatibilityResult,
    evaluate_model_compatibility,
    to_admission,
)
from castlearq.initial_knowledge import INITIAL_KNOWLEDGE_REGISTRY
from castlearq.execution import (
    ArtifactExecutionPreflight,
    ExecutionResult,
    ExecutionTarget,
)
from castlearq.importing import ImportStatus, LocalArtifactImporter
from castlearq.model_store import ModelStore
from castlearq.observation_knowledge import IntegrationResult
from castlearq.resolver import (
    ModelArtifactResolver,
    ResolvedModelArtifact,
)
from castlearq.runtimes import (
    PromptInputMode,
    RuntimeCapability,
)
from castlearq.execute_model import (
    ExecuteAdmissionDeniedError,
    ExecuteModelDependencies,
    execute_model,
)
from castlearq.runner import ModelRunner
from castlearq.runtime_artifact_evidence import ArtifactObservation, RuntimeArtifactEvidence


def _gguf(entries=(), *, version=3, magic=b"GGUF"):
    data = bytearray(magic + struct.pack("<IQQ", version, 0, len(entries)))
    for key, value in entries:
        raw = value.encode("utf-8")
        data.extend(struct.pack("<Q", len(key.encode("utf-8"))))
        data.extend(key.encode("utf-8"))
        data.extend(struct.pack("<I", 8))
        data.extend(struct.pack("<Q", len(raw)))
        data.extend(raw)
    return bytes(data)


MODEL = _gguf((("general.architecture", "qwen2"),))


class ImportedExecutionFlowTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.store = ModelStore(self.root / "models")
        self.importer = LocalArtifactImporter(self.store)
        self.sources = self.root / "sources"
        self.sources.mkdir()

    def _write(self, name, data=MODEL):
        path = self.sources / name
        path.write_bytes(data)
        return path

    def _import_artifact(self, label="qwen-3-8-27b"):
        source = self._write(f"{label}.gguf")
        result = self.importer.import_artifact(source, label=label)
        self.assertEqual(result.status, ImportStatus.IMPORTED)
        self.assertIsNotNone(result.content_id)
        self.assertIsNotNone(result.artifact)
        return result

    def _capability(self):
        return RuntimeCapability(
            name="llama.cpp CLI",
            executable_path="/fake/llama",
            version="v1",
            supported_formats=("GGUF",),
            supported_backends=("CPU",),
            prompt_input_modes=(PromptInputMode.ARGUMENT,),
            supports_one_shot=True,
            available=True,
            compatibility_names=("llama.cpp",),
        )

    def _evaluate_imported(self, label):
        evidence = RuntimeArtifactEvidence(
            runtime_identity="/fake/llama",
            runtime_version="v1",
            artifact_reference="test-artifact",
            artifact_format="GGUF",
            artifact_architecture="qwen2",
            backend="CPU",
            observation=ArtifactObservation.POSITIVE,
            provenance="test fixture",
        )
        return evaluate_model_compatibility(
            label,
            backend="CPU",
            dependencies=EvaluateCompatibilityDependencies(
                model_store=self.store,
                models=(),
                capability=self._capability(),
                registry=INITIAL_KNOWLEDGE_REGISTRY,
                integrate_fn=lambda: IntegrationResult(),
                runtime_artifact_evidence_producer=lambda **_kwargs: evidence,
            ),
        )

    # ------------------------------------------------------------------
    # 1. Resolution
    # ------------------------------------------------------------------

    def test_imported_artifact_resolves_by_label(self):
        self._import_artifact("qwen-3-8-27b")

        resolver = ModelArtifactResolver(self.store)
        resolved = resolver.resolve("qwen-3-8-27b")

        self.assertIsInstance(resolved, ResolvedModelArtifact)
        self.assertTrue(resolved.imported)
        self.assertIsNone(resolved.model.id)
        self.assertEqual(resolved.model.name, "qwen-3-8-27b")
        self.assertIsNotNone(resolved.path)
        self.assertTrue(resolved.path.is_file())

    # ------------------------------------------------------------------
    # 2. Evaluation + admission
    # ------------------------------------------------------------------

    def test_imported_artifact_admits_via_evaluation(self):
        imported = self._import_artifact("qwen-3-8-27b")
        entries = self.store.list_artifacts()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].artifact.content_id, imported.content_id)

        eval_result = self._evaluate_imported("qwen-3-8-27b")

        self.assertEqual(eval_result.status, "evaluated")
        self.assertTrue(eval_result.imported)
        self.assertIsNotNone(eval_result.evaluation)
        check_statuses = {
            check.name: check.status for check in eval_result.evaluation.result.checks
        }
        self.assertEqual(len(check_statuses), len(eval_result.evaluation.result.checks))
        self.assertIs(check_statuses["artifact-model identity"], CheckStatus.UNKNOWN)
        self.assertTrue(
            all(
                status is CheckStatus.PASSED
                for name, status in check_statuses.items()
                if name != "artifact-model identity"
            )
        )

        admission = to_admission(eval_result)
        self.assertEqual(admission.status, "evaluated")
        self.assertEqual(admission.verdict, "compatible")

    # ------------------------------------------------------------------
    # 3. Execution reaching a simulated runner
    # ------------------------------------------------------------------

    def test_imported_artifact_executes_with_admission(self):
        self._import_artifact("qwen-3-8-27b")
        capability = self._capability()
        evaluated = self._evaluate_imported("qwen-3-8-27b")
        self.assertTrue(evaluated.imported)
        admission = to_admission(evaluated)
        self.assertEqual(admission.verdict, "compatible")

        class TestRunner(ModelRunner):
            def run(self, executable_artifact, target, request):
                raise NotImplementedError

        runner = TestRunner()
        runner.run = mock.Mock()
        runner.run.return_value = ExecutionResult(
            success=True,
            exit_code=0,
            stdout="",
            stderr="",
            error=None,
        )

        compatibility = mock.Mock()
        compatibility.recommended_runtime = "llama.cpp"
        compatibility.recommended_backend = "CPU"
        compatibility.warnings = ()

        selector = mock.Mock()
        selection = mock.Mock()
        selection.target = ExecutionTarget(
            runtime=capability.name, backend="CPU"
        )
        selection.warnings = ()
        selector.select.return_value = selection

        deps = ExecuteModelDependencies(
            model_store=self.store,
            models=(),
            capability_provider=lambda: capability,
            compatibility_provider=lambda model, cap: compatibility,
            preflight_factory=ArtifactExecutionPreflight,
            selector=selector,
            runner=runner,
        )

        exec_result = execute_model(
            "qwen-3-8-27b",
            "Hello, world!",
            admission=admission,
            dependencies=deps,
        )

        self.assertTrue(exec_result.success)
        runner.run.assert_called_once()
        call_args = runner.run.call_args
        self.assertEqual(len(call_args.args), 3)
        _artifact_arg, target_arg, request_arg = call_args.args
        self.assertEqual(
            target_arg,
            ExecutionTarget(runtime=capability.name, backend="CPU"),
        )
        self.assertEqual(request_arg.prompt, "Hello, world!")

    # ------------------------------------------------------------------
    # 4. Negative: admission absent → denied
    # ------------------------------------------------------------------

    def test_execution_without_admission_is_denied(self):
        self._import_artifact("qwen-3-8-27b")
        capability = self._capability()

        deps = ExecuteModelDependencies(
            model_store=self.store,
            models=(),
            capability_provider=lambda: capability,
        )

        with self.assertRaises(ExecuteAdmissionDeniedError):
            execute_model(
                "qwen-3-8-27b",
                "Hello, world!",
                admission=None,
                dependencies=deps,
            )


if __name__ == "__main__":
    unittest.main()
