# Copyright 2026 Nicolas Bruna
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""B9.24 tests for the ``execute`` Product Caller (``castlearq/main.py``).

Observable behavior of the thin caller only: registration, usage exit 2
before composition, one composition per invocation, argument forwarding through
strict evaluation admission, ``ExecutionResult`` projection, preparation-error
projection, and the structural boundary of the new flow (no infrastructure
introduced by ``main.py``). The internals of ``execute_model()`` stay covered
by ``tests/test_execute_model.py`` and are not duplicated here.
"""

from __future__ import annotations

import ast
import io
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest import mock
from unittest.mock import patch

from castlearq.evaluate_compatibility import EvaluateCompatibilityDependencies
from castlearq.execute_model import ExecuteAdmissionDeniedError, ExecutePreparationError
from castlearq.execution import ExecutionErrorCode, ExecutionErrorInfo, ExecutionResult
from tests.evaluation_fixtures import evaluated_result

USAGE = "Usage: python3 -m castlearq.main execute <model-id> <prompt>"


def _execute_command_node():
    tree = ast.parse(
        Path("castlearq/main.py").read_text(encoding="utf-8"), filename="castlearq/main.py"
    )
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "execute_command":
            return node
    raise AssertionError("execute_command not found in castlearq/main.py")


def _referenced_names(node):
    names = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            names.add(child.id)
        elif isinstance(child, ast.Attribute):
            names.add(child.attr)
    return names


def _run_cli(*argv):
    """Run ``main()`` with injected argv/streams; return (code, out, err)."""
    from castlearq.main import main

    stdout, stderr = io.StringIO(), io.StringIO()
    with patch.object(sys, "argv", ["castlearq", *argv]), patch.object(
        sys, "stdout", new=stdout
    ), patch.object(sys, "stderr", new=stderr):
        try:
            code = main()
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 0
    return code, stdout.getvalue(), stderr.getvalue()


def _invoke(model_id, prompt, *, result=None, error=None, **forward):
    """Call ``execute_command`` with its Application seams patched.

    Returns ``(code, out, err, compose_mock, execute_mock, evaluate_mock)``.
    """
    from castlearq.main import execute_command
    if result is None:
        result = _success_result()

    evaluation_result = evaluated_result("m1")
    prepared = SimpleNamespace(
        evaluation=evaluation_result,
        admission=SimpleNamespace(status="evaluated", verdict="compatible"),
    )
    deps = object()
    out, err = io.StringIO(), io.StringIO()
    with patch(
        "castlearq.main.compose_execute_model_dependencies", return_value=deps
    ) as compose, patch(
        "castlearq.main.prepare_execute_evaluation", return_value=prepared
    ) as evaluate, patch(
        "castlearq.main.execute_model", return_value=result, side_effect=error
    ) as execute:
        code = execute_command(model_id, prompt, out=out, err=err, **forward)
    return code, out.getvalue(), err.getvalue(), compose, execute, evaluate


def _success_result(*, stdout="model output\n", warnings=()):
    return ExecutionResult(True, 0, stdout, "", warnings=tuple(warnings))


def _failure_result(*, stderr="runtime exploded\n", message="process failed"):
    return ExecutionResult(
        False,
        1,
        "",
        stderr,
        error=ExecutionErrorInfo(ExecutionErrorCode.PROCESS_FAILED, message),
    )


class ExecutionSummaryProjectionTests(unittest.TestCase):
    """Observability summary: defensive presentation of ExecutionResult."""

    def _rich_result(self, success=True):
        from datetime import datetime, timezone

        from castlearq.execution import ExecutionDiagnostics

        diagnostics = ExecutionDiagnostics(
            started_at=datetime.now(timezone.utc),
            finished_at=datetime.now(timezone.utc),
            elapsed_seconds=1.25,
            stdout_bytes=10,
            stderr_bytes=5,
            exit_code=0 if success else 1,
            timed_out=False,
            terminated_normally=True,
            requested_backend="Vulkan",
        )
        evidence = mock.Mock()
        evidence.status = mock.Mock(value="confirmed")
        evidence.offloaded_layers = 23
        evidence.total_layers = 23
        evidence.source_stream = "stderr"
        evidence.runtime_version = "build-test"
        evidence.evidence_category = "final_count"
        evidence.placement = mock.Mock(value="complete")
        evidence.runtime_device = None
        return diagnostics, evidence

    def test_success_with_diagnostics_and_confirmed(self):
        diagnostics, evidence = self._rich_result(success=True)
        result = ExecutionResult(
            True,
            0,
            "the answer\n",
            "",
            diagnostics=diagnostics,
            offload_evidence=evidence,
        )
        code, out, err, _, _, _ = _invoke("m1", "hi", result=result)
        self.assertEqual(code, 0)
        self.assertEqual(out, "the answer\n")
        self.assertIn("Requested backend: Vulkan", err)
        self.assertIn("Elapsed: 1.25 s", err)
        self.assertIn("GPU placement: FULL 23/23 layers", err)
        self.assertIn("not measured GPU utilization", err)

    def test_failure_with_diagnostics_and_unknown(self):
        from datetime import datetime, timezone

        from castlearq.execution import ExecutionDiagnostics

        diagnostics = ExecutionDiagnostics(
            started_at=datetime.now(timezone.utc),
            finished_at=datetime.now(timezone.utc),
            elapsed_seconds=0.5,
            stdout_bytes=0,
            stderr_bytes=5,
            exit_code=1,
            timed_out=False,
            terminated_normally=True,
            requested_backend="CPU",
        )
        evidence = mock.Mock()
        evidence.status = mock.Mock(value="unknown")
        evidence.evidence_category = mock.Mock(value="nonzero_exit")
        result = ExecutionResult(
            False,
            1,
            "",
            "runtime exploded\n",
            error=ExecutionErrorInfo(ExecutionErrorCode.PROCESS_FAILED, "boom"),
            diagnostics=diagnostics,
            offload_evidence=evidence,
        )
        code, out, err, _, _, _ = _invoke("m1", "hi", result=result)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("Requested backend: CPU", err)
        self.assertIn("Elapsed: 0.5 s", err)
        self.assertIn("GPU placement: unknown (nonzero_exit)", err)
        self.assertNotIn("runtime exploded", err)
        self.assertIn("Execute error: boom", err)

    def test_missing_diagnostics_and_evidence_are_unavailable(self):
        evidence = mock.Mock()
        evidence.status = mock.Mock(value="unknown")
        evidence.evidence_category = mock.Mock(value="not_executed")
        result = ExecutionResult(True, 0, "ok\n", "", offload_evidence=evidence)
        code, out, err, _, _, _ = _invoke("m1", "hi", result=result)
        self.assertEqual(code, 0)
        self.assertEqual(out, "ok\n")
        self.assertIn("Requested backend: unavailable", err)
        self.assertIn("Elapsed: unavailable", err)
        self.assertIn("GPU placement: unknown (not_executed)", err)
        self.assertNotIn("1.25", err)

    def test_absent_backend_and_evidence(self):
        result = _success_result(stdout="ok\n")
        code, out, err, _, _, _ = _invoke("m1", "hi", result=result)
        self.assertEqual(code, 0)
        self.assertEqual(out, "ok\n")
        self.assertEqual(err, "")

    def test_summary_shows_reported_device_and_verified_pci_identity(self):
        from types import SimpleNamespace

        diagnostics, evidence = self._rich_result()
        evidence.runtime_device = SimpleNamespace(
            identifier="Vulkan1", name="Intel Graphics",
            physical_identity=SimpleNamespace(
                pci_bdf="0000:03:00.0", vendor_id="0x8086", device_id="0xe223",
                status=SimpleNamespace(value="verified"),
            ),
        )
        result = ExecutionResult(
            True, 0, "answer\n", "", diagnostics=diagnostics,
            offload_evidence=evidence,
        )
        _, _, err, *_ = _invoke("m1", "hi", result=result)
        self.assertIn("Device identifier: Vulkan1", err)
        self.assertIn("Device reported: Intel Graphics", err)
        self.assertIn("Physical identity: VERIFIED", err)
        self.assertIn("PCI BDF: 0000:03:00.0", err)
        self.assertIn("PCI vendor/device: 0x8086/0xe223", err)

    def test_unknown_and_conflict_identity_are_presented_explicitly(self):
        from types import SimpleNamespace

        for state in ("unknown", "conflict"):
            with self.subTest(state=state):
                diagnostics, evidence = self._rich_result()
                evidence.runtime_device = SimpleNamespace(
                    identifier="Vulkan0", name="Intel Graphics",
                    physical_identity=SimpleNamespace(
                        pci_bdf=None, vendor_id=None, device_id=None,
                        status=SimpleNamespace(value=state),
                    ),
                )
                result = ExecutionResult(
                    True, 0, "answer\n", "", diagnostics=diagnostics,
                    offload_evidence=evidence,
                )
                _, _, err, *_ = _invoke("m1", "hi", result=result)
                self.assertIn(f"Physical identity: {state.upper()}", err)

    def test_summary_distinguishes_partial_and_no_offload(self):
        for placement, status, expected in (
            ("partial", "confirmed", "GPU placement: PARTIAL 12/23 layers"),
            ("none", "not_confirmed", "GPU placement: NONE"),
        ):
            with self.subTest(placement=placement):
                diagnostics, evidence = self._rich_result()
                evidence.placement = mock.Mock(value=placement)
                evidence.status = mock.Mock(value=status)
                evidence.offloaded_layers = 12 if placement == "partial" else 0
                result = ExecutionResult(
                    True, 0, "answer\n", "", diagnostics=diagnostics,
                    offload_evidence=evidence,
                )
                _, _, err, *_ = _invoke("m1", "hi", result=result)
                self.assertIn(expected, err)

    def test_preparation_error_shows_no_summary(self):
        from castlearq.execute_model import ExecutePreparationError

        code, out, err, _, _, _ = _invoke(
            "m1", "hi", error=ExecutePreparationError("nope")
        )
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertNotIn("Requested backend:", out)
        self.assertNotIn("Elapsed:", out)
        self.assertNotIn("GPU placement:", out)
        self.assertNotIn("GPU placement:", err)


class RegistrationTests(unittest.TestCase):
    """T1: the ``execute`` command is registered in the CLI."""

    def test_execute_is_listed_in_help_choices(self):
        code, out, _ = _run_cli("--help")
        self.assertEqual(code, 0)
        self.assertIn("run,execute,train,chat", out)

    def test_execute_dispatch_reaches_execute_command(self):
        with patch("castlearq.main.execute_command", return_value=0) as caller:
            code, _, _ = _run_cli("execute", "m1", "hello")
        self.assertEqual(code, 0)
        caller.assert_called_once_with(
            "m1", "hello", quantization=None, filename=None,
            max_tokens=None, backend=None, timeout_seconds=None, model_store=None
        )


class UsageValidationTests(unittest.TestCase):
    """T2/T3: model_id and prompt are required, before any composition."""

    def test_missing_model_id_exits_two_without_composition(self):  # T2
        with patch("castlearq.main.compose_execute_model_dependencies") as compose:
            code, out, err = _run_cli("execute")
        self.assertEqual(code, 2)
        self.assertIn(USAGE, err)
        self.assertEqual(out, "")
        compose.assert_not_called()

        code, out, err, compose, _, _ = _invoke(None, "hello")
        self.assertEqual(code, 2)
        self.assertIn(USAGE, err)
        compose.assert_not_called()

    def test_missing_prompt_exits_two_without_composition(self):  # T3
        with patch("castlearq.main.compose_execute_model_dependencies") as compose:
            code, _, err = _run_cli("execute", "m1")
        self.assertEqual(code, 2)
        self.assertIn(USAGE, err)
        compose.assert_not_called()

        for prompt in (None, "", "   "):
            with self.subTest(prompt=prompt):
                code, _, err, compose, _, _ = _invoke("m1", prompt)
                self.assertEqual(code, 2)
                self.assertIn(USAGE, err)
                compose.assert_not_called()


class ApplicationCallTests(unittest.TestCase):
    """T4-T8: forwarding, evaluation admission, composition, dependency identity."""

    def _evaluation(self, verdict="compatible"):
        strict_result = mock.Mock(status=verdict, checks=(), conditions=())
        evaluation = mock.Mock(
            result=strict_result, projection=mock.Mock(conflicts=())
        )
        return mock.Mock(
            model_id="m1",
            artifact=None,
            runtime="llama.cpp CLI",
            capability=None,
            evaluation=evaluation,
            integration=None,
            status="evaluated",
            blocking_outcome=None,
        )

    def _through_cli(self, *argv):
        with patch(
            "castlearq.main.compose_execute_model_dependencies"
        ) as compose, patch(
            "castlearq.main.prepare_execute_evaluation",
            return_value=SimpleNamespace(
                evaluation=self._evaluation(),
                admission=SimpleNamespace(status="evaluated", verdict="compatible"),
            ),
        ), patch(
            "castlearq.main.execute_model", return_value=_success_result()
        ) as execute:
            from castlearq.main import main

            stdout, stderr = io.StringIO(), io.StringIO()
            with patch.object(sys, "argv", ["castlearq", *argv]), patch.object(
                sys, "stdout", new=stdout
            ), patch.object(sys, "stderr", new=stderr):
                code = main()
        return code, stdout.getvalue(), stderr.getvalue(), compose, execute

    def test_quantization_is_forwarded(self):  # T4
        code, _, _, _, execute = self._through_cli(
            "execute", "m1", "hi", "--quantization", "Q4_K_M"
        )
        self.assertEqual(code, 0)
        self.assertEqual(execute.call_args.kwargs["quantization"], "Q4_K_M")

    def test_filename_is_forwarded(self):  # T5
        code, _, _, _, execute = self._through_cli(
            "execute", "m1", "hi", "--filename", "a.gguf"
        )
        self.assertEqual(code, 0)
        self.assertEqual(execute.call_args.kwargs["filename"], "a.gguf")

    def test_max_tokens_is_forwarded_from_cli(self):
        code, _, _, _, execute = self._through_cli(
            "execute", "m1", "hi", "--max-tokens", "41"
        )
        self.assertEqual(code, 0)
        self.assertEqual(execute.call_args.kwargs["max_tokens"], 41)

    def test_backend_and_timeout_are_forwarded_from_cli(self):
        code, _, err, _, execute = self._through_cli(
            "execute", "m1", "hi", "--backend", "CPU", "--timeout", "37"
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(execute.call_args.kwargs["backend_preference"], "CPU")
        self.assertEqual(execute.call_args.kwargs["timeout_seconds"], 37.0)

    def test_cli_rejects_unsupported_backend_and_invalid_timeout(self):
        for args in (
            ("--backend", "cuda"),
            ("--backend", "CPU", "--timeout", "0"),
        ):
            with self.subTest(args=args):
                code, _, err = _run_cli("execute", "m1", "hi", *args)
                self.assertEqual(code, 2)
                self.assertRegex(err, "backend|timeout")

    def test_max_tokens_cli_rejects_zero(self):
        code, _, err = _run_cli("execute", "m1", "hi", "--max-tokens", "0")
        self.assertEqual(code, 2)
        self.assertIn("max_tokens must be greater than zero", err)

    def test_omitted_max_tokens_preserves_runtime_default(self):
        code, _, _, _, execute = self._through_cli("execute", "m1", "hi")
        self.assertEqual(code, 0)
        self.assertIsNone(execute.call_args.kwargs["max_tokens"])

    def test_composition_runs_once_per_invocation(self):  # T6
        from castlearq.main import main

        counts = []
        with patch(
            "castlearq.main.compose_execute_model_dependencies"
        ) as compose, patch(
            "castlearq.main.prepare_execute_evaluation",
            return_value=SimpleNamespace(
                evaluation=self._evaluation(),
                admission=SimpleNamespace(status="evaluated", verdict="compatible"),
            ),
        ) as evaluate, patch(
            "castlearq.main.execute_model", return_value=_success_result()
        ):
            for _ in range(2):
                with patch.object(
                    sys, "argv", ["castlearq", "execute", "m1", "hi"]
                ), patch.object(sys, "stdout", new=io.StringIO()), patch.object(
                    sys, "stderr", new=io.StringIO()
                ):
                    self.assertEqual(main(), 0)
                counts.append(compose.call_count)
        # Exactly one composition per invocation; the second invocation
        # composes again (never cached across calls).
        self.assertEqual(counts, [1, 2])

    def test_evaluation_result_is_projected_into_admission(self):
        code, _, _, _, execute, evaluate = _invoke("m1", "hi")
        self.assertEqual(code, 0)
        # B9.74: the evaluation names its dependency holder explicitly so the
        # store selected for this invocation reaches it; with no `--model-store`
        # the holder is empty and the use case behaves exactly as before.
        evaluate.assert_called_once_with(
            "m1", quantization=None, filename=None, backend_preference=None,
            dependencies=mock.ANY,
        )
        admission = execute.call_args.kwargs["prepared_evaluation"].admission
        self.assertEqual(admission.status, "evaluated")
        self.assertEqual(admission.verdict, "compatible")

    def test_dependencies_are_the_composed_value(self):  # T8
        with patch(
            "castlearq.main.compose_execute_model_dependencies"
        ) as compose, patch(
            "castlearq.main.prepare_execute_evaluation",
            return_value=SimpleNamespace(
                evaluation=self._evaluation(),
                admission=SimpleNamespace(status="evaluated", verdict="compatible"),
            ),
        ), patch(
            "castlearq.main.execute_model", return_value=_success_result()
        ) as execute:
            from castlearq.main import execute_command

            code = execute_command(
                "m1", "hi", out=io.StringIO(), err=io.StringIO()
            )
        self.assertEqual(code, 0)
        self.assertIs(
            execute.call_args.kwargs["dependencies"], compose.return_value
        )
        # Contract: model_id and prompt arrive as keywords, selectors intact.
        self.assertEqual(execute.call_args.args, ())
        self.assertEqual(execute.call_args.kwargs["model_id"], "m1")
        self.assertEqual(execute.call_args.kwargs["prompt"], "hi")


class ExecutionResultProjectionTests(unittest.TestCase):
    """T9-T11: success, warnings and failure projection."""

    def test_success_writes_output_to_stdout_and_exits_zero(self):  # T9
        code, out, err, _, _, _ = _invoke(
            "m1", "hi", result=_success_result(stdout="the answer\n")
        )
        self.assertEqual(code, 0)
        self.assertEqual(out, "the answer\n")
        self.assertEqual(err, "")

    def test_success_warnings_are_written_to_stderr(self):  # T10
        code, out, err, _, _, _ = _invoke(
            "m1",
            "hi",
            result=_success_result(stdout="the answer\n", warnings=("low memory",)),
        )
        self.assertEqual(code, 0)
        self.assertEqual(out, "the answer\n")
        self.assertIn("Warning: low memory", err)

    def test_failure_exits_one_with_execute_error_on_stderr(self):  # T11
        code, out, err, _, _, _ = _invoke("m1", "hi", result=_failure_result())
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertNotIn("runtime exploded", err)
        self.assertIn("Execute error: process failed", err)


class PreparationErrorProjectionTests(unittest.TestCase):
    """T12: preparation/admission errors project; surprises propagate."""

    def test_preparation_error_exits_one_on_stderr(self):
        error = ExecutePreparationError(
            "Model compatibility does not permit execution",
            warnings=("marginal",),
        )
        code, out, err, _, _, _ = _invoke("m1", "hi", error=error)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn(
            "Execute error: Model compatibility does not permit execution", err
        )
        self.assertIn("Warning: marginal", err)

    def test_evaluation_failure_projects_denial_and_calls_execute(self):
        from castlearq.main import execute_command

        out, err = io.StringIO(), io.StringIO()
        with patch(
            "castlearq.main.compose_execute_model_dependencies", return_value=object()
        ), patch(
            "castlearq.main.prepare_execute_evaluation", side_effect=RuntimeError
        ) as evaluate, patch(
            "castlearq.main.execute_model", side_effect=ExecuteAdmissionDeniedError(
                "Execution denied by evaluation admission; deny-by-default applies"
            )
        ) as execute:
            code = execute_command("m1", "hi", out=out, err=err)
        self.assertEqual(code, 1)
        evaluate.assert_called_once()
        execute.assert_not_called()
        self.assertIn("Execute preparation error: RuntimeError", err.getvalue())

    def test_blocked_projection_still_reaches_execute_gate(self):
        code, _, err, _, execute, _ = _invoke(
            "m1",
            "hi",
            error=ExecuteAdmissionDeniedError("Execution denied"),
        )
        self.assertEqual(code, 1)
        self.assertEqual(
            execute.call_args.kwargs["prepared_evaluation"].admission.status,
            "evaluated",
        )
        self.assertIn("Execute error: Execution denied", err)

    def test_unexpected_exception_propagates_unchanged(self):
        with self.assertRaises(RuntimeError):
            _invoke("m1", "hi", error=RuntimeError("unexpected defect"))

    def test_no_generic_exception_handler_in_the_caller(self):
        node = _execute_command_node()
        banned = {"Exception", "BaseException"}
        for child in ast.walk(node):
            if not isinstance(child, ast.ExceptHandler):
                continue
            self.assertIsNotNone(child.type, "bare except is forbidden")
            types = (
                child.type.elts if isinstance(child.type, ast.Tuple) else [child.type]
            )
            for exc_type in types:
                self.assertNotIn(getattr(exc_type, "id", None), banned)


class StructuralBoundaryTests(unittest.TestCase):
    """§12: main.py introduces no infrastructure for the new flow."""

    SOURCE = Path("castlearq/main.py").read_text(encoding="utf-8")

    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse(cls.SOURCE, filename="castlearq/main.py")
        cls.execute_command = next(
            node
            for node in cls.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "execute_command"
        )

    def test_execute_command_references_only_the_application_boundary(self):
        names = _referenced_names(self.execute_command)
        # The new flow must reach the boundary...
        self.assertIn("compose_execute_model_dependencies", names)
        self.assertIn("execute_model", names)
        # ...and nothing from the infrastructure it must not coordinate.
        for banned in (
            "LlamaCppRunner",
            "ModelStore",
            "RuntimeBackendSelector",
            "ArtifactExecutionPreflight",
            "RuntimeCapability",
            "ModelArtifactResolver",
            "ExecutionRequest",
            "ExecuteModelDependencies",
            "detect_llama_capability",
            "detect_hardware",
            "subprocess",
            "_prepare",
        ):
            self.assertNotIn(banned, names)

    def test_execute_command_introduces_no_imports(self):
        imports = [
            child
            for child in ast.walk(self.execute_command)
            if isinstance(child, (ast.Import, ast.ImportFrom))
        ]
        self.assertEqual(imports, [], "the caller body must not import anything")

    def test_new_flow_module_imports_are_exactly_the_three_allowed_modules(self):
        received = {}
        for node in self.tree.body:
            if isinstance(node, ast.ImportFrom) and node.module in (
                "application_wiring",
                "execution_flow",
                "execute_model",
            ):
                received[node.module] = {alias.name for alias in node.names}
        self.assertEqual(
            received,
            {
                # B9.85 adds the acquisition use case's composition seam: the
                # download path must be composed through the same single
                # application composition root, not through a second one. The
                # approved boundary is widened by exactly this one name; no
                # other module is added to the flow.
                "application_wiring": {
                    "compose_acquisition_service",
                    "compose_execute_model_dependencies",
                    # B9.87 adds the catalog/query use case's composition
                    # seam: `search` must be composed through the same single
                    # application composition root. The boundary is widened by
                    # exactly this one name; no provider is imported.
                    "compose_catalog_query_service",
                },
                "execution_flow": {"prepare_execute_evaluation"},
                "execute_model": {
                    "ExecuteAdmissionDeniedError",
                    "ExecutePreparationError",
                    "execute_model",
                    "validate_execution_backend",
                    "validate_execution_timeout",
                },
            },
        )

    def test_module_never_imports_subprocess(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "subprocess")
            elif isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "subprocess")

    def test_manual_resolution_and_detection_are_absent_from_the_caller(self):
        names = _referenced_names(self.execute_command)
        for banned in (
            "resolve",
            "save_manifest",
            "list_artifacts",
            "backend_argument",
            "validate_execution_request",
        ):
            self.assertNotIn(banned, names)


if __name__ == "__main__":
    unittest.main()
