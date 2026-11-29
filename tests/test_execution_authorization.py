# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License").

"""Authorization regressions with no runtime or HTTP server."""

from dataclasses import replace
from threading import Lock
import unittest
from unittest import mock

from castlearq import api, run_service
from castlearq.admission import EvaluationAdmission
from castlearq.compatibility_domain import CheckStatus, CompatibilityCondition
from castlearq.evaluate_compatibility import to_admission
from castlearq.execute_model import (
    ExecuteAdmissionDeniedError,
    ExecuteModelDependencies,
    execute_model,
)
from castlearq.execution_preparation import (
    AdmissionDeniedError,
    require_evaluation_admission,
    validate_admission_content_binding,
)
from castlearq.models import ArtifactSpec, ModelSpec
from castlearq.resolver import ResolvedModelArtifact
from tests.evaluation_fixtures import evaluated_result


class ExecutionAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelSpec(id="demo", name="Demo")
        self.artifact = ArtifactSpec(
            model_id="demo",
            source=None,
            repository=None,
            filename="demo.gguf",
            format="GGUF",
            backend="gguf",
            content_id="a" * 64,
        )
        self.capability = mock.Mock()
        self.store = mock.Mock()

    def _result(self, identity_status):
        return replace(
            evaluated_result(
                "demo", check_overrides={"artifact-model identity": identity_status}
            ),
            artifact=self.artifact,
            capability=self.capability,
        )

    def test_execution_entries_reject_before_preflight_or_launch(self):
        resolved = ResolvedModelArtifact(self.model, self.artifact)
        admissions = (
            ("blocked", to_admission(self._result(CheckStatus.FAILED))),
            ("insufficient_evidence", to_admission(self._result(CheckStatus.UNKNOWN))),
            ("absent", None),
            ("unissued", EvaluationAdmission("evaluated", "compatible")),
        )
        runner = mock.Mock()
        factory = mock.Mock()
        run_deps = run_service.RunDependencies(
            model_store=self.store, capability=self.capability, runner=runner
        )
        chat_deps = run_service.ChatDependencies(
            model_store=self.store, capability=self.capability, session_factory=factory
        )
        exec_deps = ExecuteModelDependencies(runner=runner)

        with (
            mock.patch("castlearq.run_service.ModelArtifactResolver") as resolver,
            mock.patch("castlearq.execution_preparation.resolve_execution_target") as prepare_target,
            mock.patch("castlearq.execute_model.resolve_execution_destination") as execute_target,
            mock.patch("castlearq.execution.ArtifactExecutionPreflight") as openvino_preflight,
        ):
            resolver.return_value.resolve.return_value = resolved
            for case, admission in admissions:
                with self.subTest(admission=case):
                    with self.assertRaises(ExecuteAdmissionDeniedError):
                        run_service.prepare(
                            self.model, self.artifact, self.capability, self.store,
                            admission=admission,
                        )
                    with self.assertRaises(run_service.RunPreparationFailedError):
                        run_service.run_once(
                            "demo", "test", admission=admission, dependencies=run_deps
                        )
                    with self.assertRaises(run_service.RunPreparationFailedError):
                        run_service.open_chat_session(
                            "demo", admission=admission, dependencies=chat_deps,
                            resolved_model_artifact=resolved,
                        )
                    with self.assertRaises(ExecuteAdmissionDeniedError):
                        execute_model("demo", "test", admission=admission, dependencies=exec_deps)

                    openvino = replace(
                        self.artifact, format="OpenVINO IR", backend="openvino",
                        filename="demo.xml",
                    )
                    with self.assertRaises(ExecuteAdmissionDeniedError):
                        run_service.open_chat_session(
                            "demo", admission=admission, dependencies=chat_deps,
                            resolved_model_artifact=ResolvedModelArtifact(self.model, openvino),
                        )
        prepare_target.assert_not_called()
        execute_target.assert_not_called()
        openvino_preflight.assert_not_called()
        runner.run.assert_not_called()
        factory.assert_not_called()

    def test_issued_allow_admissions_are_accepted_and_content_identity_is_sealed(self):
        for conditions, verdict in (
            ((), "compatible"),
            (
                (CompatibilityCondition(name="required", description="test"),),
                "compatible_with_conditions",
            ),
        ):
            with self.subTest(verdict=verdict):
                result = replace(
                    evaluated_result("demo", conditions=conditions), artifact=self.artifact
                )
                admission = to_admission(result)
                self.assertEqual(admission.verdict, verdict)
                require_evaluation_admission(admission)

                object.__setattr__(admission, "content_id", "b" * 64)
                with self.assertRaisesRegex(AdmissionDeniedError, "issued evaluation decision"):
                    require_evaluation_admission(admission)

    def test_gguf_requires_content_identity_and_known_physical_format(self):
        result = self._result(CheckStatus.PASSED)
        admission = to_admission(result)
        require_evaluation_admission(admission)
        validate_admission_content_binding(admission, self.artifact)

        without_id = replace(self.artifact, content_id=None)
        unbound_admission = to_admission(replace(result, artifact=without_id))
        require_evaluation_admission(unbound_admission)
        with self.assertRaisesRegex(AdmissionDeniedError, "no content_id binding"):
            validate_admission_content_binding(unbound_admission, without_id)

        unknown_format = replace(self.artifact, format="Unknown")
        with self.assertRaisesRegex(AdmissionDeniedError, "requires GGUF format"):
            validate_admission_content_binding(admission, unknown_format)

    def test_run_request_cannot_supply_runtime_load_evidence(self):
        with self.assertRaisesRegex(ValueError, "unknown field: runtime_artifact_evidence"):
            api.parse_run_request({
                "model_id": "demo",
                "prompt": "test",
                "runtime_artifact_evidence": {"observation": "positive"},
            })

    def test_http_run_preparation_refuses_policy_denial_without_dispatching(self):
        handler_type = api._make_handler((self.model,), self.store, "test", Lock())
        handler = mock.Mock()
        request = api.parse_run_request({"model_id": "demo", "prompt": "test"})
        with (
            mock.patch(
                "castlearq.api.compose_execute_model_dependencies",
                return_value=ExecuteModelDependencies(),
            ),
            mock.patch("castlearq.execution_flow.evaluate_model_compatibility") as evaluate,
            mock.patch("castlearq.execution_flow.resolve_execution_destination") as destination,
            mock.patch("castlearq.api.execute_model") as dispatch,
        ):
            for status in (CheckStatus.FAILED, CheckStatus.UNKNOWN):
                with self.subTest(identity=status):
                    handler.reset_mock()
                    evaluate.return_value = self._result(status)
                    self.assertIsNone(handler_type._prepare_run_or_respond(handler, request))
                    handler._send_json.assert_called_once()
                    self.assertEqual(handler._send_json.call_args.args[0], 422)
        destination.assert_not_called()
        dispatch.assert_not_called()
