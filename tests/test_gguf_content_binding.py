# Copyright 2026 Nicolas Bruna
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CA-08.16-B9-F5: content binding between GGUF admission and artifact.

Tests that a GGUF admission cannot be reused for a different artifact or a
modified version of the same artifact, across all execution paths.
"""

from __future__ import annotations

import unittest
from unittest import mock

from castlearq.admission import EvaluationAdmission
from castlearq.execution_preparation import (
    AdmissionDeniedError,
    validate_admission_content_binding,
)
from castlearq.models import ArtifactSpec, ArtifactState, ModelSpec


def _artifact(
    model_id: str = "model-a",
    content_id: str | None = "a" * 64,
    fmt: str = "GGUF",
    backend: str = "gguf",
    filename: str = "model.gguf",
) -> ArtifactSpec:
    return ArtifactSpec(
        model_id=model_id,
        source=None,
        repository=None,
        filename=filename,
        format=fmt,
        backend=backend,
        quantization="Q4_K_M",
        size_bytes=1234,
        content_id=content_id,
        state=ArtifactState.VERIFIED,
    )


def _model(model_id: str = "model-a", fmt: str = "GGUF") -> ModelSpec:
    return ModelSpec(id=model_id, name=model_id, format=fmt)


def _admission(
    status: str = "evaluated",
    verdict: str | None = "compatible",
    content_id: str | None = "a" * 64,
) -> EvaluationAdmission:
    admission = EvaluationAdmission(status=status, verdict=verdict)
    if content_id is not None:
        object.__setattr__(admission, "content_id", content_id)
    return admission


class ContentBindingDirectTests(unittest.TestCase):
    """Direct validation of ``validate_admission_content_binding()``."""

    def test_matching_content_id_is_allowed(self):
        """1. Admisión GGUF y contenido correspondiente: permitido."""
        admission = _admission(content_id="a" * 64)
        artifact = _artifact(content_id="a" * 64)
        validate_admission_content_binding(admission, artifact)

    def test_admission_artifact_a_with_artifact_b_is_rejected(self):
        """2. Admisión del artefacto A con artefacto B: rechazada."""
        admission = _admission(content_id="a" * 64)
        artifact_b = _artifact(model_id="model-b", content_id="b" * 64)
        with self.assertRaises(AdmissionDeniedError):
            validate_admission_content_binding(admission, artifact_b)

    def test_artifact_b_correct_hash_but_different_from_a_is_rejected(self):
        """3. Artefacto B con hash correcto pero distinto al evaluado para A: rechazada."""
        admission = _admission(content_id="a" * 64)
        artifact_b = _artifact(model_id="model-a", content_id="b" * 64)
        with self.assertRaises(AdmissionDeniedError):
            validate_admission_content_binding(admission, artifact_b)

    def test_same_logical_model_different_content_id_no_reuse(self):
        """4. Mismo modelo lógico con diferente content_id: no reutiliza admisión."""
        admission_a = _admission(content_id="a" * 64)
        artifact_b = _artifact(model_id="model-a", content_id="b" * 64)
        with self.assertRaises(AdmissionDeniedError):
            validate_admission_content_binding(admission_a, artifact_b)

    def test_modified_file_same_path_rejected(self):
        """5. Archivo modificado en la misma ruta: rechazado."""
        admission = _admission(content_id="a" * 64)
        artifact_modified = _artifact(
            model_id="model-a", filename="model.gguf", content_id="c" * 64
        )
        with self.assertRaises(AdmissionDeniedError):
            validate_admission_content_binding(admission, artifact_modified)

    def test_replaced_file_same_path_rejected(self):
        """6. Archivo reemplazado en la misma ruta: rechazado."""
        admission = _admission(content_id="a" * 64)
        artifact_replaced = _artifact(
            model_id="model-a", filename="model.gguf", content_id="d" * 64
        )
        with self.assertRaises(AdmissionDeniedError):
            validate_admission_content_binding(admission, artifact_replaced)

    def test_content_id_none_rejected_for_dynamic_gguf(self):
        """7. content_id=None: rechazado para admisión dinámica GGUF."""
        admission = _admission(content_id=None)
        artifact = _artifact(content_id="a" * 64)
        with self.assertRaises(AdmissionDeniedError):
            validate_admission_content_binding(admission, artifact)

    def test_admission_without_content_binding_rejected_for_gguf(self):
        """8. Admisión sin vinculación de contenido: rechazada en caminos GGUF."""
        admission = _admission(content_id=None)
        artifact = _artifact(content_id="a" * 64)
        with self.assertRaises(AdmissionDeniedError):
            validate_admission_content_binding(admission, artifact)

    def test_admission_content_id_with_artifact_no_content_id_rejected(self):
        """Admisión con content_id pero artifact sin content_id: rechazada."""
        admission = _admission(content_id="a" * 64)
        artifact_no_cid = _artifact(content_id=None)
        with self.assertRaises(AdmissionDeniedError):
            validate_admission_content_binding(admission, artifact_no_cid)

    def test_none_admission_returns_early(self):
        """None admission: no binding check (already denied by require)."""
        validate_admission_content_binding(None, _artifact())

    def test_none_artifact_returns_early(self):
        """None artifact: no binding check."""
        validate_admission_content_binding(_admission(), None)

    def test_non_gguf_without_content_id_not_regressed(self):
        """13. Ejecuciones no-GGUF sin content_id no sufren regresiones."""
        admission = _admission(content_id=None)
        artifact_openvino = _artifact(
            fmt="OpenVINO IR", backend="openvino", content_id=None
        )
        validate_admission_content_binding(admission, artifact_openvino)

    def test_non_gguf_with_matching_content_id_allowed(self):
        """Non-GGUF with matching content_id: allowed."""
        admission = _admission(content_id="a" * 64)
        artifact_openvino = _artifact(
            fmt="OpenVINO IR", backend="openvino", content_id="a" * 64
        )
        validate_admission_content_binding(admission, artifact_openvino)

    def test_non_gguf_with_different_content_id_not_rejected(self):
        """Non-GGUF with different content_id: not rejected (no GGUF rule)."""
        admission = _admission(content_id="a" * 64)
        artifact_openvino = _artifact(
            fmt="OpenVINO IR", backend="openvino", content_id="b" * 64
        )
        validate_admission_content_binding(admission, artifact_openvino)


class ContentBindingPrepareTests(unittest.TestCase):
    """10. ``prepare()`` applies the content binding."""

    def test_prepare_applies_content_binding(self):
        """prepare() rejects admission with mismatched content_id."""
        from castlearq.run_service import prepare

        admission = _admission(content_id="a" * 64)
        artifact_b = _artifact(model_id="model-b", content_id="b" * 64)
        model = _model(model_id="model-b")

        capability = mock.Mock()
        capability.name = "llama.cpp"
        capability.available = True
        capability.executable_path = "/usr/bin/llama"
        capability.supported_backends = ("CPU",)
        capability.compatibility_names = ("llama.cpp",)
        capability.invocable = True

        store = mock.Mock()
        store._artifact_directory.return_value = mock.Mock()

        with mock.patch(
            "castlearq.run_service.prepare_execution"
        ) as mock_prep:
            mock_prep.return_value = mock.Mock(
                executable_artifact=mock.Mock(),
                target=mock.Mock(),
                compatibility_warnings=(),
                selection_warnings=(),
            )
            with self.assertRaises(AdmissionDeniedError):
                prepare(model, artifact_b, capability, store, admission=admission)

    def test_prepare_passes_with_matching_content_id(self):
        """prepare() allows admission with matching content_id."""
        from castlearq.run_service import prepare

        admission = _admission(content_id="a" * 64)
        artifact_a = _artifact(content_id="a" * 64)
        model = _model(model_id="model-a")

        capability = mock.Mock()
        capability.name = "llama.cpp"
        capability.available = True
        capability.executable_path = "/usr/bin/llama"
        capability.supported_backends = ("CPU",)
        capability.compatibility_names = ("llama.cpp",)
        capability.invocable = True

        store = mock.Mock()
        store._artifact_directory.return_value = mock.Mock()

        with mock.patch(
            "castlearq.run_service.prepare_execution"
        ) as mock_prep:
            mock_prep.return_value = mock.Mock(
                executable_artifact=mock.Mock(),
                target=mock.Mock(),
                compatibility_warnings=(),
                selection_warnings=(),
            )
            prepare(model, artifact_a, capability, store, admission=admission)


class ContentBindingRunOnceTests(unittest.TestCase):
    """9. ``run_once()`` applies the content binding."""

    def test_run_once_applies_content_binding(self):
        """run_once() rejects admission with mismatched content_id."""
        from castlearq.run_service import run_once

        admission = _admission(content_id="a" * 64)
        artifact_b = _artifact(model_id="model-b", content_id="b" * 64)

        with mock.patch("castlearq.run_service.ModelArtifactResolver") as mock_resolver:
            mock_resolved = mock.Mock()
            mock_resolved.model = _model(model_id="model-b")
            mock_resolved.artifact = artifact_b
            mock_resolver.return_value.resolve.return_value = mock_resolved

            with mock.patch("castlearq.run_service.prepare_execution") as mock_prep_exec:
                mock_prep_exec.return_value = mock.Mock(
                    target=mock.Mock(),
                    executable_artifact=mock.Mock(),
                    compatibility_warnings=(),
                    selection_warnings=(),
                )
                with mock.patch("castlearq.run_service._select_runner") as mock_select:
                    mock_runner = mock.Mock()
                    mock_runner.run.return_value = mock.Mock(
                        success=True,
                        stdout="",
                        exit_code=0,
                        stderr="",
                        warnings=(),
                        error=None,
                    )
                    mock_select.return_value = mock_runner
                    with self.assertRaises(AdmissionDeniedError):
                        run_once("model-b", "prompt", admission=admission)


class ContentBindingOpenChatSessionTests(unittest.TestCase):
    """11. ``open_chat_session()`` applies the content binding."""

    def test_open_chat_session_applies_content_binding(self):
        """open_chat_session() rejects admission with mismatched content_id."""
        from castlearq.run_service import open_chat_session

        admission = _admission(content_id="a" * 64)
        artifact_b = _artifact(model_id="model-b", content_id="b" * 64)

        with mock.patch("castlearq.run_service.ModelArtifactResolver") as mock_resolver:
            mock_resolved = mock.Mock()
            mock_resolved.model = _model(model_id="model-b")
            mock_resolved.artifact = artifact_b
            mock_resolved.imported = False
            mock_resolver.return_value.resolve.return_value = mock_resolved

            with mock.patch("castlearq.run_service.prepare_execution") as mock_prep_exec:
                mock_prep_exec.return_value = mock.Mock(
                    target=mock.Mock(),
                    executable_artifact=mock.Mock(),
                    compatibility_warnings=(),
                    selection_warnings=(),
                )
                with mock.patch("castlearq.run_service.detect_llama_capability") as mock_cap:
                    mock_cap.return_value = mock.Mock()
                    with mock.patch("castlearq.chat.start_chat_session") as mock_factory:
                        mock_factory.return_value = mock.Mock()
                        with self.assertRaises(AdmissionDeniedError):
                            open_chat_session("model-b", admission=admission)


class ContentBindingExecuteModelTests(unittest.TestCase):
    """Content binding in ``execute_model.execute_model()`` (non-prepared path)."""

    def test_execute_model_applies_content_binding(self):
        """execute_model() rejects admission with mismatched content_id."""
        from castlearq.execute_model import execute_model

        admission = _admission(content_id="a" * 64)
        artifact_b = _artifact(model_id="model-b", content_id="b" * 64)

        destination = mock.Mock()
        destination.artifact = artifact_b
        destination.requested_model_id = "model-b"
        destination.quantization = None
        destination.filename = None
        destination.backend = "CPU"
        destination.runtime_device = None
        destination.preparation.target.required_physical_identity = None
        destination.preparation.target.backend = "CPU"
        destination.executable_artifact = mock.Mock()
        destination.executable_fingerprint = "fp"
        destination.capability = mock.Mock()
        destination.capability.name = "llama.cpp"
        destination.capability.version = None
        destination.capability.compatibility_names = ("llama.cpp",)

        with mock.patch(
            "castlearq.execute_model.require_evaluation_admission"
        ):
            with mock.patch(
                "castlearq.execute_model._validate_prepared_evaluation"
            ):
                with self.assertRaises(AdmissionDeniedError):
                    execute_model(
                        "model-b",
                        "prompt",
                        admission=admission,
                        destination=destination,
                    )


class PreparedEvaluationPreservesControlsTests(unittest.TestCase):
    """12. ``prepared_evaluation`` preserves its current controls."""

    def test_prepared_evaluation_still_validates_destination(self):
        """_validate_prepared_evaluation still runs on prepared path."""
        from castlearq.execute_model import (
            PreparedExecuteEvaluation,
            _validate_prepared_evaluation,
            _PreparedExecutionProvenance,
            _PREPARED_EXECUTION_ISSUER,
        )

        admission = _admission(content_id="a" * 64)
        artifact_a = _artifact(content_id="a" * 64)
        destination = mock.Mock()
        destination.artifact = artifact_a
        destination.executable_path = "/usr/bin/llama"
        destination.executable_fingerprint = "fp"
        destination.backend = "CPU"
        destination.device = "CPU"
        destination.capability = mock.Mock()
        destination.capability.name = "llama.cpp"
        destination.capability.compatibility_names = ("llama.cpp",)
        destination.capability.version = None
        destination.runtime_device = None
        destination.preparation.target.required_physical_identity = None
        destination.preparation.target.backend = "CPU"
        destination.requested_model_id = "model-a"
        destination.quantization = None
        destination.filename = None

        strict_eval = mock.Mock()
        strict_eval.context.backend = "cpu"
        strict_eval.context.runtime.backend = "cpu"
        strict_eval.context.runtime.name = "llama.cpp"

        evaluation = mock.Mock()
        evaluation.status = "evaluated"
        evaluation.evaluation = strict_eval
        evaluation.artifact = artifact_a
        evaluation.capability = destination.capability
        evaluation.context.backend = "cpu"
        evaluation.context.runtime.backend = "cpu"
        evaluation.context.runtime.name = "llama.cpp"
        evaluation.runtime_artifact_evidence = mock.Mock()
        evaluation.runtime_artifact_evidence.runtime_identity = "/usr/bin/llama"
        evaluation.runtime_artifact_evidence.runtime_version = None
        evaluation.runtime_artifact_evidence.artifact_reference = artifact_a.artifact_id
        evaluation.runtime_artifact_evidence.artifact_format = "GGUF"
        evaluation.runtime_artifact_evidence.backend = "CPU"
        evaluation.runtime_artifact_evidence.selected_device = None

        diagnostics = mock.Mock()
        diagnostics.evaluation = strict_eval

        prepared = PreparedExecuteEvaluation(
            destination=destination,
            evaluation=evaluation,
            admission=admission,
            policy_diagnostics=diagnostics,
            dependencies=mock.Mock(),
        )
        provenance = _PreparedExecutionProvenance(
            prepared, _issuer=_PREPARED_EXECUTION_ISSUER
        )
        object.__setattr__(prepared, "_provenance", provenance)

        _validate_prepared_evaluation(prepared)


class NonGgufRegressionTests(unittest.TestCase):
    """13. Non-GGUF paths are not regressed."""

    def test_non_gguf_without_content_id_passes(self):
        """Non-GGUF artifact without content_id: no binding required."""
        admission = _admission(content_id=None)
        artifact = _artifact(
            fmt="OpenVINO IR", backend="openvino", content_id=None
        )
        validate_admission_content_binding(admission, artifact)

    def test_non_gguf_with_content_id_mismatch_not_rejected(self):
        """Non-GGUF with content_id mismatch: not a binding violation."""
        admission = _admission(content_id="a" * 64)
        artifact = _artifact(
            fmt="OpenVINO IR", backend="openvino", content_id="b" * 64
        )
        validate_admission_content_binding(admission, artifact)


class ContradictoryArtifactCombinationTests(unittest.TestCase):
    """Combinaciones contradictorias de backend/format GGUF."""

    def test_backend_gguf_with_format_openvino_ir_raises(self):
        """2. backend=gguf + format=OpenVINO IR: modelo de datos rechaza."""
        from castlearq.models import ArtifactSpec
        # El modelo de datos no permite backend="gguf" con format distinto de
        # "gguf". La combinación es inválida.
        with self.assertRaises(ValueError):
            ArtifactSpec(
                model_id="m",
                source=None,
                repository=None,
                filename="m.gguf",
                format="OpenVINO IR",
                backend="gguf",
                quantization="Q4_K_M",
                size_bytes=1234,
                content_id="a" * 64,
                state=ArtifactState.VERIFIED,
            )

    def test_backend_none_with_format_gguf_has_no_gguf_physical_check(self):
        """3. backend=None + format=GGUF: no evalúa GGUF físicamente."""
        artifact = _artifact(
            fmt="GGUF", backend=None, content_id="a" * 64
        )
        admission = _admission(content_id="a" * 64)
        # format == "gguf" → validate_admission_content_binding aplica
        # la verificación estricta. backend=None → no se evalúa físicamente.
        # La verificación fail-closed se mantiene.
        with self.assertRaises(AdmissionDeniedError):
            validate_admission_content_binding(admission, artifact)

    def test_backend_openvino_with_format_gguf_is_not_gguf(self):
        """4. backend=openvino + format=GGUF: no evalúa GGUF físicamente."""
        # Crear artifact inválido mediante direct assignment (bypass de
        # ArtifactSpec.__post_init__ que rechaza backend/format contradictorios).
        artifact = object.__new__(ArtifactSpec)
        object.__setattr__(artifact, "model_id", "m")
        object.__setattr__(artifact, "source", None)
        object.__setattr__(artifact, "repository", None)
        object.__setattr__(artifact, "filename", "m.gguf")
        object.__setattr__(artifact, "format", "GGUF")
        object.__setattr__(artifact, "backend", "openvino")
        object.__setattr__(artifact, "quantization", "Q4_K_M")
        object.__setattr__(artifact, "size_bytes", 1234)
        object.__setattr__(artifact, "content_id", "a" * 64)
        object.__setattr__(artifact, "state", ArtifactState.VERIFIED)

        admission = _admission(content_id="a" * 64)
        # format == "gguf" → validate_admission_content_binding aplica
        # la verificación estricta. backend=openvino → no evalúa físicamente.
        # La verificación fail-closed se mantiene.
        with self.assertRaises(AdmissionDeniedError):
            validate_admission_content_binding(admission, artifact)

    def test_backend_openvino_with_format_openvino_ir_is_not_gguf(self):
        """5. backend=openvino + format=OpenVINO IR: no es GGUF."""
        artifact = _artifact(
            fmt="OpenVINO IR", backend="openvino", content_id="a" * 64
        )
        admission = _admission(content_id="a" * 64)
        # format == "openvino ir" → no aplica vinculación estricta.
        validate_admission_content_binding(admission, artifact)

    def test_backend_formats_are_distinct_but_agree_on_gguf(self):
        """6. Ambos opinan GGUF: coherencia requerida."""
        # El caso legítimo de GGUF coincide.
        artifact = _artifact(
            fmt="GGUF", backend="gguf", content_id="a" * 64
        )
        admission = _admission(content_id="a" * 64)
        validate_admission_content_binding(admission, artifact)


class UnknownIdentityWaiverTests(unittest.TestCase):
    """14. UNKNOWN identity waiver still works under B9-F3 conditions."""

    def test_admission_from_unknown_waiver_keeps_content_binding(self):
        """Waiver admission still carries content_id for GGUF binding."""
        from castlearq.evaluation_admission import apply_policy_to_admission
        from castlearq.evaluate_compatibility import (
            EvaluateModelCompatibilityResult,
        )
        from castlearq.evaluation_policy import EvaluationOrigin
        from castlearq.observation_knowledge import IntegrationResult

        artifact = _artifact(content_id="a" * 64)

        strict = mock.Mock()
        strict.context.runtime.backend = "cpu"
        strict.context.runtime.name = "llama.cpp"

        result = EvaluateModelCompatibilityResult(
            model_id="model-a",
            artifact=artifact,
            runtime="llama.cpp",
            capability=mock.Mock(),
            evaluation=strict,
            integration=IntegrationResult(),
            status="evaluated",
            blocking_outcome=None,
            origin=EvaluationOrigin.LOCAL_IMPORT,
        )

        outcome = apply_policy_to_admission(result)
        admission = outcome.admission
        self.assertEqual(admission.content_id, "a" * 64)