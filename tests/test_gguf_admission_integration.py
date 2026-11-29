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

"""CA-08.16-B9-F4: integración de evaluación dinámica GGUF con admisión y ejecución.

Pruebas de la integración de ``evaluate_gguf_artifact()`` en el flujo
productivo de ``evaluate_model_compatibility()``, verificando que:

1. La integridad física (SHA-256 vs content_id) se comprueba antes de B9.10.
2. Falta de content_id, hash incorrecto, archivo ausente o GGUF inválido
   fallan de forma cerrada sin llegar a la política.
3. El waiver de identidad UNKNOWN (B9-F3) se preserva cuando aplica.
4. No hay autorización implícita por importación.

Usa fixtures GGUF temporales; no descarga modelos ni ejecuta inferencia.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from castlearq import evaluate_compatibility as uc
from castlearq import initial_knowledge as ik
from castlearq.admission import EvaluationAdmission
from castlearq.compatibility_domain import CheckStatus, CompatibilityStatus
from castlearq.compatibility_evaluator import STRICT_BASE_CHECK_NAMES
from castlearq.compatibility_knowledge import KnowledgeRegistry
from castlearq.evaluation_admission import apply_policy_to_admission
from castlearq.evaluation_pipeline import StrictEvaluation
from castlearq.execution import ExecutionTarget
from castlearq.execution_preparation import (
    AdmissionDeniedError,
    require_evaluation_admission,
    validate_admission_content_binding,
)
from castlearq.models import ArtifactSpec, ArtifactState, ModelSpec
from castlearq.model_store import StoredArtifact
from castlearq.observation_knowledge import IntegrationResult
from castlearq.resolver import ResolvedModelArtifact
from castlearq.runtime_artifact_evidence import ArtifactObservation, RuntimeArtifactEvidence
from castlearq.runtime_backend_evidence import BackendEvidenceState, RuntimeBackendEvidence
from castlearq.runtime_devices import RuntimeDevice
from castlearq.runtimes import PromptInputMode, RuntimeCapability
from tests.evaluation_fixtures import controlled_gguf_load, strict_evaluation


def _make_gguf(entries=(), *, version=3, magic=b"GGUF", truncate=False):
    """Build a minimal GGUF byte buffer with the given KV entries."""
    data = bytearray(magic + struct.pack("<IQQ", version, 0, len(entries)))
    for key, value in entries:
        raw = value.encode("utf-8")
        data.extend(struct.pack("<Q", len(key.encode("utf-8"))))
        data.extend(key.encode("utf-8"))
        data.extend(struct.pack("<I", 8))  # STRING type
        data.extend(struct.pack("<Q", len(raw)))
        data.extend(raw)
    return bytes(data[:-1] if truncate else data)


def _content_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Identity:
    """Minimal RuntimeIdentity for tests (name + compatibility_names)."""

    def __init__(self, name: str, *compatibility_names: str) -> None:
        self.name = name
        self.compatibility_names = tuple(compatibility_names)


def _make_resolved(
    fixture_dir: Path,
    *,
    model_id: str = "test-model",
    logical_id: str | None = None,
    architecture: str = "Unknown",
    format_value: str = "GGUF",
    backend: str = "gguf",
    content_id: str | None = None,
    path: Path | None = None,
    set_content_id: bool = True,
    size_bytes: int | None = None,
) -> ResolvedModelArtifact:
    """Build a ResolvedModelArtifact pointing at a GGUF fixture."""
    if path is None:
        path = fixture_dir / "model.gguf"
    if size_bytes is None and path is not None and path.exists():
        size_bytes = path.stat().st_size
    if size_bytes is None:
        size_bytes = 0
    resolved_content_id = content_id
    if resolved_content_id is None and set_content_id and path is not None and path.exists():
        resolved_content_id = _content_id(path.read_bytes())
    artifact = ArtifactSpec(
        model_id=model_id,
        source=None,
        repository=None,
        filename="model.gguf",
        format=format_value,
        backend=backend,
        quantization="Unknown",
        size_bytes=size_bytes,
        content_id=resolved_content_id,
        state=ArtifactState.VERIFIED,
    )
    spec = ModelSpec(
        id=logical_id if logical_id is not None else model_id,
        name=model_id,
        format=format_value,
        architecture=architecture,
    )
    return ResolvedModelArtifact(
        model=spec,
        artifact=artifact,
        imported=True,
        path=path,
    )


def _make_store(resolved):
    """Build a FakeStore with the given resolved artifact as a StoredArtifact."""
    entries = [
        StoredArtifact(
            artifact=resolved.artifact,
            state=ArtifactState.VERIFIED,
            manifest_path=resolved.path,
        )
    ]

    class _FakeStore:
        def list_artifacts(self, *, verify: bool = False):
            return entries

    return _FakeStore()


def _make_deps(resolved, capability=None, registry=None, **overrides):
    base = dict(
        model_store=_make_store(resolved),
        models=(),
        capability=capability or _Identity("llama.cpp", "llama.cpp"),
        registry=registry or ik.INITIAL_KNOWLEDGE_REGISTRY,
        integrate_fn=lambda: IntegrationResult(),
        evaluate_fn=None,
        runtime_artifact_evidence_producer=None,
        observe_runtime_artifact=False,
        resolved_model_artifact=resolved,
    )
    base.update(overrides)
    return uc.EvaluateCompatibilityDependencies(**base)


class _Fixture:
    def __init__(self):
        self._dir = tempfile.TemporaryDirectory()
        self.path = Path(self._dir.name) / "model.gguf"

    def write(self, data: bytes) -> None:
        self.path.write_bytes(data)

    def cleanup(self) -> None:
        self._dir.cleanup()


class GgufIntegrationValidTests(unittest.TestCase):
    """GGUF válido con integridad verificada puede completar la evaluación."""

    def setUp(self):
        self.fixture = _Fixture()
        self.fixture.write(_make_gguf((("general.architecture", "llama"),)))
        self.capability = _Identity("llama.cpp", "llama.cpp")
        self.registry: KnowledgeRegistry = ik.INITIAL_KNOWLEDGE_REGISTRY
        self.runtime = self.fixture.path.parent / "llama"
        self.runtime.write_bytes(b"controlled runtime")
        self.capability.executable_path = str(self.runtime)

    def tearDown(self):
        self.fixture.cleanup()

    def _observing_deps(self, resolved, producer, **overrides):
        return _make_deps(
            resolved,
            capability=self.capability,
            observe_runtime_artifact=True,
            runtime_artifact_evidence_producer=producer,
            **{"runtime_artifact_device": "none", **overrides},
        )

    def test_valid_gguf_correct_hash_evaluated(self):
        """GGUF válido, content_id correcto → status 'evaluated'."""
        resolved = _make_resolved(
            Path(self.fixture._dir.name),
            model_id="test-model",
            logical_id="test-model",
            architecture="llama",
        )
        deps = _make_deps(resolved, capability=self.capability, registry=self.registry)
        result = uc.evaluate_model_compatibility("test-model", dependencies=deps)
        self.assertEqual(result.status, "evaluated")
        self.assertIsNotNone(result.evaluation)
        self.assertIsInstance(result.evaluation, StrictEvaluation)
        # El resultado puede ser COMPATIBLE o INSUFFICIENT_EVIDENCE según
        # el conocimiento del registro; lo clave es que la integridad se
        # verificó y la evaluación estricta se ejecutó.
        self.assertIn(
            result.evaluation.result.status,
            {
                CompatibilityStatus.COMPATIBLE,
                CompatibilityStatus.COMPATIBLE_WITH_CONDITIONS,
                CompatibilityStatus.INSUFFICIENT_EVIDENCE,
            },
        )

    def test_format_variants_use_verified_gguf_evaluation(self):
        evaluations = {}
        for format_value in ("gguf", "GGUF", "Gguf"):
            with self.subTest(format=format_value):
                resolved = _make_resolved(
                    self.fixture.path.parent, format_value=format_value
                )
                producer = mock.Mock(side_effect=controlled_gguf_load())
                deps = self._observing_deps(resolved, producer)
                result = uc.evaluate_model_compatibility(
                    "test-model", backend="CPU", dependencies=deps
                )
                self.assertEqual(result.status, "evaluated")
                self.assertIs(result.artifact, resolved.artifact)
                self.assertEqual(result.artifact.format, format_value)
                evidence = result.runtime_artifact_evidence
                self.assertEqual(evidence.artifact_architecture, "llama")
                self.assertEqual(evidence.artifact_reference, resolved.artifact.content_id)
                self.assertEqual(
                    producer.call_args.kwargs["target"].artifact_path, self.fixture.path
                )
                self.assertIsInstance(result.evaluation, StrictEvaluation)
                checks = {
                    check.name: check.status for check in result.evaluation.result.checks
                }
                self.assertEqual(set(checks), set(STRICT_BASE_CHECK_NAMES))
                self.assertIs(checks["artifact-model identity"], CheckStatus.PASSED)
                self.assertIs(checks["runtime artifact support"], CheckStatus.PASSED)

                outcome = apply_policy_to_admission(result)
                self.assertEqual(outcome.admission.content_id, resolved.artifact.content_id)
                validate_admission_content_binding(outcome.admission, result.artifact)
                with self.assertRaisesRegex(AdmissionDeniedError, "does not match"):
                    validate_admission_content_binding(
                        outcome.admission, replace(result.artifact, content_id="0" * 64)
                    )
                evaluations[format_value] = result.evaluation

                if format_value == "Gguf":
                    self.assertIs(checks["artifact format support"], CheckStatus.UNKNOWN)
                    self.assertEqual(outcome.admission.verdict, "insufficient_evidence")
                else:
                    self.assertIs(checks["artifact format support"], CheckStatus.PASSED)
                    self.assertEqual(outcome.admission.verdict, "compatible")
        self.assertEqual(evaluations["gguf"], evaluations["GGUF"])

    def test_server_without_load_observation_does_not_gain_admission(self):
        resolved = _make_resolved(self.fixture.path.parent, architecture="Unknown")
        capability = RuntimeCapability(
            name="llama-server",
            executable_path="/fake/llama-server",
            version=None,
            supported_formats=("GGUF",),
            supported_backends=("CPU",),
            prompt_input_modes=(PromptInputMode.ARGUMENT,),
            supports_one_shot=True,
            available=True,
            compatibility_names=("llama.cpp",),
            is_server=True,
        )
        with mock.patch.object(uc, "RuntimeArtifactObserver") as observer:
            result = uc.evaluate_model_compatibility(
                "test-model", backend="CPU", dependencies=_make_deps(
                    resolved, capability=capability, observe_runtime_artifact=True,
                    runtime_artifact_device="none",
                )
            )
        observer.assert_not_called()
        self.assertEqual(result.evaluation.model.architecture.architecture, "llama")
        self.assertIsNone(result.runtime_artifact_evidence)
        checks = {check.name: check.status for check in result.evaluation.result.checks}
        self.assertIs(checks["runtime artifact support"], CheckStatus.UNKNOWN)
        self.assertIs(checks["runtime backend support"], CheckStatus.PASSED)
        admission = apply_policy_to_admission(result).admission
        self.assertEqual(admission.verdict, "insufficient_evidence")
        validate_admission_content_binding(admission, resolved.artifact)
        with self.assertRaises(AdmissionDeniedError):
            require_evaluation_admission(admission)

    def test_ordinary_cli_evaluation_uses_the_internal_verified_observer(self):
        resolved = _make_resolved(self.fixture.path.parent)
        observer = controlled_gguf_load().__self__
        with mock.patch.object(uc, "RuntimeArtifactObserver", return_value=observer) as create:
            result = uc.evaluate_model_compatibility(
                "test-model", backend="CPU", dependencies=self._observing_deps(resolved, None)
            )
        create.assert_called_once_with()
        self.assertEqual(result.status, "evaluated")
        self.assertEqual(result.runtime_artifact_evidence.backend, "none")
        self.assertIs(result.runtime_artifact_evidence.observation, ArtifactObservation.POSITIVE)

    def test_runtime_rejection_is_a_failed_check_not_an_integrity_failure(self):
        resolved = _make_resolved(self.fixture.path.parent)
        result = uc.evaluate_model_compatibility(
            "test-model", backend="CPU", dependencies=self._observing_deps(
                resolved, controlled_gguf_load(log="failed to load model", returncode=1)
            ),
        )
        self.assertEqual(result.status, "evaluated")
        checks = {check.name: check.status for check in result.evaluation.result.checks}
        self.assertIs(checks["runtime artifact support"], CheckStatus.FAILED)
        self.assertEqual(apply_policy_to_admission(result).admission.verdict, "blocked")

    def test_observation_of_different_content_is_blocked(self):
        resolved = _make_resolved(self.fixture.path.parent)
        other = self.fixture.path.with_name("other.gguf")
        other.write_bytes(_make_gguf((("general.architecture", "llama"), ("general.name", "other"))))
        other_id = _content_id(other.read_bytes())
        load = controlled_gguf_load()
        producer = mock.Mock(side_effect=lambda target: load(replace(
            target, artifact_path=other, content_id=other_id, artifact_reference=other_id
        )))
        result = uc.evaluate_model_compatibility(
            "test-model", backend="CPU", dependencies=self._observing_deps(resolved, producer),
        )
        self.assertEqual(result.status, "blocked")
        self.assertIn("does not match the requested load target", result.blocking_outcome)
        self.assertIsNone(result.evaluation)

    def test_bare_load_report_has_no_verified_provenance(self):
        resolved = _make_resolved(self.fixture.path.parent)

        def external_report(target):
            return RuntimeArtifactEvidence(
                runtime_identity=target.executable_path,
                runtime_version=target.runtime_version,
                artifact_reference=target.artifact_reference,
                artifact_format=target.artifact_format,
                artifact_architecture=target.artifact_architecture,
                backend=target.device,
                observation=ArtifactObservation.POSITIVE,
                provenance="CA-08.24-R4 PID 37391; model loaded; GET /health 200",
            )

        result = uc.evaluate_model_compatibility(
            "test-model", backend="CPU",
            dependencies=self._observing_deps(resolved, external_report),
        )
        self.assertEqual(result.status, "blocked")
        self.assertIn("no verified provenance", result.blocking_outcome)

    def test_observation_is_bound_to_runtime_path_and_family(self):
        resolved = _make_resolved(self.fixture.path.parent)
        other = self.runtime.with_name("other-llama")
        other.write_bytes(b"other runtime")
        issue = controlled_gguf_load()

        for case, capability, replace_fields in (
            ("executable", self.capability, {"executable_path": str(other)}),
            (
                "backend family",
                _Identity("ollama", "ollama"),
                {"runtime_family": "llama.cpp", "runtime_name": "llama.cpp"},
            ),
        ):
            with self.subTest(case=case):
                capability.executable_path = str(self.runtime)
                producer = lambda target: issue(replace(target, **replace_fields))
                result = uc.evaluate_model_compatibility(
                    "test-model", backend="CPU", dependencies=_make_deps(
                        resolved, capability=capability, observe_runtime_artifact=True,
                        runtime_artifact_device="none", runtime_artifact_evidence_producer=producer,
                    )
                )
                self.assertEqual(result.status, "blocked")
                self.assertIn("does not match the requested load target", result.blocking_outcome)

    def test_changed_runtime_bytes_invalidate_observation(self):
        resolved = _make_resolved(self.fixture.path.parent)
        issue = controlled_gguf_load()

        def observe(target):
            evidence = issue(target)
            self.runtime.write_bytes(b"replacement executable bytes")
            return evidence

        result = uc.evaluate_model_compatibility(
            "test-model", backend="CPU", dependencies=self._observing_deps(resolved, observe)
        )
        self.assertEqual(result.status, "blocked")
        self.assertIn("Runtime executable changed after observation", result.blocking_outcome)

    def test_cpu_evidence_cannot_be_reused_for_vulkan(self):
        resolved = _make_resolved(self.fixture.path.parent)
        issue = controlled_gguf_load()
        producer = lambda target: issue(
            replace(target, backend="cpu", device="none", requested_device=None)
        )
        result = uc.evaluate_model_compatibility(
            "test-model", backend="Vulkan", dependencies=self._observing_deps(
                resolved, producer, runtime_artifact_device="Vulkan0",
                runtime_device=RuntimeDevice("Vulkan0", "Vulkan"),
            ),
        )
        self.assertEqual(result.status, "blocked")
        self.assertIn("does not match the requested load target", result.blocking_outcome)

    def test_gpu_load_log_contradicts_cpu_request(self):
        resolved = _make_resolved(self.fixture.path.parent)
        producer = controlled_gguf_load(log="model loaded\nload_tensors: offloaded 3/4 layers to GPU")
        result = uc.evaluate_model_compatibility(
            "test-model", backend="CPU", dependencies=self._observing_deps(resolved, producer)
        )
        self.assertEqual(result.status, "blocked")
        self.assertIn("contradicts the CPU target", result.blocking_outcome)

    def test_expired_observation_is_rejected(self):
        resolved = _make_resolved(self.fixture.path.parent)
        with mock.patch("castlearq.runtime_artifact_observer.time.monotonic", side_effect=(0, 121)):
            result = uc.evaluate_model_compatibility(
                "test-model", backend="CPU", dependencies=self._observing_deps(
                    resolved, controlled_gguf_load()
                ),
            )
        self.assertEqual(result.status, "blocked")
        self.assertIn("observation has expired", result.blocking_outcome)

    def test_verified_load_does_not_extend_identity_tolerance_to_catalog(self):
        resolved = _make_resolved(self.fixture.path.parent)
        resolved = replace(resolved, model=replace(resolved.model, id=None))
        for imported, verdict in ((True, "compatible"), (False, "insufficient_evidence")):
            with self.subTest(imported=imported):
                result = uc.evaluate_model_compatibility(
                    "test-model", backend="CPU", dependencies=self._observing_deps(
                        replace(resolved, imported=imported), controlled_gguf_load()
                    ),
                )
                checks = {check.name: check.status for check in result.evaluation.result.checks}
                self.assertIs(checks["artifact-model identity"], CheckStatus.UNKNOWN)
                self.assertIs(checks["runtime artifact support"], CheckStatus.PASSED)
                admission = apply_policy_to_admission(result).admission
                self.assertEqual(admission.verdict, verdict)
                if not imported:
                    with self.assertRaises(AdmissionDeniedError):
                        require_evaluation_admission(admission)

    def test_backend_evidence_is_validated_and_projected_in_gguf(self):
        resolved = _make_resolved(self.fixture.path.parent)
        capability = RuntimeCapability(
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
        target = ExecutionTarget(capability.name, "CPU", requested_backend="CPU")
        unannounced = replace(capability, supported_backends=("Vulkan",))
        for cap, state, expected in (
            (capability, BackendEvidenceState.ANNOUNCED, CheckStatus.PASSED),
            (unannounced, BackendEvidenceState.NOT_ANNOUNCED, CheckStatus.FAILED),
        ):
            with self.subTest(state=state):
                evidence = RuntimeBackendEvidence.from_target(cap, target)
                result = uc.evaluate_model_compatibility(
                    "test-model", backend="CPU", dependencies=_make_deps(
                        resolved, capability=cap, runtime_backend_evidence=evidence
                    ),
                )
                self.assertIs(result.evaluation.context.runtime_backend_evidence, evidence)
                self.assertIs(evidence.state, state)
                checks = {check.name: check.status for check in result.evaluation.result.checks}
                self.assertIs(checks["runtime backend support"], expected)
                if expected is CheckStatus.FAILED:
                    self.assertEqual(apply_policy_to_admission(result).admission.verdict, "blocked")

    def test_mismatched_model_identity_is_denied_after_content_verification(self):
        resolved = _make_resolved(
            self.fixture.path.parent, logical_id="other-model", format_value="GGUF"
        )
        result = uc.evaluate_model_compatibility(
            "test-model", backend="CPU", dependencies=_make_deps(resolved)
        )
        self.assertEqual(result.status, "evaluated")
        checks = {check.name: check.status for check in result.evaluation.result.checks}
        self.assertIs(checks["artifact-model identity"], CheckStatus.FAILED)
        self.assertIs(result.evaluation.result.status, CompatibilityStatus.INCOMPATIBLE)
        self.assertEqual(apply_policy_to_admission(result).admission.verdict, "blocked")


class GgufIntegrationIntegrityTests(unittest.TestCase):
    """Fallas de integridad bloquean antes de B9.10."""

    def setUp(self):
        self.fixture = _Fixture()
        self.fixture.write(_make_gguf((("general.architecture", "llama"),)))
        self.capability = _Identity("llama.cpp", "llama.cpp")
        self.capability.executable_path = "/controlled/llama"
        self.registry: KnowledgeRegistry = ik.INITIAL_KNOWLEDGE_REGISTRY

    def tearDown(self):
        self.fixture.cleanup()

    def test_hash_mismatch_blocked_before_policy(self):
        """content_id incorrecto → blocked, política no aplicada."""
        for format_value in ("gguf", "GGUF", "Gguf"):
            with self.subTest(format=format_value):
                resolved = _make_resolved(
                    self.fixture.path.parent, content_id="0" * 64, format_value=format_value
                )
                integrate_fn = mock.Mock()
                producer = mock.Mock()
                deps = _make_deps(
                    resolved,
                    capability=self.capability,
                    integrate_fn=integrate_fn,
                    observe_runtime_artifact=True,
                    runtime_artifact_device="none",
                    runtime_artifact_evidence_producer=producer,
                )
                result = uc.evaluate_model_compatibility(
                    "test-model", backend="CPU", dependencies=deps
                )
                self.assertEqual(result.status, "blocked")
                self.assertIsNone(result.evaluation)
                self.assertIn("content_id mismatch", result.blocking_outcome)
                integrate_fn.assert_not_called()
                producer.assert_not_called()
                outcome = apply_policy_to_admission(result)
                self.assertIsNone(outcome.policy_diagnostics)
                self.assertEqual(outcome.admission.status, "blocked")
                self.assertIsNone(outcome.admission.content_id)
                with self.assertRaisesRegex(AdmissionDeniedError, "no content_id binding"):
                    validate_admission_content_binding(outcome.admission, resolved.artifact)

    def test_no_content_id_blocked_before_policy(self):
        """Falta content_id → blocked, no admisión dinámica."""
        resolved = _make_resolved(
            Path(self.fixture._dir.name),
            content_id=None,
            set_content_id=False,
        )
        deps = _make_deps(resolved, capability=self.capability, registry=self.registry)
        result = uc.evaluate_model_compatibility("test-model", dependencies=deps)
        self.assertEqual(result.status, "blocked")
        self.assertIsNone(result.evaluation)

    def test_invalid_gguf_blocked_before_policy(self):
        """Archivo no es GGUF válido → blocked, falla cerrado."""
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.gguf"
            bad.write_bytes(b"NOT A GGUF FILE")
            resolved = _make_resolved(
                Path(d), path=bad,
                content_id=_content_id(b"NOT A GGUF FILE"),
                size_bytes=len(b"NOT A GGUF FILE"),
            )
            deps = _make_deps(resolved, capability=self.capability, registry=self.registry)
            result = uc.evaluate_model_compatibility("test-model", dependencies=deps)
            self.assertEqual(result.status, "blocked")
            self.assertIsNone(result.evaluation)

    def test_missing_file_blocked_before_policy(self):
        """Archivo inexistente → blocked."""
        resolved = _make_resolved(
            Path("/nonexistent/path/model.gguf"),
            content_id="0" * 64,
            set_content_id=False,
            size_bytes=0,
        )
        deps = _make_deps(resolved, capability=self.capability, registry=self.registry)
        result = uc.evaluate_model_compatibility("test-model", dependencies=deps)
        self.assertEqual(result.status, "blocked")
        self.assertIsNone(result.evaluation)


class GgufIntegrationWaiverTests(unittest.TestCase):
    """El waiver de identidad UNKNOWN (B9-F3) se preserva tras la integración."""

    def test_identity_unknown_only_waiver_applies(self):
        """Identidad UNKNOWN como único UNKNOWN, origen LOCAL_IMPORT → compatible."""
        from castlearq.evaluate_compatibility import EvaluateModelCompatibilityResult
        from castlearq.evaluation_policy import EvaluationOrigin

        # Construimos el resultado directamente (como harían los tests de F3-P1)
        # para isolar el comportamiento del waiver del registro de conocimiento.
        strict = strict_evaluation(
            check_overrides={"artifact-model identity": CheckStatus.UNKNOWN},
        )
        result = EvaluateModelCompatibilityResult(
            model_id="test-model",
            artifact=None,
            runtime="llama.cpp",
            capability=_Identity("llama.cpp", "llama.cpp"),
            evaluation=strict,
            integration=IntegrationResult(),
            status="evaluated",
            blocking_outcome=None,
            origin=EvaluationOrigin.LOCAL_IMPORT,
        )
        outcome = apply_policy_to_admission(result)
        self.assertEqual(outcome.admission.verdict, "compatible")
        self.assertEqual(
            outcome.policy_diagnostics.reasons[0].code,
            "IMPORTED_IDENTITY_UNKNOWN_TOLERATED",
        )
        # El check de identidad permanece UNKNOWN (no se promueve).
        self.assertIs(
            outcome.policy_diagnostics.evaluation.result.checks[0].status,
            CheckStatus.UNKNOWN,
        )

    def test_identity_unknown_plus_other_unknown_no_admission(self):
        """Identidad UNKNOWN + otro UNKNOWN → insufficient_evidence (no waiver)."""
        from castlearq.evaluate_compatibility import EvaluateModelCompatibilityResult
        from castlearq.evaluation_policy import EvaluationOrigin

        strict = strict_evaluation(
            check_overrides={
                "artifact-model identity": CheckStatus.UNKNOWN,
                "artifact format support": CheckStatus.UNKNOWN,
            },
        )
        result = EvaluateModelCompatibilityResult(
            model_id="test-model",
            artifact=None,
            runtime="llama.cpp",
            capability=_Identity("llama.cpp", "llama.cpp"),
            evaluation=strict,
            integration=IntegrationResult(),
            status="evaluated",
            blocking_outcome=None,
            origin=EvaluationOrigin.LOCAL_IMPORT,
        )
        outcome = apply_policy_to_admission(result)
        self.assertEqual(outcome.admission.verdict, "insufficient_evidence")

    def test_failed_check_denies(self):
        """Cualquier check FAILED → blocked."""
        from castlearq.evaluate_compatibility import EvaluateModelCompatibilityResult
        from castlearq.evaluation_policy import EvaluationOrigin

        strict = strict_evaluation(
            check_overrides={
                "artifact-model identity": CheckStatus.UNKNOWN,
                "artifact format support": CheckStatus.FAILED,
            },
        )
        result = EvaluateModelCompatibilityResult(
            model_id="test-model",
            artifact=None,
            runtime="llama.cpp",
            capability=_Identity("llama.cpp", "llama.cpp"),
            evaluation=strict,
            integration=IntegrationResult(),
            status="evaluated",
            blocking_outcome=None,
            origin=EvaluationOrigin.LOCAL_IMPORT,
        )
        outcome = apply_policy_to_admission(result)
        self.assertEqual(outcome.admission.verdict, "blocked")

    def test_conflict_denies(self):
        """Conflicto → blocked aunque haya tolerancia de identidad."""
        from castlearq.compatibility_knowledge import (
            KnowledgeAssertion,
            KnowledgeConflict,
            KnowledgeKind,
            KnowledgePredicate,
            KnowledgeState,
            KnowledgeSubject,
        )
        from castlearq.evaluate_compatibility import EvaluateModelCompatibilityResult
        from castlearq.evaluation_policy import EvaluationOrigin

        subj = KnowledgeSubject(kind=KnowledgeKind.RUNTIME, canonical_id="llama.cpp")
        obj = KnowledgeSubject(kind=KnowledgeKind.BACKEND, canonical_id="cpu")
        conflict = KnowledgeConflict(
            assertions=(
                KnowledgeAssertion(
                    subject=subj,
                    predicate=KnowledgePredicate.SUPPORTS,
                    object=obj,
                    state=KnowledgeState.SUPPORTED,
                ),
                KnowledgeAssertion(
                    subject=subj,
                    predicate=KnowledgePredicate.SUPPORTS,
                    object=obj,
                    state=KnowledgeState.UNSUPPORTED,
                ),
            )
        )
        strict = strict_evaluation(
            check_overrides={"artifact-model identity": CheckStatus.UNKNOWN},
            conflicts=(conflict,),
        )
        result = EvaluateModelCompatibilityResult(
            model_id="test-model",
            artifact=None,
            runtime="llama.cpp",
            capability=_Identity("llama.cpp", "llama.cpp"),
            evaluation=strict,
            integration=IntegrationResult(),
            status="evaluated",
            blocking_outcome=None,
            origin=EvaluationOrigin.LOCAL_IMPORT,
        )
        outcome = apply_policy_to_admission(result)
        self.assertEqual(outcome.admission.verdict, "blocked")


class GgufIntegrationArchitectureTests(unittest.TestCase):
    """Arquitectura física desconocida no se promueve a compatibilidad."""

    def setUp(self):
        self.fixture = _Fixture()
        self.fixture.write(_make_gguf((("general.type", "model"),)))
        self.capability = _Identity("llama.cpp", "llama.cpp")
        self.registry: KnowledgeRegistry = ik.INITIAL_KNOWLEDGE_REGISTRY

    def tearDown(self):
        self.fixture.cleanup()

    def test_unknown_architecture_not_promoted(self):
        """Arquitectura física ausente → INSUFFICIENT_EVIDENCE, no compatible."""
        resolved = _make_resolved(
            Path(self.fixture._dir.name),
            architecture="Unknown",
        )
        deps = _make_deps(resolved, capability=self.capability, registry=self.registry)
        result = uc.evaluate_model_compatibility("test-model", dependencies=deps)
        self.assertEqual(result.status, "evaluated")
        self.assertEqual(
            result.evaluation.result.status,
            CompatibilityStatus.INSUFFICIENT_EVIDENCE,
        )


class NonGgufRegressionTests(unittest.TestCase):
    """Los artefactos no-GGUF siguen funcionando como antes (regresión)."""

    def test_non_gguf_does_not_use_evaluate_gguf_artifact(self):
        """Artefacto no-GGUF no llama a evaluate_gguf_artifact."""
        artifact = ArtifactSpec(
            model_id="openvino-model",
            source=None,
            repository=None,
            filename="model.xml",
            format="OpenVINO IR",
            backend="openvino",
            quantization="Unknown",
            size_bytes=100,
            content_id=None,
            state=ArtifactState.VERIFIED,
        )
        spec = ModelSpec(id="openvino-model", name="openvino-model", format="OpenVINO IR")
        resolved = ResolvedModelArtifact(
            model=spec,
            artifact=artifact,
            imported=True,
            path=Path("/tmp/model.xml"),
        )
        with (
            mock.patch.object(uc, "evaluate_gguf_artifact") as gguf_evaluate,
            mock.patch.object(uc, "compose_evaluation", wraps=uc.compose_evaluation) as compose,
        ):
            result = uc.evaluate_model_compatibility(
                "openvino-model", dependencies=replace(_make_deps(resolved), registry=None)
            )
        gguf_evaluate.assert_not_called()
        compose.assert_called_once()
        self.assertIs(compose.call_args.kwargs["registry"], ik.INITIAL_KNOWLEDGE_REGISTRY)
        self.assertEqual(result.status, "evaluated")
        self.assertIsInstance(result.evaluation, StrictEvaluation)
        self.assertEqual(result.evaluation.artifact.format, "OpenVINO IR")

    def test_unknown_format_with_gguf_backend_has_no_format_support(self):
        resolved = _make_resolved(
            Path("/unused"), format_value="Unknown", backend="gguf"
        )
        with mock.patch.object(uc, "evaluate_gguf_artifact") as gguf_evaluate:
            result = uc.evaluate_model_compatibility(
                "test-model", backend="CPU", dependencies=_make_deps(resolved)
            )
        gguf_evaluate.assert_not_called()
        self.assertEqual(result.status, "evaluated")
        self.assertEqual(result.artifact.format, "Unknown")
        self.assertIsNone(result.evaluation.artifact.format)
        checks = {check.name: check.status for check in result.evaluation.result.checks}
        self.assertIs(checks["artifact format support"], CheckStatus.UNKNOWN)
        self.assertIs(result.evaluation.result.status, CompatibilityStatus.INSUFFICIENT_EVIDENCE)
        self.assertEqual(
            apply_policy_to_admission(result).admission.verdict, "insufficient_evidence"
        )


class EvaluationAdmissionLinkageTests(unittest.TestCase):
    """La admisión generada corresponde al artefacto evaluado."""

    def test_admission_from_evaluated_result(self):
        """apply_policy_to_admission produce admisión válida desde evaluación."""
        from castlearq.evaluate_compatibility import EvaluateModelCompatibilityResult
        from castlearq.evaluation_policy import EvaluationOrigin

        artifact_spec = ArtifactSpec(
            model_id="model-a",
            source=None,
            repository=None,
            filename="model.gguf",
            format="GGUF",
            backend="gguf",
            quantization="Q4_K_M",
            size_bytes=1234,
            content_id="a" * 64,
            state=ArtifactState.VERIFIED,
        )
        spec = ModelSpec(id="model-a", name="model-a", format="GGUF")
        strict = strict_evaluation()
        result = EvaluateModelCompatibilityResult(
            model_id="model-a",
            artifact=artifact_spec,
            runtime="llama.cpp",
            capability=_Identity("llama.cpp", "llama.cpp"),
            evaluation=strict,
            integration=IntegrationResult(),
            status="evaluated",
            blocking_outcome=None,
            origin=EvaluationOrigin.LOCAL_IMPORT,
        )
        outcome = apply_policy_to_admission(result)
        admission = outcome.admission
        self.assertIsInstance(admission, EvaluationAdmission)
        self.assertEqual(admission.status, "evaluated")
        self.assertIn(
            admission.verdict,
            ("compatible", "compatible_with_conditions"),
        )


if __name__ == "__main__":
    unittest.main()
