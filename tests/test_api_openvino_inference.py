import hashlib
import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from castlearq.api import build_server
from castlearq.importing import _compute_content_id
from castlearq.model_store import ModelStore
from castlearq.models import ArtifactState
from castlearq.openvino_admission import (
    OpenVINODecision,
    apply_openvino_policy_to_admission,
    decide_openvino,
)
from castlearq.openvino_admission_linkage import (
    OpenVINOAdmission,
    OpenVINOAdmissionProvenance,
    require_openvino_admission,
)
from castlearq.openvino_compatibility import (
    ArtifactObservation,
    OpenVINOCompatibilityResult,
    OpenVINORuntimeCapability,
    RuntimeArtifactEvidence,
    evaluate_openvino_compatibility,
)
from castlearq.openvino_inference import (
    MissingDependencyError, InvalidArtifactError, PipelineInitError, GenerationError,
)
from castlearq.openvino_preparation import prepare_openvino_execution
from castlearq.openvino_resolution import (
    OpenVINOArtifactIdentity,
    OpenVINOResolutionError,
    resolve_openvino_artifact,
)

HOST = "127.0.0.1"

class Harness:
    def __init__(self, store, *, timeout=10):
        self.timeout = timeout
        self.server = build_server(HOST, 0, model_store=store)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
    @property
    def port(self): return self.server.server_address[1]
    def post(self, path, body=None, headers=None):
        conn = http.client.HTTPConnection(HOST, self.port, timeout=self.timeout)
        data = None if body is None else json.dumps(body).encode()
        conn.request("POST", path, body=data, headers=headers or {"Content-Type":"application/json"})
        r = conn.getresponse()
        raw = r.read()
        conn.close()
        try:
            payload = json.loads(raw.decode())
        except Exception:
            payload = None
        return r.status, payload, raw
    def get(self, path):
        conn = http.client.HTTPConnection(HOST, self.port, timeout=self.timeout)
        conn.request("GET", path)
        r = conn.getresponse()
        raw = r.read()
        conn.close()
        return r.status, raw
    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

class TestOpenVINOHTTP(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = ModelStore(self.root)
        d = self.root / "m" / "a"
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({
            "model_id": "ov-model",
            "source": "openvino-export",
            "repository": "r",
            "filename": "openvino_model.xml",
            "format": "OpenVINO IR",
            "quantization": "FP16",
            "files": [],
            "files_sha256": None,
        }))
        (d / "openvino_model.xml").write_text("<xml/>")
        self.h = Harness(self.store)

    def tearDown(self):
        self.h.close()
        self.tmp.cleanup()

    def test_valid_request(self):
        # OpenVINO inference is rejected because the OpenVINO artifact is not
        # a verified bundle (no backend/content_id/sha256). The service must
        # never be invoked.
        with mock.patch("castlearq.openvino_inference.OpenVINOInferenceService") as cls:
            status, payload, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "ov-model", "prompt": "Hi", "device": "GPU", "max_tokens": 4,
            })
        self.assertEqual(status, 503)
        self.assertEqual(payload["error_code"], "EXECUTION_FAILED")
        self.assertIn("verified", payload["error"].lower())
        cls.return_value.generate.assert_not_called()

    def test_invalid_json(self):
        conn = http.client.HTTPConnection(HOST, self.h.port, timeout=10)
        conn.request("POST", "/v1/openvino/infer", body=b"{bad", headers={"Content-Type":"application/json","Content-Length":"4"})
        r = conn.getresponse(); r.read(); conn.close()
        self.assertEqual(r.status, 400)

    def test_missing_fields(self):
        status, payload, _ = self.h.post("/v1/openvino/infer", {"prompt":"Hi"})
        self.assertEqual(status, 400)

    def test_unknown_model(self):
        status, payload, _ = self.h.post("/v1/openvino/infer", {"model_id":"nope","prompt":"Hi"})
        self.assertEqual(status, 404)

    def test_gguf_rejected(self):
        d = self.root / "g" / "a"
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({
            "model_id": "gguf-model",
            "source": "x",
            "repository": "r",
            "filename": "m.gguf",
            "format": "GGUF",
            "quantization": "Q4",
            "files": [],
            "files_sha256": None,
        }))
        (d / "m.gguf").write_text("x")
        status, payload, _ = self.h.post("/v1/openvino/infer", {"model_id":"gguf-model","prompt":"Hi"})
        # OpenVINO inference is rejected because the artifact resolves to a GGUF
        # bundle (not an OpenVINO verified bundle) and no OpenVINO evaluation
        # contract applies.
        self.assertEqual(status, 503)
        self.assertEqual(payload["error_code"], "EXECUTION_FAILED")
        self.assertLess(len(payload["error"]), 300)
        self.assertEqual(payload["error"].lower(),
                         "no verified openvino artifact available for model: gguf-model")

    def test_invalid_device(self):
        status, _, _ = self.h.post("/v1/openvino/infer", {"model_id":"ov-model","prompt":"Hi","device":"TPU"})
        self.assertEqual(status, 400)

    def test_invalid_max_tokens(self):
        status, _, _ = self.h.post("/v1/openvino/infer", {"model_id":"ov-model","prompt":"Hi","max_tokens":0})
        self.assertEqual(status, 400)

    def test_missing_dependency(self):
        # Admission rejection happens before OpenVINOInferenceService is used,
        # so a MissingDependencyError from the service is unreachable. The
        # endpoint returns 503 from the admission gate instead.
        with mock.patch("castlearq.openvino_inference.OpenVINOInferenceService") as cls:
            cls.return_value.generate.side_effect = MissingDependencyError("no dep")
            status, _, _ = self.h.post("/v1/openvino/infer", {"model_id":"ov-model","prompt":"Hi"})
        self.assertEqual(status, 503)
        cls.return_value.generate.assert_not_called()

    def test_init_error(self):
        # Pipeline init errors from the service are unreachable: admission
        # rejects before generate() is called. The endpoint returns 503 from
        # the admission gate instead.
        with mock.patch("castlearq.openvino_inference.OpenVINOInferenceService") as cls:
            cls.return_value.generate.side_effect = PipelineInitError("boom")
            status, _, _ = self.h.post("/v1/openvino/infer", {"model_id":"ov-model","prompt":"Hi"})
        self.assertEqual(status, 503)
        cls.return_value.generate.assert_not_called()

    def test_generation_error(self):
        # Generation errors from the service are unreachable: admission
        # rejects before generate() is called. The endpoint returns 503 from
        # the admission gate instead.
        with mock.patch("castlearq.openvino_inference.OpenVINOInferenceService") as cls:
            cls.return_value.generate.side_effect = GenerationError("genfail")
            status, _, _ = self.h.post("/v1/openvino/infer", {"model_id":"ov-model","prompt":"Hi"})
        self.assertEqual(status, 503)
        cls.return_value.generate.assert_not_called()

    def test_pipeline_reused_across_consecutive_requests(self):
        # OpenVINO inference is rejected by admission before the service is
        # used, so the pipeline is never created or reused.
        with mock.patch("castlearq.openvino_inference.OpenVINOInferenceService") as cls:
            cls.return_value.generate.return_value = SimpleNamespace(
                text="hello", initialization_status="ok",
                effective_device="unknown", physical_telemetry={"before": None, "after": None},
            )
            # First request
            status1, _, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "ov-model", "prompt": "Hi", "device": "GPU", "max_tokens": 4,
            })
            # Second request with same model/device
            status2, _, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "ov-model", "prompt": "Hi again", "device": "GPU", "max_tokens": 4,
            })
        self.assertEqual(status1, 503)
        self.assertEqual(status2, 503)
        # Constructor never called: admission rejects before service creation.
        self.assertEqual(cls.call_count, 0)
        # generate never called.
        self.assertEqual(cls.return_value.generate.call_count, 0)

    def test_concurrent_requests_share_service(self):
        # OpenVINO inference is rejected by admission before the service is
        # used, so concurrent requests never share a service instance. The
        # run_lock serializes them: one proceeds to admission rejection (503),
        # the other gets 409 while the lock is held.
        results = []
        errors = []

        def make_request():
            try:
                status, _, _ = self.h.post("/v1/openvino/infer", {
                    "model_id": "ov-model", "prompt": "Hi", "device": "CPU", "max_tokens": 4,
                })
                results.append(status)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=make_request)
        t2 = threading.Thread(target=make_request)
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

        self.assertEqual(len(errors), 0)
        self.assertEqual(len(results), 2)
        # Both requests are rejected: one by admission (503), the other by
        # lock contention (409), or both by admission if the lock was released
        # between them. Either way, no inference executes.
        for s in results:
            self.assertIn(s, (409, 503))

    def test_service_closed_on_shutdown(self):
        # OpenVINO inference is rejected by admission before the service is
        # created, so no service instance exists to close on shutdown.
        with mock.patch("castlearq.openvino_inference.OpenVINOInferenceService") as cls:
            cls.return_value.generate.return_value = SimpleNamespace(
                text="hello", initialization_status="ok",
                effective_device="unknown", physical_telemetry={"before": None, "after": None},
            )
            status, _, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "ov-model", "prompt": "Hi", "device": "CPU", "max_tokens": 4,
            })
            self.assertEqual(status, 503)
            # Constructor never called: admission rejects before service creation.
            self.assertEqual(cls.call_count, 0)
            # Shut down the server
            self.h.close()
            # No service instance was ever created.
            self.assertEqual(cls.call_count, 0)

    def test_admission_rejection_does_not_call_generate(self):
        # A request that reaches the model but cannot be admitted must not
        # invoke OpenVINOInferenceService.generate().
        generate_called = []

        def capture_generate(self_svc, manifest_path, prompt, *, device, max_new_tokens):
            generate_called.append((manifest_path, prompt, device, max_new_tokens))
            raise AssertionError("generate() must not be called without admission")

        with mock.patch("castlearq.openvino_inference.OpenVINOInferenceService.generate", capture_generate):
            status, payload, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "ov-model", "prompt": "Hi", "device": "CPU", "max_tokens": 4,
            })
        self.assertEqual(status, 503)
        self.assertEqual(payload["error_code"], "EXECUTION_FAILED")
        self.assertEqual(len(generate_called), 0)

    def test_evaluation_failure_prevents_inference(self):
        # No OpenVINO evaluation contract exists, so evaluation cannot succeed.
        # The endpoint rejects before reaching the inference service.
        with mock.patch("castlearq.openvino_inference.OpenVINOInferenceService") as cls:
            cls.return_value.generate.return_value = SimpleNamespace(text="x")
            status, _, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "ov-model", "prompt": "Hi", "device": "CPU",
            })
        self.assertEqual(status, 503)
        cls.return_value.generate.assert_not_called()

    def test_unresolvable_openvino_artifact_rejected_safely(self):
        # An OpenVINO model_id that does not exist in the store is rejected
        # with 404 before any admission or execution attempt.
        status, _, _ = self.h.post("/v1/openvino/infer", {
            "model_id": "nonexistent-ov-model", "prompt": "Hi", "device": "CPU",
        })
        self.assertEqual(status, 404)

    def test_lock_released_after_rejection(self):
        # After an admission rejection, the lock is released and a subsequent
        # request can proceed (to its own rejection).
        with mock.patch("castlearq.openvino_inference.OpenVINOInferenceService") as cls:
            cls.return_value.generate.return_value = SimpleNamespace(text="x")
            status1, _, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "ov-model", "prompt": "Hi", "device": "CPU",
            })
            status2, _, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "ov-model", "prompt": "Hi", "device": "CPU",
            })
        self.assertEqual(status1, 503)
        self.assertEqual(status2, 503)
        cls.return_value.generate.assert_not_called()

    def test_http_contracts_preserved(self):
        # Error contracts and status codes for validation are unchanged.
        # Content-Type missing → 400
        conn = http.client.HTTPConnection(HOST, self.h.port, timeout=10)
        conn.request("POST", "/v1/openvino/infer", body=b'{"model_id":"ov-model"}',
                     headers={"Content-Type": "text/plain"})
        r = conn.getresponse(); r.read(); conn.close()
        self.assertEqual(r.status, 400)

        # Missing model_id → 400
        status, _, _ = self.h.post("/v1/openvino/infer", {"prompt": "Hi"})
        self.assertEqual(status, 400)

        # Invalid device → 400
        status, _, _ = self.h.post("/v1/openvino/infer", {
            "model_id": "ov-model", "prompt": "Hi", "device": "TPU",
        })
        self.assertEqual(status, 400)

        # Model not found → 404
        status, _, _ = self.h.post("/v1/openvino/infer", {
            "model_id": "nope", "prompt": "Hi",
        })
        self.assertEqual(status, 404)

    # ------------------------------------------------------------------
    # Helpers para pruebas de artefacto VERIFIED (regresión CA-08.12.34-E2)
    # ------------------------------------------------------------------

    def _model_safe_id(self, model_id: str) -> str:
        import re
        return re.sub(
            r"[^A-Za-z0-9._-]+", "_",
            model_id.replace("/", "__").replace("\\", "__"),
        )

    def _create_verified_openvino_artifact(self, model_id: str = "verified-ov-model") -> Path:
        """Crea un artefacto OpenVINO VERIFIED (content_id y sha256 coinciden)."""
        model_dir = self.root / self._model_safe_id(model_id) / "art-1"
        model_dir.mkdir(parents=True)
        xml = "<xml/>"
        xml_bytes = xml.encode("utf-8")
        (model_dir / "openvino_model.xml").write_text(xml)
        (model_dir / "openvino_model.bin").write_bytes(b"\x00" * 16)
        payload = {
            "model_id": model_id,
            "source": None,
            "repository": None,
            "filename": "openvino_model.xml",
            "format": "OpenVINO IR",
            "backend": "openvino",
            "quantization": "FP16",
            "size_bytes": len(xml_bytes),
            "sha256": hashlib.sha256(xml_bytes).hexdigest(),
            "content_id": _compute_content_id(
                model_dir, exclude_paths=frozenset({"manifest.json"})
            ),
            "files": [],
            "files_sha256": None,
        }
        (model_dir / "manifest.json").write_text(json.dumps(payload))
        return model_dir / "manifest.json"

    def _make_openvino_runtime_mocks(self):
        """Mocka openvino/openvino_genai inyectándolos en sys.modules."""
        openvino_mock = mock.MagicMock()
        openvino_mock.__version__ = "2025.0.0"
        core_mock = mock.MagicMock()
        core_mock.available_devices = ("CPU", "GPU")
        openvino_mock.Core.return_value = core_mock

        genai_mock = mock.MagicMock()
        genai_mock.__version__ = "2025.0.0"

        return mock.patch.dict(sys.modules, {
            "openvino": openvino_mock,
            "openvino_genai": genai_mock,
        })

    def _make_positive_evidence(self) -> RuntimeArtifactEvidence:
        return RuntimeArtifactEvidence(
            runtime_identity="openvino",
            runtime_version="2025.0.0",
            artifact_reference="ref-123",
            artifact_format="openvino ir",
            artifact_architecture=None,
            backend="CPU",
            observation=ArtifactObservation.POSITIVE,
            provenance="OpenVINO:read_model device=CPU",
        )

    def test_openvino_verified_artifact_returns_200(self):
        """Regresión E2: artefacto VERIFIED + compatibilidad POSITIVE +
        política allow => HTTP 200 (no 503).

        Reproduce el escenario de diagnóstico interno a través del flujo
        HTTP: resolución, evaluación, admisión, preparación y generación.
        """
        manifest_path = self._create_verified_openvino_artifact()
        with self._make_openvino_runtime_mocks(), mock.patch(
            "castlearq.openvino_compatibility.observe_openvino_read",
            return_value=self._make_positive_evidence(),
        ), mock.patch(
            "castlearq.openvino_compatibility.observe_openvino_compile",
            return_value=self._make_positive_evidence(),
        ), mock.patch(
            "castlearq.api.OpenVINOInferenceService"
        ) as svc_cls:
            svc_cls.return_value.generate.return_value = SimpleNamespace(
                text="hello",
                device="CPU",
                requested_backend="CPU",
                initialization_status="ok",
                effective_device="unverified",
                requested_device="CPU",
                available_devices=("CPU", "GPU"),
                physical_telemetry={"before": None, "after": None},
                finish_reason=None,
            )
            status, payload, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "verified-ov-model",
                "prompt": "Hi",
                "device": "CPU",
                "max_tokens": 4,
            })
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["error_code"], "OK")
        self.assertEqual(payload["model_id"], "verified-ov-model")
        self.assertEqual(payload["text"], "hello")
        svc_cls.return_value.generate.assert_called()

    def test_openvino_point_gpu_projects_generation_result_and_metrics(self):
        manifest_path = self._create_verified_openvino_artifact()
        content_id = json.loads(manifest_path.read_text())["content_id"]
        evidence = replace(self._make_positive_evidence(), backend="GPU")
        counter = ("0000:03:00.0", "128", "drm-cycles-ccs")
        perf = SimpleNamespace(
            get_num_generated_tokens=lambda: 2,
            get_generate_duration=lambda: SimpleNamespace(mean=250.0),
        )
        with self._make_openvino_runtime_mocks(), mock.patch(
            "castlearq.openvino_compatibility.observe_openvino_read", return_value=evidence,
        ), mock.patch(
            "castlearq.openvino_compatibility.observe_openvino_compile", return_value=evidence,
        ), mock.patch(
            "castlearq.openvino_inference._gpu_compute_counters",
            side_effect=[{counter: 20}, {counter: 40}],
        ), mock.patch(
            "castlearq.openvino_inference.sample_xe_telemetry", return_value=None,
        ):
            pipeline_factory = sys.modules["openvino_genai"].LLMPipeline
            pipeline = pipeline_factory.return_value
            pipeline.generate.return_value = SimpleNamespace(texts=["hello"], perf_metrics=perf)
            status, payload, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "verified-ov-model",
                "artifact_id": content_id,
                "content_id": content_id,
                "prompt": "Hi",
                "device": "GPU",
                "max_tokens": 128,
            })

        pipeline_factory.assert_called_once_with(str(manifest_path.parent), "GPU")
        pipeline.generate.assert_called_once_with("Hi", max_new_tokens=128)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["text"], "hello")
        self.assertEqual(payload["requested_device"], "GPU")
        self.assertEqual(payload["effective_device"], "GPU (PCI 0000:03:00.0)")
        metrics = payload["runtime_metrics"]
        self.assertEqual(metrics["source"], "openvino_genai")
        self.assertEqual(metrics["scope"], "point_inference")
        self.assertEqual(metrics["requested_device"], "GPU")
        self.assertEqual(metrics["generated_tokens"], 2)
        self.assertEqual(metrics["generation_time_seconds"], 0.25)

    def test_openvino_infer_with_artifact_id(self):
        """Selección explícita por artifact_id en /v1/openvino/infer."""
        manifest_path = self._create_verified_openvino_artifact()
        # Recupera el artifact_id desde el manifest guardado.
        import json as _json
        payload = _json.loads(manifest_path.read_text(encoding="utf-8"))
        artifact_id = payload["content_id"]  # artifact_id == content_id cuando hay content_id
        with self._make_openvino_runtime_mocks(), mock.patch(
            "castlearq.openvino_compatibility.observe_openvino_read",
            return_value=self._make_positive_evidence(),
        ), mock.patch(
            "castlearq.openvino_compatibility.observe_openvino_compile",
            return_value=self._make_positive_evidence(),
        ), mock.patch(
            "castlearq.api.OpenVINOInferenceService"
        ) as svc_cls:
            svc_cls.return_value.generate.return_value = SimpleNamespace(
                text="hello",
                device="CPU",
                requested_backend="CPU",
                initialization_status="ok",
                effective_device="unverified",
                requested_device="CPU",
                available_devices=("CPU", "GPU"),
                physical_telemetry={"before": None, "after": None},
                finish_reason=None,
            )
            status, payload_resp, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "verified-ov-model",
                "prompt": "Hi",
                "device": "CPU",
                "max_tokens": 4,
                "artifact_id": artifact_id,
            })
        self.assertEqual(status, 200, payload_resp)
        self.assertEqual(payload_resp["error_code"], "OK")
        svc_cls.return_value.generate.assert_called()

    def test_openvino_infer_with_unknown_artifact_id(self):
        """artifact_id inexistente => 404 MODEL_NOT_FOUND, generate() nunca se invoca."""
        self._create_verified_openvino_artifact()
        with mock.patch("castlearq.api.OpenVINOInferenceService") as svc_cls:
            status, payload_resp, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "verified-ov-model",
                "prompt": "Hi",
                "device": "CPU",
                "max_tokens": 4,
                "artifact_id": "nonexistent-artifact-id",
            })
        self.assertEqual(status, 404)
        self.assertEqual(payload_resp["error_code"], "MODEL_NOT_FOUND")
        svc_cls.return_value.generate.assert_not_called()

    def test_openvino_runtime_unavailable_rejected(self):
        """Negativa: OpenVINO runtime no disponible => evaluación blocked =>
        política deny => HTTP 403, generate() nunca se invoca.

        No se instala openvino en el entorno, por lo que
        importlib.import_module("openvino") falla naturalmente y
        _detect_openvino_runtime devuelve available=False.
        """
        self._create_verified_openvino_artifact()
        with mock.patch(
            "castlearq.api.OpenVINOInferenceService"
        ) as svc_cls:
            status, payload, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "verified-ov-model",
                "prompt": "Hi",
                "device": "CPU",
                "max_tokens": 4,
            })
        self.assertEqual(status, 403)
        self.assertEqual(payload["error_code"], "ADMISSION_INSUFFICIENT_EVIDENCE")
        svc_cls.return_value.generate.assert_not_called()

    def test_openvino_insufficient_read_evidence_rejected(self):
        """Negativa: evidencia de lectura NO POSITIVE => evaluación blocked =>
        política deny => HTTP 403, generate() nunca se invoca.

        Nota: cuando la evidencia no es POSITIVE, evaluate_openvino_compatibility
        devuelve status="blocked" (no "evaluated"), por lo que decide_openvino
        niega con 403 en lugar de escalate con 503.
        """
        self._create_verified_openvino_artifact()
        with self._make_openvino_runtime_mocks(), mock.patch(
            "castlearq.openvino_compatibility.observe_openvino_read",
            return_value=RuntimeArtifactEvidence(
                runtime_identity="openvino",
                runtime_version="2025.0.0",
                artifact_reference="ref-123",
                artifact_format="openvino ir",
                artifact_architecture=None,
                backend="CPU",
                observation=ArtifactObservation.UNKNOWN,
                provenance="OpenVINO:read_model device=CPU",
            ),
        ), mock.patch(
            "castlearq.api.OpenVINOInferenceService"
        ) as svc_cls:
            status, payload, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "verified-ov-model",
                "prompt": "Hi",
                "device": "CPU",
                "max_tokens": 4,
            })
        self.assertEqual(status, 403)
        self.assertEqual(payload["error_code"], "ADMISSION_INSUFFICIENT_EVIDENCE")
        svc_cls.return_value.generate.assert_not_called()

    def test_admission_revoked_blocks_inference(self):
        self._create_verified_openvino_artifact()
        evidence = self._make_positive_evidence()
        with self._make_openvino_runtime_mocks(), mock.patch(
            "castlearq.openvino_compatibility.observe_openvino_read", return_value=evidence,
        ), mock.patch(
            "castlearq.openvino_compatibility.observe_openvino_compile",
            return_value=replace(evidence, observation=ArtifactObservation.NEGATIVE),
        ), mock.patch("castlearq.api.OpenVINOInferenceService") as service:
            status, payload, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "verified-ov-model", "prompt": "Hi", "device": "CPU",
            })
        self.assertEqual(status, 403, payload)
        self.assertEqual(payload["error_code"], "ADMISSION_INSUFFICIENT_EVIDENCE")
        self.assertEqual(payload["admission"], "deny")
        service.assert_not_called()


class TestOpenVINOEndToEnd(unittest.TestCase):
    """End-to-end HTTP tests for OpenVINO inference using TinyLlama."""

    def setUp(self):
        # Use the real model store, which contains the TinyLlama OpenVINO artifact
        self.store = ModelStore()
        self.h = Harness(self.store, timeout=90)

    def tearDown(self):
        self.h.close()

    @unittest.skipUnless(os.environ.get("CASTLEARQ_OPENVINO_CPU_IT") == "1", "requires local OpenVINO CPU and TinyLlama")
    def test_openvino_cpu_inference_integration(self):
        """TinyLlama OpenVINO on CPU should return 200 with generated text."""
        status, payload, _ = self.h.post("/v1/openvino/infer", {
            "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "prompt": "What is artificial intelligence?",
            "device": "CPU",
            "max_tokens": 64,
        })
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["error_code"], "OK")
        self.assertEqual(payload["model_id"], "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
        self.assertIn("text", payload)
        self.assertIn("device", payload)
        self.assertEqual(payload["device"], "CPU")
        self.assertEqual(payload["requested_device"], "CPU")
        self.assertEqual(payload["effective_device"], "unverified")
        self.assertIn("initialization_status", payload)
        self.assertEqual(payload["initialization_status"], "ok")
        self.assertIn("finish_reason", payload)
        self.assertIsInstance(payload["available_devices"], list)
        self.assertIn("CPU", payload["available_devices"])

    @unittest.skipUnless(os.environ.get("CASTLEARQ_OPENVINO_GPU_IT") == "1", "requires local OpenVINO GPU and TinyLlama")
    def test_openvino_gpu_inference_integration(self):
        """TinyLlama OpenVINO on GPU should return 200 with generated text."""
        status, payload, _ = self.h.post("/v1/openvino/infer", {
            "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            "prompt": "What is artificial intelligence?",
            "device": "GPU",
            "max_tokens": 64,
        })
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["error_code"], "OK")
        self.assertIn("text", payload)
        self.assertEqual(payload["device"], "GPU")
        self.assertEqual(payload["requested_device"], "GPU")
        self.assertRegex(payload["effective_device"], r"^(unverified|GPU \(PCI [0-9a-f:.]+\))$")
        self.assertIn("initialization_status", payload)
        self.assertEqual(payload["initialization_status"], "ok")
        self.assertIn("finish_reason", payload)
        self.assertIn("GPU", payload["available_devices"])
        self.assertIn("CPU", payload["available_devices"])

    @unittest.skipUnless(os.environ.get("CASTLEARQ_OPENVINO_GPU_IT") == "1", "requires local OpenVINO GPU and TinyLlama")
    def test_openvino_cpu_and_gpu_keep_service(self):
        """Consecutive requests with different devices share the same service."""
        with mock.patch("castlearq.openvino_inference.OpenVINOInferenceService") as cls:
            cls.return_value.generate.return_value = SimpleNamespace(
                text="ok", device="CPU", requested_backend="CPU",
                initialization_status="ok", effective_device="unverified",
                requested_device="CPU", available_devices=("CPU", "GPU"),
                physical_telemetry={"before": None, "after": None},
                finish_reason=None,
            )
            status1, _, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                "prompt": "Hi", "device": "CPU", "max_tokens": 4,
            })
            status2, _, _ = self.h.post("/v1/openvino/infer", {
                "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                "prompt": "Hi", "device": "GPU", "max_tokens": 4,
            })
        self.assertEqual(status1, 200)
        self.assertEqual(status2, 200)



if __name__ == "__main__":
    unittest.main()
