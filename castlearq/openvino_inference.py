"""OpenVINO GenAI inference service for CastleArq Core."""
from __future__ import annotations

import hashlib
import os
import glob
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from castlearq.model_store import ModelStore, StoredArtifact
from castlearq.execution import RuntimeMetrics
from castlearq.models import ArtifactState
from castlearq.execution_preparation import AdmissionDeniedError
from castlearq.openvino_admission import OpenVINOAdmission
from castlearq.openvino_admission_linkage import _identity_digest
from castlearq.openvino_preparation import (
    OpenVINOExecutionPreparation,
    OpenVINOPreparationError,
    prepare_openvino_execution,
)
from castlearq.openvino_resolution import OpenVINOArtifactIdentity
from castlearq.runtime_metrics import normalize_openvino_chat_metrics


class OpenVINOInferenceError(Exception):
    pass


class MissingDependencyError(OpenVINOInferenceError):
    pass


class InvalidArtifactError(OpenVINOInferenceError):
    pass


class PipelineInitError(OpenVINOInferenceError):
    pass


class GenerationError(OpenVINOInferenceError):
    pass


class OpenVINOGenerationCancelled(OpenVINOInferenceError):
    """The streamer returned CANCEL and the SDK returned from generation."""


class AdmissionError(OpenVINOInferenceError):
    """Error cuando la admisión no es válida o no coincide con el artefacto."""
    pass


def _extract_generated_text(result) -> str:
    """Extract the first generated text from an OpenVINO GenAI result."""
    if isinstance(result, str):
        return result
    texts = getattr(result, "texts", None)
    if isinstance(texts, (list, tuple)) and len(texts) > 0 and isinstance(texts[0], str):
        return texts[0]
    raise GenerationError("OpenVINO generation returned no text")


def _extract_finish_reason(result) -> str | None:
    """Extract the generation finish reason from an OpenVINO GenAI result.

    Handles the two shapes observed at runtime:

    * A plain ``str`` (single-prompt generation) carries no finish reason;
      returns ``None``.
    * A ``DecodedResults``-like object exposes ``finish_reasons`` as a
      non-empty list of ``GenerationFinishReason`` enums; the first element's
      ``name`` is normalised to a string (e.g. ``"LENGTH"``).
    * As backward compatibility, a singular ``finish_reason`` attribute is
      also accepted when present.

    ``status`` is deliberately not used as a substitute for ``finish_reason``.
    """
    if isinstance(result, str):
        return None

    finish_reasons = getattr(result, "finish_reasons", None)
    if isinstance(finish_reasons, (list, tuple)) and len(finish_reasons) > 0:
        first = finish_reasons[0]
        name = getattr(first, "name", None)
        if name is not None:
            return str(name)
        return str(first)

    singular = getattr(result, "finish_reason", None)
    if singular is not None:
        name = getattr(singular, "name", None)
        if name is not None:
            return str(name)
        return str(singular)

    return None



@dataclass(frozen=True)
class OpenVINOGenerationResult:
    text: str
    device: str
    requested_backend: str = ""
    initialization_status: str = "ok"
    effective_device: str = "unverified"
    requested_device: str = ""
    available_devices: tuple[str, ...] | None = None
    physical_telemetry: dict | None = None
    finish_reason: str | None = None
    metrics: RuntimeMetrics | None = None


class PipelineFactory(Protocol):
    def __call__(self, model_dir: Path, device: str) -> Any:
        ...


def sample_xe_telemetry() -> dict | None:
    samples = {}
    for hwmon in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        name_path = os.path.join(hwmon, "name")
        try:
            with open(name_path) as f:
                name = f.read().strip()
        except (OSError, ValueError):
            continue
        if name != "xe":
            continue
        readings = {}
        try:
            entries = sorted(os.listdir(hwmon))
        except OSError:
            continue
        for entry in entries:
            if not (entry.startswith("temp") and entry.endswith("_input")):
                continue
            path = os.path.join(hwmon, entry)
            try:
                with open(path) as f:
                    raw = f.read().strip()
                value = int(raw)
            except (OSError, ValueError):
                continue
            readings[entry] = value
        if readings:
            samples[os.path.basename(hwmon)] = readings
    if not samples:
        return None
    return {"source": "sysfs:hwmon:xe", "available": True, "samples": samples}


def _gpu_compute_counters() -> dict[tuple[str, str, str], int]:
    """Return per-client Intel Xe render/compute counters of this process."""
    counters = {}
    try:
        descriptors = tuple(Path("/proc/self/fdinfo").iterdir())
    except OSError:
        return counters
    for fd in descriptors:
        try:
            fields = dict(line.split(":\t", 1) for line in fd.read_text().splitlines() if ":\t" in line)
        except OSError:
            continue
        pci, client = fields.get("drm-pdev", ""), fields.get("drm-client-id", "")
        if (fields.get("drm-driver") != "xe" or not client.isdecimal()
                or not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", pci)):
            continue
        for key, raw in fields.items():
            if re.fullmatch(r"drm-(engine|cycles)-(render|compute|rcs|ccs)\d*", key):
                value = re.fullmatch(r"(\d+)(?: ns)?", raw.strip())
                if value:
                    counter = (pci, client, key)
                    counters[counter] = max(counters.get(counter, 0), int(value[1]))
    return counters


def _observed_gpu(before, after) -> str:
    devices = {key[0] for key, value in after.items() if key in before and value > before[key]}
    if len(devices) == 1:
        return f"GPU (PCI {next(iter(devices))})"
    return "unverified"


class OpenVINOInferenceService:
    def __init__(
        self,
        model_store: ModelStore,
        pipeline_factory: PipelineFactory | None = None,
        tokenizer_path: Path | str | None = None,
    ) -> None:
        self._model_store = model_store
        self._pipeline_factory = pipeline_factory
        self._tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else None
        self._pipeline = None
        self._pipeline_lock = threading.Lock()
        self._pipeline_key = None
        self._available_devices: tuple[str, ...] | None = None
        self._available_devices_checked = False
        self._service_closed = False
        self._service_closed_lock = threading.Lock()
        if self._tokenizer_path is not None and not (self._tokenizer_path / "openvino_tokenizer.xml").is_file():
            raise InvalidArtifactError("Explicit tokenizer directory missing openvino_tokenizer.xml")

    def _build_pipeline_factory(self):
        if self._pipeline_factory is not None:
            return self._pipeline_factory
        ov_genai = self._load_genai()
        tokenizer_path = self._tokenizer_path
        if tokenizer_path is None:
            def factory(d, dev):
                model_dir = Path(str(d))
                tokenizer_xml = model_dir / "openvino_tokenizer.xml"
                if tokenizer_xml.is_file():
                    tokenizer = ov_genai.Tokenizer(str(tokenizer_xml.parent))
                    return ov_genai.LLMPipeline(str(d), tokenizer, dev)
                return ov_genai.LLMPipeline(str(d), dev)
            return factory
        tokenizer = ov_genai.Tokenizer(str(tokenizer_path))
        return lambda d, dev: ov_genai.LLMPipeline(str(d), tokenizer, dev)

    def _load_genai(self):
        try:
            import openvino_genai as ov_genai
        except Exception as exc:
            raise MissingDependencyError("openvino_genai is not available") from exc
        return ov_genai
    def _validate_integrated_tokenizer(self, model_dir: Path, spec: Any) -> None:
        tokenizer_files = {
            "openvino_tokenizer.xml",
            "openvino_tokenizer.bin",
            "openvino_detokenizer.xml",
            "openvino_detokenizer.bin",
        }
        present = {name for name in tokenizer_files if (model_dir / name).is_file()}
        if not present:
            return
        if present != tokenizer_files:
            missing = sorted(tokenizer_files - present)
            raise InvalidArtifactError(
                "Integrated OpenVINO tokenizer is incomplete: missing " + ", ".join(missing)
            )
        checksums = getattr(spec, "file_checksums", None)
        if checksums:
            for name in sorted(tokenizer_files):
                expected = checksums.get(name)
                if expected is None:
                    continue
                actual = hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
                if actual != expected:
                    raise InvalidArtifactError(
                        f"Integrated OpenVINO tokenizer checksum mismatch: {name}"
                    )
        try:
            artifact = self._model_store.inspect_manifest(model_dir / "manifest.json", verify=True)
        except Exception as exc:
            raise InvalidArtifactError(str(exc)) from exc
        if artifact.state in (ArtifactState.FAILED, ArtifactState.NOT_DOWNLOADED):
            raise InvalidArtifactError(f"Artifact state invalid: {artifact.state}")
        spec = getattr(artifact, "artifact", artifact)
        if getattr(spec, "format", None) != "OpenVINO IR":
            raise InvalidArtifactError("Artifact is not OpenVINO IR")
        if getattr(spec, "filename", None) != "openvino_model.xml":
            raise InvalidArtifactError("Primary OpenVINO XML missing")
        return artifact

    def _resolve_artifact(self, manifest_path: Path) -> StoredArtifact:
        try:
            artifact = self._model_store.inspect_manifest(manifest_path, verify=True)
        except Exception as exc:
            raise InvalidArtifactError(str(exc)) from exc
        if artifact.state in (ArtifactState.FAILED, ArtifactState.NOT_DOWNLOADED):
            raise InvalidArtifactError(f"Artifact state invalid: {artifact.state}")
        spec = getattr(artifact, "artifact", artifact)
        if getattr(spec, "format", None) != "OpenVINO IR":
            raise InvalidArtifactError("Artifact is not OpenVINO IR")
        if getattr(spec, "filename", None) != "openvino_model.xml":
            raise InvalidArtifactError("Primary OpenVINO XML missing")
        return artifact
    def _validate_artifact_files(self, model_dir: Path, spec: Any) -> None:
        xml_path = model_dir / "openvino_model.xml"
        if not xml_path.is_file() or xml_path.is_symlink():
            raise InvalidArtifactError("Primary OpenVINO XML missing")
        files = getattr(spec, "files", ()) or ()
        resolved_root = model_dir.resolve()
        for rel in files:
            if not isinstance(rel, str) or not rel:
                raise InvalidArtifactError("Invalid manifest file entry")
            target = (model_dir / rel).resolve()
            try:
                target.relative_to(resolved_root)
            except ValueError:
                raise InvalidArtifactError("Manifest file escapes model directory")
            if not target.is_file() or target.is_symlink():
                raise InvalidArtifactError(f"Missing declared artifact file: {rel}")
        weight_files = [p for p in model_dir.rglob("*.bin") if p.is_file() and not p.is_symlink()]
        if not weight_files:
            raise InvalidArtifactError("Missing required .bin weights")

    def _available_openvino_devices(self) -> tuple[str, ...] | None:
        if self._available_devices_checked:
            return self._available_devices
        self._available_devices_checked = True
        try:
            import openvino as ov

            core = ov.Core()
            devices = tuple(str(device) for device in core.available_devices)
            self._available_devices = devices if devices else None
        except Exception:
            self._available_devices = None
        return self._available_devices

    def _load_prepared_pipeline(self, preparation: OpenVINOExecutionPreparation):
        if self._service_closed:
            raise GenerationError("OpenVINO InferenceService is closed")
        model_dir = preparation.manifest_path.parent
        spec = preparation.artifact
        self._validate_artifact_files(model_dir, spec)
        key = (
            preparation.manifest_path, preparation.device,
            _identity_digest(preparation.identity),
        )
        if self._pipeline is not None and self._pipeline_key == key:
            return self._pipeline

        self._validate_integrated_tokenizer(model_dir, spec)
        factory = self._build_pipeline_factory()
        try:
            pipeline = factory(str(model_dir), preparation.device)
        except Exception as exc:
            self._pipeline = None
            self._pipeline_key = None
            raise PipelineInitError(str(exc)) from exc
        self._pipeline = pipeline
        self._pipeline_key = key
        return pipeline

    def _chat_history(self, history: tuple[tuple[str, str], ...], prompt: str):
        messages = self._load_genai().ChatHistory()
        for user_text, assistant_text in history:
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": assistant_text})
        messages.append({"role": "user", "content": prompt})
        return messages

    def initialize_chat(
        self,
        admission: OpenVINOAdmission,
        identity: OpenVINOArtifactIdentity,
        *,
        device: str,
        history: tuple[tuple[str, str], ...] = (),
    ) -> None:
        preparation = prepare_openvino_execution(
            admission, identity, device, self._model_store
        )
        with self._pipeline_lock:
            pipeline = self._load_prepared_pipeline(preparation)
            try:
                probe = self._chat_history(history, "Hello")
                rendered = pipeline.get_tokenizer().apply_chat_template(probe, True)
                if not rendered.strip():
                    raise ValueError("OpenVINO chat template produced no prompt")
            except Exception as exc:
                raise PipelineInitError(str(exc)) from exc

    def supports_chat_cancellation(self) -> bool:
        genai = self._load_genai()
        streamer = getattr(genai, "StreamerBase", None)
        status = getattr(genai, "StreamingStatus", None)
        return (streamer is not None and hasattr(status, "CANCEL")
                and hasattr(status, "RUNNING"))

    def generate(
        self,
        admission: OpenVINOAdmission,
        expected_identity: OpenVINOArtifactIdentity,
        manifest_path: Path,
        prompt: str,
        *,
        device: str = "CPU",
        max_new_tokens: int = 8,
        model_store: ModelStore | None = None,
        history: tuple[tuple[str, str], ...] | None = None,
        cancellation: threading.Event | None = None,
    ) -> OpenVINOGenerationResult:
        if not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be non-empty")
        if cancellation is not None and (device != "CPU" or history is None):
            raise ValueError("OpenVINO cancellation requires a CPU chat turn")

        # 0. Validar que se proporcionaron admission e identidad explícitamente
        if admission is None:
            raise AdmissionDeniedError(
                "OpenVINO admission denied: no admission was supplied; "
                "deny-by-default applies"
            )
        if expected_identity is None:
            raise AdmissionDeniedError(
                "OpenVINO admission denied: no artifact identity was supplied; "
                "deny-by-default applies"
            )

        # 1. Validar admisión y preparar ejecución (resuelve y verifica identidad)
        if model_store is None:
            model_store = self._model_store
        preparation = prepare_openvino_execution(
            admission, expected_identity, device, model_store
        )

        # 2. Verificar que el manifest_path solicitado coincide con el preparado
        if manifest_path != preparation.manifest_path:
            raise OpenVINOPreparationError(
                "Manifest path mismatch: the manifest path does not match the "
                "prepared artifact path."
            )

        with self._pipeline_lock:
            pipeline = self._load_prepared_pipeline(preparation)
            verify_gpu = device == "GPU" and history is None
            counters_before = _gpu_compute_counters() if verify_gpu else {}
            before = sample_xe_telemetry()
            try:
                inputs = prompt if history is None else self._chat_history(history, prompt)
                if cancellation is None:
                    result = pipeline.generate(inputs, max_new_tokens=max_new_tokens)
                else:
                    result = self._generate_cancellable(pipeline, inputs, max_new_tokens, cancellation)
                text = _extract_generated_text(result)
                if history is not None and not text.strip():
                    raise GenerationError("OpenVINO chat generation returned empty text")
                finish_reason = _extract_finish_reason(result)
            except OpenVINOGenerationCancelled:
                raise
            except Exception as exc:
                raise GenerationError(str(exc)) from exc
            effective_device = _observed_gpu(counters_before, _gpu_compute_counters()) if verify_gpu else "unverified"
            after = sample_xe_telemetry()
            return OpenVINOGenerationResult(
                text=text,
                device=device,
                requested_backend=device,
                initialization_status="ok",
                effective_device=effective_device,
                requested_device=device,
                available_devices=self._available_openvino_devices(),
                physical_telemetry={"before": before, "after": after},
                finish_reason=finish_reason,
                metrics=normalize_openvino_chat_metrics(result)
                if history is None or device == "CPU" else None,
            )

    def _generate_cancellable(self, pipeline, inputs, max_new_tokens: int, cancellation: threading.Event):
        genai = self._load_genai()
        status = genai.StreamingStatus
        acknowledged = threading.Event()

        class CancellationStreamer(genai.StreamerBase):
            def write(self, token):
                if cancellation.is_set():
                    acknowledged.set()
                    return status.CANCEL
                return status.RUNNING

            def end(self):
                pass

        result = pipeline.generate(inputs, max_new_tokens=max_new_tokens, streamer=CancellationStreamer())
        if acknowledged.is_set():
            if _extract_finish_reason(result) != "NONE":
                raise GenerationError("OpenVINO returned an unexpected finish reason after CANCEL")
            raise OpenVINOGenerationCancelled("OpenVINO generation cancelled")
        return result

    def close(self) -> None:
        # Close the pipeline reference exactly once, even with concurrent calls.
        # The owning session coordinates the timing of this call (it waits for
        # in-flight turns and signals the service when it is safe to stop).
        with self._service_closed_lock:
            if self._service_closed:
                return
            self._service_closed = True
        with self._pipeline_lock:
            self._pipeline = None
            self._pipeline_key = None
