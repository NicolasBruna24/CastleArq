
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

"""Command-line interface for CastleArq."""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from types import SimpleNamespace

from ._verity import ProtectedGGUF
from .api import APIConfigurationError, serve
from ._prolonged_chat import (
    EXPERIMENTAL_TARGET, MAX_TOKENS as _OBSERVED_PILOT_MAX_TOKENS, REASONING_MODES,
    configure as configure_prolonged_chat,
)
from .runtime_artifact_observer import (
    LlamaServerLoadObserver, OBSERVED_CHAT_DEFAULT_TOKENS, RuntimeObservationError, ServerVulkanTarget,
    validate_observed_chat_generation_timeout,
)
from .run_service import (
    ChatDependencies,
    ChatLaunchFailedError,
    ExecutionPreparation,
    ModelNotFoundError,
    PreparationError,
    RunDependencies,
    RunPreparationFailedError,
    RunServiceError,
    detect_runtime_statuses as _detect_runtime_statuses,
    open_chat_session,
    run_once,
)
from .compatibility import CompatibilityConfig, CompatibilityStatus, assess_model, load_config, recommend_models
from .execution import (
    ArtifactExecutionPreflight,
    ArtifactPreflightError,
    ExecutableArtifact,
    PreflightErrorCode,
    validate_max_tokens,
)
from . import gpu_diagnosis
from . import json_output
from .gpu_diagnosis import (
    DiagnosisResult,
    DiagnosisStatus,
    GpuComponent,
    Recommendation,
)
from .gpu_setup import GpuSoftwareStatus, diagnose_gpu_software
from .gpu_diagnosis import MissingComponent, FunctionalCheck
from .remediation import (
    COMPONENT_LABELS,
    RemediationPlan,
    build_remediation_plan,
)
from .remediation_verification import (
    format_remediation_verification,
    verify_remediation,
)
from .session import (
    DiagnosisSession,
    MissingComponentRecord,
    SessionError,
    clear_session,
    load_session,
    save_session,
)
from .hardware import (
    GPUInfo,
    HardwareSnapshot,
    detect_hardware,
    detect_platform,
)
from .model_catalog import get_catalog
from .model_identity import (
    downloadable_locator,
    logical_model_id,
    source_repositories_for_logical_model,
)
from .model_store import (
    ModelStore,
    ModelStoreResolution,
    StoredArtifact,
    UnsafePathError,
    legacy_store_notice,
    resolve_model_store,
)
from .version import get_version
from .downloads import (
    DownloadPlan,
    DownloadPlanStatus,
    DownloadPlanner,
    DownloadResult,
    DownloadResultStatus,
    Downloader,
)
from .conversion import OpenVINOConversionService, OpenVINOImportService
from .models import ArtifactSpec, ArtifactState, ModelSpec
from .resolver import ModelArtifactResolutionError, ModelArtifactResolver
from .runtimes import (
    RuntimeCapability,
    RuntimeAvailability,
    RuntimeStatus,
    detect_backends,
    detect_llama_capability,
    detect_runtimes,
    recommend,
    resolve_llama_runtime,
)
from .selection import RuntimeBackendSelector, RuntimeSelection, RuntimeSelectionError
from .application_wiring import compose_training_dependencies
from .sources import HuggingFaceSource, SourceError
from .sources.huggingface import _download_url, detect_quantization
from .chat import (
    DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES, OBSERVED_CHAT_MESSAGE_BYTES_CEILING,
    ChatSessionError, start_chat_session, validate_observed_chat_max_message_bytes,
)
from .artifact_selection import ArtifactSelectionError, select_artifact
from .application_wiring import (
    compose_acquisition_service,
    compose_catalog_query_service,
    compose_execute_model_dependencies,
)
from .acquisition_service import (
    AcquisitionError,
    AcquisitionErrorCategory,
    AcquisitionOutcome,
    AcquisitionStatus,
    ModelAcquisitionService,
)
from .catalog_query_service import (
    CatalogQueryError,
    CatalogQueryErrorCategory,
)
from .discovery_selection import DiscoveredSelectionError
from .model_hub import ArtifactSelection, acquire_selected, preview_selection, select_preview
from .discovery import DiscoveryError, ModelDiscovery
from .admission import EvaluationAdmission
from .execute_model import (
    ExecuteAdmissionDeniedError,
    ExecutePreparationError,
    execute_model,
    validate_execution_backend,
    validate_execution_timeout,
)
from .execution_flow import prepare_execute_evaluation
from .evaluate_compatibility import (
    EvaluateCompatibilityDependencies,
    evaluate_model_compatibility,
    to_admission,
)
from .evaluation_admission import apply_policy_to_admission
from .compatibility_report import (
    evaluation_report,
    format_evaluation_report,
)
from .compatibility_domain import CheckStatus
from .validation_report import format_validation_report
from .importing import ImportStatus, LocalArtifactImporter
from pathlib import Path


def _catalog_model_ids() -> frozenset[str]:
    """Logical model IDs currently known by the compatibility catalog.

    Kept intentionally small and CLI-local so that no source or store gains a
    backwards dependency on the catalog. Discovery remains discovery; this is
    only a presentation/validation aid so the user sees which logical model a
    source artifact maps to and whether that model is known.
    """
    return frozenset(model.model_id for model in get_catalog())


_DEFAULT_EXECUTION_TIMEOUT_SECONDS = 600.0


def _format_gib(value: float | None) -> str:
    return f"{value:.0f} GB" if value is not None else "Unknown"


def _format_mib(value: float | None) -> str:
    return f"{value * 1024:.0f} MiB" if value is not None else "Unknown"


def _json_detect_payload(hardware, runtimes, backends, runtime, backend) -> dict:
    """Project the existing ``detect`` result; recompute nothing.

    Hardware detection keeps its own vocabulary: an empty GPU list means
    "no GPU was detected" (a definite observation, so it stays ``[]``), and
    a GPU property that exists in the model but was not observed on this
    machine (PCI id, VRAM, driver) uses the UNKNOWN structure. This payload
    is hardware detection, NOT the runtime capability model of
    ``runtime --json``, and not a compatibility evaluation.
    """
    # ``recommend()`` returns this display sentinel when nothing was
    # available; JSON reports the definite absence as null, never UNKNOWN.
    recommended_runtime = None if runtime == "None detected" else runtime
    recommended_backend = None if backend == "None detected" else backend
    return {
        "system": {
            "operating_system": _json_observed_text(hardware.operating_system),
            "architecture": _json_observed_text(hardware.architecture),
        },
        "cpu": {
            "model": _json_observed_text(hardware.cpu.model),
            "architecture": _json_observed_text(hardware.cpu.architecture),
            "cores": _json_observed(hardware.cpu.cores),
        },
        "memory": {
            "total_bytes": _json_observed(hardware.memory.total_bytes),
        },
        "gpus": [
            {
                "name": _json_observed_text(gpu.name),
                "vendor": _json_observed_text(gpu.vendor),
                "pci_id": _json_observed(gpu.pci_id),
                "device_id": _json_observed(gpu.device_id),
                "pci_address": _json_observed(gpu.pci_address),
                "driver": _json_observed_text(gpu.driver),
                "vram_bytes": _json_observed(gpu.vram_bytes),
                "vram_available_bytes": _json_observed(
                    gpu.vram_available_bytes
                ),
                "sources": dict(gpu.sources),
                "backends": list(gpu.backends),
            }
            for gpu in hardware.gpus
        ],
        "runtimes": [
            {
                "name": item.name,
                "label": item.label,
                "installed": item.installed,
                "available": item.available,
                "gpu_backend_detected": item.gpu_backend_detected,
                "supported_backends": list(item.supported_backends),
            }
            for item in runtimes
        ],
        "backends": [
            {"name": item.name, "available": item.available}
            for item in backends
        ],
        "recommendation": {
            "runtime": recommended_runtime,
            "backend": recommended_backend,
        },
    }


def print_detection(*, as_json: bool = False) -> None:
    hardware = detect_hardware()
    runtimes = detect_runtimes()
    detected_gpu_backends = {
        backend for gpu in hardware.gpus for backend in gpu.backends
    }
    backends = detect_backends(detected_gpu_backends=detected_gpu_backends)
    runtime, backend = recommend(runtimes, backends)

    if as_json:
        _emit_json_envelope(
            "detect",
            0,
            _json_detect_payload(hardware, runtimes, backends, runtime, backend),
        )
        return

    print("CastleArq")
    print("==========================")
    print("\nSystem")
    print(f"  OS: {hardware.operating_system}")
    print(f"  Architecture: {hardware.architecture}")
    print("\nCPU")
    print(f"  {hardware.cpu.model}")
    print("\nMemory")
    print(f"  RAM: {_format_gib(hardware.memory.total_gib)}")
    print("\nGPU")
    if hardware.gpus:
        for gpu in hardware.gpus:
            print(f"  {gpu.name}")
            print(f"  Vendor: {gpu.vendor}")
            print(f"  PCI ID: {gpu.pci_id or 'Unknown'}")
            print(f"  PCI Address: {gpu.pci_address or 'Unknown'}")
            print(f"  Driver: {gpu.driver}")
            print(f"  VRAM: {_format_mib(gpu.vram_gib)}")
            print(f"  VRAM available: {_format_mib(gpu.vram_available_gib)}")
            print(f"  VRAM source: {gpu.sources.get('vram', 'unavailable')}")
            print(f"  Backends: {', '.join(gpu.backends) if gpu.backends else 'None detected'}")
    else:
        print("  Not detected")
    print("\nRuntimes")
    for item in runtimes:
        print(f"  {item.name}: {item.label}")
    print("\nBackends")
    for item in backends:
        print(f"  {item.name}: {'available' if item.available else 'not available'}")
    print("\nRecommendation")
    print(f"  Recommended runtime: {runtime}")
    print(f"  Recommended backend: {backend}")


@dataclass(frozen=True)
class GpuDiagnosisReport:
    """Read-only result of the CLI ``diagnose`` command."""

    hardware: HardwareSnapshot
    software: GpuSoftwareStatus
    gpu: GPUInfo | None
    runtime: str
    backend: str
    platform: str
    diagnosis: DiagnosisResult
    recommendation: Recommendation
    plan: RemediationPlan


def _diagnosis_runtime_key(runtime_label: str) -> str:
    """Map a detected runtime label to the canonical diagnosis key.

    Detection labels look like ``"llama.cpp / llama.app"`` while the B2
    matrix is keyed by the canonical runtime (``"llama.cpp"``). Unmodelled
    labels are preserved so the diagnosis reports them as unknown instead of
    inventing support.
    """
    return runtime_label.split("/", 1)[0].strip().lower()


def _component_state(component: GpuComponent, diagnosis: DiagnosisResult) -> str:
    """Project one component's state from the diagnosis public output."""
    if any(item.component is component for item in diagnosis.missing_components):
        return "MISSING"
    if f"{component.value} status unknown" in diagnosis.warnings:
        return "UNKNOWN"
    return "READY"


def build_gpu_diagnosis_report(
    *,
    hardware: HardwareSnapshot,
    software: GpuSoftwareStatus,
    runtime: str,
    backend: str,
    platform: str,
) -> GpuDiagnosisReport:
    """Run the pure B2/B3 pipeline over already-detected facts (no I/O)."""
    gpu = hardware.gpus[0] if hardware.gpus else None
    canonical_runtime = _diagnosis_runtime_key(runtime)
    diagnosis = gpu_diagnosis.diagnose(
        software=software,
        runtime=canonical_runtime,
        backend=backend,
        gpu=gpu,
        platform=platform,
    )
    recommendation = gpu_diagnosis.recommend(diagnosis)
    plan = build_remediation_plan(diagnosis)
    return GpuDiagnosisReport(
        hardware=hardware,
        software=software,
        gpu=gpu,
        runtime=canonical_runtime,
        backend=backend,
        platform=platform,
        diagnosis=diagnosis,
        recommendation=recommendation,
        plan=plan,
    )


def format_gpu_diagnosis_report(report: GpuDiagnosisReport) -> str:
    """Render a report as human-readable text (never a Python object dump)."""
    lines = [
        "CastleArq — GPU diagnosis",
        "==========================",
        "",
        "System",
        f"  OS: {report.hardware.operating_system}",
        f"  Architecture: {report.hardware.architecture}",
        "",
        "GPU",
    ]
    if report.gpu is not None:
        lines.extend(
            (
                f"  {report.gpu.name}",
                f"  Vendor: {report.gpu.vendor}",
                f"  Driver: {report.gpu.driver}",
            )
        )
    else:
        lines.append("  Not detected")
    lines.extend(
        (
            "",
            "Target",
            f"  Platform: {report.platform or 'Unknown'}",
            f"  Runtime: {report.runtime or 'Unknown'}",
            f"  Backend: {report.backend or 'Unknown'}",
            "",
            "GPU software",
        )
    )
    requirements = gpu_diagnosis.requirements_for(report.runtime, report.backend)
    if requirements is None:
        lines.append("  No requirement model for this runtime/backend pair.")
    elif not requirements:
        lines.append("  No GPU software components are required.")
    else:
        for requirement in requirements:
            label = COMPONENT_LABELS.get(
                requirement.component, requirement.component.value)
            state = _component_state(requirement.component, report.diagnosis)
            lines.append(f"  {label}: {state}")
    lines.extend(
        (
            "",
            "Diagnosis",
            f"  Overall status: {report.diagnosis.status.value.upper()}",
        )
    )
    if report.diagnosis.warnings:
        lines.extend(("", "Warnings"))
        lines.extend(f"  - {warning}" for warning in report.diagnosis.warnings)
    lines.extend(("", "Recommendations"))
    if report.recommendation.recipe_refs:
        lines.extend(
            f"  - {recipe}" for recipe in report.recommendation.recipe_refs)
    elif report.diagnosis.status is DiagnosisStatus.MISSING_COMPONENT:
        lines.append("  No compatible recipe found for this platform.")
    elif report.diagnosis.status is DiagnosisStatus.READY:
        lines.append("  No remediation required.")
    else:
        lines.append("  No remediation available until the status is confirmed.")
    lines.extend(("", "Remediation plan"))
    lines.append(f"  Status: {report.plan.status.value.upper()}")
    if report.plan.actions:
        for action in report.plan.actions:
            lines.append(f"  {action.order}. {action.description}")
        lines.append("")
        lines.append(
            "Authorization required: "
            + ("yes" if report.plan.requires_authorization else "no"))
    else:
        for note in report.plan.notes:
            lines.append(f"  {note}")
    lines.append("No actions have been executed.")
    return "\n".join(lines)


def _diagnosis_session(report: GpuDiagnosisReport) -> DiagnosisSession:
    """Capture the context ``verify`` will need later (data only)."""
    return DiagnosisSession(
        schema_version=1,
        original_status=report.diagnosis.status,
        # Canonical keys (as canonicalised by diagnose), not the raw labels,
        # so verify always compares against the same reference context.
        runtime=report.diagnosis.runtime,
        backend=report.diagnosis.backend,
        platform=report.platform,
        missing=tuple(
            MissingComponentRecord(
                component=missing.component.value,
                required_by=missing.required_by,
                detail=missing.evidence.detail,
                source=missing.evidence.source,
            )
            for missing in report.diagnosis.missing_components
        ),
    )


def _diagnosis_from_session(session: DiagnosisSession) -> DiagnosisResult:
    """Rebuild the original diagnosis from persisted, validated data.

    Only confirmed absences were persisted (``passed`` is always ``False``),
    so ``MissingComponent``'s invariant still holds: unknown evidence is never
    turned into a missing component. An unknown component name is rejected as
    an invalid session rather than silently ignored.
    """
    components: list[MissingComponent] = []
    for record in session.missing:
        try:
            component = GpuComponent(record.component)
        except ValueError as error:
            raise ValueError(
                f"unknown component in session: {record.component!r}"
            ) from error
        components.append(
            MissingComponent(
                component,
                FunctionalCheck(False, record.detail, record.source),
                record.required_by,
            )
        )
    return DiagnosisResult(
        status=session.original_status,
        missing_components=tuple(components),
        runtime=session.runtime,
        backend=session.backend,
        platform=session.platform,
    )


def print_gpu_diagnosis() -> int:
    """Observe the environment and print the GPU software diagnosis.

    Reuses the existing detection pipeline (``hardware`` + ``gpu_setup``) and
    the pure B2/B3 modules. Read-only: it never installs, downloads or
    modifies the system, and never executes a recipe. When a component is
    confirmed missing, the context needed by ``verify`` is persisted as data
    under ``~/.castlearq/sessions/`` (never executed, never a system file).
    """
    hardware = detect_hardware()
    runtime_label, backend_label = recommend(
        detect_runtimes(),
        detect_backends(
            detected_gpu_backends={
                backend for gpu in hardware.gpus for backend in gpu.backends
            }
        ),
    )
    gpu = hardware.gpus[0] if hardware.gpus else None
    software = diagnose_gpu_software(
        driver=gpu.driver if gpu is not None else "Unknown")
    report = build_gpu_diagnosis_report(
        hardware=hardware,
        software=software,
        runtime=runtime_label,
        backend=backend_label,
        platform=detect_platform(hardware.operating_system),
    )
    print(format_gpu_diagnosis_report(report))
    if report.diagnosis.status is DiagnosisStatus.MISSING_COMPONENT:
        try:
            save_session(_diagnosis_session(report))
        except OSError as error:
            print(f"Warning: could not persist verification session: {error}")
        else:
            print(
                "Verification session saved. Apply the remediation manually,"
                " then run: python3 -m castlearq.main verify")
    return 0


def print_remediation_verification() -> int:
    """Re-observe the environment and verify the remediation (read-only).

    Loads the persisted session, rebuilds the original diagnosis and plan
    with the pure B5 builder, obtains a fresh state through the existing
    read-only probes, and compares them with the pure B7 verification.
    Nothing is ever executed: neither plan commands nor recipe commands.
    """
    try:
        session = load_session()
    except (SessionError, OSError) as error:
        print(f"Verification session is unusable: {error}")
        print("Run 'python3 -m castlearq.main diagnose' to create a new one.")
        return 2
    if session is None:
        print("No previous diagnosis session found.")
        print("Run 'python3 -m castlearq.main diagnose' first.")
        return 0
    try:
        original = _diagnosis_from_session(session)
    except ValueError as error:
        print(f"Verification session is unusable: {error}")
        print("Run 'python3 -m castlearq.main diagnose' to create a new one.")
        return 2

    plan = build_remediation_plan(original)
    hardware = detect_hardware()
    runtime_label, backend_label = recommend(
        detect_runtimes(),
        detect_backends(
            detected_gpu_backends={
                backend for gpu in hardware.gpus for backend in gpu.backends
            }
        ),
    )
    gpu = hardware.gpus[0] if hardware.gpus else None
    software = diagnose_gpu_software(
        driver=gpu.driver if gpu is not None else "Unknown")
    # The comparison is anchored to the original context; if the environment
    # now recommends a different pair, it is reported as a warning instead of
    # silently changing the reference.
    followup = gpu_diagnosis.diagnose(
        software=software,
        runtime=session.runtime,
        backend=session.backend,
        platform=session.platform,
    )
    extra_warnings: list[str] = []
    current_runtime = _diagnosis_runtime_key(runtime_label)
    if current_runtime != session.runtime:
        extra_warnings.append(
            f"the environment now recommends runtime {current_runtime!r}"
            f" (original: {session.runtime!r})")
    if backend_label.strip().lower() != session.backend:
        extra_warnings.append(
            f"the environment now recommends backend {backend_label!r}"
            f" (original: {session.backend!r})")
    current_platform = detect_platform(hardware.operating_system)
    if current_platform != session.platform:
        extra_warnings.append(
            f"detected platform changed to {current_platform!r}"
            f" (original: {session.platform!r})")
    verification = verify_remediation(original, plan, followup, software)
    print(format_remediation_verification(
        verification, extra_warnings=tuple(extra_warnings)))
    return 0


def _download_status(model_id: str) -> str:
    """Describe whether a logical model currently has a downloadable source.

    Availability comes exclusively from ``downloadable_locator`` so this
    presentation always agrees with the ``download`` command gate. The reason
    text for non-available models is derived from the same static mapping, so
    ``models`` stays offline and never guesses among multiple locators.
    """
    locator = downloadable_locator(model_id)
    if locator is not None:
        source, repository = locator
        return f"available ({source}: {repository})"
    locators = source_repositories_for_logical_model(model_id)
    if len(locators) > 1:
        return "unavailable (multiple sources mapped)"
    if len(locators) == 1:
        return "unavailable (unsupported source)"
    return "not available yet"


def _json_models_payload(hardware, results) -> dict:
    """Project the existing ``models`` result; recompute nothing.

    The catalog assessment belongs to the LEGACY compatibility domain
    (``castlearq.compatibility``: compatible / marginal / incompatible / unknown),
    which is NOT the strict B9.3 evaluation vocabulary. It is therefore
    reported under its own ``legacy_compatibility`` name so the two can
    never be read as the same thing, and its enum travels as ``.value``.

    A ``None`` here always means "not determined" for the memory estimate
    and the recommended quantization, so both use the UNKNOWN structure; a
    missing recommended runtime/backend is a definite "none recommended"
    and stays ``null``.
    """
    known_vram = [
        gpu.vram_available_bytes if gpu.vram_available_bytes is not None
        else gpu.vram_bytes
        for gpu in hardware.gpus
        if gpu.vram_available_bytes is not None or gpu.vram_bytes is not None
    ]
    models = []
    for result in results:
        quantization = result.recommended_quantization
        models.append({
            "model_id": result.model.model_id,
            "name": result.model.name,
            # Availability comes from the same downloadable locator the
            # `download` gate uses, so the two can never disagree.
            "download": _download_status(result.model.model_id),
            "legacy_compatibility": {
                "status": result.status.value,
                "score": result.score,
                "reasons": list(result.reasons),
                "warnings": list(result.warnings),
            },
            "memory": _json_observed(result.estimated_memory_bytes),
            "memory_is_estimate": result.memory_is_estimate,
            "quantization": _json_observed(
                quantization.name if quantization is not None else None
            ),
            "runtime": result.recommended_runtime,
            "backend": result.recommended_backend,
        })
    return {
        "hardware": {
            "ram_bytes": _json_observed(hardware.memory.total_bytes),
            "gpu_count": len(hardware.gpus),
            "vram_bytes_per_gpu": known_vram if known_vram else None,
        },
        "models": models,
    }


def print_models(*, as_json: bool = False) -> None:
    hardware = detect_hardware()
    runtimes = detect_runtimes()
    detected_gpu_backends = {
        backend for gpu in hardware.gpus for backend in gpu.backends
    }
    backends = detect_backends(detected_gpu_backends=detected_gpu_backends)
    results = recommend_models(
        hardware, runtimes, backends, get_catalog(), config=load_config()
    )
    if as_json:
        # Same detection, same catalog, same recommendations: only the
        # representation changes. The per-model warnings stay in the payload,
        # where they belong to that model's assessment.
        _emit_json_envelope(
            "models", 0, _json_models_payload(hardware, results)
        )
        return
    print("CastleArq - Model recommendations")
    print("==========================")
    if not results:
        print("No models available in the catalog.")
        return
    known_vram = [
        gpu.vram_available_gib if gpu.vram_available_bytes is not None
        else gpu.vram_gib
        for gpu in hardware.gpus
        if gpu.vram_available_bytes is not None or gpu.vram_bytes is not None
    ]
    vram_summary = (
        ", ".join(_format_mib(value) for value in known_vram)
        if known_vram
        else "Unknown"
    )
    print(f"\nHardware: {_format_gib(hardware.memory.total_gib)} RAM")
    print(f"  VRAM per GPU: {vram_summary}")
    if len(hardware.gpus) > 1:
        print("  Multi-GPU analysis: not supported")
    for index, result in enumerate(results, 1):
        quantization = result.recommended_quantization
        memory = (
            f"{result.estimated_memory_bytes / (1024**3):.1f} GiB estimated"
            if result.estimated_memory_bytes is not None
            else "Unknown memory"
        )
        print(f"\n{index}. {result.model.name}")
        print(f"  Model ID: {result.model.model_id}")
        print(f"  Download: {_download_status(result.model.model_id)}")
        print(f"  Status: {result.status.value.upper()}")
        print(f"  Score: {result.score}")
        print(f"  Quantization: {quantization.name if quantization else 'Unknown'}")
        print(f"  Memory: {memory}")
        print(f"  Runtime: {result.recommended_runtime or 'None'}")
        print(f"  Backend: {result.recommended_backend or 'None'}")
        for reason in result.reasons:
            print(f"  Reason: {reason}")
        for warning in result.warnings:
            print(f"  Warning: {warning}")


def _format_size(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "Unknown"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KiB"
    if size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MiB"
    return f"{size_bytes / (1024 * 1024 * 1024):.1f} GiB"


# B9.76.3: the commands that accept ``--json`` in this block. The option is
# deliberately not global: every other command keeps argparse's behaviour of
# rejecting it, so the JSON surface grows one MUST command at a time.
_JSON_COMMANDS = (
    "compatibility",
    "validate",
    "list",
    "store",
    "import",
    # B9.76.5: the SHOULD surface. Same envelope, four different domains.
    "models",
    "runtime",
    "detect",
    "plan",
    # B9.87: the search surface exposes the B9.86 catalog/query boundary.
    "search",
    # B9.92: the inspect surface exposes the B9.80 discovery.inspect port.
    "inspect",
)


def _emit_json_envelope(
    command: str,
    exit_code: int,
    payload: dict,
    *,
    error: dict | None = None,
    warnings: tuple[str, ...] = (),
    out=None,
) -> int:
    """Print exactly one ``castlearq.cli`` envelope and return ``exit_code``.

    The command built the payload and decided the exit code; the shared
    ``castlearq.json_output`` layer owns the envelope and the serialization. This
    helper never invents data and never derives an exit code: the code it is
    given is the code the process returns.
    """
    out = out if out is not None else sys.stdout
    envelope = json_output.CliEnvelope(
        command=command,
        exit_code=exit_code,
        payload=payload,
        error=error,
        warnings=warnings,
    )
    print(json_output.dumps(envelope), file=out)
    return exit_code


def _json_quantization(value: str) -> dict:
    """Represent a quantization string as an explicit observation.

    ``ArtifactSpec.quantization`` defaults to the ``"Unknown"`` sentinel, so
    an unobserved quantization becomes the ratified unknown structure and is
    never fabricated from a filename; a real value stays a known observation.
    """
    if value == "Unknown":
        return json_output.unknown("not_observed")
    return json_output.known(value)


def _json_observed(value) -> dict:
    """Represent an optional observed value without inventing a sentinel.

    ``None`` here means "this property exists in the domain model but was
    not observed on this machine" (an absent runtime version, an unprobed
    capability). It is reported as the ratified UNKNOWN structure, never as
    the string ``"Unknown"`` and never as a bare ``null``. A ``None`` that
    means "definitely absent" (no GPU detected, no runtime recommended) is
    NOT routed here: it stays ``null``.
    """
    if value is None:
        return json_output.unknown("not_observed")
    return json_output.known(value)


def _json_observed_text(value) -> dict:
    """Represent a text field whose domain default is the ``"Unknown"`` sentinel.

    ``CPUInfo.model``/``architecture``, ``GPUInfo.name``/``vendor``/``driver``
    and the snapshot's system strings all default to the literal ``"Unknown"``
    when the detector could not read them. That sentinel is a display value,
    not data: it becomes the ratified UNKNOWN structure here, so no
    ``"Unknown"`` datum ever reaches the JSON surface.
    """
    if value is None or value == "Unknown":
        return json_output.unknown("not_observed")
    return json_output.known(value)


def _json_artifact(artifact: ArtifactSpec | None) -> dict | None:
    """Project the artifact identity already present on ``ArtifactSpec``.

    Only existing fields are exposed. The declared integrity digest
    (``sha256``) and the computed content identity (``content_id``) stay two
    separate keys: neither is ever presented as the other.
    """
    if artifact is None:
        return None
    return {
        "model_id": artifact.model_id,
        "filename": artifact.filename,
        "quantization": _json_quantization(artifact.quantization),
        "size_bytes": artifact.size_bytes,
        "sha256": artifact.sha256,
        "content_id": artifact.content_id,
    }


def _json_validation_payload(
    *,
    artifact: ArtifactSpec,
    safety: CheckStatus,
    size: CheckStatus,
    integrity: CheckStatus,
    state: ArtifactState | None,
    problem: str | None = None,
) -> dict:
    """Build the ``validate --json`` payload from evidence already derived.

    The three P1.2 dimensions are reported as check statuses (enums through
    the shared serializer). The declared size and the declared SHA-256 are
    separate properties: an absent declaration stays explicitly UNKNOWN with
    its architecture-backed reason instead of collapsing into ``null``, and
    a present declaration stays a known value even when a different check
    failed before it could run.
    """
    declared_size = (
        json_output.unknown("no_size_declared")
        if artifact.size_bytes is None
        else json_output.known(artifact.size_bytes)
    )
    declared_sha256 = (
        json_output.unknown("no_checksum_declared")
        if artifact.sha256 is None
        else json_output.known(artifact.sha256)
    )
    return {
        "artifact": _json_artifact(artifact),
        "state": state,
        "checks": {
            "safety": safety,
            "size": size,
            "integrity": integrity,
        },
        "declared_size": declared_size,
        "declared_sha256": declared_sha256,
        "problem": problem,
    }


def _group_local_artifacts(
    entries: list[StoredArtifact],
) -> tuple[list[tuple[str, list[StoredArtifact]]], list[StoredArtifact]]:
    """Group stored artifacts by model and order them as ``list`` shows them.

    Shared by the human and the JSON paths so the two surfaces can never
    drift in selection or ordering: models sorted by id, artifacts sorted by
    filename, invalid manifests last, sorted by manifest path.
    """
    grouped: dict[str, list[StoredArtifact]] = {}
    invalid_entries: list[StoredArtifact] = []
    for entry in entries:
        if entry.artifact is None:
            invalid_entries.append(entry)
            continue
        grouped.setdefault(entry.artifact.model_id, []).append(entry)
    ordered = [
        (
            model_id,
            sorted(grouped[model_id], key=lambda e: e.artifact.filename),  # type: ignore[union-attr]
        )
        for model_id in sorted(grouped.keys())
    ]
    invalid_entries.sort(key=lambda e: str(e.manifest_path))
    return ordered, invalid_entries


def print_local_models(model_store: ModelStore | None = None) -> None:
    """List the artifacts of the model store selected for this invocation.

    ``model_store`` is the store B9.74 resolved for the invocation (from
    ``--model-store``); when it is omitted the command resolves the store
    itself through the same single resolution function, so both paths name the
    same root.
    """
    print("CastleArq - Local models")
    print("==========================")
    store = model_store or ModelStore()
    entries = store.list_artifacts()
    if not entries:
        print("No local model artifacts found.")
        return

    # Group valid artifacts by logical model_id; ordering shared with the
    # B9.76.3 JSON path so both surfaces show exactly the same artifacts.
    ordered, invalid_entries = _group_local_artifacts(entries)

    for model_id, artifacts in ordered:
        print(f"\n{model_id}")
        for entry in artifacts:
            artifact = entry.artifact
            assert artifact is not None
            size = _format_size(artifact.size_bytes)
            status_str = entry.state.value.upper()
            print(f"  - filename: {artifact.filename}")
            print(f"    quantization: {artifact.quantization}")
            print(f"    size: {size}")
            print(f"    status: {status_str}")
            if entry.message:
                print(f"    problem: {entry.message}")

    if invalid_entries:
        print("\nInvalid artifacts:")
        for entry in invalid_entries:
            print(f"  - {entry.manifest_path} ({entry.message or 'invalid manifest'})")


def list_command(
    model_store: ModelStore | None = None,
    *,
    out=None,
) -> int:
    """Emit the ``list --json`` document (B9.76.3).

    Read-only: the same store selection, the same artifacts and the same
    ordering as :func:`print_local_models`, only the representation changes.
    Exit ``0`` exactly like the human path, which returns ``None`` (success).
    """
    out = out if out is not None else sys.stdout
    store = model_store or ModelStore()
    ordered, invalid_entries = _group_local_artifacts(store.list_artifacts())
    artifacts: list[dict] = []
    for model_id, entries in ordered:
        for entry in entries:
            artifact = entry.artifact
            assert artifact is not None
            artifacts.append(
                {
                    "model_id": model_id,
                    "filename": artifact.filename,
                    "format": artifact.format,
                    "backend": artifact.backend,
                    "quantization": _json_quantization(artifact.quantization),
                    "size_bytes": artifact.size_bytes,
                    "status": entry.state,
                    "problem": entry.message,
                }
            )
    payload = {
        "artifacts": artifacts,
        "invalid_artifacts": [
            {
                "path": str(entry.manifest_path),
                "problem": entry.message or "invalid manifest",
            }
            for entry in invalid_entries
        ],
    }
    return _emit_json_envelope("list", 0, payload, out=out)


def _json_import_payload(result) -> dict:
    """Project one import result into the ``import --json`` payload.

    Mirrors what the human report already states, and adds nothing: the
    observed GGUF evidence, the managed location, the computed content
    identity, and the three properties an imported artifact provably does
    NOT have.

    Two separations are load-bearing and are preserved verbatim (B9.67):

    * ``content_id`` is the *computed* identity of the bytes that were
      imported. It is never an integrity declaration: the importer
      deliberately leaves ``ArtifactSpec.sha256`` unset, so ``integrity``
      stays UNKNOWN (``not_declared``) even though a content identity
      exists. The digest is never copied into ``sha256``.
    * The sanitized label is addressing and presentation, not a logical
      identity. Nothing read here establishes which model the file is, so
      ``logical_identity`` stays UNKNOWN (``no_catalog_evidence``) and no
      model id is ever synthesized from the label, the filename, the
      architecture or the content id.
    """
    artifact = result.artifact
    return {
        "status": result.status.value,
        "label": result.sanitized_label,
        "content_id": result.content_id,
        "format": (
            json_output.known(artifact.format)
            if artifact is not None
            else json_output.unknown("not_observed")
        ),
        "architecture": (
            json_output.known(result.architecture)
            if result.architecture
            else json_output.unknown("not_observed")
        ),
        "storage": {
            "path": (
                str(result.destination)
                if result.destination is not None
                else None
            ),
            "filename": result.filename,
        },
        "logical_identity": json_output.unknown("no_catalog_evidence"),
        "integrity": (
            json_output.known(artifact.sha256)
            if artifact is not None and artifact.sha256 is not None
            else json_output.unknown("not_declared")
        ),
        "memory_estimate": json_output.unknown("not_observed"),
    }


def import_command(
    path: str | None,
    *,
    label: str | None = None,
    model_store: ModelStore | None = None,
    as_json: bool = False,
) -> int:
    """Import a local GGUF file into the managed model store (B9.67).

    This is a presentation layer only. Every decision -- source validation,
    GGUF validation, content digest, label sanitization, duplicate detection,
    atomic publication and manifest registration -- belongs to
    ``LocalArtifactImporter``. The CLI deliberately computes no hash, copies
    no file and builds no ``ArtifactSpec``, so there is exactly one place
    where import policy can live.

    Nothing is resolved or executed here: importing makes an artifact
    available, and the user runs it later through the existing commands.
    """
    if not path:
        usage = (
            "Usage: python3 -m castlearq.main import <path-to-gguf> [--label LABEL]"
        )
        if as_json:
            # The human usage line goes to stdout, which JSON mode must keep
            # pure, so it moves to stderr next to the structured envelope.
            print(usage, file=sys.stderr)
            return _emit_json_envelope(
                "import",
                2,
                {},
                error=json_output.error("usage_error", usage),
            )
        print(usage)
        return 2
    # `LocalArtifactImporter` inspects the path itself. Expanding `~` here is
    # shell convenience, not validation: no sanitizer is duplicated. The store
    # is the one B9.74 resolved for this invocation, so an import lands in the
    # selected store and nowhere else.
    importer = LocalArtifactImporter(
        model_store if model_store is not None else ModelStore()
    )
    result = importer.import_artifact(Path(path).expanduser(), label=label)

    if result.status is ImportStatus.FAILED:
        if as_json:
            # A failed import is a domain outcome with an existing reason, not
            # a crash: exit 1 stays, the reason becomes the envelope error and
            # the store is still untouched.
            return _emit_json_envelope(
                "import",
                1,
                {},
                error=json_output.error(
                    "import_error", result.error or "unknown failure"
                ),
                warnings=result.warnings,
            )
        print("CastleArq - Local artifact import")
        print("==========================")
        print("  Status: FAILED")
        print(f"  Reason: {result.error or 'unknown failure'}")
        print("  Nothing was imported; the model store is unchanged.")
        return 1

    if as_json:
        return _emit_json_envelope(
            "import",
            0,
            _json_import_payload(result),
            warnings=result.warnings,
        )

    reused = result.status is ImportStatus.REUSED
    print("CastleArq - Local artifact import")
    print("==========================")
    print(f"  Status: {result.status.value.upper()}")
    if reused:
        print("  The model store already managed this exact content; the")
        print("  existing copy was kept and no second copy was created.")
    print(f"  Label: {result.sanitized_label}")
    # The content digest is the artifact's *physical* identity. It is shown
    # apart from the logical identity below so the two are never confused.
    print(f"  Content ID: {result.content_id}")
    print(f"  Format: {result.artifact.format if result.artifact else 'Unknown'}")
    print(f"  Architecture: {result.architecture or 'Unknown'}")
    print(f"  Storage: {result.destination}")
    print("  Logical identity: UNKNOWN")
    print("  Integrity declaration: UNKNOWN")
    print("  Memory estimate: UNKNOWN")
    for warning in result.warnings:
        print(f"  Warning: {warning}")
    return 0


def import_openvino_command(
    source: str | None,
    model_id: str | None,
    *,
    precision: str = "INT4",
    revision: str | None = None,
    model_store: ModelStore | None = None,
    as_json: bool = False,
) -> int:
    """Import a local OpenVINO IR directory into the managed model store.

    Presentation layer only. Every decision -- source validation, bundle
    structure, auxiliary checksums, manifest registration -- belongs to
    ``OpenVINOImportService``. The CLI computes no hash, copies no file and
    builds no ``ArtifactSpec``.

    Nothing is resolved or executed here: importing makes an artifact
    available, and the user runs it later through the existing commands.
    """
    if not source:
        usage = (
            "Usage: python3 -m castlearq.main import-openvino "
            "<source-dir> <model-id> [--precision PRECISION] [--revision REVISION]"
        )
        if as_json:
            print(usage, file=sys.stderr)
            return _emit_json_envelope(
                "import-openvino",
                2,
                {},
                error=json_output.error("usage_error", usage),
            )
        print(usage)
        return 2
    if not model_id or not model_id.strip():
        usage = "import-openvino requires a non-empty <model-id>"
        if as_json:
            print(usage, file=sys.stderr)
            return _emit_json_envelope(
                "import-openvino",
                2,
                {},
                error=json_output.error("usage_error", usage),
            )
        print(usage)
        return 2

    service = OpenVINOImportService(
        model_store if model_store is not None else ModelStore()
    )
    result = service.import_directory(
        Path(source).expanduser(),
        model_id,
        precision=precision,
        revision=revision,
    )

    if not result.success:
        if as_json:
            return _emit_json_envelope(
                "import-openvino",
                1,
                {},
                error=json_output.error("import_error", result.message or "unknown failure"),
            )
        print("CastleArq - OpenVINO artifact import")
        print("==========================")
        print("  Status: FAILED")
        print(f"  Reason: {result.message or 'unknown failure'}")
        print("  Nothing was imported; the model store is unchanged.")
        return 1

    if as_json:
        artifact = result.artifact
        return _emit_json_envelope(
            "import-openvino",
            0,
            {
                "status": "success",
                "message": result.message,
                "artifact": {
                    "model_id": artifact.model_id if artifact else None,
                    "filename": artifact.filename if artifact else None,
                    "format": artifact.format if artifact else None,
                    "backend": artifact.backend if artifact else None,
                    "quantization": artifact.quantization if artifact else None,
                    "content_id": artifact.content_id if artifact else None,
                },
                "storage": {
                    "path": str(result.manifest_path.parent) if result.manifest_path else None,
                    "manifest": str(result.manifest_path) if result.manifest_path else None,
                },
            },
        )

    print("CastleArq - OpenVINO artifact import")
    print("==========================")
    print("  Status: SUCCESS")
    print(f"  Message: {result.message}")
    artifact = result.artifact
    if artifact is not None:
        print(f"  Model ID: {artifact.model_id}")
        print(f"  Filename: {artifact.filename}")
        print(f"  Format: {artifact.format}")
        print(f"  Backend: {artifact.backend}")
        print(f"  Quantization: {artifact.quantization}")
        print(f"  Content ID: {artifact.content_id}")
    if result.manifest_path is not None:
        print(f"  Manifest: {result.manifest_path}")
    return 0


def print_source(provider: str | None, repository: str | None) -> int:
    if provider != "huggingface" or not repository:
        print("Usage: python3 -m castlearq.main source huggingface <repository>")
        return 2
    try:
        artifacts = HuggingFaceSource().discover_artifacts(repository)
    except SourceError as error:
        print(f"Source error: {error}")
        return 1
    print(f"CastleArq - Hugging Face metadata: {repository}")
    print("==========================")
    if not artifacts:
        print("No GGUF artifacts found.")
        return 0

    catalog_ids = _catalog_model_ids()
    model_ids = sorted({artifact.model_id for artifact in artifacts})
    for model_id in model_ids:
        status = "in catalog" if model_id in catalog_ids else "not in catalog"
        print(f"\n  Model: {model_id}")
        print(f"    Catalog: {status}")
    if model_ids and model_ids[0] not in catalog_ids:
        print(
            "\n  Warning: the logical model ID above is not in the local catalog;"
            " run/chat will not resolve it until it is added."
        )

    for artifact in artifacts:
        print(f"\n  {artifact.filename}")
        print(f"    Format: {artifact.format}")
        print(f"    Quantization: {artifact.quantization}")
        print(f"    Size: {artifact.size_bytes if artifact.size_bytes is not None else 'Unknown'}")
        print(f"    SHA-256: {artifact.sha256 or 'Unknown'}")
        print(f"    URL: {artifact.download_url}")
        print(f"    Artifact ID: {artifact.artifact_id}")
    return 0


# B9.87: the first production caller of the B9.86 application catalog/query
# boundary. This function is a CLI adapter only: it holds no discovery logic,
# constructs no provider (the composition root does), and interprets nothing it
# is given. Query, limit and cursor are forwarded unchanged; candidates and the
# opaque next_cursor are presented exactly as the application boundary returned
# them. No ranking, no recommendation, no compatibility judgement.


def _search_candidates_payload(candidates) -> list[dict]:
    """Project B9.86 ``ModelCandidate`` objects for the JSON envelope.

    Field-for-field pass-through of the L1 remote metadata the discovery domain
    already declares. Nothing is added, renamed, derived, normalized or
    reinterpreted, and no field is omitted.
    """
    return [
        {
            "provider_id": candidate.provider_id,
            "repository": candidate.repository,
            "display_name": candidate.display_name,
            "author": candidate.author,
            "description": candidate.description,
            "tags": list(candidate.tags),
            "declared_architecture": candidate.declared_architecture,
            "has_gguf": candidate.has_gguf,
        }
        for candidate in candidates
    ]


def search_command(
    query: str | None,
    *,
    limit: int | None = None,
    cursor: str | None = None,
    as_json: bool = False,
    out=None,
    err=None,
    service=None,
) -> int:
    """Query the configured model discovery/catalog capability.

    B9.87. The single production caller of
    :meth:`castlearq.catalog_query_service.ModelCatalogQueryService.query`.
    The service is composed through
    :func:`castlearq.application_wiring.compose_catalog_query_service`, so this
    command never imports or instantiates a discovery provider.

    ``limit`` is forwarded to the application boundary, which owns no bound of
    its own; when omitted the boundary's own default applies. ``cursor`` is an
    opaque value produced by a previous call and is forwarded verbatim: it is
    never decoded, validated, rebuilt or persisted here.

    Returns 0 on a completed query — including a completed query that returned
    no candidates — and 1 when the application boundary reports a failure.
    """
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    if not query:
        usage = "Usage: castlearq search <query>"
        if as_json:
            return _emit_json_envelope(
                "search", 2, {}, error=json_output.error("usage_error", usage)
            )
        print(usage, file=err)
        return 2

    catalog_query = (
        service if service is not None else compose_catalog_query_service()
    )
    # Forwarded only when the user supplied one: the application boundary owns
    # its own default and the provider owns the bound, so passing ``None``
    # through would replace a declared default with an invalid value.
    query_kwargs = {}
    if limit is not None:
        query_kwargs["limit"] = limit
    try:
        outcome = catalog_query.query(query, **query_kwargs, cursor=cursor)
    except CatalogQueryError as error:
        kind = f"search_{error.category.value}"
        if as_json:
            return _emit_json_envelope(
                "search",
                1,
                {"query": query},
                error=json_output.error(kind, error.message),
            )
        print(f"Search error: {error.message}", file=err)
        return 1

    payload = {
        "query": query,
        "candidates": _search_candidates_payload(outcome.candidates),
        "next_cursor": outcome.next_cursor,
    }
    if as_json:
        return _emit_json_envelope("search", 0, payload)

    print(f"CastleArq - Model discovery search: {query}", file=out)
    print("=" * 43, file=out)
    if not outcome.candidates:
        print("No candidates found.", file=out)
    for candidate in outcome.candidates:
        print(f"\n  {candidate.repository}", file=out)
        print(f"    Provider: {candidate.provider_id}", file=out)
        if candidate.display_name is not None:
            print(f"    Name: {candidate.display_name}", file=out)
        if candidate.author is not None:
            print(f"    Author: {candidate.author}", file=out)
        if candidate.declared_architecture is not None:
            print(f"    Architecture: {candidate.declared_architecture}", file=out)
        print(f"    GGUF: {'yes' if candidate.has_gguf else 'no'}", file=out)
        if candidate.tags:
            print(f"    Tags: {', '.join(candidate.tags)}", file=out)
        if candidate.description is not None:
            print(f"    Description: {candidate.description}", file=out)
    print("", file=out)
    if outcome.next_cursor is not None:
        print(f"  Next cursor: {outcome.next_cursor}", file=out)
    else:
        print("  Next cursor: none", file=out)
    return 0
# B9.92: the read-only inspection half of the CLI discovery-to-acquisition
# product flow. ``castlearq inspect <repository>`` is a presentation adapter
# only. It reaches the existing B9.80 ``ModelDiscovery.inspect(repository)``
# port, receives the provider's own ``ModelVariant``/``DiscoveredArtifact``
# tuples, and presents them unchanged.
#
# What this adapter deliberately does NOT do:
#   * it is identity-free -- the repository is a discovery locator, not a
#     logical model identity, and nothing here touches ``model_identity.py``;
#   * it performs no acquisition -- no ArtifactSpec, no URL construction, no
#     DownloadPlanner, no Downloader, no ModelAcquisitionService;
#   * it adds no revision semantics -- the declared revision is displayed as
#     the provider declared it. B9.90 remains the only locator authority.
#
# Selection stays with B9.84 and acquisition stays with B9.85: after reading
# the variants here, the user passes the existing ``--quantization`` /
# ``--filename`` inputs to the existing ``download`` command.


def _compose_inspection_discovery() -> ModelDiscovery:
    """Return the discovery collaborator the CLI already composes.

    B9.92 introduces no new composition function and no second provider
    construction path. The B9.86 composition root already builds exactly one
    ``ModelDiscovery`` for the catalog/query use case, and the inspection
    command reuses that same collaborator, so a single provider implementation
    and a single injection mechanism remain in the CLI.
    """
    return compose_catalog_query_service().discovery_provider


def _inspect_variants_payload(variants) -> list[dict]:
    """Project discovered variants and artifacts for the JSON envelope.

    Field-for-field pass-through of the declared remote metadata the B9.80
    domain already carries. Variant grouping and artifact order are the
    provider's, reproduced verbatim: nothing is regrouped, re-sorted,
    normalized, promoted from DECLARED to verified, or invented. A ``None``
    declared value becomes the shared UNKNOWN structure rather than a default.
    """
    return [
        {
            "declared_quantization": variant.declared_quantization,
            "artifacts": [
                {
                    "filename": artifact.filename,
                    "format": artifact.format,
                    "declared_quantization": artifact.declared_quantization,
                    "declared_size": _json_observed(artifact.declared_size),
                    "declared_sha256": _json_observed(artifact.declared_sha256),
                    "revision": _json_observed(artifact.revision),
                }
                for artifact in variant.artifacts
            ],
        }
        for variant in variants
    ]


def inspect_command(
    repository: str | None,
    *,
    filename: str | None = None,
    as_json: bool = False,
    out=None,
    err=None,
    discovery=None,
) -> int:
    """Inspect one remote repository through the existing discovery port.

    B9.92. Read-only: it performs one ``ModelDiscovery.inspect(repository)``
    round-trip and prints what the provider declared. It downloads nothing and
    changes no state.

    Exit codes follow the established CLI convention:

    * ``0`` -- the inspection completed, **including** a completed inspection
      that found no variants/artifacts (a repository with no GGUF artifacts is
      an empty result, not a failure);
    * ``1`` -- the discovery boundary reported an operational failure;
    * ``2`` -- usage error (no repository was supplied).
    """
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    if not repository:
        usage = "Usage: castlearq inspect <repository>"
        if as_json:
            return _emit_json_envelope(
                "inspect", 2, {}, error=json_output.error("usage_error", usage)
            )
        print(usage, file=err)
        return 2

    provider = (
        discovery if discovery is not None else _compose_inspection_discovery()
    )
    try:
        variants = tuple(provider.inspect(repository))
        if filename is not None:
            return _inspect_selected(repository, variants, filename, as_json=as_json, out=out)
    except (DiscoveryError, DiscoveredSelectionError) as error:
        if as_json:
            return _emit_json_envelope(
                "inspect",
                1,
                {"repository": repository},
                error=json_output.error("inspect_discovery_failed", str(error)),
                out=out if filename is not None else None,
            )
        print(f"Inspect error: {error}", file=err)
        return 1

    if as_json:
        return _emit_json_envelope(
            "inspect",
            0,
            {
                "repository": repository,
                "variants": _inspect_variants_payload(variants),
            },
        )

    print(f"CastleArq - Model inspection: {repository}", file=out)
    print("=" * 43, file=out)
    if not variants:
        print("No GGUF artifacts found.", file=out)
        return 0
    for variant in variants:
        print(
            f"\n  Variant: {variant.declared_quantization}",
            file=out,
        )
        for artifact in variant.artifacts:
            print(f"\n    {artifact.filename}", file=out)
            print(f"      Format: {artifact.format}", file=out)
            print(
                "      Quantization: "
                f"{artifact.declared_quantization}",
                file=out,
            )
            size = (
                artifact.declared_size
                if artifact.declared_size is not None
                else "Unknown"
            )
            print(f"      Declared size: {size}", file=out)
            print(
                f"      Declared SHA-256: {artifact.declared_sha256 or 'Unknown'}",
                file=out,
            )
            print(f"      Revision: {artifact.revision or 'Unknown'}", file=out)
    print("", file=out)
    return 0


def _inspect_selected(repository, variants, filename, *, as_json, out) -> int:
    artifacts, candidate = select_preview(variants, filename)
    artifact = artifacts[0]
    payload = preview_selection(artifacts, candidate, hardware_provider=detect_hardware)
    compatibility = payload["compatibility_estimate"]
    size = artifact.declared_size
    ram = compatibility["installed_ram_bytes"]
    screen = compatibility["weights_screen"]
    license_id = payload["license"].get("value")
    if as_json:
        return _emit_json_envelope("inspect", 0, payload, out=out)

    print(f"Repository: {repository} ({artifact.source})", file=out)
    print(f"License: {license_id or 'Unknown'}", file=out)
    print(f"Revision: {artifact.revision or 'Unknown'}", file=out)
    print(f"File: {artifact.filename} ({artifact.format}, {artifact.declared_quantization})", file=out)
    required = payload["required_disk_bytes"].get("value", "Unknown")
    print(f"Declared entry size: {size if size is not None else 'Unknown'} / required disk bytes: {required}", file=out)
    for sibling in artifacts[1:]:
        print(f"  Fragment: {sibling.filename} ({sibling.declared_size} bytes)", file=out)
    print(f"Declared SHA-256: {artifact.declared_sha256 or 'Unknown'}", file=out)
    print(f"Compatibility: insufficient evidence before local evaluation (CPU weights: {screen})", file=out)
    if ram is not None:
        print(f"Installed RAM: {ram} bytes", file=out)
    for note in compatibility["assumptions"] + compatibility["limitations"]:
        print(f"  {note}", file=out)
    return 0


def _json_plan_payload(artifact, plan) -> dict:
    """Project the existing ``plan`` result; the planner is untouched.

    A ``None`` destination, required size or available disk space means the
    offline planner could not determine it -- the human report says
    ``Unknown`` -- so each becomes the ratified UNKNOWN structure. A BLOCKED
    plan is a plan *status*, not an operational error: it stays in the
    payload with a null error, and UNKNOWN is never turned into a failure.
    """
    return {
        "artifact": {
            "model_id": artifact.model_id,
            "source": artifact.source,
            "repository": artifact.repository,
            "filename": artifact.filename,
            "format": artifact.format,
            "quantization": _json_quantization(artifact.quantization),
            "download_url": artifact.download_url,
        },
        "plan": {
            "status": plan.status.value,
            "destination": _json_observed(
                str(plan.destination) if plan.destination is not None else None
            ),
            "required_bytes": _json_observed(plan.required_bytes),
            "available_bytes": _json_observed(plan.available_bytes),
            "existing": plan.existing,
            "reasons": list(plan.reasons),
        },
    }


def print_plan(
    repository: str | None,
    filename: str | None,
    model_store: ModelStore | None = None,
    *,
    as_json: bool = False,
) -> int:
    if not repository or not filename:
        usage = "Usage: python3 -m castlearq.main plan <repository> <filename>"
        if as_json:
            print(usage, file=sys.stderr)
            return _emit_json_envelope(
                "plan", 2, {}, error=json_output.error("usage_error", usage)
            )
        print(usage)
        return 2
    model_id = logical_model_id("huggingface", repository)
    if model_id is None:
        message = (
            f"repository is not mapped to a catalog model: {repository}"
        )
        if as_json:
            # The reason travels in the envelope; stdout stays a single
            # document, so the human line is not printed in this mode.
            return _emit_json_envelope(
                "plan", 1, {}, error=json_output.error("plan_error", message)
            )
        print(f"Plan error: {message}")
        return 1
    try:
        download_url = _download_url(repository, filename)
    except SourceError as error:
        if as_json:
            return _emit_json_envelope(
                "plan", 1, {}, error=json_output.error("plan_error", str(error))
            )
        print(f"Plan error: {error}")
        return 1
    artifact = ArtifactSpec(
        model_id=model_id,
        source="huggingface",
        repository=repository,
        filename=filename,
        format="GGUF",
        quantization=detect_quantization(filename),
        download_url=download_url,
    )
    plan = DownloadPlanner(model_store=model_store).plan(artifact)
    if as_json:
        return _emit_json_envelope(
            "plan",
            0 if plan.status != DownloadPlanStatus.BLOCKED else 1,
            _json_plan_payload(artifact, plan),
        )
    print("CastleArq - Offline download plan")
    print("==========================")
    print(f"  Model: {artifact.model_id}")
    print(f"  Repository: {artifact.repository}")
    print(f"  Filename: {artifact.filename}")
    print(f"  Format: {artifact.format}")
    print(f"  Quantization: {artifact.quantization}")
    print(f"  Status: {plan.status.value.upper()}")
    print(f"  Destination: {plan.destination or 'Unknown'}")
    print(f"  Size: {plan.required_bytes if plan.required_bytes is not None else 'Unknown'}")
    print(
        f"  Available disk: "
        f"{plan.available_bytes if plan.available_bytes is not None else 'Unknown'}"
    )
    print(f"  Existing: {'yes' if plan.existing else 'no'}")
    print(f"  Reasons: {', '.join(plan.reasons) if plan.reasons else 'none'}")
    print("  Network: offline; metadata discovery is not performed")
    return 0 if plan.status != DownloadPlanStatus.BLOCKED else 1


def run_download(
    model_id: str | None,
    *,
    quantization: str | None = None,
    filename: str | None = None,
    source_factory=None,
    planner_factory=None,
    downloader_factory=None,
    model_store: ModelStore | None = None,
    out=None,
    err=None,
    service: "ModelAcquisitionService | None" = None,
) -> int:
    """Download exactly one explicit artifact for a logical model ID.

    Since B9.85 this function is a CLI adapter only and holds no business
    orchestration. Discovery, deterministic selection, acquisition mapping,
    identity resolution, planning, transfer and manifest registration are
    performed by :class:`ModelAcquisitionService`, which this command composes
    through :func:`castlearq.application_wiring.compose_acquisition_service`.
    The service composes the B9.80-B9.84 chain: B9.80/B9.81 discovery, then
    B9.84 deterministic selection, then B9.82 acquisition mapping, then
    planning, transfer and B9.40 registration.

    CLI responsibility (unchanged): argument validation, presentation of the
    :class:`AcquisitionOutcome`, and the exit status.

    Discovered-repository form (compatible extension): the positional accepts
    either a logical model ID (form above) OR a Hugging Face repository
    locator in ``owner/name`` form. The two forms are unambiguous because no
    logical model ID contains ``/``. With a repository, the CLI resolves the
    logical identity through the existing admitted authority (curated first,
    deterministic derivation on a curated miss) and explicitly registers it
    in the existing identity-admission and acquisition-binding registries --
    both fail-closed and idempotent -- via
    :func:`castlearq.admitted_commands.ensure_discovered_repository`, then
    delegates to the exact same service flow. The curated static catalog is
    never edited and the acquisition service itself never creates bindings.

    Selection policy (explicit, no guessing), now enforced by the application
    boundary:
    - the logical ID must resolve to exactly one (source, repository)
      via :mod:`castlearq.model_identity`;
    - deterministic selection selects exactly one discovered artifact, or fails
      with an ambiguity that this command presents to the user;
    - ``DownloadPlanner.plan`` then owns all destination/state/space
      validation and the ``Downloader`` performs the transfer.

    Registration policy (B9.40), now performed by the application boundary: a
    successful transfer is not the end of the
    flow. The orchestrator persists the artifact manifest through
    :meth:`ModelStore.save_manifest` so the artifact becomes discoverable and
    resolvable by the store and the resolver. Persistence happens only after
    ``DownloadResult.success``; the ``Downloader`` itself never persists
    manifests and its transfer contract is unchanged. If the manifest cannot
    be persisted, the download is *not* reported as a complete success: an
    explicit error is printed and the command fails.
    """
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    if not model_id:
        print(
            "Usage: python3 -m castlearq.main download <model-id> | <owner/name>",
            file=err,
        )
        return 2

    acquisition_target = model_id
    resolved_repository: str | None = None
    if "/" in model_id:
        # Discovered-repository form. No logical model ID contains "/", so
        # the two forms are unambiguous. Identity resolution and the explicit
        # registry writes happen HERE, on the owner's request naming this
        # exact repository; the acquisition service below is unchanged and
        # never creates bindings itself.
        from .acquisition_resolution import AcquisitionBindingError
        from .admitted_commands import ensure_discovered_repository
        from .identity_admission import IdentityAdmissionError

        try:
            acquisition_target = ensure_discovered_repository(
                "huggingface", model_id
            )
        except (ValueError, IdentityAdmissionError, AcquisitionBindingError) as error:
            print(f"Download error: {error}", file=err)
            return 1
        # The repository named by the owner is the authoritative locator for
        # this invocation: it resolved to acquisition_target through the
        # admitted authority above. It is passed verbatim to presentation so
        # the final outcome stays traceable without reconstructing a
        # repository from the model id.
        resolved_repository = model_id
        print(f"Repository: {model_id}", file=out)
        print(f"Resolved model: {acquisition_target}", file=out)

    acquisition = service if service is not None else _compose_acquisition(
        source_factory=source_factory,
        planner_factory=planner_factory,
        downloader_factory=downloader_factory,
        model_store=model_store,
    )

    try:
        outcome = acquisition.acquire(
            acquisition_target,
            quantization=quantization,
            filename=filename,
        )
    except AcquisitionError as error:
        _present_acquisition_candidates(error, out=out)
        print(f"Download error: {error}", file=err)
        return 1

    return _present_acquisition_outcome(
        outcome, out=out, err=err, repository=resolved_repository
    )


def download_pinned_command(
    repository: str, filename: str, revision: str, *, model_store=None,
    as_json: bool = False,
) -> int:
    from .acquisition_resolution import AcquisitionBindingError
    from .identity_admission import IdentityAdmissionError

    revision = revision.lower()
    payload = {
        "provider": "huggingface",
        "repository": repository,
        "filename": filename,
        "revision": revision,
    }
    try:
        outcome = acquire_selected(
            _compose_acquisition(model_store=model_store),
            ArtifactSelection(repository, filename, revision),
        )
    except (AcquisitionError, ValueError, IdentityAdmissionError, AcquisitionBindingError) as error:
        if as_json:
            return _emit_json_envelope(
                "download", 1, payload, error=json_output.error("acquisition_failed", str(error))
            )
        print(f"Download error: {error}", file=sys.stderr)
        return 1

    if as_json:
        payload.update(
            status=outcome.status.value,
            model_id=outcome.model_id,
            artifact_id=outcome.artifact_id,
            content_id=outcome.content_id,
            **({"package_content_id": outcome.package_content_id} if outcome.package_content_id else {}),
            size_bytes=outcome.size_bytes,
            manifest_path=outcome.manifest_path,
            bytes_downloaded=outcome.bytes_downloaded,
            source_checksum=(
                "verified" if outcome.verified else "unknown" if outcome.succeeded else "unverified"
            ),
        )
        error = None if outcome.succeeded else json_output.error(
            outcome.failure_status or "acquisition_failed",
            outcome.message or "; ".join(outcome.reasons) or "Acquisition failed",
        )
        return _emit_json_envelope("download", 0 if outcome.succeeded else 1, payload, error=error)

    code = _present_acquisition_outcome(outcome, out=sys.stdout, err=sys.stderr, repository=repository)
    if outcome.succeeded:
        print(f"Revision: {revision}")
        print(f"Content ID: {outcome.content_id}")
        print(f"Source SHA-256: {'verified' if outcome.verified else 'unknown (no declaration)'}")
    return code


def _compose_acquisition(
    *,
    source_factory=None,
    planner_factory=None,
    downloader_factory=None,
    model_store: ModelStore | None = None,
) -> ModelAcquisitionService:
    """Build one acquisition service through the application composition root.

    B9.85: the CLI performs no orchestration and constructs no collaborators of
    its own. ``source_factory`` is the legacy test seam; when supplied it yields
    the discovery collaborator, which keeps the existing injection points
    working without reintroducing legacy discovery into this command.
    """
    discovery_provider = None
    if source_factory is not None:
        discovery_provider = _as_discovery_provider(source_factory())

    return compose_acquisition_service(
        discovery_provider=discovery_provider,
        model_store=model_store,
        planner_factory=planner_factory,
        downloader_factory=downloader_factory,
    )


def _as_discovery_provider(candidate):
    """Accept either a B9.81 discovery provider or a legacy source object.

    A genuine B9.81 provider implements the B9.80 port and is used directly.
    A legacy ``ModelSource`` implements only ``discover_artifacts`` and is
    adapted through a thin shim over the B9.80 port, so the existing
    ``source_factory`` test seam keeps working while this command runs the
    B9.80-B9.84 chain. ``ModelSource`` itself is untouched.
    """
    if isinstance(candidate, ModelDiscovery):
        return candidate
    if hasattr(candidate, "discover_artifacts"):
        return _LegacySourceDiscoveryAdapter(candidate)
    return candidate


class _LegacySourceDiscoveryAdapter:
    """Expose a legacy ``ModelSource`` through the B9.80 discovery port.

    This is a compatibility shim for the existing ``source_factory`` test seam
    only. It never retires or deprecates ``ModelSource``: the legacy
    architecture stays operational and untouched.
    """

    def __init__(self, source) -> None:
        self._source = source

    def inspect(self, repository: str):
        """Return B9.80 variants derived from the legacy declared artifacts."""
        from .discovery import (
            DiscoveredArtifact,
            ModelCandidate,
            ModelVariant,
        )

        try:
            artifacts = tuple(self._source.discover_artifacts(repository))
        except SourceError as error:
            # The legacy seam raises SourceError; the B9.80 port speaks
            # DiscoveryError, so the boundary translation happens here.
            raise DiscoveryError(str(error)) from error

        groups: dict[str, list] = {}
        for spec in artifacts:
            declared = DiscoveredArtifact(
                repository=spec.repository,
                filename=spec.filename,
                format=spec.format,
                declared_quantization=spec.quantization,
                model_id=spec.model_id,
                source=spec.source,
                download_url=spec.download_url,
                declared_size=spec.size_bytes,
                declared_sha256=spec.sha256,
                revision=spec.revision,
            )
            groups.setdefault(declared.declared_quantization, []).append(declared)

        provider_id = (
            getattr(artifacts[0], "source", None) if artifacts else "legacy"
        )
        candidate = ModelCandidate(
            provider_id=provider_id or "legacy",
            repository=repository,
            has_gguf=bool(artifacts),
        )
        return tuple(
            ModelVariant(
                candidate=candidate,
                declared_quantization=quantization,
                artifacts=tuple(groups[quantization]),
            )
            for quantization in sorted(groups)
        )

    def search(self, query, *, limit=20, cursor=None):
        """Not supported by the legacy seam; the B9.80 port requires it."""
        raise DiscoveryError(
            "the legacy source seam does not implement discovery search"
        )


def _present_acquisition_candidates(error: AcquisitionError, *, out) -> None:
    """Present discovered candidates for a refused selection.

    Candidate data is produced by the application boundary from the artifacts
    it already discovered; this function only prints. It is populated only
    when no explicit selector was supplied, which is exactly when candidates
    are worth showing.
    """
    if not error.candidates:
        if error.category is AcquisitionErrorCategory.SELECTION_FAILED and (
            not error.candidate_filenames
        ):
            # Discovery returned nothing at all; this is the legacy
            # "No GGUF artifacts found." presentation.
            print("CastleArq - Download candidates for model: " f"{error.model_id}", file=out)
            print("==========================", file=out)
            print("No GGUF artifacts found.", file=out)
        return
    print(f"CastleArq - Download candidates for model: {error.model_id}", file=out)
    print("==========================", file=out)
    for candidate in error.candidates:
        size = (
            candidate.declared_size
            if candidate.declared_size is not None
            else "Unknown"
        )
        print(f"\n  {candidate.filename}", file=out)
        print(f"    Quantization: {candidate.quantization}", file=out)
        print(f"    Size: {size}", file=out)
        print(f"    SHA-256: {candidate.declared_sha256 or 'Unknown'}", file=out)


def _failure_detail(message: str) -> str:
    """Recover the downloader's own error text from the boundary message."""
    _, _, detail = message.partition("): ")
    return detail if detail else message


def _present_acquisition_outcome(
    outcome: AcquisitionOutcome, *, out, err, repository: str | None = None
) -> int:
    """Present an application outcome and return the CLI exit status.

    ``repository`` is the authoritative locator already resolved for this
    invocation (the ``owner/name`` form of ``download``), passed verbatim by
    the caller. It is echoed for traceability only and never reconstructed
    from the model id. Curated model-id invocations pass ``None`` and their
    output is unchanged.
    """
    if outcome.status is AcquisitionStatus.BLOCKED:
        for reason in outcome.reasons or ("download plan is blocked",):
            print(f"Download error: {reason}", file=err)
        return 1

    if outcome.status is AcquisitionStatus.FAILED:
        # Keep the legacy, more specific download-failure wording the CLI
        # established, derived from the downloader status the boundary kept.
        status = outcome.failure_status
        detail = _failure_detail(outcome.message or "")
        if status == "checksum_mismatch":
            print(f"Download error: SHA-256 verification failed: {detail}", file=err)
        elif status in {"http_error", "network_error"}:
            print(f"Download error: download failed: {detail}", file=err)
        elif status == "filesystem_error":
            print(f"Download error: filesystem error: {detail}", file=err)
        else:
            print(f"Download error: {outcome.message}", file=err)
        return 1

    if outcome.status is AcquisitionStatus.ALREADY_DOWNLOADED:
        if repository is not None:
            print(f"Repository: {repository}", file=out)
        print(f"Model: {outcome.model_id}", file=out)
        print(f"Artifact: {outcome.filename}", file=out)
        print("Artifact already downloaded.", file=out)
        return 0

    if repository is not None:
        print(f"Repository: {repository}", file=out)
    print(f"Model: {outcome.model_id}", file=out)
    print(f"Artifact: {outcome.filename}", file=out)
    if outcome.size_bytes is not None:
        print(f"Size: {outcome.size_bytes}", file=out)
    print("Source: Hugging Face", file=out)
    print("", file=out)
    print("Planning download...", file=out)
    if outcome.destination is not None:
        print(f"Destination: {outcome.destination}", file=out)
    print("Downloading...", file=out)

    print("Download complete.", file=out)
    if outcome.verified:
        print("SHA-256 verified.", file=out)
    print("Artifact state: downloaded", file=out)
    if outcome.manifest_path is not None:
        print(f"Registered manifest: {outcome.manifest_path}", file=out)
    return 0


def _error_message(error: BaseException) -> str:
    """B9.78: preparation and admission failures report through one accessor."""
    return str(getattr(error, "message", None) or error)


def _error_warnings(error: BaseException) -> tuple[str, ...]:
    return tuple(getattr(error, "warnings", ()) or ())


def _print_runtime_stderr(stderr: str) -> None:
    """B9.89 HADR Amendment A section 16.2: present runtime stderr.

    Restores the pre-B9.89 presentation: nothing is emitted when the runtime
    produced no stderr, and a trailing newline is added only when missing. The
    application boundary transports this text; the CLI owns printing it.
    """
    if stderr:
        print(stderr, file=sys.stderr, end="" if stderr.endswith("\n") else "\n")


def _prepare_warnings(error: BaseException) -> tuple[str, ...]:
    """B9.78: preparation failures may carry compatibility and selection warnings."""
    return (
        tuple(getattr(error, "compatibility_warnings", ()) or ())
        + tuple(getattr(error, "selection_warnings", ()) or ())
    )


def _admit_for_preparation(
    model_id: str,
    capability: RuntimeCapability,
    *,
    quantization: str | None,
    filename: str | None,
    model_store: ModelStore,
) -> EvaluationAdmission | None:
    """B9.78 — one strict evaluation for the ``run``/``chat`` preparation paths.

    Returns the admission to transport into ``run_service``, or ``None`` when
    the evaluation itself raised. ``None`` is NOT authorization: it is handed
    to a fail-closed gate, so a broken evaluation still refuses execution.

    The capability detected immediately before preparation is injected, so no
    second runtime detection happens (one request -> one evaluation).

    B9.48 P0-2 is preserved: a raised evaluation is reported as an evaluation
    error, never folded into a compatibility denial.
    """
    try:
        result = evaluate_model_compatibility(
            model_id,
            quantization=quantization,
            filename=filename,
            dependencies=EvaluateCompatibilityDependencies(
                model_store=model_store, capability=capability
            ),
        )
    except (ModelArtifactResolutionError, RuntimeError, ValueError, OSError) as error:
        print(
            f"Compatibility evaluation error: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return None
    return apply_policy_to_admission(result).admission


def run_model(
    model_id: str | None,
    prompt: str | None,
    *,
    quantization: str | None = None,
    filename: str | None = None,
    model_store: ModelStore | None = None,
) -> int:
    if not model_id or prompt is None or not prompt.strip():
        print("Usage: python3 -m castlearq.main run <model-id> --prompt <text>", file=sys.stderr)
        return 2

    model_store = model_store if model_store is not None else ModelStore()
    capability = detect_llama_capability()
    # B9.89: the CLI owns compatibility evaluation and admission. The admission
    # is forwarded unchanged to the application boundary, which validates it and
    # never mints one.
    admission = _admit_for_preparation(
        model_id,
        capability,
        quantization=quantization,
        filename=filename,
        model_store=model_store,
    )

    # B9.89: resolution, preparation and runtime invocation belong to the
    # application boundary that the HTTP API already consumes. The CLI keeps
    # dependency acquisition, admission and presentation only.
    try:
        outcome = run_once(
            model_id,
            prompt,
            quantization=quantization,
            filename=filename,
            dependencies=RunDependencies(
                model_store=model_store,
                capability=capability,
            ),
            admission=admission,
        )
    except RunServiceError as error:
        # B9.89 HADR Amendment A section 16.2: a failed runtime's stderr was
        # printed before the "Run error:" line before B9.89 and remains part of
        # the observable contract.
        _print_runtime_stderr(getattr(error, "stderr", ""))
        print(f"Run error: {_error_message(error)}", file=sys.stderr)
        for warning in _error_warnings(error):
            print(f"Warning: {warning}", file=sys.stderr)
        return 1

    print(outcome.output, end="" if outcome.output.endswith("\n") else "\n")
    # B9.89 HADR Amendment A section 16.2: successful runtime stderr is printed
    # between stdout and warnings, matching the pre-B9.89 ordering.
    _print_runtime_stderr(outcome.stderr)
    for warning in outcome.warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    return 0


def chat_model(
    model_id: str | None,
    *,
    quantization: str | None = None,
    filename: str | None = None,
    input_fn=None,
    out=None,
    err=None,
    session_factory=None,
    model_store: ModelStore | None = None,
) -> int:
    """Interactive multi-turn chat over one persistent runtime process."""
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    input_fn = input_fn if input_fn is not None else input

    if not model_id:
        print("Usage: python3 -m castlearq.main chat <model-id>", file=err)
        return 2

    # B9.88 — caller convergence. The CLI owns compatibility evaluation and
    # admission (one evaluation, one admission per invocation); resolution,
    # preparation and session opening are delegated to the existing
    # application boundary that the HTTP API already consumes. The admission is
    # forwarded unchanged: open_chat_session validates it, it never mints one.
    capability = detect_llama_capability()
    if not capability.invocable:
        print(
            "Chat error: no invocable runtime is available",
            file=err,
        )
        return 1

    model_store = model_store if model_store is not None else ModelStore()

    admission = _admit_for_preparation(
        model_id,
        capability,
        quantization=quantization,
        filename=filename,
        model_store=model_store,
    )

    def stream(chunk: str) -> None:
        out.write(chunk)
        out.flush()

    # The existing ChatDependencies.session_factory seam carries the CLI's
    # chunk callback into the runtime session. open_chat_session does not
    # expose chunk_callback itself and its application contract is unchanged by
    # B9.88; this is the injection point the API tests already use.
    def factory(capability_, executable_artifact, target):
        if session_factory is not None:
            return session_factory(
                capability_, executable_artifact, target, chunk_callback=stream
            )
        return start_chat_session(
            capability_,
            executable_artifact,
            target,
            chunk_callback=stream,
        )

    try:
        opened = open_chat_session(
            model_id,
            quantization=quantization,
            filename=filename,
            dependencies=ChatDependencies(
                model_store=model_store,
                capability=capability,
                session_factory=factory,
            ),
            admission=admission,
        )
    except ModelNotFoundError as error:
        print(f"Chat error: {_error_message(error)}", file=err)
        return 1
    except (RunPreparationFailedError, ChatLaunchFailedError) as error:
        print(f"Chat error: {_error_message(error)}", file=err)
        for warning in _error_warnings(error):
            print(f"Warning: {warning}", file=err)
        return 1

    session = opened.session

    # B9.88: preserve the pre-B9.88 successful-path selection warnings. These
    # come from the preparation the application boundary already performed; no
    # selection is recomputed here.
    for warning in opened.warnings:
        print(f"Warning: {warning}", file=err)

    print("CastleArq — chat", file=out)
    print(f"Model: {model_id}", file=out)
    print("Type /exit to quit.", file=out)
    try:
        while True:
            try:
                out.write("you> ")
                out.flush()
                prompt = input_fn()
            except EOFError:
                break
            except KeyboardInterrupt:
                # Ctrl+C while waiting for input: close the session cleanly.
                break
            if not prompt.strip():
                continue
            if prompt.strip() == "/exit":
                break
            try:
                session.send(prompt)
            except KeyboardInterrupt:
                session.cancel()
                if session.state.value != "ready":
                    break
            except ChatSessionError as error:
                print(f"Chat error: {error}", file=err)
                break
            out.write("\n")
            out.flush()
    finally:
        session.close()
    print("Session closed.", file=out)
    return 0


def train_command(
    base_model: str | None,
    dataset: str | None,
    output_dir: str | None,
    *,
    max_steps: int = 10,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    as_json: bool = False,
) -> int:
    """Train a LoRA adapter with bounded SFT (prototype).

    This is a presentation layer only. Every decision -- request
    validation, base-model validation, dataset validation, destination
    validation, admission enforcement, runner execution and staged
    publication -- belongs to ``train_adapter_model``. The CLI computes no
    hash, trains no model and copies no file, so there is exactly one place
    where training policy lives.

    Nothing is registered in the managed model store: the adapter is
    published to the caller-selected output directory, outside CastleArq's
    executable-artifact contracts.
    """
    from .training import (
        TRAINING_METADATA_FILENAME,
        TrainingErrorCode,
        TrainingPreparationError,
        TrainingRequest,
        train_adapter_model,
    )

    if not base_model or not dataset or not output_dir:
        usage = (
            "Usage: castlearq train --base-model <transformers-dir> "
            "--dataset <data.jsonl> --output-dir <adapter-dir> "
            "[--max-steps N] [--lora-rank R] [--lora-alpha A]"
        )
        if as_json:
            print(usage, file=sys.stderr)
            return _emit_json_envelope(
                "train",
                2,
                {},
                error=json_output.error("usage_error", usage),
            )
        print(usage)
        return 2
    try:
        request = TrainingRequest(
            base_model_dir=base_model,
            dataset_path=dataset,
            output_dir=output_dir,
            max_steps=int(max_steps),
            lora_rank=int(lora_rank),
            lora_alpha=int(lora_alpha),
        )
    except (TypeError, ValueError):
        message = "max-steps, lora-rank and lora-alpha must be integers"
        if as_json:
            print(message, file=sys.stderr)
            return _emit_json_envelope(
                "train",
                2,
                {},
                error=json_output.error("usage_error", message),
            )
        print(message)
        return 2
    try:
        dependencies = compose_training_dependencies()
    except Exception as error:
        message = f"Training preparation failed: {error}"
        if as_json:
            print(message, file=sys.stderr)
            return _emit_json_envelope(
                "train",
                1,
                {},
                error=json_output.error("preparation_failed", message),
            )
        print(message, file=sys.stderr)
        return 1
    try:
        result = train_adapter_model(request, dependencies=dependencies)
    except TrainingPreparationError as error:
        message = f"Training failed [{error.code.value}]: {error.message}"
        if as_json:
            print(message, file=sys.stderr)
            return _emit_json_envelope(
                "train",
                1,
                {},
                error=json_output.error(error.code.value, error.message),
            )
        print(message, file=sys.stderr)
        return 1
    if not result.success:
        code = (
            result.error.code.value
            if result.error is not None
            else TrainingErrorCode.RUN_FAILED.value
        )
        detail = (
            result.error.message
            if result.error is not None
            else "training failed"
        )
        message = f"Training failed [{code}]: {detail}"
        if as_json:
            print(message, file=sys.stderr)
            return _emit_json_envelope(
                "train", 1, {}, error=json_output.error(code, detail)
            )
        print(message, file=sys.stderr)
        return 1
    # Device evidence is never inferred: a missing field is reported as an
    # explicit neutral value, matching the JSON ``null`` rule in metadata.
    selected_device = result.selected_device or "unavailable"
    effective_device = result.effective_device or "unavailable"
    metadata_path = Path(result.output_dir) / TRAINING_METADATA_FILENAME
    summary = (
        f"Trained adapter in {result.output_dir} "
        f"(steps={result.steps_completed}"
        + (f", loss={result.final_loss:.4f}" if result.final_loss else "")
        + f", selected_device={selected_device}"
        + f", effective_device={effective_device}"
        + ")\n"
        + f"Metadata: {metadata_path}"
    )
    if as_json:
        return _emit_json_envelope(
            "train",
            0,
            {
                "output_dir": json_output.known(result.output_dir),
                "base_model_dir": json_output.known(result.base_model_dir),
                "steps_completed": json_output.known(result.steps_completed),
                "files": json_output.known(list(result.files)),
                "admission_path": json_output.known(result.admission_path),
            },
        )
    print(summary)
    return 0


def execute_command(
    model_id: str | None,
    prompt: str | None,
    *,
    quantization: str | None = None,
    filename: str | None = None,
    max_tokens: int | None = None,
    backend: str | None = None,
    timeout_seconds: float | None = None,
    out=None,
    err=None,
    model_store=None,
) -> int:
    """Run one prompt through the Execute Model use case (B9.24).

    Thin Product Caller: usage validation, one composition per invocation,
    one ``execute_model`` call with a fail-closed evaluation admission, and
    projection of
    the Application result to streams and exit code (0 success, 1 failure,
    2 usage). Infrastructure stays behind the Composition Root.

    B9.74: ``model_store`` is the opaque store the CLI resolved for this
    invocation, handed on to the two Application seams that own it (the
    composition and the evaluation dependencies). It is deliberately
    unannotated: the ratified B9.24 boundary check forbids this caller from
    naming infrastructure types, and the caller still coordinates none --
    it only forwards the value it was given. ``None`` means "no CLI selection"
    and leaves both seams on their unchanged environment-resolved default.
    """
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    try:
        max_tokens = validate_max_tokens(max_tokens)
    except ValueError as error:
        print(f"Invalid max_tokens: {error}", file=err)
        return 2
    try:
        backend = validate_execution_backend(backend)
        timeout_seconds = validate_execution_timeout(timeout_seconds)
    except ValueError as error:
        print(f"Invalid execute option: {error}", file=err)
        return 2
    if not model_id or prompt is None or not prompt.strip():
        print(
            "Usage: python3 -m castlearq.main execute <model-id> <prompt>",
            file=err,
        )
        return 2

    dependencies = compose_execute_model_dependencies(model_store=model_store)
    try:
        prepared_evaluation = prepare_execute_evaluation(
            model_id,
            quantization=quantization,
            filename=filename,
            backend_preference=backend,
            dependencies=dependencies,
        )
    except (
        ModelArtifactResolutionError,
        ExecutePreparationError,
        RuntimeError,
        ValueError,
        OSError,
    ) as error:
        # B9.48 (P0-2): an evaluation that RAISED is not an evaluation that
        # DENIED. The previous behaviour folded both into
        # ``to_admission(None)``, so a broken GGUF read or a resolution
        # failure surfaced to the user as "deny-by-default applies" -- a
        # policy statement that was never actually made.
        #
        # The distinction is preserved end to end:
        #   * the cause is reported as an EVALUATION ERROR, not a denial;
        #   * execution is still fail-closed (no admission is minted, so the
        #     Execute gate cannot admit), preserving deny-by-default for the
        #     cases that really are decisions.
        print(f"Execute preparation error: {type(error).__name__}: {error}", file=err)
        return 1

    evaluation_result = prepared_evaluation.evaluation
    admission = prepared_evaluation.admission

    try:
        result = execute_model(
            model_id=model_id,
            prompt=prompt,
            quantization=quantization,
            filename=filename,
            timeout_seconds=timeout_seconds,
            max_tokens=max_tokens,
            backend_preference=backend,
            prepared_evaluation=prepared_evaluation,
            dependencies=dependencies,
        )
    except (ExecutePreparationError, ExecuteAdmissionDeniedError) as error:
        print(f"Execute error: {error.message}", file=err)
        # B9.48 (P0-1): when the admission gate is what refused execution,
        # show the evaluation that produced it. The gate's own message says
        # only that deny-by-default applies; the checks, reasons and evidence
        # already computed by the evaluation are printed here so the user can
        # see WHICH check blocked and why. Nothing is inferred or invented.
        if evaluation_result is not None:
            print(format_evaluation_report(evaluation_result), file=err)
        for warning in error.warnings:
            print(f"Warning: {warning}", file=err)
        return 1

    if result.success:
        print(
            result.stdout,
            end="" if result.stdout.endswith("\n") else "\n",
            file=out,
        )
        for warning in result.warnings:
            print(f"Warning: {warning}", file=err)
        _print_execution_summary(result, err=err)
        return 0
    if result.error is not None:
        print(f"Execute error: {result.error.message}", file=err)
    for warning in result.warnings:
        print(f"Warning: {warning}", file=err)
    _print_execution_summary(result, err=err)
    return 1


def _print_execution_summary(result, *, err) -> None:
    """Print the observability summary already carried by ``ExecutionResult``.

    Presentation only, on the diagnostics stream: reads ``diagnostics`` and
    ``offload_evidence`` defensively and never fabricates values. Missing
    diagnostics render as ``unavailable``; a missing requested backend renders
    as ``unavailable``; missing evidence renders as
    ``GPU placement: unavailable``. Offload placement is runtime-reported
    layer placement, never measured GPU utilization, and ``NOT_CONFIRMED``
    is preserved literally. Model stdout is left byte-identical.
    """
    diagnostics = getattr(result, "diagnostics", None)
    evidence = getattr(result, "offload_evidence", None)
    if diagnostics is None and evidence is None:
        # Nothing informative to report: keep the pre-existing streams
        # byte-identical instead of printing three "unavailable" lines.
        return
    requested_backend = getattr(diagnostics, "requested_backend", None)
    print(f"Requested backend: {requested_backend or 'unavailable'}", file=err)
    runtime_device = getattr(evidence, "runtime_device", None)
    if runtime_device is not None:
        print(f"Device identifier: {getattr(runtime_device, 'identifier', None) or 'unknown'}", file=err)
        name = getattr(runtime_device, "name", None)
        print(f"Device reported: {name or 'unknown'}", file=err)
        identity = getattr(runtime_device, "physical_identity", None)
        identity_status = getattr(identity, "status", None) if identity is not None else None
        identity_status = getattr(identity_status, "value", identity_status)
        identity_status = str(identity_status or "unknown").upper()
        print(f"Physical identity: {identity_status}", file=err)
        if identity is not None:
            bdf = getattr(identity, "pci_bdf", None)
            vendor = getattr(identity, "vendor_id", None)
            device = getattr(identity, "device_id", None)
            if bdf:
                print(f"PCI BDF: {bdf}", file=err)
            if vendor or device:
                print(f"PCI vendor/device: {vendor or 'unknown'}/{device or 'unknown'}", file=err)
    elif requested_backend and str(requested_backend).upper() == "VULKAN":
        print("Device: unknown (no selection reported)", file=err)
    elapsed = getattr(diagnostics, "elapsed_seconds", None)
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
        print("Elapsed: unavailable", file=err)
    else:
        print(f"Elapsed: {elapsed} s", file=err)
    if evidence is None:
        print("GPU placement: unavailable", file=err)
        return
    placement = getattr(getattr(evidence, "placement", None), "value", None)
    if placement in {"complete", "partial", "none"}:
        label = {"complete": "FULL", "partial": "PARTIAL", "none": "NONE"}[placement]
    else:
        label = "UNKNOWN"
    status = str(getattr(getattr(evidence, "status", ""), "value", getattr(evidence, "status", "")) or "")
    if status == "confirmed":
        layers = ""
        offloaded = getattr(evidence, "offloaded_layers", None)
        total = getattr(evidence, "total_layers", None)
        if offloaded is not None and total is not None:
            layers = f" {offloaded}/{total} layers"
        source = getattr(evidence, "source_stream", None)
        version = getattr(evidence, "runtime_version", None)
        detail = "".join(
            (
                f" (source: {source})" if source else "",
                f" [runtime: {version}]" if version else "",
            )
        )
        print(f"GPU placement: {label}{layers}{detail}", file=err)
        print(
            "Note: runtime-reported layer placement, not measured GPU utilization.",
            file=err,
        )
        return
    if status == "not_confirmed":
        print(f"GPU placement: {label}", file=err)
        return
    category = getattr(evidence, "evidence_category", None)
    category = str(getattr(category, "value", category) or "")
    if category:
        print(f"GPU placement: unknown ({category})", file=err)
    else:
        print("GPU placement: unknown", file=err)


def _compatibility_evaluation_payload(result) -> dict:
    """Project one strict evaluation into the ``compatibility --json`` payload.

    Mirrors ``evaluate_model_compatibility()`` without adding anything: the
    application status, the strict verdict, the checks with their evidence
    and the model/artifact identity already on the result. The admission
    projection is deliberately NOT computed here -- the command adds it as a
    separate sibling payload key, so a strict INSUFFICIENT_EVIDENCE and a
    permitting admission remain observable at the same time. Enums pass
    through the shared serializer (``.value``, never their uppercase name).
    """

    def items(value) -> tuple:
        # Same defensive rule as castlearq.compatibility_report: only real
        # collections are projected, a stand-in degrades to "nothing to show".
        return tuple(value) if isinstance(value, (tuple, list)) else ()

    evaluation = result.evaluation
    strict = evaluation.result if evaluation is not None else None
    return {
        "status": result.status,
        "verdict": strict.status if strict is not None else None,
        "model_id": result.model_id,
        "runtime": result.runtime,
        "imported": result.imported,
        "blocking_outcome": result.blocking_outcome,
        "artifact": _json_artifact(result.artifact),
        "checks": items(getattr(strict, "checks", ())) if strict else (),
        "conditions": items(getattr(strict, "conditions", ())) if strict else (),
        "warnings": items(getattr(strict, "warnings", ())) if strict else (),
        "notes": items(getattr(strict, "notes", ())) if strict else (),
    }


def compatibility_command(
    model_id: str | None,
    *,
    quantization: str | None = None,
    filename: str | None = None,
    backend: str | None = None,
    out=None,
    err=None,
    model_store: ModelStore | None = None,
    as_json: bool = False,
) -> int:
    """Report the existing strict compatibility evaluation (B9.48).

    Read-only Product Caller for
    :func:`~castlearq.evaluate_compatibility.evaluate_model_compatibility`.
    It asks the question ``execute`` would answer implicitly, and it answers
    it WITHOUT running inference.

    Guarantees, in line with B9.48 section 7:

    * it runs no inference and launches no runtime process;
    * it performs no download and creates no artifact;
    * it does not modify the ModelStore -- it only reads it, through the same
      use case ``execute`` uses;
    * it creates no persistent state and writes no session or manifest;
    * it applies the same operational policy as ``execute`` and reports the
      resulting admission without executing the model;
    * an explicit ``backend`` (when given) is forwarded verbatim to the use
      case; it is never detected, defaulted or validated physically.

    Exit codes follow the existing CLI convention: ``0`` when the evaluation
    admits execution, ``1`` when it does not, ``2`` on usage error.
    """
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    if not model_id or not model_id.strip():
        print(
            "Usage: python3 -m castlearq.main compatibility <model-id>",
            file=err,
        )
        if as_json:
            return _emit_json_envelope(
                "compatibility",
                2,
                {},
                error=json_output.error(
                    "usage_error",
                    "Usage: python3 -m castlearq.main compatibility <model-id>",
                ),
                out=out,
            )
        return 2

    try:
        result = evaluate_model_compatibility(
            model_id,
            quantization=quantization,
            filename=filename,
            backend=backend,
            dependencies=EvaluateCompatibilityDependencies(
                model_store=model_store, observe_runtime_artifact=False
            ),
        )
    except (
        ModelArtifactResolutionError,
        RuntimeError,
        ValueError,
        OSError,
    ) as error:
        # Same P0-2 distinction as `execute`: a raised error is reported as an
        # evaluation error, never as a compatibility verdict.
        message = f"{type(error).__name__}: {error}"
        print(f"Compatibility evaluation error: {message}", file=err)
        if as_json:
            # A raised evaluation is the operational failure it always was;
            # the envelope structures it, the exit code stays exactly 1.
            return _emit_json_envelope(
                "compatibility",
                1,
                {},
                error=json_output.error("evaluation_error", message),
                out=out,
            )
        return 1

    # Compatibility reporting uses the exact policy path used by execution.
    # This reports the final admission while preserving the factual evaluation
    # separately; it never starts the runtime.
    policy_outcome = apply_policy_to_admission(result)
    admission = policy_outcome.admission
    exit_code = 0 if admission.status == "evaluated" and admission.verdict in (
        "compatible",
        "compatible_with_conditions",
    ) else 1
    if as_json:
        # A denial is a payload, never an `error`: only the operational
        # failure above gets the envelope's error object.
        payload = {
            "evaluation": _compatibility_evaluation_payload(result),
            "admission": {
                "status": admission.status,
                "verdict": admission.verdict,
            },
            "policy": (
                None
                if policy_outcome.policy_diagnostics is None
                else {
                    "policy_id": policy_outcome.policy_diagnostics.policy_id,
                    "reasons": policy_outcome.policy_diagnostics.reasons,
                }
            ),
        }
        return _emit_json_envelope("compatibility", exit_code, payload, out=out)
    print(format_evaluation_report(result), file=out)
    print("\nOperational admission", file=out)
    print(f"  Status: {admission.status}", file=out)
    print(f"  Verdict: {admission.verdict or 'unknown'}", file=out)
    diagnostics = policy_outcome.policy_diagnostics
    if diagnostics is not None:
        print(f"  Policy: {diagnostics.policy_id}", file=out)
        for reason in diagnostics.reasons:
            print(f"  Reason: {reason.code}: {reason.message}", file=out)
    return exit_code


# P1.3: the P1.2 contract is already implemented inside
# `ArtifactExecutionPreflight.validate()` and `ModelStore.inspect_manifest()`.
# This command only *names* the evidence those two already produced. It
# re-implements no check of its own: no symlink logic, no path validation, no
# `.part` handling, no hashing and no size comparison.
#
#   SHA-256 declared + matches -> integrity PASSED
#   SHA-256 declared + differs -> integrity FAILED  (CHECKSUM_MISMATCH)
#   SHA-256 absent            -> integrity UNKNOWN  (NOT a failure, exit 0)
#   size_bytes absent         -> size UNKNOWN       (NOT a failure, exit 0)
#
# `UNKNOWN` is `CheckStatus.UNKNOWN` -- "insufficient evidence to decide" --
# the same vocabulary and the same rule the compatibility surface already uses
# ("UNKNOWN is never silently converted into a failure", README).
_PREFLIGHT_DIMENSION = {
    PreflightErrorCode.MISSING_ARTIFACT: "safety",
    PreflightErrorCode.PARTIAL_ARTIFACT: "safety",
    PreflightErrorCode.INCONSISTENT_ARTIFACT: "safety",
    PreflightErrorCode.UNSAFE_ARTIFACT: "safety",
    PreflightErrorCode.INVALID_ARTIFACT: "safety",
    PreflightErrorCode.SIZE_MISMATCH: "size",
    PreflightErrorCode.CHECKSUM_MISMATCH: "integrity",
}


def validate_command(
    model_id: str | None,
    *,
    quantization: str | None = None,
    filename: str | None = None,
    out=None,
    err=None,
    resolver: ModelArtifactResolver | None = None,
    preflight: ArtifactExecutionPreflight | None = None,
    store: ModelStore | None = None,
    as_json: bool = False,
) -> int:
    """Report what can be proven about one stored artifact (P1.3).

    Read-only Product Caller over the existing resolver and the existing
    execution preflight. It answers "what can I prove right now, and what
    evidence do I not have" without changing execution policy, artifact state
    or admission, and without writing anything.

    Exit codes follow the existing CLI convention: ``0`` when the validation
    operation succeeded, ``1`` when a check or the resolution actually failed,
    ``2`` on usage error.

    A missing SHA-256 is reported as ``UNKNOWN`` and exits ``0``: absence of
    evidence is not a failure, and this command makes no checksum policy.

    B9.74: ``store`` is the store the CLI resolved for this invocation. When it
    is given, the resolver is built on it, so resolution and the preflight
    cannot end up reading two different stores.
    """
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    if not model_id or not model_id.strip():
        print("Usage: python3 -m castlearq.main validate <model-id>", file=err)
        if as_json:
            return _emit_json_envelope(
                "validate",
                2,
                {},
                error=json_output.error(
                    "usage_error",
                    "Usage: python3 -m castlearq.main validate <model-id>",
                ),
                out=out,
            )
        return 2

    resolver = resolver or ModelArtifactResolver(store)
    store = store if store is not None else resolver.model_store
    preflight = preflight or ArtifactExecutionPreflight(store)

    try:
        resolved = resolver.resolve(
            model_id, quantization=quantization, filename=filename
        )
    except (ModelArtifactResolutionError, ValueError) as error:
        print(f"Validation error: {error}", file=err)
        if as_json:
            return _emit_json_envelope(
                "validate",
                1,
                {},
                error=json_output.error("validation_error", str(error)),
                out=out,
            )
        return 1

    artifact = resolved.artifact
    if artifact.gguf_parts:
        manifest = store.inspect_manifest(store.artifact_directory(artifact) / "manifest.json", verify=True)
        passed = manifest.state is ArtifactState.VERIFIED
        status = 0 if passed else 1
        if as_json:
            payload = _json_validation_payload(
                artifact=artifact, safety=CheckStatus.PASSED if passed else CheckStatus.UNKNOWN,
                size=CheckStatus.PASSED if passed else CheckStatus.UNKNOWN,
                integrity=CheckStatus.PASSED if passed else CheckStatus.FAILED,
                state=manifest.state, problem=manifest.message,
            )
            payload["package_content_id"] = artifact.package_content_id
            return _emit_json_envelope("validate", status, payload, out=out)
        print(
            "GGUF split integrity: verified" if passed else f"GGUF split integrity failed: {manifest.message}",
            file=out,
        )
        return status

    # `ArtifactState` is context only, never the validation verdict. It is
    # derived fresh and is not persisted, per B9.41.
    try:
        state = store.inspect_manifest(
            store._artifact_directory(artifact) / "manifest.json"
        ).state
    except (OSError, ValueError, KeyError, TypeError, UnsafePathError):
        state = None

    safety = size = integrity = CheckStatus.UNKNOWN
    executable = None
    preflight_error = None

    try:
        executable = preflight.validate(artifact)
    except ArtifactPreflightError as error:
        preflight_error = error
    except UnsafePathError as error:
        # The inspector raises this for an unsafe path before the codes above
        # apply. It is a filesystem-safety refusal, not a checksum decision.
        if as_json:
            return _emit_json_envelope(
                "validate",
                1,
                _json_validation_payload(
                    artifact=artifact,
                    safety=CheckStatus.FAILED,
                    size=size,
                    integrity=integrity,
                    state=state,
                    problem=str(error),
                ),
                out=out,
            )
        print(
            format_validation_report(
                model_id=artifact.model_id,
                filename=artifact.filename,
                safety=CheckStatus.FAILED,
                size=size,
                integrity=integrity,
                state=state,
                failure=str(error),
            ),
            file=out,
        )
        return 1

    if preflight_error is not None:
        error = preflight_error
        if error.code == PreflightErrorCode.MISSING_INTEGRITY_IDENTIFIERS:
            # No integrity identifiers (content_id nor sha256): not a
            # validation failure. Report what can be proven without them.
            safety = CheckStatus.PASSED
            integrity = CheckStatus.UNKNOWN
            size = (
                CheckStatus.PASSED
                if artifact.size_bytes is not None
                else CheckStatus.UNKNOWN
            )
        else:
            failed = _PREFLIGHT_DIMENSION.get(error.code, "safety")
            if failed == "size":
                size = CheckStatus.FAILED
                safety = CheckStatus.PASSED
                integrity = CheckStatus.UNKNOWN
            elif failed == "integrity":
                integrity = CheckStatus.FAILED
                safety = CheckStatus.PASSED
                size = (
                    CheckStatus.PASSED
                    if artifact.size_bytes is not None
                    else CheckStatus.UNKNOWN
                )
            else:
                safety = CheckStatus.FAILED
            if as_json:
                return _emit_json_envelope(
                    "validate",
                    1,
                    _json_validation_payload(
                        artifact=artifact,
                        safety=safety,
                        size=size,
                        integrity=integrity,
                        state=state,
                        problem=f"{error.code.value}: {error.message}",
                    ),
                    out=out,
                )
            print(
                format_validation_report(
                    model_id=artifact.model_id,
                    filename=artifact.filename,
                    safety=safety,
                    size=size,
                    integrity=integrity,
                    state=state,
                    failure=f"{error.code.value}: {error.message}",
                ),
                file=out,
            )
            return 1

    if executable is not None:
        safety = CheckStatus.PASSED
        size = (
            CheckStatus.PASSED
            if executable.size_verified
            else CheckStatus.UNKNOWN
        )
        integrity = (
            CheckStatus.PASSED
            if executable.checksum_verified
            else CheckStatus.UNKNOWN
        )

    if as_json:
        # `UNKNOWN` is not a failure: exit 0, and the payload carries the
        # architecture-backed reasons instead of an "Unknown" datum.
        return _emit_json_envelope(
            "validate",
            0,
            _json_validation_payload(
                artifact=artifact,
                safety=safety,
                size=size,
                integrity=integrity,
                state=state,
            ),
            out=out,
        )
    print(
        format_validation_report(
            model_id=artifact.model_id,
            filename=artifact.filename,
            safety=safety,
            size=size,
            integrity=integrity,
            state=state,
        ),
        file=out,
    )
    # `UNKNOWN` is not a failure: the operation succeeded and the artifact is
    # exactly as usable as it was before this command ran.
    return 0


USAGE_FLOW = """\
usage flow:
  0. search the catalog:   castlearq search "<query>"
  1. discover models:      castlearq models
  2. download a model:     castlearq download <model-id>
                           castlearq download <owner/name> --quantization <Q>
  3. import a local GGUF:  castlearq import <path>
  4. list local artifacts: castlearq list
  5. check compatibility:  castlearq compatibility <model-id>
  6. run a single prompt:  castlearq execute <model-id> "<prompt>"
  7. start a chat session: castlearq chat <model-id>
  8. diagnose GPU software: castlearq diagnose
  9. inspect llama runtime:  castlearq runtime
  10. re-check remediation:  castlearq verify

artifacts:
  artifacts come either from the catalog (models, download) or from a GGUF
  file you already have (import). Importing one is a single step: it copies
  the file into the model store and reports the label to use afterwards.
  `models` lists catalog and recommended models; `list` lists the managed
  artifacts available for use, including imported ones. A label is the
  operational identifier for later commands, not a claim about the model's
  logical identity, which may remain UNKNOWN.

execution:
  execute is the recommended command. It evaluates strict compatibility
  first and refuses to run when admission denies, printing the checks,
  reasons and evidence behind the refusal.
  run <model-id> --prompt "<text>" is the legacy interface. It reaches the
  same llama.cpp runtime through the legacy preparation pipeline and
  applies the same strict evaluation admission via that delegated
  preparation path. Prefer execute for the strict-admission flow.

read-only inspection:
  detect  system, CPU, memory and GPU
  runtime resolved llama.cpp runtime state
  search <query>
          query the configured model discovery/catalog capability and print
          the remote candidates it returned. Results are reported as the
          discovery provider declared them: no ranking, no recommendation and
          no compatibility judgement. `--limit` is forwarded unchanged to the
          provider, which owns the bound. When more results exist, the opaque
          `next_cursor` is printed and can be passed back with `--cursor`;
          CastleArq never interprets it.
  inspect <repository>
          inspect one remote repository through the existing model discovery
          boundary and print the declared variants and artifacts: filename,
          declared quantization, declared size, declared SHA-256 and declared
          revision. Read-only: it downloads nothing and changes no state. All
          metadata is reported as the provider DECLARED it, never as verified;
          a value the provider did not declare is printed as Unknown. Missing
          values are never defaulted and no model identity is created here:
          the repository is a discovery locator, not a logical model id. To
          acquire, pass the repository itself to `download <owner/name>`
          together with the reported `--quantization` / `--filename`: the
          logical identity is resolved and explicitly registered at that
          point, without editing the curated catalog.
  models  scored model recommendations
  list    locally stored artifacts and their derived state
  validate <model-id>
          validate one stored artifact: reports safety, declared size and
          cryptographic integrity separately. Read-only; an absent SHA-256 is
          reported as UNKNOWN, never as a failure
  compatibility <model-id>
          strict compatibility evaluation, without running inference
  source huggingface <repository>   inspect a remote source
  plan <repository> <filename>      inspect one remote artifact
  diagnose / verify
          GPU software diagnosis and its read-only re-verification
          (these concern the ENVIRONMENT, not artifact integrity)

model store:
  store   report the store in use: path, source (cli, config, xdg, default or
          legacy-compatibility), existence and legacy status. Read-only

  selection order, highest first:
    --model-store PATH  ->  config.toml [models] directory  ->  XDG_DATA_HOME
    ->  ~/.local/share/castlearq/models  ->  legacy compatibility fallback
  An explicit selection wins even when its directory does not exist yet, and
  --model-store PATH selects it for one invocation only. Nothing is ever
  moved, copied or deleted: CastleArq does not migrate models.

serving (EXECUTES MODELS - not a status-only surface):
  serve   HTTP API on 127.0.0.1. POST /v1/run runs real inference and
          POST /v1/chat/sessions opens a live chat session. Both apply the
          same strict evaluation admission as execute: a denied model answers
          403, and an evaluation that errors answers 500. See the README.

admitted models (explicit B9.99 lifecycle):
  admitted --op admit --source SRC --repo OWNER/NAME
          explicitly admit one logical model identity (forward-only)
  admitted --op describe --model-id ID --source SRC --repo OWNER/NAME [...]
          create the durable Executable Model Description (forward-only)
  admitted --op bind --model-id ID --source SRC --repo OWNER/NAME
          create the explicit acquisition binding (never automatic)
  admitted --op show --model-id ID
          read-only: accepted claims, provenance, pending, counts
  admitted --op observe --model-id ID --claim CLAIM --value VALUE --context-note NOTE
          explicit durable local-observation capture (ordinary evaluation
          never records observations implicitly)
  admitted --op refresh --model-id ID [...]
          explicit on-demand refresh: stages a pending declaration only
  admitted --op reconcile --model-id ID --claim CLAIM --decision keep_accepted|accept_pending|mark_unknown --basis BASIS
          explicit claim-scoped human-directed reconciliation (single-claim
          CLI form; multi-claim via the Python boundary)

model-id notes:
  models prints a friendly name (e.g. "Qwen2.5-Coder 7B Instruct") together
  with the canonical model id (e.g. "qwen2.5-coder-7b-instruct"). Always pass
  the model id, never the friendly name, to download, execute, chat,
  compatibility and run.

exit codes:
  0  success / compatible      1  failure / not compatible      2  usage error

examples:
  castlearq models
  castlearq download qwen2.5-coder-7b-instruct
  castlearq compatibility qwen2.5-coder-7b-instruct
  castlearq validate qwen2.5-coder-7b-instruct
  castlearq execute qwen2.5-coder-7b-instruct "Reply with exactly OK"
  castlearq run qwen2.5-coder-7b-instruct --prompt "Hello"
  castlearq diagnose
  python3 -m castlearq.main --help  # development from checkout


"""
def _json_runtime_payload(resolved) -> dict:
    """Project the already-resolved llama.cpp runtime state.

    ``RuntimeCapability`` keeps its own model, and this payload never borrows
    the hardware vocabulary of ``detect --json`` nor a compatibility
    vocabulary. Properties that exist in the runtime model but were not
    observed (an absent version, an unprobed capability) use the UNKNOWN
    structure; ``availability`` travels as its enum ``.value``.
    """
    identity = resolved.identity
    capability = resolved.capability
    payload = {
        "runtime": {
            "canonical_id": identity.canonical_id,
            "executable_name": _json_observed(identity.executable_name),
            "executable_path": _json_observed(identity.executable_path),
            "version": _json_observed(identity.version),
            "build_identifier": _json_observed(identity.build_identifier),
            "availability": identity.availability.value,
            "reason": identity.reason,
        },
        "capability": (
            _json_observed(None)
            if capability is None
            else {
                "name": capability.name,
                "executable_path": _json_observed(getattr(capability, "executable_path", None)),
                "version": _json_observed(getattr(capability, "version", None)),
                "available": getattr(capability, "available", None),
                "reason": getattr(capability, "reason", None),
                "supports_one_shot": getattr(capability, "supports_one_shot", False),
                "supported_formats": list(getattr(capability, "supported_formats", ())),
                "supported_backends": list(getattr(capability, "supported_backends", ())),
                "prompt_input_modes": [
                    mode.value
                    for mode in getattr(capability, "prompt_input_modes", ())
                ],
                "compatibility_names": list(getattr(capability, "compatibility_names", ())),
            }
        ),
    }
    return payload


def print_runtime_diagnostics(out=None, *, as_json: bool = False) -> int:
    """Present the resolved official llama.cpp runtime state."""
    out = out if out is not None else sys.stdout
    resolved = resolve_llama_runtime()
    identity = resolved.identity
    if as_json:
        return _emit_json_envelope(
            "runtime",
            0 if identity.availability is RuntimeAvailability.AVAILABLE else 1,
            _json_runtime_payload(resolved),
            out=out,
        )
    print("Runtime: llama.cpp", file=out)
    print("Launcher: llama", file=out)
    if identity.executable_path is not None:
        print(f"Executable: {identity.executable_path}", file=out)
    if identity.version is not None:
        print(f"Version: {identity.version}", file=out)
    if identity.build_identifier is not None:
        print(f"Build: {identity.build_identifier}", file=out)
    print(f"Availability: {identity.availability.name}", file=out)
    if identity.reason:
        print(f"Reason: {identity.reason}", file=out)
    if resolved.capability is not None:
        print("Capabilities:", file=out)
        for capability in resolved.capability.supported_formats:
            print(f"  {capability}", file=out)
        for backend in resolved.capability.supported_backends:
            print(f"  {backend}", file=out)
    return 0 if identity.availability is RuntimeAvailability.AVAILABLE else 1


def serve_command(
    host: str | None = None,
    port: int | None = None,
    model_store: ModelStore | None = None,
    *,
    llama_server: str | None = None,
    llama_server_sha256: str | None = None,
    observed_content_id: str | None = None,
    observed_vulkan: list[str] | None = None,
    observed_vulkan_chat: bool = False,
    observed_chat_generation_timeout_seconds: int | None = None,
    observed_chat_max_message_bytes: int | None = None,
    observed_chat_max_generation_tokens: int | None = None,
    observed_chat_operation_timeout_seconds: int | None = None,
    observed_chat_reasoning_mode: str = "model_default",
    openai_compatible: bool = False,
    openai_resident: bool = False,
    openai_resident_context_size: int | str | None = None,
    openai_tools: bool = False,
    openai_default_max_tokens: int | None = None,
    openai_verity_registration: tuple[str, str] | None = None,
) -> int:
    """Start the HTTP API server (loopback-only).

    B9.50: this is NOT a read-only surface. It executes models --
    ``POST /v1/run`` performs real inference and the ``/v1/chat`` routes
    open live sessions. The previous docstring and README/help text called
    it a "read-only HTTP API", which was factually wrong.

    Execution policy: the RATIFIED architectural policy (B9.51, which closes
    B9.23 section 13 K-3) is that HTTP execution shares the strict
    compatibility admission that ``execute`` applies -- admission is a
    property of execution, not of a command name or a transport. IMPLEMENTED in
    B9.52: ``POST /v1/run`` now evaluates, projects the admission through
    ``to_admission`` and executes through ``execute_model``, the same use case
    the CLI uses. The ratified contract (403 for a denial, 500 for an
    evaluation ERROR which is not a denial, 404 for an unknown model, 422
    preparation, 503 runtime, and a rejection body exposing only
    ``status``/``verdict``) lives in
    ``docs/B9.51-http-admission-contract-decision.md``.

    ``POST /v1/chat/sessions`` starts a model too, so it obeys the same gate
    and takes the same global ``run_lock``.

    Loopback binding is a NETWORK property and is not what makes the policy
    acceptable; the two are documented separately. ``run`` is unaffected:
    B9.52 performs no ``run`` -> ``execute`` cutover, so ``run`` keeps its
    historical legacy policy.

    B9.74: ``model_store`` is the store this invocation selected; the server
    uses it for listing, resolution and evaluation. HTTP execution keeps its
    own ratified composition (B9.52), which B9.74 does not touch.
    """
    host = host or "127.0.0.1"
    port = 8000 if port is None else port
    if openai_resident and (not openai_compatible or observed_chat_reasoning_mode != "direct"):
        print("--openai-resident requires --openai-compatible and --observed-chat-reasoning-mode direct", file=sys.stderr)
        return 2
    if openai_resident_context_size is not None and not openai_resident:
        print("--openai-resident-context-size requires --openai-resident", file=sys.stderr)
        return 2
    if openai_tools and (not openai_compatible or observed_chat_reasoning_mode != "direct"):
        print("--openai-tools requires --openai-compatible and --observed-chat-reasoning-mode direct", file=sys.stderr)
        return 2
    if openai_verity_registration is not None and not openai_resident:
        print("--openai-verity-registration requires --openai-resident", file=sys.stderr)
        return 2
    if openai_default_max_tokens is not None and not openai_compatible:
        print("--openai-default-max-tokens requires --openai-compatible", file=sys.stderr)
        return 2
    if (
        not observed_vulkan_chat and not openai_compatible and type(observed_chat_reasoning_mode) is str and observed_chat_reasoning_mode == "model_default"
        and all(value is None for value in (
            llama_server, llama_server_sha256, observed_content_id, observed_vulkan,
            observed_chat_generation_timeout_seconds, observed_chat_max_message_bytes,
            observed_chat_max_generation_tokens, observed_chat_operation_timeout_seconds,
            openai_default_max_tokens,
        ))
    ):
        return serve(host=host, port=port, model_store=model_store)

    if observed_vulkan_chat:
        if (
            observed_content_id is not None or not observed_vulkan or len(observed_vulkan) != 4
            or openai_compatible or observed_chat_reasoning_mode != "model_default"
            or observed_chat_max_generation_tokens is not None
            or observed_chat_operation_timeout_seconds is not None
        ):
            print("--observed-vulkan-chat requires --observed-vulkan and excludes pinned content and pilot modes", file=sys.stderr)
            return 2
    elif not observed_content_id:
        print("serve requires --llama-server, --llama-server-sha256 and --observed-content-id together", file=sys.stderr)
        return 2
    if not llama_server or not llama_server_sha256:
        message = ("serve requires --llama-server and --llama-server-sha256 for --observed-vulkan-chat"
                   if observed_vulkan_chat else
                   "serve requires --llama-server, --llama-server-sha256 and --observed-content-id together")
        print(message, file=sys.stderr)
        return 2
    if not re.fullmatch(r"[0-9a-fA-F]{64}", llama_server_sha256) or (
        observed_content_id is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", observed_content_id)
    ):
        message = ("serve requires a SHA-256 hex digest for --llama-server-sha256"
                   if observed_vulkan_chat else
                   "serve requires SHA-256 hex digests for --llama-server-sha256 and --observed-content-id")
        print(message, file=sys.stderr)
        return 2
    try:
        if openai_compatible:
            from ._openai_compat import credential_digest

            openai_key = os.environ.get("CASTLEARQ_OPENAI_API_KEY")
            credential_digest(openai_key)
        pilot = configure_prolonged_chat(
            observed_chat_max_generation_tokens, observed_chat_operation_timeout_seconds,
            observed_chat_generation_timeout_seconds, reasoning_mode=observed_chat_reasoning_mode,
            resident_context_size=openai_resident_context_size,
        )
        if openai_compatible and pilot is None:
            raise ValueError("OpenAI-compatible mode requires the observed GGUF pilot")
        if openai_default_max_tokens is not None:
            from ._openai_compat import validate_openai_default_max_tokens

            assert pilot is not None
            validate_openai_default_max_tokens(openai_default_max_tokens, ceiling=pilot.max_tokens)
        if pilot is not None:
            pinned = EXPERIMENTAL_TARGET
            if (
                llama_server_sha256.lower() != pinned.executable_sha or observed_content_id.lower() != pinned.content_id
                or observed_vulkan is None or len(observed_vulkan) != 4 or observed_vulkan[0] != pinned.device
                or observed_vulkan[1].lower() != pinned.pci or observed_vulkan[3].lower() != pinned.plugin_sha
            ):
                raise ValueError("Observed GGUF pilot requires its pinned runtime, content and Vulkan device")
        message_limit = DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES
        if observed_chat_max_message_bytes is not None:
            message_limit = validate_observed_chat_max_message_bytes(observed_chat_max_message_bytes)
        observer_options = {}
        if observed_chat_generation_timeout_seconds is not None:
            observer_options["chat_generation_timeout_seconds"] = validate_observed_chat_generation_timeout(
                observed_chat_generation_timeout_seconds,
            )
        if observed_vulkan is not None:
            device, pci, icd, plugin_sha256 = observed_vulkan
            observer_options["vulkan_target"] = ServerVulkanTarget(device, pci, Path(icd), plugin_sha256)
        context_max = os.environ.get("CASTLEARQ_CHAT_CONTEXT_MAX")
        if context_max is not None:
            if not re.fullmatch(r"[0-9]{1,10}", context_max):
                raise ValueError("CASTLEARQ_CHAT_CONTEXT_MAX must be an integer token count")
            observer_options["chat_context_max"] = int(context_max)
        observer = LlamaServerLoadObserver(llama_server, llama_server_sha256, **observer_options)
        if pilot is not None and not observer.supports_prolonged_chat(observed_content_id.lower()):
            raise ValueError("Observed GGUF pilot device or runtime evidence does not match")
        if observed_chat_generation_timeout_seconds is not None:
            print(
                f"Observed GGUF chat generation timeout: {observer.chat_generation_timeout_seconds} seconds",
                file=sys.stderr,
            )
        protected = None
        if openai_verity_registration is not None:
            registration_path, registration_digest = openai_verity_registration
            protected = ProtectedGGUF(Path(registration_path), registration_digest)
        return serve(
            host=host, port=port, model_store=model_store,
            server_load_observer=observer,
            observed_content_id=observed_content_id.lower() if observed_content_id is not None else None,
            **({"observed_vulkan_chat": True} if observed_vulkan_chat else {}),
            observed_chat_max_message_bytes=message_limit,
            **({"pilot_policy": pilot} if pilot is not None else {}),
            **({"openai_compatible": True, "openai_key": openai_key} if openai_compatible else {}),
            **({"openai_resident": True} if openai_resident else {}),
            **({"openai_tools": True} if openai_tools else {}),
            **({"openai_default_max_tokens": openai_default_max_tokens} if openai_default_max_tokens is not None else {}),
            **({"protected_gguf": protected} if protected is not None else {}),
        )
    except (RuntimeObservationError, APIConfigurationError, OSError, ValueError) as error:
        print(f"Cannot start configured serve: {error}", file=sys.stderr)
        return 2


def store_command(
    *,
    model_store_path: str | None = None,
    out=None,
    as_json: bool = False,
) -> int:
    """Report which model store CastleArq uses for this invocation (B9.74).

    Read-only, and honest about it: the store is *resolved* (the same single
    resolution function every other command uses) and then *observed*. Nothing
    is created, moved, copied or deleted -- the report says ``Exists: no`` for
    a selected store that does not exist yet, and leaving it that way is the
    correct outcome, because the directory is created only when a write
    operation actually needs it.
    """
    out = out if out is not None else sys.stdout
    resolution = resolve_model_store(model_store_path)
    if as_json:
        # The five ratified B9.74 sources, reported exactly as resolution
        # named them; the resolution policy itself is untouched.
        payload = {
            "path": str(resolution.path),
            "source": resolution.source,
            "exists": resolution.path.exists(),
            "legacy_detected": resolution.legacy_detected,
            "legacy_used": resolution.legacy_used,
        }
        return _emit_json_envelope("store", 0, payload, out=out)
    print("Store", file=out)
    print(f"Path: {resolution.path}", file=out)
    print(f"Source: {resolution.source}", file=out)
    print(f"Exists: {'yes' if resolution.path.exists() else 'no'}", file=out)
    print(f"Legacy detected: {'yes' if resolution.legacy_detected else 'no'}", file=out)
    print(f"Legacy used: {'yes' if resolution.legacy_used else 'no'}", file=out)
    return 0


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Help formatter that never breaks hyphenated terms mid-word.

    ``textwrap``'s default ``break_on_hyphens=True`` can wrap tokens such as
    ``model-id`` as ``model-`` / ``id`` depending on terminal width, which
    corrupts the documented CLI contract (``model-id for download/run/chat``).
    Wrapping only at spaces keeps those terms intact at any width.
    """

    def _split_lines(self, text: str, width: int) -> list[str]:
        import textwrap

        text = self._whitespace_matcher.sub(" ", text).strip()
        wrapper = textwrap.TextWrapper(
            width=width,
            break_on_hyphens=False,
            break_long_words=False,
        )
        return wrapper.wrap(text)


def _admitted_command(
    op,
    *,
    source=None,
    repo=None,
    model_id=None,
    quantization=None,
    filename=None,
    arch=None,
    params_b=None,
    context=None,
    model_format=None,
    revision=None,
    claim=None,
    value=None,
    decision=None,
    basis=None,
    context_note=None,
    physical_gguf=False,
    out=None,
    err=None,
) -> int:
    """B9.99 findings resolution (B3): minimal user-reachable lifecycle.

    One existing-CLI command group over the explicit Python boundaries in
    ``castlearq.admitted_commands``. Single-claim CLI form for observe and
    reconcile; multi-claim work stays on the Python boundary. No automation:
    every mutation requires an explicit op with explicit arguments.
    """
    import sys

    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    from . import admitted_commands as _ac

    if op not in ("admit", "describe", "bind", "show", "observe", "refresh", "reconcile"):
        print(
            "Usage: castlearq admitted --op admit|describe|bind|show|observe|refresh|reconcile [...]",
            file=err,
        )
        return 2
    if op == "admit":
        if not source or not repo:
            print("Usage: castlearq admitted --op admit --source SRC --repo OWNER/NAME", file=err)
            return 2
        return _ac.admit_command(source, repo, out=out, err=err)
    if op == "describe":
        if not model_id or not source or not repo:
            print(
                "Usage: castlearq admitted --op describe --model-id ID --source SRC --repo OWNER/NAME [...]",
                file=err,
            )
            return 2
        return _ac.describe_command(
            model_id,
            source,
            repo,
            filename=filename,
            quantization=quantization,
            revision=revision,
            architecture=arch,
            parameter_count_b=params_b,
            context_length=context,
            fmt=model_format,
            out=out,
            err=err,
        )
    if op == "bind":
        if not model_id or not source or not repo:
            print(
                "Usage: castlearq admitted --op bind --model-id ID --source SRC --repo OWNER/NAME",
                file=err,
            )
            return 2
        return _ac.bind_command(model_id, source, repo, out=out, err=err)
    if op == "show":
        if not model_id:
            print("Usage: castlearq admitted --op show --model-id ID", file=err)
            return 2
        return _ac.show_command(model_id, out=out, err=err)
    if op == "observe":
        if physical_gguf:
            if not model_id or claim is not None or value is not None:
                print(
                    "Usage: castlearq admitted --op observe --model-id ID --physical-gguf [--quantization Q] [--filename F]",
                    file=err,
                )
                return 2
            return _ac.observe_physical_command(
                model_id,
                quantization=quantization,
                filename=filename,
                out=out,
                err=err,
            )
        if not model_id or not claim or value is None or not context_note:
            print(
                "Usage: castlearq admitted --op observe --model-id ID --claim CLAIM --value VALUE --context-note NOTE",
                file=err,
            )
            return 2
        return _ac.observe_command(
            model_id, claim, value, observation_context=context_note, out=out, err=err
        )
    if op == "refresh":
        if not model_id:
            print("Usage: castlearq admitted --op refresh --model-id ID [...] ", file=err)
            return 2
        return _ac.refresh_command(
            model_id,
            architecture=arch,
            parameter_count_b=params_b,
            context_length=context,
            fmt=model_format,
            out=out,
            err=err,
        )
    if not model_id or not claim or not decision or not basis:
        print(
            "Usage: castlearq admitted --op reconcile --model-id ID --claim CLAIM --decision keep_accepted|accept_pending|mark_unknown --basis BASIS",
            file=err,
        )
        return 2
    return _ac.reconcile_command(model_id, {claim: decision}, basis=basis, out=out, err=err)

def convert_command(model, *, precision="fp16", model_store=None, as_json=False) -> int:
    if model_store is None:
        resolution = resolve_model_store(None)
        model_store = ModelStore(resolution.path)
    service = OpenVINOConversionService(model_store)
    result = service.convert(model, precision=precision)
    if as_json:
        payload = {"message": result.message, "success": result.success}
        if result.artifact is not None:
            payload["artifact"] = _json_artifact(result.artifact)
        return _emit_json_envelope("convert", 0 if result.success else 1, payload)
    print(result.message)
    return 0 if result.success else 1




def main() -> int:
    parser = argparse.ArgumentParser(
        prog="castlearq",
        description=(
            "CastleArq: local GGUF model management, compatibility evaluation "
            "and admitted execution with llama.cpp"
        ),
        epilog=USAGE_FLOW,
        formatter_class=_HelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"castlearq {get_version()}",
        help="show the installed CastleArq version and exit",
    )
    parser.add_argument("command", nargs="?", choices=("detect", "diagnose", "verify", "models", "list", "runtime", "source", "search", "inspect", "plan", "compatibility", "validate", "download", "import", "import-openvino", "run", "execute", "train", "chat", "serve", "store", "admitted", "convert", "ov-run"), help="command to execute")
    parser.add_argument(
        "provider",
        nargs="?",
        help=(
            "command-specific value: model-id for download/run/chat/execute/"
            "compatibility/validate; a discovered repository (owner/name) is "
            "also accepted by download; source provider for source; "
            "repository for plan/inspect"
        ),
    )
    parser.add_argument(
        "repository",
        nargs="?",
        help=(
            "command-specific value: repository for source; "
            "artifact filename for plan; prompt for execute"
        ),
    )
    parser.add_argument("--prompt", help="prompt text for run")
    parser.add_argument(
        "--host",
        help="bind address for serve (loopback only; default 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        help="TCP port for serve (default 8000)",
    )
    parser.add_argument("--llama-server", help="absolute path to the observed llama-server executable for serve")
    parser.add_argument("--llama-server-sha256", help="expected SHA-256 of --llama-server")
    parser.add_argument("--observed-content-id", help="GGUF SHA-256 eligible for observed execution in serve")
    parser.add_argument("--observed-vulkan-chat", action="store_true", default=None,
                        help="allow observed Vulkan chat for a GGUF selected by registered IDs per request")
    parser.add_argument("--openai-compatible", action="store_true", default=None,
                        help="serve the experimental loopback Chat Completions adapter")
    parser.add_argument(
        "--openai-verity-registration", nargs=2, metavar=("RECORD", "RECORD_SHA256"),
        help="explicitly require fs-verity for the Direct resident model using a pinned local registration",
    )
    parser.add_argument("--openai-resident", action="store_true", default=None,
                        help="opt in to sequential resident reuse for the Direct OpenAI adapter")
    parser.add_argument(
        "--openai-resident-context-size", metavar="TOKENS|auto",
        type=lambda value: value if value == "auto" else int(value),
        help="select the Direct resident slot context (16384 by default, up to 65536 in steps of 256, or auto)",
    )
    parser.add_argument("--openai-tools", action="store_true", default=None,
                        help="opt in to the minimal experimental tool calling contract on the Direct OpenAI adapter")
    parser.add_argument(
        "--openai-default-max-tokens", metavar="N",
        help=(
            "default generation budget when OpenAI Chat Completions requests omit max_tokens "
            f"and max_completion_tokens (1 to {_OBSERVED_PILOT_MAX_TOKENS}, default: {OBSERVED_CHAT_DEFAULT_TOKENS})"
        ),
    )
    parser.add_argument(
        "--observed-chat-generation-timeout-seconds", metavar="N",
        help="generation timeout for observed GGUF chat in serve (45 to 75 seconds, default: 45)",
    )
    parser.add_argument(
        "--observed-chat-max-generation-tokens", metavar="N", type=int,
        help="opt-in observed GGUF chat pilot generation maximum (1023 to 2048)",
    )
    parser.add_argument(
        "--observed-chat-operation-timeout-seconds", metavar="N", type=int,
        help="opt-in observed GGUF chat pilot operation deadline (240 seconds)",
    )
    parser.add_argument(
        "--observed-chat-reasoning-mode", choices=REASONING_MODES,
        help="experimental observed GGUF chat rendering mode in serve (default: model_default)",
    )
    parser.add_argument(
        "--observed-chat-max-message-bytes", metavar="N",
        help=(
            "UTF-8 bytes per user message in observed GGUF chat in serve "
            f"(default: {DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES}, maximum: {OBSERVED_CHAT_MESSAGE_BYTES_CEILING})"
        ),
    )
    parser.add_argument(
        "--observed-vulkan", nargs=4, metavar=("DEVICE", "PCI", "ICD", "PLUGIN_SHA256"),
        help="configure a single verified Vulkan target for observed /v1/run",
    )
    parser.add_argument(
        "--quantization",
        help="quantization level to select for download, execute, compatibility, run or chat",
    )
    parser.add_argument(
        "--filename",
        help="exact artifact filename to select for download, execute, compatibility, run or chat",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=(
            "maximum tokens generated by 'execute' (positive integer; "
            "if omitted, use the llama.cpp runtime default)"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        help="execution timeout in seconds for 'execute'",
    )
    parser.add_argument(
        "--backend",
        help=(
            "explicit backend for 'execute' or 'compatibility' (CPU, Vulkan, SYCL)"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        help=(
            "maximum number of candidates for search; forwarded unchanged to "
            "the discovery provider, which owns the bound"
        ),
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="interactive persistent mode for ov-run (reads prompts from stdin)",
    )
    parser.add_argument(
        "--cursor",
        help=(
            "opaque next_cursor from a previous search, forwarded unchanged; "
            "CastleArq never interprets it"
        ),
    )
    parser.add_argument(
        "--label",
        help=(
            "presentation/storage label for import; sanitized by the model "
            "store and never used as a logical model identity"
        ),
    )
    parser.add_argument(
        "--precision",
        help=(
            "OpenVINO precision for 'import-openvino' (fp16, int8, int4); "
            "defaults to INT4"
        ),
    )
    parser.add_argument(
        "--model-store",
        metavar="PATH",
        help=(
            "model store to use for this invocation only; overrides config.toml "
            "[models] directory and XDG_DATA_HOME. Never created or modified by "
            "resolution alone"
        ),
    )
    # B9.99 findings resolution (B3): minimal explicit admitted-model options.
    # No new product surface: one existing-CLI command group carrying the
    # explicit lifecycle operations.
    parser.add_argument(
        "--op",
        help=(
            "admitted-model operation for the 'admitted' command: admit, "
            "describe, bind, show, observe, refresh or reconcile"
        ),
    )
    parser.add_argument(
        "--source",
        help="acquisition source for the 'admitted' command (e.g. huggingface)",
    )
    parser.add_argument(
        "--repo",
        help="repository locator for the 'admitted' command (owner/name)",
    )
    parser.add_argument(
        "--model-id",
        help="admitted logical model identity for the 'admitted' command",
    )
    parser.add_argument(
        "--arch",
        help="declared architecture for admitted describe/refresh",
    )
    parser.add_argument(
        "--params-b",
        type=float,
        help="declared parameter count (billions) for admitted describe/refresh",
    )
    parser.add_argument(
        "--context",
        type=int,
        help="declared context length for admitted describe/refresh",
    )
    parser.add_argument(
        "--format",
        dest="model_format",
        help="declared artifact format for admitted describe/refresh",
    )
    parser.add_argument(
        "--revision",
        help="immutable commit SHA for pinned download, or declared revision for admitted describe",
    )
    parser.add_argument(
        "--claim",
        help="claim name for admitted observe/reconcile (single-claim CLI form)",
    )
    parser.add_argument(
        "--value",
        help="observed value for admitted observe (single-claim CLI form)",
    )
    parser.add_argument(
        "--decision",
        help=(
            "reconciliation decision for admitted reconcile (single-claim CLI "
            "form): keep_accepted, accept_pending or mark_unknown"
        ),
    )
    parser.add_argument(
        "--basis",
        help="human-directed basis recorded for admitted reconcile",
    )
    parser.add_argument(
        "--context-note",
        help="provenance note recorded for admitted observe",
    )
    parser.add_argument(
        "--physical-gguf",
        action="store_true",
        help=(
            "read general.architecture from the resolved local GGUF for "
            "admitted observe instead of recording --value"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "print exactly one castlearq.cli JSON document on stdout "
            "instead of human output (available for compatibility, "
            "validate, list and store, for import, and for the SHOULD "
            "commands models, runtime, detect and plan, and for search "
            "and inspect)"
        ),
    )
    parser.add_argument(
        "--base-model",
        help="local Transformers checkpoint directory for 'train'",
    )
    parser.add_argument(
        "--dataset",
        help="local training dataset (.jsonl) for 'train'",
    )
    parser.add_argument(
        "--output-dir",
        help="caller-selected adapter output directory for 'train'",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10,
        help="bounded training steps for 'train' (default 10)",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=8,
        help="LoRA rank for 'train' (default 8)",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=16,
        help="LoRA alpha for 'train' (default 16)",
    )
    args = parser.parse_args()
    if args.command is None:
        parser.error("a command is required")
    supported_flags = {
        "detect": (),
        "diagnose": (),
        "verify": (),
        "models": (),
        "list": (),
        "runtime": (),
        "source": (),
        "search": ("limit", "cursor"),
        "inspect": ("filename",),
        "plan": (),
        "compatibility": ("quantization", "filename", "backend"),
        "validate": ("quantization", "filename"),
        "download": ("quantization", "filename", "revision"),
        "import": ("label",),
        "import-openvino": ("precision", "revision"),
        "run": ("prompt", "quantization", "filename"),
        "execute": ("quantization", "filename", "max_tokens", "backend", "timeout"),
        "train": (
            "base_model",
            "dataset",
            "output_dir",
            "max_steps",
            "lora_rank",
            "lora_alpha",
        ),
        "chat": ("quantization", "filename"),
        "serve": (),
        "store": (),
        "convert": ("quantization",),
        "ov-run": ("backend", "limit"),
        "admitted": (
            "op",
            "source",
            "repo",
            "model_id",
            "quantization",
            "filename",
            "arch",
            "params_b",
            "context",
            "model_format",
            "revision",
            "claim",
            "value",
            "decision",
            "basis",
            "context_note",
        ),
    }
    # B9.74: the commands that consume a model store. They are exactly the ones
    # that accept --model-store, and exactly the ones where the legacy
    # compatibility notice can be meaningful.
    store_commands = (
        "list",
        "plan",
        "download",
        "import",
        "validate",
        "run",
        "execute",
        "compatibility",
        "chat",
        "serve",
        "store",
        "convert",
        "import-openvino",
    )
    for flag in ("prompt", "quantization", "filename", "label", "limit", "cursor",
                 "backend", "precision", "timeout", "revision"):
        if getattr(args, flag) is not None and flag not in supported_flags[args.command]:
            parser.error(f"--{flag} is not valid for command '{args.command}'")
    if args.command == "execute":
        try:
            validate_execution_backend(args.backend)
            validate_execution_timeout(args.timeout)
        except ValueError as error:
            parser.error(str(error))
    for flag in (
        "host", "port", "llama_server", "llama_server_sha256", "observed_content_id", "observed_vulkan_chat",
        "observed_chat_generation_timeout_seconds", "observed_chat_max_message_bytes",
        "observed_chat_max_generation_tokens", "observed_chat_operation_timeout_seconds",
        "observed_chat_reasoning_mode", "openai_compatible", "openai_resident", "openai_tools",
        "openai_default_max_tokens", "openai_verity_registration", "openai_resident_context_size",
    ):
        if getattr(args, flag) is not None and args.command != "serve":
            parser.error(f"--{flag.replace('_', '-')} is not valid for command '{args.command}'")
    observed_timeout = None
    if args.observed_chat_generation_timeout_seconds is not None:
        raw_timeout = args.observed_chat_generation_timeout_seconds
        digits = raw_timeout.lstrip("0")
        if not raw_timeout.isascii() or not raw_timeout.isdecimal() or len(digits) > 2:
            parser.error("--observed-chat-generation-timeout-seconds requires an ASCII integer from 45 to 75")
        observed_timeout = int(digits or "0")
    observed_message_limit = None
    if args.observed_chat_max_message_bytes is not None:
        raw_limit = args.observed_chat_max_message_bytes
        if not re.fullmatch(r"[0-9]{1,5}", raw_limit):
            parser.error("--observed-chat-max-message-bytes requires an ASCII integer")
        observed_message_limit = int(raw_limit)
    openai_default_tokens = None
    if args.openai_default_max_tokens is not None:
        raw_openai_default = args.openai_default_max_tokens
        if not re.fullmatch(r"[0-9]{1,4}", raw_openai_default):
            parser.error("--openai-default-max-tokens requires an ASCII integer")
        openai_default_tokens = int(raw_openai_default)
    # B9.99 (B3): the admitted-model options belong to the admitted command
    # only. Dashes in argparse map to underscores in `args`.
    for flag in (
        "op",
        "source",
        "repo",
        "model_id",
        "arch",
        "params_b",
        "context",
        "model_format",
        "claim",
        "value",
        "decision",
        "basis",
        "context_note",
    ):
        if getattr(args, flag) is not None and args.command != "admitted":
            parser.error(f"--{flag.replace('_', '-')} is not valid for command '{args.command}'")
    # B9.76.3: --json exists only for the four MUST commands of the first
    # JSON surface. Everything else keeps argparse's behaviour: stderr + exit
    # 2, never JSON.
    pinned_download = args.command == "download" and args.revision is not None
    if args.json and args.command not in _JSON_COMMANDS and not pinned_download:
        parser.error(f"--json is not valid for command '{args.command}'")
    if pinned_download:
        if not args.provider or "/" not in args.provider or not args.filename or args.quantization:
            parser.error("pinned download requires <owner/name> --filename FILE --revision SHA")
        if not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
            parser.error("--revision requires a 40-character commit SHA for download")
    # Forwarded only when set, so the human-mode dispatch calls keep exactly
    # the signature they had before the JSON surface existed.
    json_kwargs = {"as_json": True} if args.json else {}
    if args.model_store is not None:
        if not args.model_store.strip():
            parser.error("--model-store requires a non-empty path")
        if args.command not in store_commands:
            parser.error(
                f"--model-store is not valid for command '{args.command}'"
            )
    if args.command == "diagnose" and (
        args.provider is not None or args.repository is not None
    ):
        parser.error("diagnose takes no arguments")
    if args.command == "verify" and (
        args.provider is not None or args.repository is not None
    ):
        parser.error("verify takes no arguments")

    # B9.74: select the store ONCE per invocation, through the single
    # resolution function, and hand the result to the command. The legacy
    # compatibility fallback is announced on stderr only when it is the store
    # actually selected, and nothing remembers that the notice was shown.
    #
    # `--model-store` is the one selection the CLI alone knows, so it is the
    # one value the CLI forwards as a store. Every other source (config,
    # XDG_DATA_HOME, default, legacy) is resolved by the command itself through
    # that same function when no store is forwarded, so both paths name exactly
    # the same root and no command can ever resolve a second, divergent store.
    model_store: ModelStore | None = None
    if args.command in store_commands:
        resolution = resolve_model_store(args.model_store)
        notice = legacy_store_notice(resolution)
        if notice is not None:
            print(notice, file=sys.stderr)
        if args.model_store is not None:
            model_store = ModelStore(resolution.path)

    if args.command == "detect":
        print_detection(as_json=args.json)
    elif args.command == "diagnose":
        return print_gpu_diagnosis()
    elif args.command == "verify":
        return print_remediation_verification()
    elif args.command == "models":
        print_models(as_json=args.json)
    elif args.command == "list":
        if args.json:
            return list_command(model_store, out=sys.stdout)
        print_local_models(model_store)
    elif args.command == "runtime":
        return print_runtime_diagnostics(as_json=args.json)
    elif args.command == "source":
        return print_source(args.provider, args.repository)
    elif args.command == "search":
        if args.repository is not None:
            parser.error("search accepts exactly one query")
        return search_command(
            args.provider,
            limit=args.limit,
            cursor=args.cursor,
            **json_kwargs,
        )
    elif args.command == "inspect":
        if args.repository is not None:
            parser.error("inspect accepts exactly one repository")
        if args.filename is not None:
            return inspect_command(args.provider, filename=args.filename, as_json=args.json)
        return inspect_command(
            args.provider,
            **json_kwargs,
        )
    elif args.command == "plan":
        return print_plan(
            args.provider,
            args.repository,
            model_store=model_store,
            **json_kwargs,
        )
    elif args.command == "store":
        return store_command(
            model_store_path=args.model_store,
            out=sys.stdout,
            **json_kwargs,
        )
    elif args.command == "compatibility":
        if args.repository is not None:
            parser.error("compatibility accepts exactly one model-id")
        return compatibility_command(
            args.provider,
            quantization=args.quantization,
            filename=args.filename,
            backend=args.backend,
            model_store=model_store,
            **json_kwargs,
        )
    elif args.command == "validate":
        if args.repository is not None:
            parser.error("validate accepts exactly one model-id")
        return validate_command(
            args.provider,
            quantization=args.quantization,
            filename=args.filename,
            store=model_store,
            **json_kwargs,
        )
    elif args.command == "download":
        if args.repository is not None:
            parser.error("download accepts exactly one model-id")
        if pinned_download:
            return download_pinned_command(
                args.provider, args.filename, args.revision, model_store=model_store, as_json=args.json
            )
        return run_download(
            args.provider,
            quantization=args.quantization,
            filename=args.filename,
            model_store=model_store,
        )
    elif args.command == "import":
        if args.repository is not None:
            parser.error("import accepts exactly one path")
        return import_command(
            args.provider,
            label=args.label,
            model_store=model_store,
            **json_kwargs,
        )
    elif args.command == "import-openvino":
        if args.provider is None or args.repository is None:
            parser.error("import-openvino requires <source-dir> <model-id>")
        precision = args.precision or "INT4"
        return import_openvino_command(
            args.provider,
            args.repository,
            precision=precision,
            revision=args.revision,
            model_store=model_store,
            **json_kwargs,
        )
    elif args.command == "run":
        if args.repository is not None:
            parser.error("run accepts exactly one model-id")
        return run_model(
            args.provider,
            args.prompt,
            quantization=args.quantization,
            filename=args.filename,
            model_store=model_store,
        )
    elif args.command == "execute":
        return execute_command(
            args.provider,
            args.repository,
            quantization=args.quantization,
            filename=args.filename,
            max_tokens=args.max_tokens,
            backend=args.backend,
            timeout_seconds=args.timeout,
            model_store=model_store,
        )
    elif args.command == "train":
        if args.repository is not None:
            parser.error("train takes no positional argument")
        return train_command(
            args.base_model,
            args.dataset,
            args.output_dir,
            max_steps=args.max_steps,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            as_json=args.json,
        )
    elif args.command == "chat":
        if args.repository is not None:
            parser.error("chat accepts exactly one model-id")
        return chat_model(
            args.provider,
            quantization=args.quantization,
            filename=args.filename,
            model_store=model_store,
        )
    elif args.command == "serve":
        return serve_command(
            host=args.host, port=args.port, model_store=model_store,
            llama_server=args.llama_server, llama_server_sha256=args.llama_server_sha256,
            observed_content_id=args.observed_content_id,
            observed_vulkan=args.observed_vulkan,
            **({"observed_vulkan_chat": True} if args.observed_vulkan_chat else {}),
            observed_chat_generation_timeout_seconds=observed_timeout,
            observed_chat_max_message_bytes=observed_message_limit,
            observed_chat_max_generation_tokens=args.observed_chat_max_generation_tokens,
            observed_chat_operation_timeout_seconds=args.observed_chat_operation_timeout_seconds,
            observed_chat_reasoning_mode=args.observed_chat_reasoning_mode or "model_default",
            **({"openai_compatible": True} if args.openai_compatible else {}),
            **({"openai_resident": True} if args.openai_resident else {}),
            **({"openai_resident_context_size": args.openai_resident_context_size}
               if args.openai_resident_context_size is not None else {}),
            **({"openai_tools": True} if args.openai_tools else {}),
            **({"openai_default_max_tokens": openai_default_tokens} if openai_default_tokens is not None else {}),
            **({"openai_verity_registration": tuple(args.openai_verity_registration)}
               if args.openai_verity_registration else {}),
        )
    elif args.command == "admitted":
        return _admitted_command(
            args.op,
            source=args.source,
            repo=args.repo,
            model_id=args.model_id,
            quantization=args.quantization,
            filename=args.filename,
            arch=args.arch,
            params_b=args.params_b,
            context=args.context,
            model_format=args.model_format,
            revision=args.revision,
            claim=args.claim,
            value=args.value,
            decision=args.decision,
            basis=args.basis,
            context_note=args.context_note,
            physical_gguf=args.physical_gguf,
        )
    elif args.command == "ov-run":
        if args.provider is None:
            parser.error("ov-run requires <model-id>")
        if not args.interactive and args.repository is None:
            parser.error("ov-run requires <model-id> <prompt>")
        from pathlib import Path
        from castlearq.openvino_inference import OpenVINOInferenceService
        store = model_store if model_store is not None else ModelStore()
        manifests = list(Path(str(store.root)).glob(f"{args.provider.replace('/', '__')}/*/manifest.json"))
        if not manifests:
            print("Artifact not found", file=sys.stderr)
            return 1
        if len(manifests) > 1:
            print("Ambiguous artifact: multiple manifests found for the given model id", file=sys.stderr)
            return 1
        svc = OpenVINOInferenceService(store)
        try:
            if args.interactive:
                for line in sys.stdin:
                    prompt = line.strip()
                    if not prompt:
                        continue
                    if prompt.lower() == "exit":
                        break
                    res = svc.generate(manifests[0], prompt, device=(args.backend or "CPU"), max_new_tokens=int(args.limit or 8))
                    print(res.text)
                    print(f"requested_backend={res.requested_backend} initialization_status={res.initialization_status} effective_device={res.effective_device}", file=sys.stderr)
                svc.close()
                return 0
            res = svc.generate(manifests[0], args.repository, device=(args.backend or "CPU"), max_new_tokens=int(args.limit or 8))
        except Exception as e:
            print(f"OpenVINO error: {e}", file=sys.stderr)
            try:
                svc.close()
            except Exception:
                pass
            return 1
        print(res.text)
        print(f"requested_backend={res.requested_backend} initialization_status={res.initialization_status} effective_device={res.effective_device}", file=sys.stderr)
        return 0
    elif args.command == "convert":
        if args.provider is None:
            parser.error("convert requires a model")
        precision = args.quantization or "fp16"
        if precision not in ("fp16", "int8", "int4"):
            parser.error("invalid precision")
        return convert_command(args.provider, precision=precision, model_store=model_store, **json_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
