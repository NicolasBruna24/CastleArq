# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0.

"""Application operations and metadata shared by the Model Hub callers."""

from __future__ import annotations

from dataclasses import dataclass

from . import json_output
from .acquisition_service import ModelAcquisitionService
from .admitted_commands import ensure_discovered_repository
from .discovery import DiscoveredArtifact, ModelCandidate, ModelVariant
from .discovery_selection import select_gguf_files
from .downloads.control import AcquisitionControl
from .hardware import detect_hardware


@dataclass(frozen=True)
class ArtifactSelection:
    repository: str
    filename: str
    revision: str


def select_preview(
    variants: tuple[ModelVariant, ...], filename: str, *, revision: str | None = None,
) -> tuple[tuple[DiscoveredArtifact, ...], ModelCandidate]:
    artifacts = select_gguf_files(variants, filename=filename, revision=revision)
    candidate = next(variant.candidate for variant in variants if artifacts[0] in variant.artifacts)
    return artifacts, candidate


def _observed(value):
    return json_output.unknown("not_observed") if value is None else json_output.known(value)


def artifact_metadata(artifact: DiscoveredArtifact) -> dict:
    quantization = artifact.declared_quantization
    return {
        "provider": artifact.source,
        "repository": artifact.repository,
        "revision": _observed(artifact.revision),
        "filename": artifact.filename,
        "format": artifact.format,
        "quantization": _observed(None if quantization == "Unknown" else quantization),
        "declared_size": _observed(artifact.declared_size),
        "declared_sha256": _observed(artifact.declared_sha256),
    }


def preview_selection(
    artifacts: tuple[DiscoveredArtifact, ...], candidate: ModelCandidate, *, hardware_provider=detect_hardware,
) -> dict:
    artifact = artifacts[0]
    size = sum(item.declared_size for item in artifacts) if all(
        item.declared_size is not None for item in artifacts
    ) else None
    split = ({
        "entrypoint": artifact.filename, "files": [artifact_metadata(item) for item in artifacts],
    } if len(artifacts) > 1 else {})
    ram = hardware_provider().memory.total_bytes if size else None
    if size and ram:
        screen = "weights_fit" if size < ram else "weights_exceed_or_fill_ram"
    else:
        screen = "insufficient_evidence"
    return {
        **artifact_metadata(artifact),
        **split,
        "license": _observed(getattr(candidate, "declared_license", None)),
        "required_disk_bytes": _observed(size),
        "compatibility_estimate": {
            "status": "insufficient_evidence",
            "architecture": candidate.declared_architecture,
            "backend": "CPU",
            "weights_screen": screen,
            "weights_bytes_estimate": size,
            "installed_ram_bytes": ram,
            "assumptions": ["Fully resident CPU weights approximated by the declared file size."],
            "limitations": [
                "Installed RAM is not free RAM. Context, runtime overhead and GPU offload are excluded.",
                "Architecture, runtime support and execution admission require local evidence.",
            ],
        },
    }


def acquire_selected(
    service: ModelAcquisitionService, selection: ArtifactSelection, *, control: AcquisitionControl | None = None,
):
    if control:
        control.checkpoint()
    model_id = ensure_discovered_repository("huggingface", selection.repository)
    return service.acquire_pinned(
        model_id, repository=selection.repository, filename=selection.filename,
        revision=selection.revision, **({"control": control} if control else {}),
    )
