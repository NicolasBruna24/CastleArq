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

"""Pure classifier for runtime-reported GPU layer-offload evidence.

Inspects only captured stdout/stderr from a controlled llama.cpp
invocation. It never executes commands, reads files, touches the
environment, or persists data.

Scope: runtime-reported layer *placement* for one inference run, not
independently measured GPU utilization or proof of GPU computation.
"""

from dataclasses import dataclass
from enum import Enum
import re

from .runtime_devices import RuntimeDevice, parse_runtime_selected_device


#: Normalized runtime identity (leading ``version:`` prefix stripped) for
#: which the final-report format below was validated against real output.
SUPPORTED_RUNTIME_VERSION = "0.4.0-dev (build 10909, commit a2878d30d)"
SUPPORTED_RUNTIME_VERSION_LLAMA_090 = "0.9.0-dev (build 1, commit cd959ba)"

SUPPORTED_RUNTIME_VERSIONS = frozenset({SUPPORTED_RUNTIME_VERSION})


#: Runtime versions allowed for CPU/Vulkan backend.
#: Only build 10909 is valid; build 11776 (SYCL) is not admitted.
SUPPORTED_RUNTIME_VERSIONS_CPU_VULKAN = frozenset({
    SUPPORTED_RUNTIME_VERSION,
    SUPPORTED_RUNTIME_VERSION_LLAMA_090,
})
_VALIDATED_ZERO_REPORT_VERSIONS = frozenset({SUPPORTED_RUNTIME_VERSION_LLAMA_090})

#: Runtime versions allowed for SYCL backend.
#: Only build 11776 is valid; build 10909 (CPU/Vulkan) is not admitted.
SUPPORTED_RUNTIME_VERSIONS_SYCL = frozenset({"0.7.0-dev (build 11776, commit ead9f3205)"})
#: Exact final-report line observed in build 10909 stderr, e.g.
#: ``load_tensors: offloaded 23/23 layers to GPU``. ASCII digits only.
_FINAL_COUNT = re.compile(
    r"(?:[0-9]+\.[0-9]{2}\.[0-9]{3}\.[0-9]{3} I )?"
    r"load_tensors:[ \t]*offloaded[ \t]+([0-9]+)[ \t]*/[ \t]*([0-9]+)"
    r"[ \t]+layers[ \t]+to[ \t]+GPU"
)
_FINAL_CANDIDATE = re.compile(
    r"load_tensors:[^\r\n]*offloaded[^\r\n]*layers[ \t]+to[ \t]+GPU",
    re.IGNORECASE,
)

#: Sanity cap for a plausible layer total; larger totals are malformed.
_MAX_PLAUSIBLE_LAYERS = 1_000_000


class OffloadStatus(str, Enum):
    """Tri-state outcome of offload-evidence classification."""

    CONFIRMED = "confirmed"
    NOT_CONFIRMED = "not_confirmed"
    UNKNOWN = "unknown"


class OffloadPlacement(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    NONE = "none"
    UNKNOWN = "unknown"


class OffloadEvidenceCategory(str, Enum):
    """Short normalized reason for the classification."""

    FINAL_COUNT = "final_count"
    NO_OFFLOAD = "no_offload"
    NO_FINAL_COUNT = "no_final_count"
    CONFLICTING_REPORTS = "conflicting_reports"
    MALFORMED_COUNT = "malformed_count"
    UNVALIDATED_ZERO = "unvalidated_zero"
    NONZERO_EXIT = "nonzero_exit"
    TIMEOUT = "timeout"
    LAUNCH_FAILURE = "launch_failure"
    NOT_EXECUTED = "not_executed"
    UNSUPPORTED_VERSION = "unsupported_version"


@dataclass(frozen=True)
class GpuOffloadEvidence:
    """In-memory, per-run assessment of runtime-reported layer placement.

    Runtime version and exact final report lines retain classification
    provenance. ``backend`` is only the requested target context.
    """

    status: OffloadStatus
    evidence_category: str
    offloaded_layers: int | None = None
    total_layers: int | None = None
    source_stream: str | None = None
    runtime_version: str | None = None
    backend: str | None = None
    placement: OffloadPlacement = OffloadPlacement.UNKNOWN
    evidence_lines: tuple[str, ...] = ()
    runtime_device: RuntimeDevice | None = None



def normalize_runtime_version(version: str | None) -> str | None:
    """Strip a leading ``version:`` prefix; ``None`` when empty."""
    if not isinstance(version, str):
        return None
    text = version.strip()
    if not text:
        return None
    if text.lower().startswith("version:"):
        text = text[len("version:"):].strip()
        if not text:
            return None
    return text


def _unknown(category: OffloadEvidenceCategory, version: str | None = None,
              backend: str | None = None, *,
              evidence_lines: tuple[str, ...] = (),
              runtime_device: RuntimeDevice | None = None) -> GpuOffloadEvidence:
    return GpuOffloadEvidence(
        status=OffloadStatus.UNKNOWN,
        evidence_category=category.value,
        runtime_version=version,
        backend=backend,
        evidence_lines=evidence_lines,
        runtime_device=runtime_device,
    )


def _reported_lines(stdout: str | None, stderr: str | None) -> tuple[str, ...]:
    return tuple(
        line.strip()
        for text in (stdout, stderr)
        if isinstance(text, str)
        for line in text.splitlines()
        if _FINAL_CANDIDATE.search(line)
    )


def assess_gpu_offload(
    stdout: str | None,
    stderr: str | None,
    exit_code: int | None,
    *,
    timed_out: bool = False,
    launch_failed: bool = False,
    not_executed: bool = False,
    runtime_version: str | None = None,
    backend: str | None = None,
) -> GpuOffloadEvidence:
    """Classify runtime-reported layer offload for one inference run.

    Pure: no subprocess, file I/O, env access, or persistence.
    Precedence: not_executed > launch_failed > timed_out > nonzero exit
    > unsupported version > parse. Explicit zero counts are ``NOT_CONFIRMED``
    only for the runtime version whose final-count format was verified.
    """
    runtime_device = parse_runtime_selected_device(
        f"{stdout or ''}\n{stderr or ''}"
    )
    report_lines = _reported_lines(stdout, stderr)
    if not_executed:
        return _unknown(OffloadEvidenceCategory.NOT_EXECUTED,
                        runtime_version, backend,
                        evidence_lines=report_lines,
                        runtime_device=runtime_device)
    if launch_failed:
        return _unknown(OffloadEvidenceCategory.LAUNCH_FAILURE,
                        runtime_version, backend,
                        evidence_lines=report_lines,
                        runtime_device=runtime_device)
    if timed_out:
        return _unknown(OffloadEvidenceCategory.TIMEOUT, runtime_version, backend,
                        evidence_lines=report_lines,
                        runtime_device=runtime_device)
    if not isinstance(exit_code, bool) and exit_code != 0:
        return _unknown(OffloadEvidenceCategory.NONZERO_EXIT,
                        runtime_version, backend,
                        evidence_lines=report_lines,
                        runtime_device=runtime_device)
    # --- Backend-aware version validation ---
    norm_version = normalize_runtime_version(runtime_version)

    if backend is None:
        # No backend supplied: fail-closed, no ambiguous admission.
        return _unknown(OffloadEvidenceCategory.UNSUPPORTED_VERSION,
                        runtime_version, backend,
                        evidence_lines=report_lines,
                        runtime_device=runtime_device)
    elif backend in ("CPU", "VULKAN"):
        allowed = SUPPORTED_RUNTIME_VERSIONS_CPU_VULKAN
    elif backend == "SYCL":
        allowed = SUPPORTED_RUNTIME_VERSIONS_SYCL
    else:
        # Desconocido -> fail-closed
        return _unknown(OffloadEvidenceCategory.UNSUPPORTED_VERSION,
                        runtime_version, backend,
                        evidence_lines=report_lines,
                        runtime_device=runtime_device)

    if norm_version not in allowed:
        return _unknown(OffloadEvidenceCategory.UNSUPPORTED_VERSION,
                        runtime_version, backend,
                        evidence_lines=report_lines,
                        runtime_device=runtime_device)
    # -------------------------------------------

    found: list[tuple[int, int, str, str]] = []
    malformed_lines: list[tuple[str, str]] = []
    for text, stream in ((stdout, "stdout"), (stderr, "stderr")):
        if not isinstance(text, str) or not text:
            continue
        for line in text.splitlines():
            match = _FINAL_COUNT.fullmatch(line)
            if match is None:
                if _FINAL_CANDIDATE.search(line):
                    malformed_lines.append((line.strip(), stream))
                continue
            try:
                off = int(match.group(1))
                tot = int(match.group(2))
            except ValueError:
                return _unknown(
                    OffloadEvidenceCategory.MALFORMED_COUNT,
                    runtime_version)
            found.append((off, tot, stream, line.strip()))
    if malformed_lines:
        return _unknown(
            OffloadEvidenceCategory.MALFORMED_COUNT,
            runtime_version,
            backend,
            evidence_lines=tuple(line for line, _ in malformed_lines),
            runtime_device=runtime_device,
        )
    if not found:
        return _unknown(OffloadEvidenceCategory.NO_FINAL_COUNT,
                        runtime_version, backend, runtime_device=runtime_device)
    distinct = {(off, tot) for off, tot, _, _ in found}
    if len(distinct) > 1:
        return _unknown(OffloadEvidenceCategory.CONFLICTING_REPORTS,
                        runtime_version, backend,
                        evidence_lines=tuple(line for _, _, _, line in found),
                        runtime_device=runtime_device)
    off, tot = next(iter(distinct))
    if tot <= 0 or tot > _MAX_PLAUSIBLE_LAYERS or off < 0 or off > tot:
        return _unknown(OffloadEvidenceCategory.MALFORMED_COUNT,
                        runtime_version, backend,
                        evidence_lines=tuple(line for _, _, _, line in found),
                        runtime_device=runtime_device)
    if off == 0:
        if norm_version in _VALIDATED_ZERO_REPORT_VERSIONS:
            streams = {stream for _, _, stream, _ in found}
            return GpuOffloadEvidence(
                status=OffloadStatus.NOT_CONFIRMED,
                evidence_category=OffloadEvidenceCategory.NO_OFFLOAD.value,
                offloaded_layers=off,
                total_layers=tot,
                source_stream=("stderr" if "stderr" in streams else "stdout"),
                runtime_version=runtime_version,
                backend=backend,
                placement=OffloadPlacement.NONE,
                evidence_lines=tuple(line for _, _, _, line in found),
                runtime_device=runtime_device,
            )
        return _unknown(
            OffloadEvidenceCategory.UNVALIDATED_ZERO,
            runtime_version,
            backend,
            evidence_lines=tuple(line for _, _, _, line in found),
            runtime_device=runtime_device,
        )
    streams = {stream for _, _, stream, _ in found}
    source = "stderr" if "stderr" in streams else next(iter(streams))
    return GpuOffloadEvidence(
        status=OffloadStatus.CONFIRMED,
        evidence_category=OffloadEvidenceCategory.FINAL_COUNT.value,
        offloaded_layers=off,
        total_layers=tot,
        source_stream=source,
        runtime_version=runtime_version,
        backend=backend,
        placement=(OffloadPlacement.COMPLETE if off == tot else OffloadPlacement.PARTIAL),
        evidence_lines=tuple(line for _, _, _, line in found),
        runtime_device=runtime_device,
    )
