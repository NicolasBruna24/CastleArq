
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

"""Runtime and backend selection for validated local artifacts."""

from dataclasses import dataclass
from enum import Enum

from .compatibility import CompatibilityResult, CompatibilityStatus
from .execution import ExecutableArtifact, ExecutionTarget
from .runtime_devices import PhysicalDeviceIdentity, RuntimeDevice
from .runtimes import RuntimeCapability


class SelectionErrorCode(str, Enum):
    INCOMPATIBLE_MODEL = "incompatible_model"
    UNKNOWN_COMPATIBILITY = "unknown_compatibility"
    RUNTIME_UNAVAILABLE = "runtime_unavailable"
    RUNTIME_MISMATCH = "runtime_mismatch"
    FORMAT_UNSUPPORTED = "format_unsupported"
    BACKEND_UNSUPPORTED = "backend_unsupported"
    CPU_FALLBACK_UNAVAILABLE = "cpu_fallback_unavailable"
    DEVICE_NOT_FOUND = "device_not_found"
    DEVICE_SELECTION_REQUIRED = "device_selection_required"
    DEVICE_IDENTITY_UNKNOWN = "device_identity_unknown"
    DEVICE_IDENTITY_MISMATCH = "device_identity_mismatch"


class RuntimeSelectionError(Exception):
    """Raised when compatibility cannot be satisfied by a runtime capability."""

    def __init__(self, code: SelectionErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class RuntimeSelection:
    target: ExecutionTarget
    warnings: tuple[str, ...] = ()


class RuntimeBackendSelector:
    """Combine compatibility facts with one detected runtime capability."""

    def select(
        self,
        compatibility: CompatibilityResult,
        capability: RuntimeCapability,
        executable_artifact: ExecutableArtifact,
        *,
        allow_cpu_fallback: bool = False,
        requested_backend: str | None = None,
        requested_device_id: str | None = None,
        requested_physical_identity: PhysicalDeviceIdentity | None = None,
    ) -> RuntimeSelection:
        # B9.78: the legacy INCOMPATIBLE/UNKNOWN verdict is no longer an
        # admission gate. Strict admission already decided whether execution may
        # proceed (B9.19 section 7) and is the sole authority. What remains here
        # is selection only: which runtime and which backend. A marginal verdict
        # still produces its resource-constrained warning, because that is
        # advice about the target, not a decision about permission.
        if not capability.invocable:
            raise RuntimeSelectionError(
                SelectionErrorCode.RUNTIME_UNAVAILABLE,
                "Selected runtime is not available for invocation",
            )
        if not capability.supports_runtime_name(
            compatibility.recommended_runtime or ""
        ):
            raise RuntimeSelectionError(
                SelectionErrorCode.RUNTIME_MISMATCH,
                "Compatibility recommendation does not match runtime capability",
            )
        if executable_artifact.artifact.format.upper() not in {
            value.upper() for value in capability.supported_formats
        }:
            raise RuntimeSelectionError(
                SelectionErrorCode.FORMAT_UNSUPPORTED,
                "Artifact format is not supported by the runtime",
            )

        # If requested_backend is explicitly provided, use it directly
        # otherwise fall back to the compatibility recommended_backend
        if requested_backend is not None:
            if requested_backend in capability.supported_backends:
                recommended_backend = requested_backend
            else:
                raise RuntimeSelectionError(
                    SelectionErrorCode.BACKEND_UNSUPPORTED,
                    f"Requested backend '{requested_backend}' is not supported by the runtime",
                )
        else:
            recommended_backend = compatibility.recommended_backend
        
        if recommended_backend in capability.supported_backends:
            runtime_device: RuntimeDevice | None = None
            device_argument: str | None = None
            if recommended_backend == "Vulkan" and capability.devices:
                if requested_device_id is None:
                    if len(capability.devices) != 1:
                        raise RuntimeSelectionError(
                            SelectionErrorCode.DEVICE_SELECTION_REQUIRED,
                            "A Vulkan device must be selected explicitly when the runtime enumerates multiple devices",
                        )
                    runtime_device = capability.devices[0]
                else:
                    runtime_device = next(
                        (item for item in capability.devices if item.identifier == requested_device_id),
                        None,
                    )
                    if runtime_device is None:
                        raise RuntimeSelectionError(
                            SelectionErrorCode.DEVICE_NOT_FOUND,
                            f"Requested Vulkan device '{requested_device_id}' is not enumerated",
                        )
                if requested_physical_identity is not None:
                    actual_identity = runtime_device.physical_identity
                    if (
                        actual_identity is not None
                        and actual_identity.verified
                        and not actual_identity.matches(requested_physical_identity)
                    ):
                        raise RuntimeSelectionError(
                            SelectionErrorCode.DEVICE_IDENTITY_MISMATCH,
                            "Enumerated Vulkan device does not match the requested physical identity",
                        )
                device_argument = capability.backend_argument(
                    recommended_backend, runtime_device.identifier
                )
            else:
                device_argument = capability.backend_argument(recommended_backend)
                if requested_device_id is not None:
                    raise RuntimeSelectionError(
                        SelectionErrorCode.DEVICE_NOT_FOUND,
                        f"Requested device '{requested_device_id}' is not enumerated",
                    )
                if requested_physical_identity is not None:
                    raise RuntimeSelectionError(
                        SelectionErrorCode.DEVICE_IDENTITY_UNKNOWN,
                        "Requested physical device identity cannot be verified from the available runtime evidence",
                    )
            warnings = (
                ("Compatibility is marginal; execution may be resource constrained.",)
                if compatibility.status == CompatibilityStatus.MARGINAL
                else ()
            )
            return RuntimeSelection(
                ExecutionTarget(
                    runtime=capability.name,
                    backend=recommended_backend,
                    requested_backend=recommended_backend,
                    requested_device_argument=device_argument,
                    runtime_device=runtime_device,
                    required_physical_identity=requested_physical_identity,
                ),
                warnings,
            )

        if allow_cpu_fallback and "CPU" in capability.supported_backends:
            warning = (
                "Explicit CPU fallback selected because the recommended backend "
                "is unavailable."
            )
            return RuntimeSelection(
                ExecutionTarget(
                    runtime=capability.name,
                    backend="CPU",
                    requested_backend="CPU",
                    requested_device_argument=capability.backend_argument("CPU"),
                ),
                (warning,),
            )
        raise RuntimeSelectionError(
            SelectionErrorCode.BACKEND_UNSUPPORTED,
            "Recommended backend is not supported by the runtime",
        )

    # B9.78: ``_validate_compatibility`` is retained for callers that still
    # consult it, but it is no longer part of ``select()``. The legacy
    # INCOMPATIBLE/UNKNOWN verdict may not refuse execution now that strict
    # admission is the authority.
    @staticmethod
    def _validate_compatibility(result: CompatibilityResult) -> None:
        if result.status == CompatibilityStatus.INCOMPATIBLE:
            raise RuntimeSelectionError(
                SelectionErrorCode.INCOMPATIBLE_MODEL,
                "Model compatibility is explicitly incompatible",
            )
        if result.status == CompatibilityStatus.UNKNOWN:
            raise RuntimeSelectionError(
                SelectionErrorCode.UNKNOWN_COMPATIBILITY,
                "Model compatibility is unknown",
            )
