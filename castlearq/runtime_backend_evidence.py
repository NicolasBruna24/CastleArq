# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0.

"""Typed dynamic evidence for one selected runtime backend target."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from .runtime_devices import DeviceEnumerationStatus, RuntimeDevice

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .runtimes import RuntimeCapability


class BackendEvidenceState(str, Enum):
    ANNOUNCED = "announced"
    NOT_ANNOUNCED = "not_announced"
    ENUMERATION_FAILED = "enumeration_failed"
    ENUMERATION_UNKNOWN = "enumeration_unknown"
    INVALID = "invalid"


@dataclass(frozen=True)
class RuntimeBackendEvidence:
    """Snapshot of detector facts bound to the selected target.

    This deliberately carries only backend-related capability facts, not a
    second RuntimeCapability. It says nothing about model loading, Vulkan
    initialization, physical PCI identity, or GPU offload.
    """

    runtime_name: str
    runtime_names: tuple[str, ...]
    executable_path: str | None
    version: str | None
    detected_backends: tuple[str, ...]
    enumeration_status: DeviceEnumerationStatus
    devices: tuple[RuntimeDevice, ...]
    target_runtime: str
    requested_backend: str
    requested_device: str | None
    selected_device: RuntimeDevice | None
    state: BackendEvidenceState

    @classmethod
    def from_target(
        cls, capability: RuntimeCapability, target: object
    ) -> "RuntimeBackendEvidence":
        """Bind existing resolved capability facts to the chosen target."""
        requested = getattr(target, "backend", None)
        requested_backend = getattr(target, "requested_backend", None)
        device_argument = getattr(target, "requested_device_argument", None)
        runtime = getattr(target, "runtime", None)
        selected = getattr(target, "runtime_device", None)
        names = (capability.name, *capability.compatibility_names)

        if (
            not capability.available
            or not capability.executable_path
            or not capability.version
            or not isinstance(requested, str)
            or not requested
            or requested_backend != requested
            or runtime not in names
            or (selected is not None and type(selected) is not RuntimeDevice)
        ):
            state = BackendEvidenceState.INVALID
        elif requested not in ("CPU", "Vulkan"):
            # CA-08.7 deliberately covers only the existing llama CPU/Vulkan
            # path; other backends retain their current evidence contract.
            state = BackendEvidenceState.INVALID
        elif requested in capability.supported_backends:
            if requested == "Vulkan":
                listed = next(
                    (device for device in capability.devices
                     if device.identifier == device_argument), None
                )
                if (
                    capability.device_enumeration_status
                    is not DeviceEnumerationStatus.AVAILABLE
                    or listed is None
                    or selected != listed
                    or selected is None
                    or selected.backend != "Vulkan"
                ):
                    state = BackendEvidenceState.INVALID
                else:
                    state = BackendEvidenceState.ANNOUNCED
            elif requested == "CPU":
                state = BackendEvidenceState.ANNOUNCED
            else:
                state = BackendEvidenceState.ANNOUNCED
        elif requested == "Vulkan":
            if capability.device_enumeration_status in (
                DeviceEnumerationStatus.AVAILABLE,
                DeviceEnumerationStatus.NO_DEVICES,
            ):
                state = BackendEvidenceState.NOT_ANNOUNCED
            elif capability.device_enumeration_status is DeviceEnumerationStatus.FAILED:
                state = BackendEvidenceState.ENUMERATION_FAILED
            else:
                state = BackendEvidenceState.ENUMERATION_UNKNOWN
        elif requested == "CPU":
            state = BackendEvidenceState.NOT_ANNOUNCED

        return cls(
            runtime_name=capability.name,
            runtime_names=tuple(names),
            executable_path=capability.executable_path,
            version=capability.version,
            detected_backends=tuple(capability.supported_backends),
            enumeration_status=capability.device_enumeration_status,
            devices=tuple(capability.devices),
            target_runtime=runtime,
            requested_backend=requested,
            requested_device=device_argument,
            selected_device=selected,
            state=state,
        )

    def is_valid_for(
        self, capability: RuntimeCapability, runtime_name: str, backend: str | None
    ) -> bool:
        """Check that evidence still describes this runtime and target."""
        if not self.matches_evaluation(runtime_name, backend):
            return False
        snapshot_matches = (
            self.runtime_name == getattr(capability, "name", None)
            and self.runtime_names == (
                getattr(capability, "name", None),
                *getattr(capability, "compatibility_names", ()),
            )
            and self.executable_path == getattr(capability, "executable_path", None)
            and self.version == getattr(capability, "version", None)
            and self.detected_backends == getattr(capability, "supported_backends", None)
            and self.enumeration_status is getattr(
                capability, "device_enumeration_status", None
            )
            and self.devices == getattr(capability, "devices", None)
        )
        return snapshot_matches

    def matches_evaluation(self, runtime_name: str, backend: str | None) -> bool:
        """Check evidence against the evaluator's canonical runtime/backend."""
        return (
            self.is_self_consistent()
            and isinstance(runtime_name, str)
            and runtime_name in self.runtime_names
            and self.target_runtime in self.runtime_names
            and isinstance(backend, str)
            and self.requested_backend.lower() == backend.lower()
        )

    def is_self_consistent(self) -> bool:
        """Reject malformed or contradictory evidence without runtime input."""
        if (
            not isinstance(self.runtime_name, str)
            or not isinstance(self.executable_path, str)
            or not self.executable_path
            or not isinstance(self.version, str)
            or not self.version
            or not isinstance(self.runtime_names, tuple)
            or not all(isinstance(name, str) and name for name in self.runtime_names)
            or not isinstance(self.detected_backends, tuple)
            or not all(isinstance(name, str) and name for name in self.detected_backends)
            or not isinstance(self.enumeration_status, DeviceEnumerationStatus)
            or not isinstance(self.devices, tuple)
            or any(type(device) is not RuntimeDevice for device in self.devices)
            or not isinstance(self.target_runtime, str)
            or not isinstance(self.requested_backend, str)
            or not self.requested_backend
            or (self.requested_device is not None
                and not isinstance(self.requested_device, str))
            or (self.selected_device is not None
                and type(self.selected_device) is not RuntimeDevice)
            or not isinstance(self.state, BackendEvidenceState)
        ):
            return False
        if self.state is BackendEvidenceState.ANNOUNCED:
            if self.requested_backend not in self.detected_backends:
                return False
            if self.requested_backend == "Vulkan":
                listed = next(
                    (device for device in self.devices
                     if device.identifier == self.requested_device), None
                )
                return (
                    self.enumeration_status is DeviceEnumerationStatus.AVAILABLE
                    and listed is not None
                    and self.selected_device == listed
                    and listed.backend == "Vulkan"
                )
            return True
        if self.state is BackendEvidenceState.NOT_ANNOUNCED:
            return (
                self.requested_backend not in self.detected_backends
                and (
                    self.requested_backend != "Vulkan"
                    or self.enumeration_status in (
                        DeviceEnumerationStatus.AVAILABLE,
                        DeviceEnumerationStatus.NO_DEVICES,
                    )
                )
                and not any(
                    device.backend.lower() == self.requested_backend.lower()
                    for device in self.devices
                )
            )
        if self.state is BackendEvidenceState.ENUMERATION_FAILED:
            return self.enumeration_status is DeviceEnumerationStatus.FAILED
        if self.state is BackendEvidenceState.ENUMERATION_UNKNOWN:
            return self.enumeration_status is DeviceEnumerationStatus.UNKNOWN
        return False
