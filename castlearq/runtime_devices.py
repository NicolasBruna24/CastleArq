# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0.

"""Runtime-reported devices and independently checked PCI identity."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import re
from typing import Callable

__all__ = [
    "DeviceEnumerationStatus",
    "DeviceIdentityStatus",
    "PhysicalDeviceIdentity",
    "RuntimeDevice",
    "parse_llama_devices",
    "parse_runtime_selected_device",
    "verify_device_pci_identity",
]


class DeviceEnumerationStatus(str, Enum):
    AVAILABLE = "available"
    NO_DEVICES = "no_devices"
    FAILED = "failed"
    UNKNOWN = "unknown"


class DeviceIdentityStatus(str, Enum):
    UNKNOWN = "unknown"
    VERIFIED = "verified"
    CONFLICT = "conflict"


@dataclass(frozen=True)
class PhysicalDeviceIdentity:
    """PCI identity; VERIFIED means BDF-to-IDs were checked through sysfs."""

    pci_bdf: str | None = None
    vendor_id: str | None = None
    device_id: str | None = None
    status: DeviceIdentityStatus = DeviceIdentityStatus.UNKNOWN
    source: str | None = None

    @property
    def verified(self) -> bool:
        return (
            self.status is DeviceIdentityStatus.VERIFIED
            and self.pci_bdf is not None
            and _PCI_BDF.fullmatch(self.pci_bdf) is not None
            and self.vendor_id is not None
            and self.device_id is not None
            and self.source == "linux-sysfs"
        )

    def matches(self, expected: "PhysicalDeviceIdentity") -> bool:
        if not self.verified:
            return False
        expected_vendor = _normalize_pci_id(expected.vendor_id)
        expected_device = _normalize_pci_id(expected.device_id)
        if expected_vendor is not None and self.vendor_id != expected_vendor:
            return False
        if expected_device is not None and self.device_id != expected_device:
            return False
        if expected.pci_bdf is not None and self.pci_bdf != expected.pci_bdf.lower():
            return False
        return any(
            value is not None
            for value in (expected.vendor_id, expected.device_id, expected.pci_bdf)
        )


def _normalize_pci_id(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.lower()
    return "0x" + normalized if re.fullmatch(r"[0-9a-f]{4}", normalized) else normalized


@dataclass(frozen=True)
class RuntimeDevice:
    """One runtime device reference and facts the runtime actually reported."""

    identifier: str
    backend: str
    name: str | None = None
    physical_identity: PhysicalDeviceIdentity | None = None
    memory_total_mib: int | None = None
    memory_available_mib: int | None = None


_DEVICE_ROW = re.compile(r"^\s*(Vulkan[0-9]+)\s*:\s*(.*?)\s*$", re.IGNORECASE)
_MEMORY = re.compile(
    r"\((?P<total>[0-9][0-9,]*)\s*MiB\s*,\s*"
    r"(?P<free>[0-9][0-9,]*)\s*MiB\s+free\)", re.IGNORECASE
)
_PCI_BDF = re.compile(r"(?<![0-9a-f])(?P<bdf>[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])(?![0-9a-f])", re.IGNORECASE)
_PCI_IDS = re.compile(r"\[(?P<vendor>[0-9a-f]{4}):(?P<device>[0-9a-f]{4})\]", re.IGNORECASE)
_SELECTED_DEVICE = re.compile(
    r"using device\s+(?P<identifier>Vulkan[0-9]+)\s+\((?P<detail>.+)",
    re.IGNORECASE,
)


def _identity_from_text(text: str) -> PhysicalDeviceIdentity | None:
    bdf_match = _PCI_BDF.search(text)
    ids_match = _PCI_IDS.search(text)
    if bdf_match is None and ids_match is None:
        return None
    return PhysicalDeviceIdentity(
        pci_bdf=bdf_match.group("bdf").lower() if bdf_match else None,
        vendor_id=("0x" + ids_match.group("vendor").lower()) if ids_match else None,
        device_id=("0x" + ids_match.group("device").lower()) if ids_match else None,
        status=DeviceIdentityStatus.UNKNOWN,
        source="llama-runtime" if ids_match or bdf_match else None,
    )


def parse_llama_devices(text: str | None) -> tuple[RuntimeDevice, ...]:
    """Parse Vulkan device rows without inferring identity from order/name."""
    if not isinstance(text, str):
        return ()
    devices: list[RuntimeDevice] = []
    for line in text.splitlines():
        match = _DEVICE_ROW.match(line)
        if match is None:
            continue
        identifier = match.group(1)
        detail = match.group(2).strip()
        memory = _MEMORY.search(detail)
        memory_total = memory_available = None
        if memory:
            memory_total = int(memory.group("total").replace(",", ""))
            memory_available = int(memory.group("free").replace(",", ""))
            detail = detail[:memory.start()].rstrip()
        identity = _identity_from_text(detail)
        # Strip only an explicit PCI token; names remain runtime-reported text.
        detail = _PCI_IDS.sub("", detail)
        detail = _PCI_BDF.sub("", detail).strip()
        devices.append(RuntimeDevice(
            identifier=identifier,
            backend="Vulkan",
            name=detail or None,
            physical_identity=identity,
            memory_total_mib=memory_total,
            memory_available_mib=memory_available,
        ))
    return tuple(devices)


def parse_runtime_selected_device(text: str | None) -> RuntimeDevice | None:
    """Parse llama.cpp's actual ``using device`` line from captured logs."""
    if not isinstance(text, str):
        return None
    for line in text.splitlines():
        match = _SELECTED_DEVICE.search(line)
        if match is None:
            continue
        identifier = match.group("identifier")
        detail = match.group("detail").strip()
        # Runtime output may append ``(BDF) - ...`` after the device name.
        detail = re.sub(r"\s+-\s+.*$", "", detail)
        identity = _identity_from_text(detail)
        if identity and identity.pci_bdf:
            # Remove only the address suffix; the name may contain parentheses.
            detail = re.sub(r"\s*\(" + re.escape(identity.pci_bdf) + r"\)\s*$", "", detail, flags=re.IGNORECASE)
        # The final close parenthesis wraps the device name in llama's log.
        if detail.endswith(")"):
            detail = detail[:-1].rstrip()
        detail = _PCI_IDS.sub("", detail).strip()
        return RuntimeDevice(
            identifier=identifier,
            backend="Vulkan",
            name=detail or None,
            physical_identity=identity,
        )
    return None


PciReader = Callable[[str], tuple[str, str] | None]


def _read_sysfs_pci_ids(pci_bdf: str) -> tuple[str, str] | None:
    if _PCI_BDF.fullmatch(pci_bdf) is None:
        return None
    base = Path("/sys/bus/pci/devices") / pci_bdf.lower()
    try:
        vendor = (base / "vendor").read_text(encoding="ascii").strip().lower()
        device = (base / "device").read_text(encoding="ascii").strip().lower()
    except (OSError, UnicodeError):
        return None
    if re.fullmatch(r"0x[0-9a-f]{4}", vendor) and re.fullmatch(r"0x[0-9a-f]{4}", device):
        return vendor, device
    return None


def verify_device_pci_identity(
    device: RuntimeDevice,
    *,
    pci_reader: PciReader = _read_sysfs_pci_ids,
) -> RuntimeDevice:
    """Enrich a runtime-reported BDF only when Linux sysfs confirms its IDs."""
    identity = device.physical_identity
    if identity is None or identity.pci_bdf is None:
        return device
    if _PCI_BDF.fullmatch(identity.pci_bdf) is None:
        if identity.status is not DeviceIdentityStatus.VERIFIED:
            return device
        return RuntimeDevice(
            identifier=device.identifier,
            backend=device.backend,
            name=device.name,
            physical_identity=PhysicalDeviceIdentity(
                pci_bdf=identity.pci_bdf,
                vendor_id=identity.vendor_id,
                device_id=identity.device_id,
                status=DeviceIdentityStatus.UNKNOWN,
                source=None,
            ),
            memory_total_mib=device.memory_total_mib,
            memory_available_mib=device.memory_available_mib,
        )
    actual = pci_reader(identity.pci_bdf)
    if actual is None:
        return device
    vendor, pci_device = (value.lower() for value in actual)
    if not (re.fullmatch(r"0x[0-9a-f]{4}", vendor) and re.fullmatch(r"0x[0-9a-f]{4}", pci_device)):
        return device
    reported_conflict = (
        (identity.vendor_id is not None and identity.vendor_id.lower() != vendor)
        or (identity.device_id is not None and identity.device_id.lower() != pci_device)
    )
    checked = PhysicalDeviceIdentity(
        pci_bdf=identity.pci_bdf.lower(),
        vendor_id=vendor,
        device_id=pci_device,
        status=DeviceIdentityStatus.CONFLICT if reported_conflict else DeviceIdentityStatus.VERIFIED,
        source="linux-sysfs",
    )
    return RuntimeDevice(
        identifier=device.identifier,
        backend=device.backend,
        name=device.name,
        physical_identity=checked,
        memory_total_mib=device.memory_total_mib,
        memory_available_mib=device.memory_available_mib,
    )
