import unittest

from castlearq.runtime_devices import (
    DeviceIdentityStatus,
    PhysicalDeviceIdentity,
    RuntimeDevice,
    parse_llama_devices,
    parse_runtime_selected_device,
    verify_device_pci_identity,
)


class RuntimeDeviceTests(unittest.TestCase):
    def test_list_device_name_and_memory_are_reported_without_pci_inference(self):
        (device,) = parse_llama_devices(
            "Available devices:\n"
            "  Vulkan0: Intel(R) Graphics (BMG G31) (32656 MiB, 26055 MiB free)"
        )
        self.assertEqual(device.identifier, "Vulkan0")
        self.assertEqual(device.name, "Intel(R) Graphics (BMG G31)")
        self.assertEqual(device.memory_total_mib, 32656)
        self.assertEqual(device.memory_available_mib, 26055)
        self.assertIsNone(device.physical_identity)

    def test_runtime_bdf_stays_unverified_without_sysfs(self):
        device = parse_runtime_selected_device(
            "llama_prepare_model_devices: using device Vulkan0 "
            "(Intel(R) Graphics (BMG G31)) (0000:03:00.0) - 26055 MiB free"
        )
        self.assertIsNotNone(device)
        assert device is not None
        self.assertEqual(device.identifier, "Vulkan0")
        self.assertEqual(device.name, "Intel(R) Graphics (BMG G31)")
        self.assertEqual(device.physical_identity.pci_bdf, "0000:03:00.0")
        self.assertFalse(device.physical_identity.verified)

    def test_sysfs_correlates_runtime_bdf_to_pci_ids(self):
        device = parse_runtime_selected_device(
            "using device Vulkan0 (Intel Graphics (BMG G31)) (0000:03:00.0)"
        )
        assert device is not None
        verified = verify_device_pci_identity(
            device, pci_reader=lambda bdf: ("0x8086", "0xe223")
        )
        identity = verified.physical_identity
        self.assertIs(identity.status, DeviceIdentityStatus.VERIFIED)
        self.assertTrue(identity.verified)
        self.assertEqual(identity.vendor_id, "0x8086")
        self.assertEqual(identity.device_id, "0xe223")
        self.assertEqual(identity.source, "linux-sysfs")

    def test_conflicting_runtime_ids_and_sysfs_remain_conflict(self):
        device = RuntimeDevice(
            identifier="Vulkan0",
            backend="Vulkan",
            physical_identity=PhysicalDeviceIdentity(
                pci_bdf="0000:03:00.0",
                vendor_id="0x8086",
                device_id="0xffff",
            ),
        )
        verified = verify_device_pci_identity(
            device, pci_reader=lambda bdf: ("0x8086", "0xe223")
        )
        self.assertIs(verified.physical_identity.status, DeviceIdentityStatus.CONFLICT)
        self.assertFalse(verified.physical_identity.verified)

    def test_sysfs_failure_preserves_unknown_identity(self):
        device = parse_runtime_selected_device(
            "using device Vulkan0 (Intel Graphics) (0000:03:00.0)"
        )
        assert device is not None
        result = verify_device_pci_identity(device, pci_reader=lambda _: None)
        self.assertIs(result.physical_identity.status, DeviceIdentityStatus.UNKNOWN)
        self.assertFalse(result.physical_identity.verified)

    def test_malformed_bdf_does_not_call_sysfs_reader_or_verify_identity(self):
        calls = []
        device = RuntimeDevice(
            identifier="Vulkan1",
            backend="Vulkan",
            physical_identity=PhysicalDeviceIdentity(
                pci_bdf="0000:GG:00.0",
                vendor_id="0x8086",
                device_id="0xe223",
                status=DeviceIdentityStatus.VERIFIED,
                source="linux-sysfs",
            ),
        )
        result = verify_device_pci_identity(
            device,
            pci_reader=lambda bdf: calls.append(bdf) or ("0x8086", "0xe223"),
        )
        self.assertEqual(calls, [])
        self.assertIs(result.physical_identity.status, DeviceIdentityStatus.UNKNOWN)
        self.assertFalse(result.physical_identity.verified)

    def test_malformed_runtime_bdf_is_not_parsed_as_physical_identity(self):
        device = parse_runtime_selected_device(
            "using device Vulkan1 (Intel Graphics) (0000:GG:00.0)"
        )
        self.assertIsNotNone(device)
        self.assertIsNone(device.physical_identity)


if __name__ == "__main__":
    unittest.main()
