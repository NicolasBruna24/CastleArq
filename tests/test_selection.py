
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

import unittest

from castlearq.compatibility import CompatibilityResult, CompatibilityStatus
from castlearq.execution import ExecutableArtifact, ExecutionTarget
from castlearq.models import ArtifactSpec, ModelSpec
from castlearq.runtimes import (
    PromptInputMode,
    RuntimeCapability,
)
from castlearq.runtime_devices import (
    DeviceIdentityStatus,
    PhysicalDeviceIdentity,
    RuntimeDevice,
)
from castlearq.selection import (
    RuntimeBackendSelector,
    RuntimeSelectionError,
    SelectionErrorCode,
)


def artifact(format="GGUF"):
    return ArtifactSpec(
        model_id="qwen/coder",
        source="huggingface",
        repository="owner/repository",
        filename="model.gguf",
        format=format,
    )


def capability(**overrides):
    values = {
        "name": "llama.cpp CLI",
        "executable_path": "/opt/llama",
        "version": "test",
        "supported_formats": ("GGUF",),
        "supported_backends": ("CPU", "Vulkan"),
        "prompt_input_modes": (PromptInputMode.ARGUMENT,),
        "supports_one_shot": True,
        "available": True,
        "compatibility_names": ("llama.cpp / llama.app",),
    }
    values.update(overrides)
    return RuntimeCapability(**values)


def compatibility(
    status=CompatibilityStatus.COMPATIBLE,
    runtime="llama.cpp / llama.app",
    backend="Vulkan",
):
    return CompatibilityResult(
        model=ModelSpec(name="test"),
        status=status,
        score=50,
        reasons=("reason",),
        warnings=(),
        estimated_memory_bytes=None,
        memory_is_estimate=True,
        recommended_quantization=None,
        recommended_runtime=runtime,
        recommended_backend=backend,
    )


def executable(format="GGUF"):
    return ExecutableArtifact(artifact(format=format), "/models/model.gguf", False, False)


class RuntimeBackendSelectorTests(unittest.TestCase):
    def setUp(self):
        self.selector = RuntimeBackendSelector()

    def test_compatible_supported_backend_selects_target(self):
        result = self.selector.select(compatibility(), capability(), executable())
        self.assertEqual(
            result.target,
            ExecutionTarget(
                runtime="llama.cpp CLI",
                backend="Vulkan",
                requested_backend="Vulkan",
            ),
        )
        self.assertEqual(result.warnings, ())

    def test_marginal_selection_reports_warning(self):
        result = self.selector.select(
            compatibility(CompatibilityStatus.MARGINAL), capability(), executable()
        )
        self.assertTrue(result.warnings)

    def test_incompatible_no_longer_refuses_selection(self):
        # B9.78 (D1-A): the legacy verdict is recommendation data, not an
        # admission gate. Admission already decided permission; selection only
        # decides which runtime and backend. An INCOMPATIBLE verdict with a
        # usable recommendation still selects.
        result = self.selector.select(
            compatibility(CompatibilityStatus.INCOMPATIBLE),
            capability(),
            executable(),
        )
        self.assertIsNotNone(result.target)

    def test_unknown_no_longer_refuses_selection(self):
        result = self.selector.select(
            compatibility(CompatibilityStatus.UNKNOWN), capability(), executable()
        )
        self.assertIsNotNone(result.target)

    def test_explicit_cpu_overrides_compatibility_recommendation(self):
        cap = capability(
            backend_arguments=(("CPU", "none"), ("Vulkan", "Vulkan0"))
        )
        result = self.selector.select(
            compatibility(backend="Vulkan"),
            cap,
            executable(),
            requested_backend="CPU",
        )
        self.assertEqual(result.target.backend, "CPU")
        self.assertEqual(result.target.requested_backend, "CPU")
        self.assertEqual(result.target.requested_device_argument, "none")

    def test_explicit_cpu_fails_when_runtime_does_not_support_cpu(self):
        cap = capability(
            supported_backends=("Vulkan",),
            backend_arguments=(("Vulkan", "Vulkan0"),),
        )
        with self.assertRaises(RuntimeSelectionError) as raised:
            self.selector.select(
                compatibility(backend="Vulkan"),
                cap,
                executable(),
                requested_backend="CPU",
            )
        self.assertEqual(raised.exception.code, SelectionErrorCode.BACKEND_UNSUPPORTED)

    def test_marginal_still_warns_about_the_target(self):
        # The marginal warning survives: it is advice about the target, not a
        # decision about permission.
        result = self.selector.select(
            compatibility(CompatibilityStatus.MARGINAL), capability(), executable()
        )
        self.assertTrue(any("marginal" in w.lower() for w in result.warnings))

    def test_unavailable_runtime_is_rejected(self):
        with self.assertRaises(RuntimeSelectionError):
            self.selector.select(
                compatibility(),
                capability(available=False, executable_path=None),
                executable(),
            )

    def test_incomplete_capability_is_rejected(self):
        incomplete = capability(supports_one_shot=False, available=False)
        with self.assertRaises(RuntimeSelectionError):
            self.selector.select(compatibility(), incomplete, executable())

    def test_unsupported_format_is_rejected(self):
        with self.assertRaises(RuntimeSelectionError):
            self.selector.select(compatibility(), capability(), executable("ONNX"))

    def test_unsupported_backend_is_rejected(self):
        with self.assertRaises(RuntimeSelectionError):
            self.selector.select(
                compatibility(backend="CUDA"), capability(), executable()
            )

    def test_cpu_recommendation_selects_cpu(self):
        result = self.selector.select(
            compatibility(backend="CPU"), capability(), executable()
        )
        self.assertEqual(result.target.backend, "CPU")

    def test_gpu_recommendation_does_not_silently_switch_to_cpu(self):
        with self.assertRaises(RuntimeSelectionError):
            self.selector.select(
                compatibility(backend="Vulkan"),
                capability(supported_backends=("CPU",)),
                executable(),
            )

    def _vulkan_capability(self, devices):
        return capability(devices=tuple(devices))

    def test_selects_one_enumerated_vulkan_device_and_preserves_reference(self):
        device = RuntimeDevice("Vulkan0", "Vulkan", "Intel Graphics")
        result = self.selector.select(
            compatibility(), self._vulkan_capability([device]), executable()
        )
        self.assertIs(result.target.runtime_device, device)
        self.assertEqual(result.target.requested_device_argument, "Vulkan0")

    def test_selects_requested_device_from_multiple_without_order_guess(self):
        devices = (
            RuntimeDevice("Vulkan0", "Vulkan", "llvmpipe"),
            RuntimeDevice("Vulkan1", "Vulkan", "Intel Graphics"),
        )
        with self.assertRaises(RuntimeSelectionError) as ambiguous:
            self.selector.select(compatibility(), self._vulkan_capability(devices), executable())
        self.assertIs(ambiguous.exception.code, SelectionErrorCode.DEVICE_SELECTION_REQUIRED)
        selected = self.selector.select(
            compatibility(), self._vulkan_capability(devices), executable(),
            requested_device_id="Vulkan1",
        )
        self.assertEqual(selected.target.requested_device_argument, "Vulkan1")
        self.assertIs(selected.target.runtime_device, devices[1])

    def test_missing_requested_device_is_rejected(self):
        capability_with_device = self._vulkan_capability(
            [RuntimeDevice("Vulkan0", "Vulkan", "Intel Graphics")]
        )
        with self.assertRaises(RuntimeSelectionError) as raised:
            self.selector.select(
                compatibility(), capability_with_device, executable(),
                requested_device_id="Vulkan2",
            )
        self.assertIs(raised.exception.code, SelectionErrorCode.DEVICE_NOT_FOUND)

    def test_requested_physical_identity_remains_an_unverified_requirement(self):
        device = RuntimeDevice("Vulkan0", "Vulkan", "Intel Graphics")
        expected = PhysicalDeviceIdentity(vendor_id="0x8086", device_id="0xe223")
        selected = self.selector.select(
            compatibility(), self._vulkan_capability([device]), executable(),
            requested_physical_identity=expected,
        )
        self.assertIs(selected.target.runtime_device, device)
        self.assertIs(selected.target.required_physical_identity, expected)
        self.assertIsNone(selected.target.runtime_device.physical_identity)

    def test_requested_physical_identity_requires_verified_exact_match(self):
        device = RuntimeDevice(
            "Vulkan0", "Vulkan", "Intel Graphics",
            PhysicalDeviceIdentity(
                pci_bdf="0000:03:00.0", vendor_id="0x8086", device_id="0xe223",
                status=DeviceIdentityStatus.VERIFIED, source="linux-sysfs",
            ),
        )
        expected = PhysicalDeviceIdentity(vendor_id="0x8086", device_id="0xe223")
        selected = self.selector.select(
            compatibility(), self._vulkan_capability([device]), executable(),
            requested_physical_identity=expected,
        )
        self.assertIs(selected.target.runtime_device, device)
        wrong = PhysicalDeviceIdentity(vendor_id="0x8086", device_id="0x1234")
        with self.assertRaises(RuntimeSelectionError) as raised:
            self.selector.select(
                compatibility(), self._vulkan_capability([device]), executable(),
                requested_physical_identity=wrong,
            )
        self.assertIs(raised.exception.code, SelectionErrorCode.DEVICE_IDENTITY_MISMATCH)

    def test_explicit_cpu_fallback_is_reported(self):
        result = self.selector.select(
            compatibility(backend="Vulkan"),
            capability(supported_backends=("CPU",)),
            executable(),
            allow_cpu_fallback=True,
        )
        self.assertEqual(result.target.backend, "CPU")
        self.assertIn("Explicit CPU fallback", result.warnings[0])

    def test_runtime_name_mismatch_is_rejected(self):
        with self.assertRaises(RuntimeSelectionError):
            self.selector.select(
                compatibility(runtime="Ollama"), capability(), executable()
            )

    def test_types_are_immutable(self):
        result = self.selector.select(compatibility(), capability(), executable())
        with self.assertRaises(AttributeError):
            result.target.backend = "CPU"

    def test_selector_does_not_accept_process_configuration(self):
        self.assertFalse(hasattr(ExecutionTarget, "executable_path"))
        self.assertFalse(hasattr(ExecutionTarget, "command"))
        self.assertFalse(hasattr(ExecutionTarget, "environment"))

    def test_inputs_are_not_mutated(self):
        compatible = compatibility()
        runtime = capability()
        artifact_value = executable()
        self.selector.select(compatible, runtime, artifact_value)
        self.assertEqual(compatible.recommended_backend, "Vulkan")
        self.assertEqual(runtime.name, "llama.cpp CLI")
        self.assertEqual(artifact_value.artifact.format, "GGUF")


if __name__ == "__main__":
    unittest.main()
