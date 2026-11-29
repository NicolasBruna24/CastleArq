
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

import os
import stat
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

import urllib.error
import socket

from castlearq.execution import (
    ExecutableArtifact,
    ExecutionErrorCode,
    ExecutionRequest,
    ExecutionTarget,
    RuntimeMetricSource,
)
from castlearq.models import ArtifactSpec, ArtifactState
from castlearq.offload_evidence import SUPPORTED_RUNTIME_VERSION_LLAMA_090
from castlearq.runner import LlamaCppRunner, _ServerResponseError
from castlearq.runtime_devices import (
    DeviceIdentityStatus,
    PhysicalDeviceIdentity,
    RuntimeDevice,
    verify_device_pci_identity,
)
from castlearq.runtimes import PromptInputMode, RuntimeCapability


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        root = Path(self.tempdir.name)
        self.executable = root / "llama"
        self.executable.write_text("test executable")
        self.executable.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        self.model = root / "model.gguf"
        self.model.write_bytes(b"model")
        self.spec = ArtifactSpec(
            model_id="model",
            source="huggingface",
            repository="owner/repo",
            filename="model.gguf",
            format="GGUF",
            state=ArtifactState.VERIFIED,
        )
        self.artifact = ExecutableArtifact(self.spec, self.model, False, False)
        self.capability = RuntimeCapability(
            name="llama.cpp CLI",
            executable_path=str(self.executable),
            version="test",
            supported_formats=("GGUF",),
            supported_backends=("CPU", "Vulkan"),
            prompt_input_modes=(PromptInputMode.ARGUMENT,),
            supports_one_shot=True,
            available=True,
            compatibility_names=("llama.cpp / llama.app",),
            backend_arguments=(("CPU", "none"), ("Vulkan", "Vulkan0")),
        )
        self.target = ExecutionTarget("llama.cpp CLI", "Vulkan")
        self.request = ExecutionRequest(self.spec, "hello; touch /tmp/pwned", self.target)

    def tearDown(self):
        self.tempdir.cleanup()

    def make_runner(self, completed=None):
        process = Mock(return_value=completed)
        return LlamaCppRunner(self.capability, process), process

    def test_builds_safe_vulkan_argv(self):
        completed = Mock(returncode=0, stdout="out", stderr="")
        runner, process = self.make_runner(completed)
        result = runner.run(self.artifact, self.target, self.request)
        self.assertTrue(result.success)
        argv = process.call_args.args[0]
        self.assertEqual(
            argv,
            [
                str(self.executable), "cli", "--simple-io", "--model", str(self.model),
                "--device", "Vulkan0", "--prompt", self.request.prompt,
                "--single-turn", "--gpu-layers", "all",
                "-lv", "4",
            ],
        )
        self.assertIs(process.call_args.kwargs["shell"], False)
        self.assertNotIsInstance(argv, str)
        self.assertEqual(
            argv[8],
            "hello; touch /tmp/pwned",
        )
        self.assertNotIn("--show-timings", argv)
        self.assertNotIn("--perf", argv)
        self.assertNotIn("--log-jsonl", argv)
        self.assertNotIn("--output", argv)

    def test_vulkan_target_device_is_preserved_with_explicit_full_offload(self):
        device = RuntimeDevice("Vulkan1", "Vulkan", "Intel BMG G31")
        capability = replace(
            self.capability,
            devices=(RuntimeDevice("Vulkan0", "Vulkan", "Other GPU"), device),
        )
        target = ExecutionTarget(
            "llama.cpp CLI", "Vulkan", requested_device_argument="Vulkan1",
            runtime_device=device,
        )
        process = Mock(return_value=Mock(returncode=0, stdout="out", stderr=""))
        runner = LlamaCppRunner(capability, process)
        request = ExecutionRequest(self.spec, "hello", target)
        result = runner.run(self.artifact, target, request)
        self.assertTrue(result.success)
        argv = process.call_args.args[0]
        self.assertEqual(argv[argv.index("--device") + 1], "Vulkan1")
        self.assertEqual(argv[argv.index("--gpu-layers"):argv.index("-lv")], ["--gpu-layers", "all"])
        self.assertEqual(argv[-2:], ["-lv", "4"])
        self.assertNotIn("--n-predict", argv)

    def test_builds_cpu_argv_without_automatic_fallback(self):
        completed = Mock(returncode=0, stdout="", stderr="")
        runner, process = self.make_runner(completed)
        target = ExecutionTarget("llama.cpp CLI", "CPU")
        result = runner.run(
            self.artifact, target, ExecutionRequest(self.spec, "hello", target)
        )
        self.assertTrue(result.success)
        self.assertEqual(
            process.call_args.args[0][-3:],
            ["--prompt", "hello", "--single-turn"],
        )
        self.assertIn("--simple-io", process.call_args.args[0])
        self.assertIn("none", process.call_args.args[0])
        self.assertNotIn("--gpu-layers", process.call_args.args[0])
        self.assertNotIn("-lv", process.call_args.args[0])
        self.assertNotIn("--n-predict", process.call_args.args[0])

    def test_vulkan_stderr_and_stdout_are_preserved_and_parsed(self):
        selected = (
            "llama_prepare_model_devices: using device Vulkan0 "
            "(Intel Graphics) (0000:03:00.0)"
        )
        runner, _ = self.make_runner(Mock(
            returncode=0,
            stdout=b"answer\nload_tensors: offloaded 23/23 layers to GPU\n",
            stderr=(selected + "\n").encode(),
        ))
        runner.capability = replace(
            runner.capability, version=SUPPORTED_RUNTIME_VERSION_LLAMA_090
        )
        result = runner.run(self.artifact, self.target, self.request)
        self.assertEqual(result.stdout, "answer\nload_tensors: offloaded 23/23 layers to GPU\n")
        self.assertEqual(result.stderr, selected + "\n")
        self.assertEqual(result.offload_evidence.offloaded_layers, 23)
        self.assertEqual(result.offload_evidence.total_layers, 23)
        self.assertEqual(result.offload_evidence.source_stream, "stdout")
        self.assertEqual(result.offload_evidence.runtime_device.identifier, "Vulkan0")

    def test_final_runtime_device_is_compared_to_selected_target(self):
        selected_identity = PhysicalDeviceIdentity(
            "0000:04:00.0", "0x8086", "0xe223",
            DeviceIdentityStatus.VERIFIED, "linux-sysfs",
        )
        selected = RuntimeDevice(
            "Vulkan1", "Vulkan", "Selected GPU", selected_identity
        )
        capability = replace(
            self.capability,
            version=SUPPORTED_RUNTIME_VERSION_LLAMA_090,
            devices=(RuntimeDevice("Vulkan0", "Vulkan", "Other GPU"), selected),
        )
        target = ExecutionTarget(
            "llama.cpp CLI", "Vulkan", requested_device_argument="Vulkan1",
            runtime_device=selected,
        )
        request = ExecutionRequest(self.spec, "hello", target)
        completed = Mock(
            returncode=0,
            stdout=b"",
            stderr=("using device Vulkan0 (Other GPU) (0000:03:00.0)\n"
                    "load_tensors: offloaded 23/23 layers to GPU\n").encode(),
        )
        runner = LlamaCppRunner(capability, Mock(return_value=completed))
        with patch(
            "castlearq.runner.verify_device_pci_identity",
            side_effect=lambda device: verify_device_pci_identity(
                device, pci_reader=lambda _: ("0x8086", "0xe223")
            ),
        ):
            result = runner.run(self.artifact, target, request)
        identity = result.offload_evidence.runtime_device.physical_identity
        self.assertIs(identity.status, DeviceIdentityStatus.CONFLICT)
        self.assertEqual(identity.source, "execution-target-comparison")

    def test_missing_final_selection_does_not_reuse_target_identity(self):
        selected = RuntimeDevice(
            "Vulkan0", "Vulkan", "Selected GPU",
            PhysicalDeviceIdentity("0000:03:00.0", "0x8086", "0xe223",
                                   DeviceIdentityStatus.VERIFIED, "linux-sysfs"),
        )
        target = ExecutionTarget(
            "llama.cpp CLI", "Vulkan", requested_device_argument="Vulkan0",
            runtime_device=selected,
        )
        runner, _ = self.make_runner(Mock(
            returncode=0, stdout=b"answer", stderr=b""
        ))
        runner.capability = replace(
            runner.capability, version=SUPPORTED_RUNTIME_VERSION_LLAMA_090
        )
        result = runner.run(
            self.artifact, target, ExecutionRequest(self.spec, "hello", target)
        )
        self.assertIsNone(result.offload_evidence.runtime_device)

    def test_reported_name_without_bdf_remains_physically_unknown(self):
        runner, _ = self.make_runner(Mock(
            returncode=0, stdout=b"",
            stderr=b"using device Vulkan0 (Intel Graphics)\n",
        ))
        runner.capability = replace(
            runner.capability, version=SUPPORTED_RUNTIME_VERSION_LLAMA_090
        )
        result = runner.run(self.artifact, self.target, self.request)
        device = result.offload_evidence.runtime_device
        self.assertEqual(device.identifier, "Vulkan0")
        self.assertIsNone(device.physical_identity)

    def test_final_bdf_is_verified_and_matches_selected_target(self):
        identity = PhysicalDeviceIdentity(
            "0000:03:00.0", "0x8086", "0xe223",
            DeviceIdentityStatus.VERIFIED, "linux-sysfs",
        )
        selected = RuntimeDevice("Vulkan1", "Vulkan", "Intel Graphics", identity)
        capability = replace(
            self.capability,
            version=SUPPORTED_RUNTIME_VERSION_LLAMA_090,
            devices=(RuntimeDevice("Vulkan0", "Vulkan", "Other GPU"), selected),
        )
        target = ExecutionTarget(
            "llama.cpp CLI", "Vulkan", requested_device_argument="Vulkan1",
            runtime_device=selected,
        )
        runner, _ = self.make_runner(Mock(
            returncode=0, stdout=b"",
            stderr=("using device Vulkan1 (Intel Graphics) (0000:03:00.0)\n"
                    "load_tensors: offloaded 23/23 layers to GPU\n").encode(),
        ))
        runner.capability = capability

        with patch(
            "castlearq.runner.verify_device_pci_identity",
            side_effect=lambda device: verify_device_pci_identity(
                device, pci_reader=lambda _: ("0x8086", "0xe223")
            ),
        ):
            result = runner.run(
                self.artifact, target, ExecutionRequest(self.spec, "hello", target)
            )
        final = result.offload_evidence.runtime_device.physical_identity
        self.assertTrue(final.verified)
        self.assertIs(final.status, DeviceIdentityStatus.VERIFIED)
        self.assertEqual(result.offload_evidence.runtime_device.identifier, "Vulkan1")

    def test_explicit_max_tokens_is_forwarded_as_separate_argv(self):
        runner, process = self.make_runner(Mock(returncode=0, stdout="out", stderr=""))
        request = ExecutionRequest(self.spec, "hello", self.target, max_tokens=37)
        runner.run(self.artifact, self.target, request)
        argv = process.call_args.args[0]
        index = argv.index("--n-predict")
        self.assertEqual(argv[index:index + 2], ["--n-predict", "37"])
        self.assertIs(process.call_args.kwargs["shell"], False)

    def test_backend_without_capability_is_rejected(self):
        runner, process = self.make_runner()
        target = ExecutionTarget("llama.cpp CLI", "CUDA")
        result = runner.run(self.artifact, target, self.request)
        self.assertEqual(result.error.code, ExecutionErrorCode.INVALID_REQUEST)
        process.assert_not_called()

    def test_success_and_process_failure(self):
        success_runner, _ = self.make_runner(Mock(returncode=0, stdout=b"o", stderr=b"e"))
        success = success_runner.run(self.artifact, self.target, self.request)
        self.assertTrue(success.success)
        self.assertEqual(success.stdout, "o")
        self.assertEqual(success.diagnostics.stdout_bytes, 1)
        self.assertEqual(success.diagnostics.stderr_bytes, 1)
        self.assertEqual(success.diagnostics.exit_code, 0)
        self.assertFalse(success.diagnostics.timed_out)
        self.assertTrue(success.diagnostics.terminated_normally)
        self.assertGreaterEqual(success.diagnostics.elapsed_seconds, 0)
        self.assertLessEqual(
            success.diagnostics.started_at, success.diagnostics.finished_at
        )
        failure_runner, _ = self.make_runner(
            Mock(returncode=2, stdout=b"o", stderr=b"bad")
        )
        result = failure_runner.run(self.artifact, self.target, self.request)
        self.assertFalse(result.success)
        self.assertEqual(result.exit_code, 2)
        self.assertEqual(result.error.code, ExecutionErrorCode.PROCESS_FAILED)
        self.assertEqual(result.diagnostics.exit_code, 2)
        self.assertFalse(result.diagnostics.timed_out)
        self.assertTrue(result.diagnostics.terminated_normally)
        self.assertIsNone(result.runtime_metrics)

    def test_success_parses_runtime_metrics_from_stdout(self):
        completed = Mock(
            returncode=0,
            stdout=b"response\n[ Prompt: 100 t/s | Generation: 42 t/s ]\n",
            stderr=b"diagnostic",
        )
        runner, process = self.make_runner(completed)
        result = runner.run(self.artifact, self.target, self.request)

        self.assertTrue(result.success)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.stdout, completed.stdout.decode())
        self.assertEqual(result.stderr, "diagnostic")
        self.assertEqual(result.diagnostics.stdout_bytes, len(completed.stdout))
        self.assertTrue(result.diagnostics.terminated_normally)
        self.assertEqual(result.runtime_metrics.prompt_tokens_per_second, 100.0)
        self.assertEqual(result.runtime_metrics.generation_tokens_per_second, 42.0)
        self.assertEqual(
            result.runtime_metrics.source,
            RuntimeMetricSource.LLAMA_HUMAN_OUTPUT,
        )
        self.assertEqual(process.call_count, 1)

    def test_success_without_runtime_metrics_returns_none(self):
        runner, _ = self.make_runner(
            Mock(returncode=0, stdout=b"plain response", stderr=b"")
        )
        result = runner.run(self.artifact, self.target, self.request)
        self.assertTrue(result.success)
        self.assertIsNone(result.runtime_metrics)

    def test_metrics_are_parsed_only_from_stdout(self):
        runner, _ = self.make_runner(
            Mock(
                returncode=0,
                stdout=b"plain response",
                stderr=b"[ Prompt: 100 t/s | Generation: 42 t/s ]",
            )
        )
        result = runner.run(self.artifact, self.target, self.request)
        self.assertTrue(result.success)
        self.assertIsNone(result.runtime_metrics)

    def test_success_preserves_partial_runtime_metrics(self):
        runner, _ = self.make_runner(
            Mock(returncode=0, stdout=b"[ Prompt: 100 t/s | ]", stderr=b"")
        )
        result = runner.run(self.artifact, self.target, self.request)
        self.assertTrue(result.success)
        self.assertEqual(result.runtime_metrics.prompt_tokens_per_second, 100.0)
        self.assertIsNone(result.runtime_metrics.generation_tokens_per_second)

    def test_process_failure_remains_failure_with_runtime_metrics(self):
        runner, _ = self.make_runner(
            Mock(
                returncode=2,
                stdout=b"[ Prompt: 100 t/s | Generation: 42 t/s ]",
                stderr=b"bad",
            )
        )
        result = runner.run(self.artifact, self.target, self.request)
        self.assertFalse(result.success)
        self.assertEqual(result.error.code, ExecutionErrorCode.PROCESS_FAILED)
        self.assertEqual(result.runtime_metrics.prompt_tokens_per_second, 100.0)
        self.assertEqual(result.runtime_metrics.generation_tokens_per_second, 42.0)

    def test_timeout_is_mapped(self):
        error = subprocess.TimeoutExpired(
            "llama", 1, output=b"out", stderr=b"err"
        )
        process = Mock(side_effect=error)
        result = LlamaCppRunner(self.capability, process).run(
            self.artifact, self.target, self.request
        )
        self.assertEqual(result.error.code, ExecutionErrorCode.TIMEOUT)
        self.assertEqual(result.diagnostics.stdout_bytes, 3)
        self.assertEqual(result.diagnostics.stderr_bytes, 3)
        self.assertTrue(result.diagnostics.timed_out)
        self.assertFalse(result.diagnostics.terminated_normally)
        self.assertIsNone(result.diagnostics.exit_code)

    def test_invalid_timeout_is_rejected_before_subprocess(self):
        for timeout in (0, -1, float("nan"), float("inf"), True, "30"):
            with self.subTest(timeout=timeout):
                process = Mock()
                request = ExecutionRequest(
                    self.spec, "hello", self.target, timeout
                )
                result = LlamaCppRunner(self.capability, process).run(
                    self.artifact, self.target, request
                )
                self.assertEqual(result.error.code, ExecutionErrorCode.INVALID_REQUEST)
                process.assert_not_called()

    def test_empty_prompt_is_rejected_before_subprocess(self):
        process = Mock()
        request = ExecutionRequest(self.spec, "   ", self.target)
        result = LlamaCppRunner(self.capability, process).run(
            self.artifact, self.target, request
        )
        self.assertEqual(result.error.code, ExecutionErrorCode.INVALID_REQUEST)
        process.assert_not_called()

    def test_missing_and_permission_errors_are_mapped(self):
        for error, code in (
            (FileNotFoundError("missing"), ExecutionErrorCode.EXECUTABLE_MISSING),
            (PermissionError("denied"), ExecutionErrorCode.PERMISSION_DENIED),
        ):
            process = Mock(side_effect=error)
            result = LlamaCppRunner(self.capability, process).run(
                self.artifact, self.target, self.request
            )
            self.assertEqual(result.error.code, code)

    def test_missing_capability_executable_is_rejected_before_launch(self):
        capability = RuntimeCapability(
            name=self.capability.name,
            executable_path=str(Path(self.tempdir.name) / "missing-llama"),
            version=self.capability.version,
            supported_formats=self.capability.supported_formats,
            supported_backends=self.capability.supported_backends,
            prompt_input_modes=self.capability.prompt_input_modes,
            supports_one_shot=True,
            available=True,
            compatibility_names=self.capability.compatibility_names,
            backend_arguments=self.capability.backend_arguments,
        )
        process = Mock()
        result = LlamaCppRunner(capability, process).run(
            self.artifact, self.target, self.request
        )
        self.assertEqual(result.error.code, ExecutionErrorCode.EXECUTABLE_MISSING)
        process.assert_not_called()

    def test_request_cannot_supply_command_environment_or_executable(self):
        self.assertFalse(hasattr(ExecutionRequest, "command"))
        self.assertFalse(hasattr(ExecutionRequest, "environment"))
        self.assertFalse(hasattr(ExecutionRequest, "executable"))

    def test_artifact_mismatch_and_partial_are_rejected(self):
        runner, process = self.make_runner(Mock(returncode=0, stdout="", stderr=""))
        other = ArtifactSpec(
            model_id="other", source="huggingface", repository="owner/repo",
            filename="model.gguf", format="GGUF",
        )
        result = runner.run(
            ExecutableArtifact(other, self.model, False, False),
            self.target,
            self.request,
        )
        self.assertEqual(result.error.code, ExecutionErrorCode.ARTIFACT_INVALID)
        process.assert_not_called()
        partial = self.model.with_name("model.gguf.part")
        partial.write_bytes(b"part")
        result = runner.run(
            ExecutableArtifact(self.spec, partial, False, False),
            self.target,
            self.request,
        )
        self.assertEqual(result.error.code, ExecutionErrorCode.ARTIFACT_INVALID)

    def test_manifest_and_artifact_spec_state_are_unchanged(self):
        before = self.spec
        runner, _ = self.make_runner(Mock(returncode=0, stdout="", stderr=""))
        runner.run(self.artifact, self.target, self.request)
        self.assertEqual(self.spec, before)
        self.assertEqual(self.spec.state, ArtifactState.VERIFIED)

    def test_runner_is_single_synchronous_invocation(self):
        completed = Mock(returncode=0, stdout="", stderr="")
        runner, process = self.make_runner(completed)
        runner.run(self.artifact, self.target, self.request)
        self.assertEqual(process.call_count, 1)

    def test_environment_is_controlled(self):
        completed = Mock(returncode=0, stdout="", stderr="")
        runner, process = self.make_runner(completed)
        runner.run(self.artifact, self.target, self.request)
        environment = process.call_args.kwargs["env"]
        self.assertEqual(environment, {"PATH": os.defpath})
        for name in ("LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME"):
            self.assertNotIn(name, environment)


class FakeServerProcess:
    """Simula subprocess.Popen para los tests de modo servidor."""

    def __init__(self, returncode=None):
        self._returncode = returncode
        self.terminated = False
        self.killed = False

    def poll(self):
        return self._returncode

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return None


class LlamaServerModeTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        root = Path(self.tempdir.name)
        self.model = root / "model.gguf"
        self.model.write_bytes(b"model")
        self.spec = ArtifactSpec(
            model_id="model",
            source="huggingface",
            repository="owner/repo",
            filename="model.gguf",
            format="GGUF",
            state=ArtifactState.VERIFIED,
        )
        self.artifact = ExecutableArtifact(self.spec, self.model, False, False)
        self.capability = RuntimeCapability(
            name="llama-server",
            executable_path=str(root / "llama-server"),
            version=None,
            supported_formats=("GGUF",),
            supported_backends=("CPU",),
            prompt_input_modes=(PromptInputMode.ARGUMENT,),
            supports_one_shot=True,
            available=True,
            is_server=True,
            server_port=19931,
        )
        # Hacer ejecutable para pasar las validaciones de _validate_inputs
        server_exe = root / "llama-server"
        server_exe.write_text("fake server")
        server_exe.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        self.target = ExecutionTarget("llama-server", "CPU")
        self.request = ExecutionRequest(
            self.spec, "hola mundo", self.target, max_tokens=10
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def _make_runner(self):
        runner = LlamaCppRunner(self.capability)
        return runner

    def test_server_builds_correct_command(self):
        runner = self._make_runner()
        fake_proc = FakeServerProcess()
        with patch(
            "castlearq.runner.subprocess.Popen", return_value=fake_proc
        ) as mock_popen, patch.object(
            LlamaCppRunner, "_wait_for_server_health", return_value=True
        ), patch.object(
            runner, "_post_generate", return_value="texto generado"
        ), patch.object(
            LlamaCppRunner, "_terminate_server"
        ):
            runner.run(self.artifact, self.target, self.request)
        argv = mock_popen.call_args.args[0]
        self.assertEqual(argv[0], str(root := self.tempdir.name) + "/llama-server")
        self.assertIn("--host", argv)
        self.assertIn("--port", argv)
        self.assertIn("19931", argv)
        self.assertIn("--model", argv)
        self.assertIn(str(self.model), argv)
        self.assertIn("--threads", argv)
        self.assertIn("--ctx-size", argv)
        self.assertIn("--n-predict", argv)
        self.assertIn("10", argv)

    def test_server_generation_success(self):
        runner = self._make_runner()
        fake_proc = FakeServerProcess()
        with patch(
            "castlearq.runner.subprocess.Popen", return_value=fake_proc
        ), patch.object(
            LlamaCppRunner, "_wait_for_server_health", return_value=True
        ), patch.object(
            runner, "_post_generate", return_value="CastleArq funciona"
        ) as mock_post, patch.object(
            LlamaCppRunner,
            "_terminate_server",
            side_effect=lambda proc: proc.terminate(),
        ) as mock_term:
            result = runner.run(self.artifact, self.target, self.request)
        self.assertTrue(result.success)
        self.assertEqual(result.stdout, "CastleArq funciona")
        self.assertTrue(result.diagnostics.terminated_normally)
        mock_post.assert_called_once()
        mock_term.assert_called_once()
        self.assertTrue(fake_proc.terminated)

    def test_server_health_timeout(self):
        runner = self._make_runner()
        fake_proc = FakeServerProcess()
        with patch(
            "castlearq.runner.subprocess.Popen", return_value=fake_proc
        ), patch.object(
            LlamaCppRunner, "_wait_for_server_health", return_value=False
        ), patch.object(
            runner, "_post_generate"
        ) as mock_post, patch.object(
            LlamaCppRunner,
            "_terminate_server",
            side_effect=lambda proc: proc.terminate(),
        ) as mock_term:
            result = runner.run(self.artifact, self.target, self.request)
        self.assertFalse(result.success)
        self.assertEqual(result.error.code, ExecutionErrorCode.TIMEOUT)
        mock_post.assert_not_called()
        mock_term.assert_called_once()
        self.assertTrue(fake_proc.terminated)

    def test_server_generate_error(self):
        runner = self._make_runner()
        fake_proc = FakeServerProcess()
        with patch(
            "castlearq.runner.subprocess.Popen", return_value=fake_proc
        ), patch.object(
            LlamaCppRunner, "_wait_for_server_health", return_value=True
        ), patch.object(
            runner, "_post_generate", side_effect=RuntimeError("conexión caída")
        ), patch.object(
            LlamaCppRunner,
            "_terminate_server",
            side_effect=lambda proc: proc.terminate(),
        ) as mock_term:
            result = runner.run(self.artifact, self.target, self.request)
        self.assertFalse(result.success)
        self.assertEqual(result.error.code, ExecutionErrorCode.INVALID_REQUEST)
        mock_term.assert_called_once()
        self.assertTrue(fake_proc.terminated)

    def test_server_popen_launch_failed(self):
        runner = self._make_runner()
        with patch(
            "castlearq.runner.subprocess.Popen",
            side_effect=OSError("no se puede ejecutar"),
        ), patch.object(
            LlamaCppRunner, "_wait_for_server_health"
        ) as mock_health, patch.object(
            LlamaCppRunner, "_terminate_server"
        ) as mock_term:
            result = runner.run(self.artifact, self.target, self.request)
        self.assertFalse(result.success)
        self.assertEqual(result.error.code, ExecutionErrorCode.LAUNCH_FAILED)
        mock_health.assert_not_called()
        mock_term.assert_not_called()

    def test_post_generate_uses_completion_endpoint(self):
        """La petición debe enviarse a /completion, nunca a /api/generate."""
        runner = self._make_runner()
        captured = {}

        class FakeResponse:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return b'{"content": "ok"}'
            @property
            def status(self):
                return 200

        def fake_urlopen(request, *args, **kwargs):
            captured["url"] = request.full_url
            captured["method"] = request.method
            captured["body"] = request.data
            captured["headers"] = dict(request.header_items())
            return FakeResponse()

        with patch(
            "castlearq.runner.urllib.request.urlopen", side_effect=fake_urlopen
        ):
            texto = runner._post_generate("127.0.0.1", 19931, "prompt", 5, None)
        self.assertEqual(texto, "ok")
        self.assertIn("/completion", captured["url"])
        self.assertNotIn("/api/generate", captured["url"])
        self.assertEqual(captured["method"], "POST")
        content_type = next(
            (v for k, v in captured["headers"].items()
             if k.lower() == "content-type"),
            None,
        )
        self.assertEqual(content_type, "application/json")
        import json as _json
        payload = _json.loads(captured["body"])
        self.assertEqual(payload["prompt"], "prompt")
        self.assertEqual(payload["n_predict"], 5)

    def test_post_generate_json_content(self):
        """Se extrae correctamente el campo 'content' de /completion."""
        runner = self._make_runner()

        class FakeResponse:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return b'{"content": "texto generado por llama-server"}'
            @property
            def status(self):
                return 200

        with patch(
            "castlearq.runner.urllib.request.urlopen", return_value=FakeResponse()
        ):
            texto = runner._post_generate("127.0.0.1", 19931, "prompt", None, None)
        self.assertEqual(texto, "texto generado por llama-server")

    def test_post_generate_malformed_json(self):
        """Respuesta no JSON se rechaza con PROCESS_FAILED."""
        runner = self._make_runner()

        class FakeResponse:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return b"no es json"
            @property
            def status(self):
                return 200

        with patch(
            "castlearq.runner.urllib.request.urlopen", return_value=FakeResponse()
        ):
            with self.assertRaises(_ServerResponseError) as ctx:
                runner._post_generate("127.0.0.1", 19931, "prompt", None, None)
        self.assertEqual(
            ctx.exception.code, ExecutionErrorCode.PROCESS_FAILED
        )

    def test_post_generate_missing_content(self):
        """Campo 'content' ausente se rechaza con PROCESS_FAILED."""
        runner = self._make_runner()

        class FakeResponse:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return b'{"response": "deberia ignorarse"}'
            @property
            def status(self):
                return 200

        with patch(
            "castlearq.runner.urllib.request.urlopen", return_value=FakeResponse()
        ):
            with self.assertRaises(_ServerResponseError) as ctx:
                runner._post_generate("127.0.0.1", 19931, "prompt", None, None)
        self.assertEqual(
            ctx.exception.code, ExecutionErrorCode.PROCESS_FAILED
        )

    def test_post_generate_unexpected_content_type(self):
        """Campo 'content' de tipo inesperado se rechaza con PROCESS_FAILED."""
        runner = self._make_runner()

        class FakeResponse:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return b'{"content": 12345}'
            @property
            def status(self):
                return 200

        with patch(
            "castlearq.runner.urllib.request.urlopen", return_value=FakeResponse()
        ):
            with self.assertRaises(_ServerResponseError) as ctx:
                runner._post_generate("127.0.0.1", 19931, "prompt", None, None)
        self.assertEqual(
            ctx.exception.code, ExecutionErrorCode.PROCESS_FAILED
        )

    def test_post_generate_http_400(self):
        """HTTP 400 se mapea a INVALID_REQUEST."""
        runner = self._make_runner()
        error = urllib.error.HTTPError(
            "http://127.0.0.1:19931/completion", 400, "Bad Request", {}, None
        )
        with patch(
            "castlearq.runner.urllib.request.urlopen", side_effect=error
        ):
            with self.assertRaises(_ServerResponseError) as ctx:
                runner._post_generate("127.0.0.1", 19931, "prompt", None, None)
        self.assertEqual(
            ctx.exception.code, ExecutionErrorCode.INVALID_REQUEST
        )

    def test_post_generate_http_404(self):
        """HTTP 404 se mapea a PROCESS_FAILED."""
        runner = self._make_runner()
        error = urllib.error.HTTPError(
            "http://127.0.0.1:19931/api/generate", 404, "Not Found", {}, None
        )
        with patch(
            "castlearq.runner.urllib.request.urlopen", side_effect=error
        ):
            with self.assertRaises(_ServerResponseError) as ctx:
                runner._post_generate("127.0.0.1", 19931, "prompt", None, None)
        self.assertEqual(
            ctx.exception.code, ExecutionErrorCode.PROCESS_FAILED
        )

    def test_post_generate_http_500(self):
        """HTTP 500 se mapea a PROCESS_FAILED."""
        runner = self._make_runner()
        error = urllib.error.HTTPError(
            "http://127.0.0.1:19931/completion", 500, "Internal Error", {}, None
        )
        with patch(
            "castlearq.runner.urllib.request.urlopen", side_effect=error
        ):
            with self.assertRaises(_ServerResponseError) as ctx:
                runner._post_generate("127.0.0.1", 19931, "prompt", None, None)
        self.assertEqual(
            ctx.exception.code, ExecutionErrorCode.PROCESS_FAILED
        )

    def test_post_generate_connection_timeout(self):
        """Timeout de conexión se mapea a TIMEOUT."""
        runner = self._make_runner()
        error = urllib.error.URLError("timed out")
        error.reason = socket.timeout()
        with patch(
            "castlearq.runner.urllib.request.urlopen", side_effect=error
        ):
            with self.assertRaises(_ServerResponseError) as ctx:
                runner._post_generate("127.0.0.1", 19931, "prompt", None, None)
        self.assertEqual(ctx.exception.code, ExecutionErrorCode.TIMEOUT)

    def test_post_generate_connection_refused(self):
        """Error de conexión se mapea a LAUNCH_FAILED."""
        runner = self._make_runner()
        error = urllib.error.URLError("conexión rechazada")
        with patch(
            "castlearq.runner.urllib.request.urlopen", side_effect=error
        ):
            with self.assertRaises(_ServerResponseError) as ctx:
                runner._post_generate("127.0.0.1", 19931, "prompt", None, None)
        self.assertEqual(
            ctx.exception.code, ExecutionErrorCode.LAUNCH_FAILED
        )

    def test_wait_for_server_health_success(self):
        runner = self._make_runner()
        fake_proc = FakeServerProcess()

        class FakeResponse:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            @property
            def status(self):
                return 200

        with patch(
            "castlearq.runner.urllib.request.urlopen", return_value=FakeResponse()
        ), patch(
            "castlearq.runner.time.sleep", return_value=None
        ):
            ok = runner._wait_for_server_health(fake_proc, "127.0.0.1", 19931, 1.0)
        self.assertTrue(ok)

    def test_wait_for_server_health_process_died(self):
        runner = self._make_runner()
        fake_proc = FakeServerProcess(returncode=1)  # proceso ya terminó

        with patch(
            "castlearq.runner.urllib.request.urlopen"
        ) as mock_urlopen, patch(
            "castlearq.runner.time.sleep", return_value=None
        ):
            ok = runner._wait_for_server_health(fake_proc, "127.0.0.1", 19931, 1.0)
        self.assertFalse(ok)
        mock_urlopen.assert_not_called()

    def test_wait_for_server_health_timeout(self):
        runner = self._make_runner()
        fake_proc = FakeServerProcess(returncode=None)  # proceso vive pero no responde

        with patch(
            "castlearq.runner.urllib.request.urlopen",
            side_effect=ConnectionRefusedError("conexión rechazada"),
        ), patch(
            "castlearq.runner.time.sleep", return_value=None
        ):
            ok = runner._wait_for_server_health(fake_proc, "127.0.0.1", 19931, 0.1)
        self.assertFalse(ok)

    def test_terminate_server_graceful(self):
        fake_proc = FakeServerProcess()
        LlamaCppRunner._terminate_server(fake_proc)
        self.assertTrue(fake_proc.terminated)

    def test_terminate_server_kill_on_timeout(self):
        class SlowProc:
            def terminate(self):
                pass
            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired("cmd", 1)
            def kill(self):
                self.killed = True

        proc = SlowProc()
        proc.killed = False
        LlamaCppRunner._terminate_server(proc)
        self.assertTrue(proc.killed)


if __name__ == "__main__":
    unittest.main()
