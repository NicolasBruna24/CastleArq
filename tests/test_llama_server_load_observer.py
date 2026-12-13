"""Controlled llama-server load and ordinary evaluation with simulated OS facts."""

from contextlib import ExitStack
from dataclasses import replace
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import unittest
from dataclasses import replace
from unittest import mock

from castlearq import api, main as cli, runtime_artifact_observer as observation
from castlearq.compatibility_knowledge import KnowledgeState
from castlearq.evaluate_compatibility import (
    EvaluateCompatibilityDependencies,
    evaluate_model_compatibility,
)
from castlearq.evaluation_admission import apply_policy_to_admission
from castlearq.execution_preparation import (
    AdmissionDeniedError,
    require_evaluation_admission,
    validate_admission_content_binding,
)
from castlearq.gguf_evaluation import _QWEN35_VULKAN_ARCHITECTURE
from castlearq.initial_knowledge import INITIAL_KNOWLEDGE_REGISTRY
from castlearq.models import ArtifactSpec, ModelSpec
from castlearq.hardware import CPUInfo, HardwareSnapshot, MemoryInfo
from castlearq.importing import LocalArtifactImporter
from castlearq.model_store import ModelStore
from castlearq.observation_knowledge import IntegrationResult
from castlearq.resolver import ModelArtifactResolver, ResolvedModelArtifact
from castlearq.runtime_artifact_evidence import ArtifactObservation
from castlearq.runtime_devices import DeviceIdentityStatus
from castlearq.runtimes import RuntimeProbeResult
from tests.evaluation_fixtures import gguf_header


class LlamaServerPortTests(unittest.TestCase):
    def test_server_can_reopen_with_its_previous_connection_in_time_wait(self):
        host = "127.0.0.1"
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((host, 0))
            port = listener.getsockname()[1]
            listener.listen()
            with socket.create_connection((host, port), timeout=2) as client:
                connection, _ = listener.accept()
                with connection:
                    connection.settimeout(2)
                    # The server sends FIN first so TIME-WAIT is on its port.
                    connection.shutdown(socket.SHUT_WR)
                    self.assertEqual(client.recv(1), b"")
                    client.shutdown(socket.SHUT_WR)
                    self.assertEqual(connection.recv(1), b"")
        self.assertEqual(observation._server_listeners(port), {})
        with socket.socket() as strict_probe:
            with self.assertRaises(OSError) as unavailable:
                strict_probe.bind((host, port))
            self.assertEqual(unavailable.exception.errno, errno.EADDRINUSE)

        observation._check_server_port(port)

        with socket.socket() as replacement:
            replacement.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            replacement.bind((host, port))
            replacement.listen()
            with self.assertRaisesRegex(observation.RuntimeObservationError, "already occupied"):
                observation._check_server_port(port)

    def test_bound_socket_without_listener_remains_a_conflict(self):
        with socket.socket() as owner:
            owner.bind(("127.0.0.1", 0))
            port = owner.getsockname()[1]
            self.assertEqual(observation._server_listeners(port), {})
            with self.assertRaisesRegex(observation.RuntimeObservationError, "Cannot reserve"):
                observation._check_server_port(port)


class LlamaServerLoadObserverTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        self.executable = root / "llama-server"
        self.executable.write_bytes(b"runtime fixture")
        self.executable.chmod(0o700)
        self.runtime_sha = hashlib.sha256(self.executable.read_bytes()).hexdigest()
        self.artifact = root / "demo.gguf"
        key, value = b"general.architecture", b"llama"
        data = b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, len(key)) + key
        self.artifact.write_bytes(data + struct.pack("<IQ", 8, len(value)) + value)
        self.content_id = hashlib.sha256(self.artifact.read_bytes()).hexdigest()

        self.proc = root / "proc"
        (self.proc / "net").mkdir(parents=True)
        (self.proc / "net/tcp6").write_text("header\n")
        self.set_listener()
        self.enterContext(mock.patch.object(observation, "_PROC_ROOT", self.proc))

        flags = (
            "--model --host --port LLAMA_API_KEY "
            + " ".join(observation._SERVER_CPU_OPTIONS)
            + "\n--port PORT (default: 8080)"
        )
        self.probe = self.enterContext(mock.patch.object(
            observation, "_run_runtime_probe",
            side_effect=lambda args: RuntimeProbeResult(
                0, flags if args[-1] == "--help" else "version: simulated llama-server", ""
            ),
        ))
        self.enterContext(mock.patch.object(observation.socket, "socket"))
        self.enterContext(mock.patch.object(observation.os, "killpg"))
        self.sleep = self.enterContext(mock.patch.object(observation.time, "sleep"))
        self.popen = self.enterContext(mock.patch.object(
            observation.subprocess, "Popen", side_effect=self.start_process
        ))
        self.http = self.enterContext(mock.patch.object(observation.http.client, "HTTPConnection"))
        self.http.return_value.getresponse.side_effect = (
            self.response(503, {"error": {"message": "Loading model"}}),
            self.response(200, {"status": "ok"}),
        )
        self.owned_inode = "42"
        self.listener_inode = self.owned_inode
        self.mapped_path = self.artifact
        self.cpu_log = "llama threadpool init, n_threads = 4"
        self.ready_log = "srv llama_server: model loaded"
        self.exited_early = False

    @staticmethod
    def response(status, payload):
        return mock.Mock(status=status, read=mock.Mock(return_value=json.dumps(payload).encode()))

    def set_listener(self, inode=None):
        row = f"0: 0100007F:1F90 00000000:0000 0A 0 0 0 1000 0 {inode}\n" if inode else ""
        (self.proc / "net/tcp").write_text("header\n" + row)

    def start_process(self, args, *, stdout, **kwargs):
        pid = 123
        self.set_listener(self.listener_inode)
        child = self.proc / str(pid)
        (child / "fd").mkdir(parents=True, exist_ok=True)
        if not (child / "fd/5").is_symlink():
            (child / "fd/5").symlink_to(f"socket:[{self.owned_inode}]")
        if not (child / "exe").is_symlink():
            (child / "exe").symlink_to(self.executable)
        (child / "cmdline").write_bytes(b"\0".join(os.fsencode(arg) for arg in args) + b"\0")
        info = self.mapped_path.stat()
        device = f"{os.major(info.st_dev):x}:{os.minor(info.st_dev):x}"
        (child / "maps").write_text(f"01-ff r--s 0 {device} {info.st_ino} {self.mapped_path}\n")
        model_reference = args[args.index("--model") + 1]
        log = f"srv load_model: loading model '{model_reference}'\n{self.cpu_log}\n{self.ready_log}\n"
        os.write(stdout.fileno(), log.encode())
        self.process = mock.Mock(pid=pid, returncode=1 if self.exited_early else None)
        self.process.poll.side_effect = lambda: self.process.returncode

        def stop(timeout):
            self.process.returncode = 0
            if self.listener_inode == self.owned_inode:
                self.set_listener()
            return 0

        self.process.wait.side_effect = stop
        return self.process

    def observer(self, **kwargs):
        return observation.LlamaServerLoadObserver(str(self.executable), self.runtime_sha, **kwargs)

    def target(self, server):
        return observation.GGUFLoadTarget(
            self.artifact, self.content_id, self.content_id, "GGUF", "llama",
            str(self.executable), "llama-server", "llama.cpp", server.capability.version,
            "cpu", "none", None,
        )

    def vulkan_observer(self, *, device="Vulkan0", bdf="0000:03:00.0", plugin_sha=None, version=None,
                        chat_context_max=observation.OBSERVED_CHAT_OPERATIONAL_MAX, **options):
        plugin = self.executable.with_name("libggml-vulkan.so")
        plugin.write_bytes(b"vulkan plugin fixture")
        icd = self.executable.with_name("intel_icd.json")
        icd.write_text("{}")
        help_result = self.probe.side_effect((str(self.executable), "--help"))

        def probe(args, **kwargs):
            if args[-1] == "--help":
                return replace(help_result, stdout=help_result.stdout + "\n--list-devices --verbosity")
            if args[-1] == "--version":
                return RuntimeProbeResult(0, "version: " + (version or observation._VULKAN_SERVER_VERSION), "")
            return RuntimeProbeResult(0, "Vulkan0: Intel(R) Graphics (BMG G31) (32656 MiB, 28855 MiB free)", "")

        def verify_pci(device):
            identity = device.physical_identity
            if identity is None or identity.pci_bdf not in ("0000:03:00.0", "0000:04:00.0"):
                return device
            return replace(device, physical_identity=replace(
                identity, vendor_id="0x8086", device_id="0xe223", source="linux-sysfs",
                status=DeviceIdentityStatus.VERIFIED,
            ))

        self.enterContext(mock.patch.object(observation, "verify_device_pci_identity", side_effect=verify_pci))
        self.enterContext(mock.patch.object(self.probe, "side_effect", probe))
        self.vulkan_logs = (
            "llama_prepare_model_devices: using device Vulkan0 (Intel(R) Graphics (BMG G31)) "
            "(0000:03:00.0) - 28855 MiB free\n"
            "load_tensors: offloaded 29/29 layers to GPU\n"
            "load_tensors:      Vulkan0 model buffer size = 1910.50 MiB"
        )
        self.real_vulkan_verifier = observation.LlamaServerLoadObserver._verify_vulkan_process
        self.verify_vulkan_process = self.enterContext(mock.patch.object(
            observation.LlamaServerLoadObserver, "_verify_vulkan_process",
        ))
        self.enterContext(mock.patch.object(observation, "_vulkan_render_fds", return_value=()))
        return self.observer(chat_context_max=chat_context_max, **options, vulkan_target=observation.ServerVulkanTarget(
            device, bdf, icd, plugin_sha or hashlib.sha256(plugin.read_bytes()).hexdigest(),
        ))

    def vulkan_target(self, server):
        return replace(
            self.target(server), backend="vulkan", device="Vulkan0", requested_device=server.vulkan_device,
        )

    def test_vulkan_load_binds_offload_to_pci_and_revokes_receipt(self):
        server = self.vulkan_observer()
        target = self.vulkan_target(server)
        self.cpu_log = self.vulkan_logs
        with server.observe(target) as (receipt, details):
            self.assertEqual(details.argv[7:11], ("--device", "Vulkan0", "--n-gpu-layers", "99"))
            self.assertEqual(details.argv[11:13], ("--verbosity", "4"))
            self.assertIn("intel_icd.json", self.popen.call_args.kwargs["env"]["VK_DRIVER_FILES"])
            evidence = receipt.evidence_for(target)
            self.assertEqual(evidence.offload_evidence.offloaded_layers, 29)
            self.assertEqual(evidence.selected_device.physical_identity.pci_bdf, "0000:03:00.0")
        with self.assertRaisesRegex(observation.RuntimeObservationError, "closed"):
            receipt.evidence_for(target)
        self.assert_stopped()

    def test_vulkan_load_rejects_absent_or_contradictory_evidence(self):
        server = self.vulkan_observer()
        for logs in (
            self.cpu_log,
            self.vulkan_logs.replace("29/29", "0/29"),
            self.vulkan_logs.replace("1910.50", "0.00"),
            self.vulkan_logs.replace("Vulkan0 model", "Vulkan1 model"),
            self.vulkan_logs.replace("0000:03:00.0", "0000:04:00.0"),
            self.vulkan_logs + "\nload_tensors: offloaded 0/29 layers to GPU",
        ):
            with self.subTest(logs=logs):
                self.cpu_log = logs
                self.http.return_value.getresponse.side_effect = [self.response(200, {"status": "ok"})]
                with self.assertRaises(observation.RuntimeObservationError):
                    with server.observe(self.vulkan_target(server)):
                        self.fail("unverified Vulkan load issued a receipt")
                self.assertEqual(self.process.poll(), 0)
        self.assertFalse(any(call.args[0] == "POST" for call in self.http.return_value.request.call_args_list))

    def test_vulkan_scope_requires_template_and_rejects_other_device_before_loading(self):
        server = self.vulkan_observer()
        target = self.vulkan_target(server)
        with self.assertRaisesRegex(observation.RuntimeObservationError, "chat template"):
            with server.observe(target, persistent_chat=True):
                self.fail("Vulkan chat started")
        with self.assertRaisesRegex(observation.RuntimeObservationError, "configured Vulkan target"):
            with server.observe(replace(target, device="Vulkan1")):
                self.fail("wrong Vulkan device started")
        self.popen.assert_not_called()

    def test_vulkan_configuration_rejects_unenumerated_device(self):
        with self.assertRaisesRegex(observation.RuntimeObservationError, "not enumerated"):
            self.vulkan_observer(device="Vulkan1")
        self.popen.assert_not_called()

    def test_vulkan_configuration_rejects_wrong_plugin_hash(self):
        with self.assertRaisesRegex(observation.RuntimeObservationError, "plugin SHA-256"):
            self.vulkan_observer(plugin_sha="0" * 64)
        self.popen.assert_not_called()

    def test_vulkan_configuration_rejects_unknown_runtime_version(self):
        with self.assertRaisesRegex(observation.RuntimeObservationError, "log format"):
            self.vulkan_observer(version="unknown")
        self.popen.assert_not_called()

    def test_vulkan_telemetry_reads_only_matching_pci_compute_clients(self):
        server = self.vulkan_observer()
        child = self.proc / "123"
        (child / "fdinfo").mkdir(parents=True)
        files = {
            "5": "drm-pdev:\t0000:03:00.0\ndrm-client-id:\t7\ndrm-cycles-rcs:\t210\ndrm-cycles-bcs:\t350\n",
            "6": "drm-pdev:\t0000:03:00.0\ndrm-client-id:\t7\ndrm-cycles-rcs:\t211\n",
            "7": "drm-pdev:\t0000:04:00.0\ndrm-client-id:\t8\ndrm-cycles-rcs:\t260\n",
        }
        for fd, info in files.items():
            (child / "fdinfo" / fd).write_text(info)
        with mock.patch.object(observation, "_vulkan_render_fds", return_value=tuple(Path(fd) for fd in files)):
            counters = observation._drm_compute_counters(child, self.vulkan_target(server))
        self.assertEqual(counters, {"7/drm-cycles-rcs": 211})

    def test_vulkan_requires_pinned_plugin_mapping_and_matching_render_device(self):
        server = self.vulkan_observer()
        # Call the real verifier using controlled /proc observations.
        verifier = self.real_vulkan_verifier
        target = self.vulkan_target(server)
        with (
            mock.patch.object(observation, "_has_mapped_artifact", return_value=False) as mapped,
            mock.patch.object(observation, "_vulkan_render_fds", return_value=()),
        ):
            with self.assertRaisesRegex(observation.RuntimeObservationError, "pinned mapping"):
                verifier(server, self.proc / "123", target)
            mapped.return_value = True
            with self.assertRaisesRegex(observation.RuntimeObservationError, "render device"):
                verifier(server, self.proc / "123", target)

    def test_vulkan_http_run_admits_bound_target_and_projects_offload(self):
        server = self.vulkan_observer()
        self.cpu_log = self.vulkan_logs
        (status, body), call = self.run_http_fixture(
            self.response(200, {"content": "listo", "tokens_predicted": 1}), server=server, backend="Vulkan",
        )
        self.assertEqual(status, 200)
        self.assertEqual(call.args, ("POST", "/completion"))
        self.assertEqual(body["output"], "listo")
        self.assertEqual(body["execution_evidence"]["device"]["identifier"], "Vulkan0")
        self.assertEqual(body["execution_evidence"]["offload"]["layers_offloaded"], 29)
        self.assertEqual(body["runtime_metrics"]["generated_tokens"], 1)

    def test_vulkan_http_requires_pin_before_observing_or_falling_back(self):
        server = self.vulkan_observer()
        handler = object.__new__(api._make_handler(
            (), mock.Mock(), "test", threading.Lock(), server_load_observer=server,
            observed_content_id=self.content_id,
        ))
        handler._send_json = mock.Mock()
        for digest in (None, "0" * 64):
            with self.subTest(digest=digest), ExitStack() as scope:
                request = api.RunRequestDTO("demo", "prompt", content_id=digest, backend="Vulkan", max_tokens=32)
                self.assertIsNone(handler._prepare_run_or_respond(request, scope))
                self.assertEqual(handler._send_json.call_args.args[0], 422)
        self.popen.assert_not_called()

    def assert_stopped(self):
        observation.os.killpg.assert_called_once_with(123, signal.SIGTERM)
        self.process.wait.assert_called_once_with(timeout=5.0)
        self.assertEqual(self.process.poll(), 0)

    def serve_cli(self, *flags):
        with mock.patch("sys.argv", ["castlearq", "serve", *flags]):
            return cli.main()

    def serve_flags(self, *, path=None, runtime_sha=None, content_id=None):
        return (
            "--llama-server", str(path if path is not None else self.executable),
            "--llama-server-sha256", runtime_sha if runtime_sha is not None else self.runtime_sha,
            "--observed-content-id", content_id if content_id is not None else self.content_id,
        )

    def test_ordinary_serve_constructs_but_does_not_load_during_startup_or_catalog(self):
        store = ModelStore(self.artifact.parent / "catalog-store")
        with (
            mock.patch.object(api, "_APIServer") as socket_server,
            mock.patch.object(api, "build_server", wraps=api.build_server) as build,
            mock.patch.object(api, "ModelStore", return_value=store),
        ):
            socket_server.return_value.server_address = ("127.0.0.1", 8000)
            self.assertEqual(self.serve_cli(*self.serve_flags(content_id=self.content_id.upper())), 0)
        build.assert_called_once()
        self.assertEqual(build.call_args.kwargs["observed_content_id"], self.content_id)
        observer = build.call_args.kwargs["server_load_observer"]
        self.assertIsInstance(observer, observation.LlamaServerLoadObserver)
        self.assertEqual(observer.capability.executable_path, str(self.executable))
        self.assertEqual([call.args[0][-1] for call in self.probe.call_args_list], ["--help", "--version"])
        socket_server.return_value.serve_forever.assert_called_once_with()
        socket_server.return_value.server_close.assert_called_once_with()
        self.popen.assert_not_called()
        self.http.assert_not_called()

        handler = object.__new__(socket_server.call_args.args[1])
        handler._send_json = mock.Mock()
        for path in ("/health", "/v1/models", "/v1/artifacts"):
            handler.path = path
            handler._dispatch_get()
            self.assertEqual(handler._send_json.call_args.args[0], 200)
        self.popen.assert_not_called()
        self.http.assert_not_called()

    def test_ordinary_serve_configures_context_ceiling_without_launching(self):
        with (
            mock.patch.dict(cli.os.environ, {"CASTLEARQ_CHAT_CONTEXT_MAX": "12288"}),
            mock.patch.object(cli, "LlamaServerLoadObserver") as observer,
            mock.patch.object(cli, "serve", return_value=0),
        ):
            self.assertEqual(self.serve_cli(*self.serve_flags()), 0)
        observer.assert_called_once_with(str(self.executable), self.runtime_sha, chat_context_max=12288)

    def test_ordinary_serve_rejects_invalid_context_ceiling_before_binding(self):
        for value in ("invalid", "512", "1025", "2147483648"):
            with (
                self.subTest(value=value),
                mock.patch.dict(cli.os.environ, {"CASTLEARQ_CHAT_CONTEXT_MAX": value}),
                mock.patch.object(cli, "serve") as serve,
                mock.patch("sys.stderr", new_callable=io.StringIO),
            ):
                self.assertEqual(self.serve_cli(*self.serve_flags()), 2)
                serve.assert_not_called()
        self.popen.assert_not_called()

    def test_ordinary_serve_without_flags_does_not_construct_observer(self):
        with (
            mock.patch.object(cli, "LlamaServerLoadObserver") as observer,
            mock.patch.object(cli, "serve", return_value=0) as serve,
        ):
            self.assertEqual(self.serve_cli(), 0)
        observer.assert_not_called()
        serve.assert_called_once_with(host="127.0.0.1", port=8000, model_store=None)

    def test_serve_rejects_invalid_observer_configuration_before_binding(self):
        for flags, message in (
            (("--llama-server", str(self.executable)), "together"),
            (self.serve_flags(runtime_sha="invalid"), "SHA-256 hex digests"),
            (self.serve_flags(content_id="invalid"), "SHA-256 hex digests"),
            (self.serve_flags(path="llama-server"), "missing or not executable"),
            (self.serve_flags(path=self.executable.parent / "missing"), "missing or not executable"),
            (self.serve_flags(path=self.artifact), "missing or not executable"),
            (self.serve_flags(path=self.executable.parent), "Is a directory"),
            (self.serve_flags(runtime_sha="0" * 64), "SHA-256 mismatch"),
        ):
            with (
                self.subTest(flags=flags),
                mock.patch.object(api, "_APIServer") as socket_server,
                mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                self.assertEqual(self.serve_cli(*flags), 2)
                self.assertIn(message, stderr.getvalue())
                socket_server.assert_not_called()
        self.probe.assert_not_called()
        self.popen.assert_not_called()

    def test_serve_rejects_core_port_equal_to_observer_port(self):
        with (
            mock.patch.object(api, "_APIServer") as socket_server,
            mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            self.assertEqual(self.serve_cli("--port", "8080", *self.serve_flags()), 2)
            self.assertIn("require different ports", stderr.getvalue())
        socket_server.assert_not_called()
        self.popen.assert_not_called()

    def test_matching_content_requires_explicit_cpu_and_token_limit_before_loading(self):
        server = self.observer()
        handler = object.__new__(api._make_handler(
            (), mock.Mock(), "test", threading.Lock(), server_load_observer=server,
            observed_content_id=self.content_id,
        ))
        handler._send_json = mock.Mock()
        for backend, max_tokens in ((None, 16), ("CPU", None)):
            with self.subTest(backend=backend, max_tokens=max_tokens), ExitStack() as scope:
                request = api.RunRequestDTO(
                    "demo", "prompt", content_id=self.content_id, backend=backend, max_tokens=max_tokens,
                )
                self.assertIsNone(handler._prepare_run_or_respond(request, scope))
                self.assertEqual(handler._send_json.call_args.args[0], 422)
        self.popen.assert_not_called()

    def test_owned_cpu_load_emits_receipt_until_scope_closes(self):
        server = self.observer()
        target = self.target(server)
        with server.observe(target) as (receipt, details):
            self.assertEqual(receipt.evidence_for(target).observation, ArtifactObservation.POSITIVE)
            self.assertEqual(receipt.executable_sha256, self.runtime_sha)
            self.assertEqual([code for code, _ in details.health], [503, 200])
            self.assertIn("--no-warmup", details.argv)
            self.assertIn("--offline", details.argv)
            self.assertNotIn("--prompt", details.argv)
            token = self.popen.call_args.kwargs["env"]["LLAMA_API_KEY"]
            self.assertEqual(
                self.http.return_value.request.call_args_list,
                [mock.call("GET", "/health", headers={"Authorization": "Bearer " + token})] * 2,
            )
        self.assert_stopped()
        self.assertEqual(observation._server_listeners(8080), {})
        with self.assertRaisesRegex(observation.RuntimeObservationError, "scope is closed"):
            receipt.evidence_for(target)

    def test_wrong_runtime_sha_and_missing_executable_fail_before_probe(self):
        with self.assertRaisesRegex(observation.RuntimeObservationError, "SHA-256 mismatch"):
            observation.LlamaServerLoadObserver(str(self.executable), "0" * 64)
        with self.assertRaisesRegex(observation.RuntimeObservationError, "missing or not executable"):
            observation.LlamaServerLoadObserver(str(self.executable) + ".missing", self.runtime_sha)
        self.probe.assert_not_called()
        self.popen.assert_not_called()

    def test_wrong_gguf_hash_and_target_fail_before_start(self):
        server = self.observer()
        target = self.target(server)
        with self.assertRaisesRegex(observation.RuntimeObservationError, "content_id"):
            with server.observe(replace(target, content_id="a" * 64)):
                self.fail("wrong GGUF reached server observation")
        with self.assertRaisesRegex(observation.RuntimeObservationError, "pinned CPU target"):
            with server.observe(replace(target, backend="vulkan", device="Vulkan0")):
                self.fail("wrong device reached server observation")
        self.popen.assert_not_called()

    def test_preexisting_listener_is_not_started_or_signaled(self):
        server = self.observer()
        self.set_listener("99")
        with self.assertRaisesRegex(observation.RuntimeObservationError, "already occupied"):
            with server.observe(self.target(server)):
                self.fail("occupied port reached server observation")
        self.popen.assert_not_called()
        observation.os.killpg.assert_not_called()
        self.http.assert_not_called()

    def test_foreign_listener_is_never_queried(self):
        server = self.observer()
        self.listener_inode = "99"
        with self.assertRaisesRegex(observation.RuntimeObservationError, "not owned exclusively"):
            with server.observe(self.target(server)):
                self.fail("foreign listener accepted")
        self.assert_stopped()
        self.http.assert_not_called()
        self.assertIn("99", observation._server_listeners(8080))

    def test_load_timeout_cleans_up(self):
        server = self.observer(timeout_seconds=0.1)
        with mock.patch.object(observation.time, "monotonic", side_effect=(0, 1, 1)):
            with self.assertRaisesRegex(observation.RuntimeObservationError, "timed out"):
                with server.observe(self.target(server)):
                    self.fail("timeout emitted evidence")
        self.assert_stopped()

    def test_readiness_with_wrong_mapping_or_missing_logs_is_rejected(self):
        for issue in ("mapping", "missing marker", "contradictory device"):
            with self.subTest(issue=issue):
                server = self.observer()
                if issue == "mapping":
                    self.mapped_path = self.executable
                else:
                    self.mapped_path = self.artifact
                self.ready_log = {
                    "mapping": "srv llama_server: model loaded",
                    "missing marker": "srv listening",
                    "contradictory device": "srv llama_server: model loaded\nusing device CUDA0",
                }[issue]
                self.http.return_value.getresponse.side_effect = None
                self.http.return_value.getresponse.return_value = self.response(200, {"status": "ok"})
                with self.assertRaisesRegex(observation.RuntimeObservationError, "lacks matching CPU"):
                    with server.observe(self.target(server)):
                        self.fail("invalid load emitted evidence")
                observation.os.killpg.assert_called_with(123, signal.SIGTERM)

    def test_premature_exit_is_rejected(self):
        server = self.observer()
        self.exited_early = True
        self.listener_inode = None
        self.ready_log = "error loading model"
        with self.assertRaisesRegex(observation.RuntimeObservationError, "load failed"):
            with server.observe(self.target(server)):
                self.fail("failed load emitted evidence")
        self.http.assert_not_called()
        observation.os.killpg.assert_not_called()

    def test_exception_in_consumer_revokes_evidence_and_cleans_up(self):
        server = self.observer()
        target = self.target(server)
        with self.assertRaisesRegex(ValueError, "consumer interrupted"):
            with server.observe(target) as (receipt, _):
                raise ValueError("consumer interrupted")
        self.assert_stopped()
        with self.assertRaisesRegex(observation.RuntimeObservationError, "scope is closed"):
            receipt.evidence_for(target)

    def test_unresponsive_owned_process_is_forcefully_reaped(self):
        server = self.observer()
        with server.observe(self.target(server)):
            stop = self.process.wait.side_effect
            attempts = 0

            def wait(timeout):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise subprocess.TimeoutExpired("llama-server", timeout)
                return stop(timeout)

            self.process.wait.side_effect = wait
        self.assertEqual(observation.os.killpg.call_args_list, [
            mock.call(123, signal.SIGTERM), mock.call(123, signal.SIGKILL)
        ])
        self.assertEqual(self.process.poll(), 0)

    def test_default_evaluation_stays_passive_and_explicit_observation_reaches_policy(self):
        server = self.observer()
        model = ModelSpec(id=None, name="demo", format="GGUF")
        artifact = ArtifactSpec(
            model_id="demo", source=None, repository=None, filename=self.artifact.name,
            format="GGUF", backend="gguf", content_id=self.content_id,
        )
        deps = EvaluateCompatibilityDependencies(
            model_store=mock.Mock(), models=(), capability=server.capability,
            integrate_fn=IntegrationResult, runtime_artifact_device="none",
            resolved_model_artifact=ResolvedModelArtifact(model, artifact, True, self.artifact),
        )
        baseline = evaluate_model_compatibility("demo", backend="CPU", dependencies=deps)
        denied = apply_policy_to_admission(baseline).admission
        self.popen.assert_not_called()
        self.assertEqual(denied.verdict, "insufficient_evidence")
        with self.assertRaises(AdmissionDeniedError):
            require_evaluation_admission(denied)
        with ExitStack() as resources:
            def observe(target):
                receipt, _ = resources.enter_context(server.observe(target))
                return receipt

            evaluated = evaluate_model_compatibility(
                "demo", backend="CPU",
                dependencies=replace(deps, runtime_artifact_evidence_producer=observe),
            )
            self.assertEqual(evaluated.runtime_artifact_evidence.observation, ArtifactObservation.POSITIVE)
            outcome = apply_policy_to_admission(evaluated)
            self.assertEqual(outcome.admission.verdict, "compatible")
            self.assertEqual(outcome.policy_diagnostics.reasons[0].code, "IMPORTED_IDENTITY_UNKNOWN_TOLERATED")
            validate_admission_content_binding(outcome.admission, artifact)
        self.assert_stopped()

    def run_http_fixture(
        self, runtime_response, *, template=None, server=None, backend="CPU",
        prompt="Responde únicamente con la palabra: listo", expected_replies=1,
    ):
        label = "demo"
        if template is not None:
            template_key = b"tokenizer.chat_template"
            data = bytearray(self.artifact.read_bytes())
            struct.pack_into("<Q", data, 16, 2)
            encoded = template.encode()
            data.extend(struct.pack("<Q", len(template_key)) + template_key)
            data.extend(struct.pack("<IQ", 8, len(encoded)) + encoded)
            self.artifact.write_bytes(data)
            self.content_id = hashlib.sha256(data).hexdigest()
        store = ModelStore(self.artifact.parent / "store")
        LocalArtifactImporter(store).import_artifact(self.artifact, label=label)
        resolved = ModelArtifactResolver(store, models=()).resolve(label)
        self.artifact = self.mapped_path = resolved.path
        server = server or self.observer()
        handler = object.__new__(api._make_handler(
            (), store, "test", threading.Lock(), server_load_observer=server,
            observed_content_id=self.content_id,
        ))
        handler.headers = {"Content-Type": "application/json"}
        handler.path = "/v1/run"
        handler._read_json_body = mock.Mock(return_value={
            "model_id": label, "content_id": self.content_id, "backend": backend,
            "prompt": prompt, "max_tokens": 16, "timeout": 45,
        })
        handler.log_message = mock.Mock()
        handler.log_error = mock.Mock()
        handler.send_response = mock.Mock()
        handler.send_header = mock.Mock()
        handler.end_headers = mock.Mock()
        handler.wfile = io.BytesIO()
        send_json = handler._send_json
        self.run_handler = handler

        def check_reply(status, body):
            if status == 200:
                self.assert_stopped()
            send_json(status, body)

        handler._send_json = mock.Mock(side_effect=check_reply)
        self.http.return_value.getresponse.side_effect = (
            self.response(503, {"error": {"message": "Loading model"}}),
            self.response(200, {"status": "ok"}),
            runtime_response,
        )
        hardware = HardwareSnapshot("Linux", "x86_64", CPUInfo(), MemoryInfo(16 * 1024**3))
        with (
            mock.patch("castlearq.evaluate_compatibility.compose_and_integrate", return_value=IntegrationResult()),
            mock.patch("castlearq.execute_model.detect_hardware", return_value=hardware),
            mock.patch("castlearq.execute_model._detect_backends", return_value=[]),
        ):
            handler._handle_run()
        self.popen.assert_called_once()
        self.assertEqual(handler._send_json.call_count, expected_replies)
        self.assert_stopped()
        posts = [call for call in self.http.return_value.request.call_args_list if call.args[0] == "POST"]
        self.assertEqual(len(posts), 1)
        return handler._send_json.call_args_list[0].args, posts[0]

    def test_different_local_gguf_uses_passive_evaluation_and_is_denied(self):
        label = "different"
        store = ModelStore(self.artifact.parent / "store")
        LocalArtifactImporter(store).import_artifact(self.artifact, label=label)
        server = self.observer()
        handler = object.__new__(api._make_handler(
            (), store, "test", threading.Lock(), server_load_observer=server,
            observed_content_id="0" * 64,
        ))
        handler.headers = {"Content-Type": "application/json"}
        handler.path = "/v1/run"
        handler._read_json_body = mock.Mock(return_value={
            "model_id": label, "content_id": self.content_id, "backend": "CPU",
            "prompt": "prompt", "max_tokens": 16,
        })
        handler._send_json = mock.Mock()
        handler.log_message = mock.Mock()
        dependencies = api.ExecuteModelDependencies(
            model_store=store, models=(), capability_provider=lambda: server.capability,
        )
        with (
            mock.patch.object(api, "compose_execute_model_dependencies", return_value=dependencies) as compose,
            mock.patch("castlearq.evaluate_compatibility.detect_llama_capability", return_value=server.capability),
            mock.patch("castlearq.evaluate_compatibility.compose_and_integrate", return_value=IntegrationResult()),
        ):
            handler._handle_run()
        compose.assert_called_once_with(model_store=store)
        handler._send_json.assert_called_once()
        status, body = handler._send_json.call_args.args
        self.assertEqual(status, 422, body)
        self.assertEqual(body["error_code"], "EXECUTION_PREPARATION_FAILED")
        self.assertIn("insufficient_evidence", body["error"])
        self.popen.assert_not_called()
        self.http.assert_not_called()

    def test_http_run_without_template_keeps_native_completion(self):
        (status, body), post = self.run_http_fixture(self.response(200, {
            "content": " listo", "tokens_predicted": 2,
        }))
        self.assertEqual(status, 200, body)
        self.assertEqual(body["output"], " listo")
        self.assertEqual(body["runtime_metrics"]["generated_tokens"], 2)
        self.assertEqual(post.args, ("POST", "/completion"))
        self.assertEqual(json.loads(post.kwargs["body"]), {
            "prompt": "Responde únicamente con la palabra: listo", "n_predict": 16, "stream": False,
        })

    def test_http_run_uses_model_template_on_observed_server_and_closes_before_reply(self):
        (status, body), post = self.run_http_fixture(self.response(200, {
            "choices": [{"message": {"role": "assistant", "content": " listo "}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 2},
        }), template="{{ messages[0].content }}")
        self.assertEqual(status, 200, body)
        self.assertEqual(body["output"], " listo ")
        self.assertEqual(body["runtime_metrics"]["generated_tokens"], 2)
        self.assertEqual(post.args, ("POST", "/v1/chat/completions"))
        self.assertEqual(json.loads(post.kwargs["body"]), {
            "messages": [{"role": "user", "content": "Responde únicamente con la palabra: listo"}],
            "max_tokens": 16, "stream": False,
        })

    def test_chat_rejects_empty_content_and_cleans_up(self):
        (status, body), _ = self.run_http_fixture(self.response(200, {
            "choices": [{"message": {"content": "  "}}],
            "usage": {"completion_tokens": 2},
        }), template="template")
        self.assertEqual(status, 503, body)

    def test_chat_rejects_native_response_and_cleans_up(self):
        (status, body), _ = self.run_http_fixture(self.response(200, {
            "content": "listo", "tokens_predicted": 2,
        }), template="template")
        self.assertEqual(status, 503, body)

    def test_chat_rejects_token_count_above_limit_and_cleans_up(self):
        (status, body), _ = self.run_http_fixture(self.response(200, {
            "choices": [{"message": {"content": "listo"}}],
            "usage": {"completion_tokens": 17},
        }), template="template")
        self.assertEqual(status, 503, body)

    def test_chat_rejects_http_error_without_native_retry_and_cleans_up(self):
        (status, body), post = self.run_http_fixture(self.response(500, {
            "error": {"message": "chat failure"},
        }), template="template")
        self.assertEqual(status, 503, body)
        self.assertEqual(post.args, ("POST", "/v1/chat/completions"))

    def test_chat_rejects_malformed_json_and_cleans_up(self):
        response = mock.Mock(status=200, read=mock.Mock(return_value=b"{"))
        (status, body), _ = self.run_http_fixture(response, template="template")
        self.assertEqual(status, 503, body)

    def test_observed_run_transport_message_is_sanitized(self):
        marker = "SYNTHETIC_TRANSPORT_DETAIL"
        (status, body), _ = self.run_http_fixture(
            ConnectionResetError(marker), template="template",
        )
        self.assertEqual(status, 503)
        self.assertEqual(body["error_code"], "EXECUTION_FAILED")
        self.assertEqual(body["error"], "Observed llama-server transport or response protocol failed")
        self.assertNotIn(marker.encode(), self.run_handler.wfile.getvalue())
        self.assertEqual(json.loads(self.run_handler.wfile.getvalue()), body)

    def test_expired_receipt_and_foreign_listener_prevent_generation(self):
        server = self.observer()
        target = self.target(server)
        with server.observe(target) as (receipt, _):
            with mock.patch.object(observation.time, "monotonic", return_value=receipt.observed_at + 121):
                with self.assertRaisesRegex(observation.RuntimeObservationError, "expired"):
                    receipt.complete_on_observed_server(target, "prompt", 16, 1)
            self.set_listener("99")
            with self.assertRaisesRegex(observation.RuntimeObservationError, "not owned exclusively"):
                receipt.complete_on_observed_server(target, "prompt", 16, 1)
        self.assert_stopped()
        self.assertTrue(all(
            call.args[0] == "GET" for call in self.http.return_value.request.call_args_list
        ))

    def test_completion_failure_cannot_retry_on_the_same_scope(self):
        server = self.observer()
        target = self.target(server)
        self.http.return_value.getresponse.side_effect = (
            self.response(503, {}), self.response(200, {"status": "ok"}),
            self.response(500, {"error": "generation failed"}),
        )
        with server.observe(target) as (receipt, _):
            with self.assertRaisesRegex(observation.RuntimeObservationError, "HTTP 500"):
                receipt.complete_on_observed_server(target, "prompt", 16, 1)
            with self.assertRaisesRegex(observation.RuntimeObservationError, "already received"):
                receipt.complete_on_observed_server(target, "prompt", 16, 1)
        self.assert_stopped()
        self.assertEqual(sum(
            call.args[0] == "POST" for call in self.http.return_value.request.call_args_list
        ), 1)

    def persistent_fixture(
        self, *, template=True, pinned=True, vulkan=False, slot_context=None,
        chat_context_max=observation.OBSERVED_CHAT_OPERATIONAL_MAX, model_context=None, verified_runtime=False,
        chat_generation_timeout_seconds=observation.OBSERVED_CHAT_GENERATION_TIMEOUT_SECONDS,
        observed_chat_max_message_bytes=api.DEFAULT_OBSERVED_CHAT_MAX_MESSAGE_BYTES,
        pilot_policy=None,
        context_metadata_key=b"llama.context_length", label="demo", observed_vulkan_chat=False,
    ):
        if template:
            key, value = b"tokenizer.chat_template", b"template"
            original = self.artifact.read_bytes()
            updated = original[:16] + struct.pack("<Q", 2) + original[24:]
            updated += struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(value)) + value
            self.artifact.write_bytes(updated)
            self.content_id = hashlib.sha256(updated).hexdigest()
        if model_context is not None:
            key = context_metadata_key
            original = self.artifact.read_bytes()
            count = struct.unpack("<Q", original[16:24])[0]
            updated = original[:16] + struct.pack("<Q", count + 1) + original[24:]
            updated += struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, model_context)
            self.artifact.write_bytes(updated)
            self.content_id = hashlib.sha256(updated).hexdigest()
        store = ModelStore(self.artifact.parent / "persistent-store")
        LocalArtifactImporter(store).import_artifact(self.artifact, label=label)
        resolved = ModelArtifactResolver(store, models=()).resolve(label)
        self.artifact = self.mapped_path = resolved.path
        registry = api._ChatSessionRegistry()
        if (slot_context is not None or verified_runtime) and not vulkan:
            default_probe = self.probe.side_effect
            self.probe.side_effect = lambda args: (
                RuntimeProbeResult(0, "version: " + observation._VULKAN_SERVER_VERSION, "")
                if args[-1] == "--version" else default_probe(args)
            )
        factory = self.vulkan_observer if vulkan else self.observer
        server = factory(
            chat_context_max=chat_context_max, chat_generation_timeout_seconds=chat_generation_timeout_seconds,
        )
        if vulkan:
            self.cpu_log = self.vulkan_logs
        if slot_context is not None:
            self.cpu_log += (
                f"\n0.00.100.000 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = {slot_context}, kv_unified = 'false'"
            )
        handler = object.__new__(api._make_handler(
            (), store, "test", threading.Lock(), chat_registry=registry,
            server_load_observer=server, observed_content_id=self.content_id if pinned else None,
            observed_chat_max_message_bytes=observed_chat_max_message_bytes,
            pilot_policy=pilot_policy,
            observed_vulkan_chat=observed_vulkan_chat,
        ))
        for method in ("_send_json", "log_message", "log_error", "send_response", "end_headers"):
            setattr(handler, method, mock.Mock())
        handler.headers = {"Content-Type": "application/json"}
        handler._read_json_body = mock.Mock(return_value={
            "mode": "observed_gguf", "model_id": label, "device": "Vulkan0" if vulkan else "CPU",
            "content_id": self.content_id, "artifact_id": resolved.artifact.artifact_id,
        })
        hardware = HardwareSnapshot("Linux", "x86_64", CPUInfo(), MemoryInfo(16 * 1024**3))
        self.enterContext(mock.patch("castlearq.evaluate_compatibility.compose_and_integrate", return_value=IntegrationResult()))
        self.enterContext(mock.patch("castlearq.execute_model.detect_hardware", return_value=hardware))
        self.enterContext(mock.patch("castlearq.execute_model._detect_backends", return_value=[]))
        self.addCleanup(registry.close_all)
        return handler, registry, server

    def general_chat_fixture(self, label="first-model", *, architecture="llama"):
        handler, registry, server = self.persistent_fixture(
            pinned=False, vulkan=True, slot_context=4096, model_context=8192, label=label,
            observed_vulkan_chat=True,
            context_metadata_key=f"{architecture}.context_length".encode(),
        )
        handler.path = "/v1/artifacts"
        handler._dispatch_get()
        status, payload = handler._send_json.call_args.args
        self.assertEqual(status, 200)
        offer = payload["artifacts"][0]["gguf_chat"]
        self.assertEqual(offer["status"], "evaluation_pending")
        self.assertEqual(offer["runtime"]["family"], "llama.cpp")
        self.assertEqual(offer["backend"], "Vulkan")
        self.assertEqual(offer["device"]["identifier"], "Vulkan0")
        self.popen.assert_not_called()
        handler._read_json_body.return_value.update(
            device_fingerprint=offer["device"]["device_fingerprint"], context_size=4096,
        )
        return handler, registry, server

    def assert_general_chat_admits(self, label, *, architecture="llama"):
        handler, registry, _ = self.general_chat_fixture(label, architecture=architecture)
        handler._handle_chat_create()
        status, result = handler._send_json.call_args.args
        self.assertEqual(status, 201, result)
        self.assertEqual(result["model_id"], label)
        self.assertEqual(result["admission"]["verdict"], "compatible")
        self.assertEqual(result["context_size"], 4096)
        self.assertEqual(result["device"], "Vulkan0")
        self.assertEqual(result["execution_evidence"]["offload"]["layers_offloaded"], 29)
        self.popen.assert_called_once()
        handler._handle_chat_delete(result["session_id"])
        handler.send_response.assert_called_once_with(204)
        self.assertEqual(len(registry), 0)
        self.assert_stopped()

    def test_general_chat_admits_first_registered_model(self):
        self.assert_general_chat_admits("first-registered-gguf")

    def test_general_chat_admits_unrelated_registered_model(self):
        self.artifact.write_bytes(gguf_header("qwen2"))
        self.assert_general_chat_admits("independent-gguf", architecture="qwen2")

    def test_general_chat_rejects_wrong_selection_device_context_and_integrity_before_load(self):
        handler, registry, _ = self.general_chat_fixture()
        request = handler._read_json_body.return_value.copy()
        for changes, status, code in (
            ({"artifact_id": None}, 400, "CHAT_GGUF_SELECTION_REQUIRED"),
            ({"content_id": "a" * 64}, 404, api.ERROR_CODE_MODEL_NOT_FOUND),
            ({"device": "Vulkan1"}, 422, "CHAT_VULKAN_UNAVAILABLE"),
            ({"device": "CPU", "device_fingerprint": None}, 422, "CHAT_VULKAN_UNAVAILABLE"),
            ({"device_fingerprint": "a" * 64}, 422, "CHAT_VULKAN_IDENTITY_MISMATCH"),
            ({"context_size": 8448}, 422, "CHAT_CONTEXT_NOT_SUPPORTED"),
        ):
            with self.subTest(changes=changes):
                handler._read_json_body.return_value = request | changes
                if handler._read_json_body.return_value.get("device_fingerprint") is None:
                    handler._read_json_body.return_value.pop("device_fingerprint")
                handler._handle_chat_create()
                actual, error = handler._send_json.call_args.args
                self.assertEqual((actual, error["error_code"]), (status, code))
                self.assertEqual(error["status"], "rejected")
                self.assertTrue(error["recommended_action"])
        original = self.artifact.read_bytes()
        self.artifact.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        handler._read_json_body.return_value = request
        handler._handle_chat_create()
        self.assertEqual(handler._send_json.call_args.args[0], 422)
        self.assertEqual(handler._send_json.call_args.args[1]["error_code"], "CHAT_GGUF_ARTIFACT_INVALID")
        self.assertEqual(len(registry), 0)
        self.popen.assert_not_called()

    def test_general_chat_insufficient_evidence_never_opens_session(self):
        handler, registry, _ = self.general_chat_fixture()
        # Reuse the normal admission path with an observation that proves no support.
        with mock.patch("castlearq.evaluate_compatibility._observe_gguf_load", return_value=None):
            handler._handle_chat_create()
        status, error = handler._send_json.call_args.args
        self.assertEqual(status, 403, error)
        self.assertEqual(error["admission"]["verdict"], "insufficient_evidence")
        self.assertEqual(error["phase"], "admission")
        self.assertEqual(len(registry), 0)
        self.popen.assert_not_called()

    def test_general_chat_excludes_multi_file_registration(self):
        handler, registry, _ = self.general_chat_fixture()
        manifest_path = self.artifact.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"] = ["auxiliary.gguf"]
        (manifest_path.parent / "auxiliary.gguf").write_bytes(gguf_header("llama"))
        manifest_path.write_text(json.dumps(manifest))
        handler._dispatch_get()
        self.assertNotIn("gguf_chat", handler._send_json.call_args.args[1]["artifacts"][0])
        handler._handle_chat_create()
        self.assertNotEqual(handler._send_json.call_args.args[0], 201)
        self.assertEqual(len(registry), 0)
        self.popen.assert_not_called()

    def test_general_vulkan_reports_the_context_policy_without_loading(self):
        handler, _, _ = self.general_chat_fixture()
        body = handler._send_json.call_args.args[1]["artifacts"][0]
        self.assertEqual(body["chat_context"]["flexible"]["Vulkan0"]["step_tokens"], 256)
        self.assertEqual(body["chat_context"]["flexible"]["Vulkan0"]["max_tokens"], 8192)
        self.assertEqual(body["gguf_chat"]["default_max_tokens"], 32)
        self.popen.assert_not_called()

    def test_general_vulkan_empty_turn_keeps_confirmed_history(self):
        handler, registry, _ = self.general_chat_fixture()
        ready = self.response(200, {"status": "ok"})
        count = self.response(200, {"input_tokens": 30})
        def answer(content, finish, tokens):
            return self.response(200, {
                "choices": [{"message": {"content": content, "reasoning_content": "privado"},
                             "finish_reason": finish}],
                "usage": {"completion_tokens": tokens},
            })
        self.http.return_value.getresponse.side_effect = (
            ready, count, answer("Primero.", "stop", 3),
            count, answer(None, "length", 32),
            count, answer("<think>sin texto</think>", "stop", 9),
            count, answer("Segundo.", "length", 32),
        )
        handler._handle_chat_create()
        status, opened = handler._send_json.call_args.args
        self.assertEqual(status, 201, opened)
        sid = opened["session_id"]
        for number, (status, code) in enumerate((
            (200, None), (422, "CHAT_OUTPUT_LIMIT"), (422, "CHAT_NO_VISIBLE_RESPONSE"), (200, None),
        )):
            handler._read_json_body.return_value = {"prompt": f"mensaje {number}", "max_tokens": 32}
            handler._handle_chat_turn(sid)
            actual, body = handler._send_json.call_args.args
            self.assertEqual(actual, status, body)
            if code:
                self.assertEqual(body["error_code"], code)
                self.assertEqual(len(registry.get(sid).session.turns), 1)
            self.assertEqual(registry.get(sid).session.state.value, "ready")
        self.assertEqual(body["turn_count"], 2)
        self.assertEqual(body["finish_reason"], "length")
        posts = [json.loads(call.kwargs["body"]) for call in self.http.return_value.request.call_args_list
                 if call.args == ("POST", "/v1/chat/completions")]
        self.assertEqual(len(posts), 4)
        self.assertEqual(posts[-1]["messages"], [
            {"role": "user", "content": "mensaje 0"},
            {"role": "assistant", "content": "Primero."},
            {"role": "user", "content": "mensaje 3"},
        ])
        handler._handle_chat_delete(sid)
        self.assert_stopped()

    def test_general_chat_requires_authorized_vulkan_runtime(self):
        with self.assertRaisesRegex(api.APIConfigurationError, "verified Vulkan observer"):
            api.build_server(observed_vulkan_chat=True)
        with self.assertRaisesRegex(api.APIConfigurationError, "verified Vulkan observer"):
            api.build_server(observed_vulkan_chat=True, server_load_observer=self.observer())
        self.popen.assert_not_called()

    def test_default_policy_retains_discrete_contract_and_advertises_flexible_range(self):
        handler, registry, _ = self.persistent_fixture(slot_context=1024, model_context=131072)
        handler.path = "/v1/artifacts"
        handler._dispatch_get()
        caps = handler._send_json.call_args.args[1]["artifacts"][0]["chat_context"]
        self.assertEqual(caps, {
            "default_tokens": 1024, "profiles": {"CPU": [1024, 2048]}, "pending": {"CPU": [4096]},
            "flexible": {"CPU": {
                "min_tokens": 1024, "max_tokens": 16384, "step_tokens": 256,
                "model_max_tokens": 131072, "operational_max_tokens": 16384,
                "suggested_tokens": [1024, 2048, 4096, 8192, 12288, 16384],
            }},
        })
        for status, values in ((400, (0, -1, True, "1024", 1024.0, None)),
                               (422, (768, 1025, 16640, 2**100))):
            for size in values:
                with self.subTest(size=size):
                    handler._read_json_body.return_value["context_size"] = size
                    handler._handle_chat_create()
                    self.assertEqual(handler._send_json.call_args.args[0], status)
                    self.assertEqual(len(registry), 0)
        self.popen.assert_not_called()
        handler._read_json_body.return_value.pop("context_size")
        handler._handle_chat_create()
        status, opened = handler._send_json.call_args.args
        self.assertEqual(status, 201, opened)
        self.assertNotIn("context_size", opened)
        self.assertEqual(opened["generation_limits"]["context_tokens"], 1024)
        argv = self.popen.call_args.args[0]
        self.assertEqual(argv[argv.index("--ctx-size") + 1], "1024")
        handler._handle_chat_delete(opened["session_id"])
        self.assertEqual(len(registry), 0)
        self.assert_stopped()

    def test_cpu_explicit_2048_uses_confirmed_context(self):
        self.assert_explicit_context(2048, vulkan=False)

    def test_history_can_be_restored_into_1024_when_budget_allows(self):
        self.assert_explicit_context(1024, vulkan=False)

    def test_cpu_explicit_custom_context_uses_confirmed_context(self):
        self.assert_explicit_context(3072, vulkan=False)

    def test_cpu_explicit_8192_uses_confirmed_context(self):
        self.assert_explicit_context(8192, vulkan=False)

    def test_vulkan_explicit_2048_uses_confirmed_context(self):
        self.assert_explicit_context(2048, vulkan=True)

    def test_vulkan_explicit_4096_uses_confirmed_context(self):
        self.assert_explicit_context(4096, vulkan=True)

    def test_vulkan_explicit_12288_uses_confirmed_context(self):
        self.assert_explicit_context(12288, vulkan=True)

    def test_vulkan_explicit_context_at_default_operational_ceiling(self):
        self.assert_explicit_context(16384, vulkan=True)

    def assert_explicit_context(self, size, *, vulkan):
        handler, registry, server = self.persistent_fixture(
            vulkan=vulkan, slot_context=size, model_context=131072,
        )
        if vulkan:
            handler.path = "/v1/artifacts"
            handler._dispatch_get()
            caps = handler._send_json.call_args.args[1]["artifacts"][0]["chat_context"]
            self.assertEqual(caps["profiles"], {"CPU": [1024, 2048], "Vulkan0": [1024, 2048]})
            self.assertEqual(caps["flexible"]["CPU"], caps["flexible"]["Vulkan0"])
        history = [{"role": "user", "content": "Original"}, {"role": "assistant", "content": "Respuesta"}]
        probe = {"messages": history + [{"role": "user", "content": ""}], "max_tokens": 1, "stream": False}
        self.http.return_value.getresponse.side_effect = (
            self.response(200, {"status": "ok"}),
            self.response(200, {"input_tokens": 20}),
        )
        handler._read_json_body.return_value.update(context_size=size, initial_history=history)
        if vulkan:
            handler._read_json_body.return_value["device_fingerprint"] = api._chat_device_fingerprint(server.vulkan_device)
        handler._handle_chat_create()
        status, opened = handler._send_json.call_args.args
        self.assertEqual(status, 201, opened)
        self.assertEqual(opened["context_size"], size)
        self.assertEqual(opened["generation_limits"]["context_tokens"], size)
        self.assertEqual(opened["generation_limits"]["max_tokens"], 1022)
        self.assertEqual(opened["restored_turn_count"], 1)
        argv = self.popen.call_args.args[0]
        self.assertEqual(argv.count("--ctx-size"), 1)
        self.assertEqual(argv[argv.index("--ctx-size") + 1], str(size))
        self.assertEqual(argv[argv.index("--parallel") + 1], "1")
        self.assertEqual(argv[argv.index("--n-gpu-layers") + 1], "99" if vulkan else "0")
        sid = opened["session_id"]
        handler.path = f"/v1/chat/sessions/{sid}"
        handler._dispatch_get()
        self.assertEqual(handler._send_json.call_args.args[1]["context_size"], size)
        self.http.return_value.getresponse.side_effect = (
            self.response(200, {"input_tokens": size - 32}),
            self.response(200, {"input_tokens": size - 33}),
            self.response(200, {"choices": [{"message": {"content": "Continuación"}}],
                                "usage": {"completion_tokens": 2}}),
        )
        handler._read_json_body.return_value = {"prompt": "Siguiente", "max_tokens": 32}
        handler._handle_chat_turn(sid)
        self.assertEqual(handler._send_json.call_args.args[1]["error_code"], "CHAT_CONTEXT_EXCEEDED")
        self.assertEqual(len(registry.get(sid).session.turns), 1)
        handler._handle_chat_turn(sid)
        self.assertEqual(handler._send_json.call_args.args[0], 200)
        generation = [json.loads(call.kwargs["body"]) for call in self.http.return_value.request.call_args_list
                      if call.args == ("POST", "/v1/chat/completions")]
        count_requests = [json.loads(call.kwargs["body"]) for call in self.http.return_value.request.call_args_list
                          if call.args == ("POST", "/v1/chat/completions/input_tokens")]
        self.assertEqual(count_requests, [probe, generation[0], generation[0]])
        self.assertEqual(generation, [{"messages": history + [{"role": "user", "content": "Siguiente"}],
                                       "max_tokens": 32, "stream": False}])
        handler._handle_chat_delete(sid)
        self.assert_stopped()

    def test_restore_into_1024_requires_history_to_fit_before_registering_session(self):
        handler, registry, _ = self.persistent_fixture(slot_context=1024, model_context=2048)
        history = [{"role": "user", "content": "Original"}, {"role": "assistant", "content": "Respuesta"}]
        handler._read_json_body.return_value.update(context_size=1024, initial_history=history)
        self.http.return_value.getresponse.side_effect = (
            self.response(200, {"status": "ok"}),
            self.response(200, {"input_tokens": 1023}),
        )
        handler._handle_chat_create()
        status, error = handler._send_json.call_args.args
        self.assertEqual((status, error["error_code"]), (422, "CHAT_CONTEXT_EXCEEDED"))
        self.assertEqual(len(registry), 0)
        self.assertEqual(handler._read_json_body.return_value["initial_history"], history)
        self.assert_stopped()
        self.assertFalse(any(call.args == ("POST", "/v1/chat/completions")
                             for call in self.http.return_value.request.call_args_list))

    def test_explicit_context_rejects_missing_slot_size_and_stops_process(self):
        self.assert_ctx_rejected(slot_context=None)

    def test_explicit_context_rejects_smaller_slot_and_stops_process(self):
        self.assert_ctx_rejected(slot_context=1024)

    def test_explicit_context_rejects_larger_slot_and_stops_process(self):
        self.assert_ctx_rejected(slot_context=4096)

    def test_explicit_context_rejects_ambiguous_slot_and_stops_process(self):
        self.assert_ctx_rejected(slot_context=2048, ambiguous=True)

    def assert_ctx_rejected(self, *, slot_context, ambiguous=False):
        handler, registry, _ = self.persistent_fixture(
            slot_context=slot_context, model_context=8192, verified_runtime=True,
        )
        if ambiguous:
            self.cpu_log += "\nsrv load_model: initializing, n_slots = 2, n_ctx_slot = 2048, kv_unified = 'false'"
        handler._read_json_body.return_value["context_size"] = 2048
        handler._handle_chat_create()
        status, error = handler._send_json.call_args.args
        expected = "CHAT_CONTEXT_UNVERIFIED" if ambiguous or slot_context is None else "CHAT_CONTEXT_MISMATCH"
        self.assertEqual((status, error["error_code"]), (422, expected), error)
        if expected == "CHAT_CONTEXT_MISMATCH":
            self.assertEqual(error["requested_context_size"], 2048)
            self.assertEqual(error["effective_context_size"], slot_context)
        self.assertEqual(len(registry), 0)
        self.popen.assert_called_once()
        self.assert_stopped()

    def test_context_above_gguf_declaration_fails_before_process(self):
        handler, registry, _ = self.persistent_fixture(
            slot_context=4096, model_context=4000,
        )
        handler._read_json_body.return_value["context_size"] = 4096
        handler._handle_chat_create()
        self.assertEqual(handler._send_json.call_args.args[1]["error_code"], "CHAT_CONTEXT_NOT_SUPPORTED")
        self.popen.assert_not_called()
        self.assertEqual(len(registry), 0)

    def test_metadata_absence_preserves_legacy_but_does_not_advertise_a_range(self):
        handler, _, _ = self.persistent_fixture(slot_context=1024)
        handler.path = "/v1/artifacts"
        handler._dispatch_get()
        self.assertNotIn("chat_context", handler._send_json.call_args.args[1]["artifacts"][0])
        handler._read_json_body.return_value["context_size"] = 2048
        handler._handle_chat_create()
        self.assertEqual(handler._send_json.call_args.args[1]["error_code"], "CHAT_CONTEXT_NOT_SUPPORTED")
        self.popen.assert_not_called()
        handler._read_json_body.return_value.pop("context_size")
        handler._handle_chat_create()
        status, opened = handler._send_json.call_args.args
        self.assertEqual(status, 201)
        handler._handle_chat_delete(opened["session_id"])
        self.assert_stopped()

    def test_configured_ceiling_limits_discovery_and_requests(self):
        handler, registry, _ = self.persistent_fixture(slot_context=3072, model_context=24000, chat_context_max=3072)
        handler.path = "/v1/artifacts"
        handler._dispatch_get()
        caps = handler._send_json.call_args.args[1]["artifacts"][0]["chat_context"]
        self.assertEqual(caps["flexible"]["CPU"]["operational_max_tokens"], 3072)
        self.assertEqual(caps["flexible"]["CPU"]["max_tokens"], 3072)
        handler._read_json_body.return_value["context_size"] = 3328
        handler._handle_chat_create()
        self.assertEqual(handler._send_json.call_args.args[1]["error_code"], "CHAT_CONTEXT_NOT_SUPPORTED")
        self.popen.assert_not_called()
        self.assertEqual(len(registry), 0)

    def test_model_declaration_caps_range_to_an_exact_runtime_step(self):
        handler, _, _ = self.persistent_fixture(slot_context=3072, model_context=3200)
        handler.path = "/v1/artifacts"
        handler._dispatch_get()
        cap = handler._send_json.call_args.args[1]["artifacts"][0]["chat_context"]["flexible"]["CPU"]
        self.assertEqual(cap["model_max_tokens"], 3200)
        self.assertEqual(cap["max_tokens"], 3072)

    def test_initialization_failure_with_resource_evidence_releases_owned_process(self):
        handler, registry, _ = self.persistent_fixture(slot_context=12288, model_context=16384)
        handler._read_json_body.return_value["context_size"] = 12288
        self.cpu_log = "failed to allocate buffer for kv cache"
        handler._handle_chat_create()
        status, error = handler._send_json.call_args.args
        self.assertEqual((status, error["error_code"]), (503, "CHAT_CONTEXT_RESOURCES_UNAVAILABLE"))
        self.assertEqual(len(registry), 0)
        self.popen.assert_called_once()
        self.assert_stopped()

    def test_initialization_failure_without_resource_evidence_keeps_generic_error(self):
        handler, registry, _ = self.persistent_fixture(slot_context=12288, model_context=16384)
        handler._read_json_body.return_value["context_size"] = 12288
        self.cpu_log = "error loading model"
        handler._handle_chat_create()
        status, error = handler._send_json.call_args.args
        self.assertEqual((status, error["error_code"]), (503, api.ERROR_CODE_EXECUTION_FAILED))
        self.assertEqual(len(registry), 0)
        self.assert_stopped()

    def test_unverified_runtime_allows_legacy_but_not_explicit_context(self):
        handler, _, _ = self.persistent_fixture(model_context=131072)
        handler._read_json_body.return_value["context_size"] = 1024
        handler._handle_chat_create()
        self.assertEqual(handler._send_json.call_args.args[1]["error_code"], "CHAT_CONTEXT_NOT_SUPPORTED")
        self.popen.assert_not_called()
        handler._read_json_body.return_value.pop("context_size")
        handler._handle_chat_create()
        status, opened = handler._send_json.call_args.args
        self.assertEqual(status, 201, opened)
        self.assertNotIn("context_size", opened)
        handler._handle_chat_delete(opened["session_id"])
        self.assert_stopped()

    def test_observed_chat_turn_schema_validates_integer_and_contract_ceiling(self):
        for value in (1, 32, 512, 768, 1022):
            with self.subTest(value=value):
                self.assertEqual(api.parse_chat_turn_request({"prompt": "x", "max_tokens": value}).max_tokens, value)
        for value in (0, -1, True, 32.0, "32", None, 1023, 1024, 2048, 4096, 8192, 10000):
            with self.subTest(value=value), self.assertRaises(ValueError):
                api.parse_chat_turn_request({"prompt": "x", "max_tokens": value})
        self.assertIsNone(api.parse_chat_turn_request({"prompt": "x"}).max_tokens)

    def test_cpu_observed_chat_uses_verified_slot_to_extend_budget(self):
        self.assert_observed_chat_extended_budget(vulkan=False)

    def test_vulkan_observed_chat_uses_verified_slot_to_extend_budget(self):
        self.assert_observed_chat_extended_budget(vulkan=True)

    def assert_observed_chat_extended_budget(self, *, vulkan):
        handler, registry, _ = self.persistent_fixture(vulkan=vulkan, slot_context=1024)
        ready = self.response(200, {"status": "ok"})
        count = self.response(200, {"input_tokens": 30})
        answer = self.response(200, {
            "choices": [{"message": {"content": "CASTILLO."}}], "usage": {"completion_tokens": 6},
        })
        self.http.return_value.getresponse.side_effect = (
            ready, count, answer, self.response(200, {"input_tokens": 256}),
            count, self.response(400, {"error": {"type": "exceed_context_size_error"}}),
            count, answer,
        )
        handler._handle_chat_create()
        status, opened = handler._send_json.call_args.args
        self.assertEqual(status, 201, opened)
        sid = opened["session_id"]
        self.assertEqual(opened["generation_limits"], {
            "min_tokens": 1, "default_max_tokens": 32, "max_tokens": 1022,
            "scope": "session_context_ceiling", "context_tokens": 1024,
        })
        entry = registry.get(sid)
        for prompt, limit, expected in (
            ("Recuerda CASTILLO", None, 200),
            ("Intenta con demasiado contexto", 768, 422),
            ("Rechazo del runtime", 768, 422),
            ("¿Qué palabra?", 768, 200),
        ):
            body = {"prompt": prompt}
            if limit is not None:
                body["max_tokens"] = limit
            handler._read_json_body.return_value = body
            handler._handle_chat_turn(sid)
            status, response = handler._send_json.call_args.args
            self.assertEqual(status, expected, response)
            if expected == 422:
                self.assertEqual(response["error_code"], "CHAT_CONTEXT_EXCEEDED")
                self.assertEqual(len(entry.session.turns), 1)
            self.assertEqual(entry.session.state.value, "ready")
            self.assertIs(registry.get(sid), entry)
        self.assertEqual(len(entry.session.turns), 2)
        self.assertEqual(entry.session.pid, 123)
        posts = [json.loads(call.kwargs["body"]) for call in self.http.return_value.request.call_args_list
                 if call.args == ("POST", "/v1/chat/completions")]
        self.assertEqual([post["max_tokens"] for post in posts], [32, 768, 768])
        self.assertEqual(posts[-1]["messages"], [
            {"role": "user", "content": "Recuerda CASTILLO"},
            {"role": "assistant", "content": "CASTILLO."},
            {"role": "user", "content": "¿Qué palabra?"},
        ])
        handler.path = f"/v1/chat/sessions/{sid}"
        handler._dispatch_get()
        self.assertEqual(handler._send_json.call_args.args[1]["generation_limits"], opened["generation_limits"])
        handler._handle_chat_delete(sid)
        self.popen.assert_called_once()
        self.assert_stopped()

    def test_observed_chat_unknown_context_announces_and_enforces_legacy_ceiling(self):
        handler, registry, _ = self.persistent_fixture()
        handler._handle_chat_create()
        status, opened = handler._send_json.call_args.args
        self.assertEqual(status, 201, opened)
        self.assertEqual(opened["generation_limits"], {
            "min_tokens": 1, "default_max_tokens": 32, "max_tokens": 512, "scope": "legacy_contract",
        })
        self.assert_observed_session_limit_rejected(handler, registry, opened["session_id"], 513)

    def test_observed_chat_honors_lower_slot_context(self):
        handler, registry, _ = self.persistent_fixture(slot_context=512)
        handler._handle_chat_create()
        status, opened = handler._send_json.call_args.args
        self.assertEqual(status, 201, opened)
        self.assertEqual(opened["generation_limits"]["context_tokens"], 512)
        self.assertEqual(opened["generation_limits"]["max_tokens"], 510)
        self.assert_observed_session_limit_rejected(handler, registry, opened["session_id"], 511)

    def assert_observed_session_limit_rejected(self, handler, registry, sid, limit):
        handler._read_json_body.return_value = {"prompt": "test", "max_tokens": limit}
        handler._handle_chat_turn(sid)
        status, error = handler._send_json.call_args.args
        self.assertEqual((status, error["error_code"]), (400, "CHAT_INVALID_TOKEN_LIMIT"))
        self.assertEqual(registry.get(sid).session.turns, ())
        self.assertFalse(any(call.args[0] == "POST" for call in self.http.return_value.request.call_args_list))
        handler._handle_chat_delete(sid)
        self.assert_stopped()

    def test_persistent_http_turns_renew_after_expiry_and_close_same_process(self):
        self.assert_persistent_http_turns()

    def test_vulkan_persistent_http_turns_renew_and_close_same_process(self):
        self.assert_persistent_http_turns(vulkan=True)

    def assert_persistent_http_turns(self, *, vulkan=False):
        handler, registry, _ = self.persistent_fixture(vulkan=vulkan)
        ready = self.response(200, {"status": "ok"})
        count = self.response(200, {"input_tokens": 49})
        def response(text):
            return self.response(200, {
                "choices": [{"message": {"content": text}}], "usage": {"completion_tokens": 3},
            })
        self.http.return_value.getresponse.side_effect = (
            ready, count, response("Entendido."), ready, count, response("CASTILLO"),
        )
        handler._handle_chat_create()
        status, data = handler._send_json.call_args.args
        self.assertEqual(status, 201, data)
        self.assertEqual(data["mode"], "observed_gguf")
        if vulkan:
            self.assertEqual(data["device"], "Vulkan0")
            self.assertTrue(data["cancel_supported"])
        sid = data["session_id"]
        self.assertEqual(registry.get(sid).session.pid, 123)

        # Capacity and turn serialization stay in the existing registry.
        handler._handle_chat_create()
        self.assertEqual(handler._send_json.call_args.args[0], 409)
        entry = registry.begin_turn(sid)
        try:
            handler._handle_chat_delete(sid)
            self.assertEqual(handler._send_json.call_args.args[0], 409)
            handler._handle_chat_turn(sid)
            self.assertEqual(handler._send_json.call_args.args[0], 400)
            handler._read_json_body.return_value = {"prompt": "Recuerda CASTILLO"}
            handler._handle_chat_turn(sid)
            self.assertEqual(handler._send_json.call_args.args[0], 409)
        finally:
            registry.end_turn(entry)
        handler._handle_chat_turn(sid)
        self.assertEqual(handler._send_json.call_args.args[1]["turn_count"], 1)
        handler._read_json_body.return_value = {"prompt": "¿Qué palabra?"}
        now = observation.time.monotonic()
        with mock.patch.object(observation.time, "monotonic", return_value=now + 121):
            handler._handle_chat_turn(sid)
        status, data = handler._send_json.call_args.args
        self.assertEqual((status, data["response"], data["turn_count"]), (200, "CASTILLO", 2))
        if vulkan:
            self.assertEqual(data["generated_tokens"], 3)
            reports = [str(call.args) for call in handler.log_message.call_args_list]
            self.assertEqual(sum("Vulkan generation submission" in report for report in reports), 2)
            self.assertEqual(sum("Observed GGUF chat authorized" in report for report in reports), 3)

        calls = self.http.return_value.request.call_args_list
        self.assertEqual(sum(call.args == ("GET", "/health") for call in calls), 2)
        posts = [json.loads(call.kwargs["body"]) for call in calls if call.args == ("POST", "/v1/chat/completions")]
        self.assertEqual(posts, [
            {"messages": [{"role": "user", "content": "Recuerda CASTILLO"}], "max_tokens": 32, "stream": False},
            {"messages": [
                {"role": "user", "content": "Recuerda CASTILLO"},
                {"role": "assistant", "content": "Entendido."},
                {"role": "user", "content": "¿Qué palabra?"},
            ], "max_tokens": 32, "stream": False},
        ])
        handler._handle_chat_delete(sid)
        handler.send_response.assert_called_once_with(204)
        self.assertIsNone(registry.get(sid))
        self.popen.assert_called_once()
        self.assert_stopped()

    def test_generation_timing_requires_checked_version_and_compatible_quantities(self):
        payload = {"timings": {"predicted_n": 5, "predicted_ms": 200, "predicted_per_second": 20.000001}}
        read_timing = observation.observed_chat_generation_timing
        version = "version: " + observation._VULKAN_SERVER_VERSION
        self.assertEqual(read_timing(payload, 5, version), (.2, 20.000001))
        self.assertEqual(read_timing(payload, 5, "version: other"), (None, None))
        payload["timings"]["predicted_per_second"] = 25
        self.assertEqual(read_timing(payload, 5, version), (.2, 20.0))
        self.assertEqual(read_timing(payload, 6, version), (None, None))

    def test_cpu_projects_verified_generation_metrics(self):
        self.assert_generation_metrics_response(vulkan=False)

    def test_vulkan_projects_verified_device_offload_and_generation_metrics(self):
        self.assert_generation_metrics_response(vulkan=True)

    def assert_generation_metrics_response(self, *, vulkan):
        handler, registry, _ = self.persistent_fixture(vulkan=vulkan, slot_context=1024)
        handler._handle_chat_create()
        status, opened = handler._send_json.call_args.args
        self.assertEqual(status, 201, opened)
        sid = opened["session_id"]
        evidence = opened["execution_evidence"]
        device = "Vulkan0" if vulkan else "CPU"
        self.assertEqual((evidence["engine"], evidence["requested_device"]), ("llama.cpp", device))
        self.assertEqual(evidence["device"]["identifier"], device)
        self.assertEqual(evidence["source"], "runtime_load_observation")
        if vulkan:
            self.assertEqual(evidence["physical_identity"]["status"], "verified")
            self.assertEqual(evidence["offload"]["status"], "full")
            self.assertEqual(evidence["offload"]["layers_offloaded"], evidence["offload"]["layers_total"])
        else:
            self.assertIsNone(evidence["physical_identity"])
            self.assertEqual(evidence["offload"]["status"], "unknown")
            self.assertIsNone(evidence["offload"]["layers_offloaded"])
        handler.path = f"/v1/chat/sessions/{sid}"
        handler._dispatch_get()
        self.assertEqual(handler._send_json.call_args.args[1]["execution_evidence"], evidence)

        cases = [
            (5, {"predicted_n": 5, "predicted_ms": 200.0, "prompt_ms": 800, "predicted_per_second": 20}, .2),
            (5, None, None),
            (5, {"predicted_n": 5, "predicted_ms": 0}, None),
            (5, {"predicted_n": 5, "predicted_ms": -20}, None),
            (5, {"predicted_n": 5, "predicted_ms": float("inf")}, None),
            (5, {"predicted_n": 5, "predicted_ms": float("nan")}, None),
            (5, {"predicted_n": 6, "predicted_ms": 200}, None),
            (5, {"predicted_n": 5, "predicted_ms": True}, None),
            (1, {"predicted_n": 1, "predicted_ms": 1}, None),
            (None, {"predicted_n": 5, "predicted_ms": 200}, None),
            (True, {"predicted_n": 1, "predicted_ms": 200}, None),
        ]
        for count, timings, seconds in cases:
            with self.subTest(count=count, timings=timings):
                payload = {"choices": [{"message": {"content": "respuesta"}}]}
                if count is not None:
                    payload["usage"] = {"completion_tokens": count}
                if timings is not None:
                    payload["timings"] = timings
                self.http.return_value.getresponse.side_effect = (
                    self.response(200, {"input_tokens": 24}), self.response(200, payload),
                )
                handler._read_json_body.return_value = {"prompt": "turno breve", "max_tokens": 32}
                handler._handle_chat_turn(sid)
                status, response = handler._send_json.call_args.args
                self.assertEqual(status, 200, response)
                self.assertEqual(response["response"], "respuesta")
                if type(count) is not int:
                    self.assertNotIn("runtime_metrics", response)
                    self.assertNotIn("generated_tokens", response)
                    continue
                metrics = response["runtime_metrics"]
                self.assertEqual(metrics["generated_tokens"], count)
                self.assertEqual(metrics["source"], "llama_server_json")
                self.assertEqual(metrics.get("generation_time_seconds"), seconds)
                self.assertEqual(metrics["generation_tokens_per_second"], 20 if seconds else None)
                if vulkan:
                    self.assertEqual(response["generated_tokens"], count)
        self.assertEqual(len(registry.get(sid).session.turns), len(cases))
        # A trusted count over the generation budget remains a runtime error.
        self.http.return_value.getresponse.side_effect = (
            self.response(200, {"input_tokens": 24}),
            self.response(200, {"choices": [{"message": {"content": "exceso"}}],
                                "usage": {"completion_tokens": 33}}),
        )
        handler._handle_chat_turn(sid)
        status, error = handler._send_json.call_args.args
        self.assertEqual(status, 503)
        self.assertNotIn("runtime_metrics", error)
        self.assertEqual(len(registry.get(sid).session.turns), len(cases))
        handler._handle_chat_delete(sid)
        self.assert_stopped()

    def test_restore_http_validates_shape_and_requires_explicit_observed_binding(self):
        request = {
            "mode": "observed_gguf", "model_id": "demo", "device": "CPU",
            "content_id": "hash", "artifact_id": "file",
        }
        exchange = [{"role": "user", "content": " ¿sí?\n"}, {"role": "assistant", "content": " Sí.\n"}]
        self.assertIsNone(api.parse_chat_session_request(request).initial_turns)
        self.assertEqual(api.parse_chat_session_request(request | {"initial_history": []}).initial_turns, ())
        # Identical exchanges can be intentional. Positions, not content, identify messages.
        turns = api.parse_chat_session_request(request | {"initial_history": exchange * 2}).initial_turns
        self.assertEqual([(turn.user, turn.assistant) for turn in turns], [(" ¿sí?\n", " Sí.\n")] * 2)
        invalid = (
            None, {}, exchange[:1], exchange[::-1], exchange * 32,
            [{"role": "system", "content": "x"}, exchange[1]],
            [{"role": "user", "content": 12}, exchange[1]],
            [{"role": "user", "content": " "}, exchange[1]],
            [{"role": "user", "content": "x" * 4097}, exchange[1]],
            [{"role": "user", "content": chr(0xD800)}, exchange[1]],
            [exchange[0], exchange[1] | {"state": "pending"}],
        )
        for history in invalid:
            with self.subTest(history=repr(history)[:100]), self.assertRaises(ValueError):
                api.parse_chat_session_request(request | {"initial_history": history})
        for changes in ({"mode": None}, {"artifact_id": None}, {"device": "Vulkan0"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                api.parse_chat_session_request(request | {"initial_history": exchange} | changes)

    def test_restore_cpu_without_generation(self):
        self.assert_restored_http_turns(vulkan=False)

    def test_restore_vulkan_without_generation(self):
        self.assert_restored_http_turns(vulkan=True)

    def assert_restored_http_turns(self, *, vulkan):
        handler, registry, server = self.persistent_fixture(vulkan=vulkan, slot_context=1024)
        history = [
            {"role": "user", "content": "  Recuerda Ñ.\n"}, {"role": "assistant", "content": "Entendido.\n"},
            {"role": "user", "content": "Y recuerda Z."}, {"role": "assistant", "content": "Entendido."},
        ]
        handler._read_json_body.return_value["initial_history"] = history
        if vulkan:
            handler.path = "/v1/artifacts"
            handler._dispatch_get()
            item = handler._send_json.call_args.args[1]["artifacts"][0]
            self.assertIs(item["chat_restore_supported"], True)
            fingerprint = item["chat_vulkan"]["device_fingerprint"]
            handler._read_json_body.return_value["device_fingerprint"] = fingerprint
            self.assertEqual(fingerprint, api._chat_device_fingerprint(server.vulkan_device))

        def answer(content):
            return self.response(200, {
                "choices": [{"message": {"content": content}}], "usage": {"completion_tokens": 3},
            })
        responses = [
            self.response(200, {"status": "ok"}),
            self.response(200, {"input_tokens": 1000}),  # First turn won't fit at 32 tokens.
            self.response(200, {"input_tokens": 1000}), answer("Ñ y Z."),
            self.response(200, {"input_tokens": 70}), answer("Todavía Ñ y Z."),
        ]
        self.http.return_value.getresponse.side_effect = responses
        handler._handle_chat_create()
        status, data = handler._send_json.call_args.args
        self.assertEqual((status, data["restored_turn_count"]), (201, 2), data)
        self.assertEqual(data["device"], "Vulkan0" if vulkan else "CPU")
        sid = data["session_id"]
        session = registry.get(sid).session
        initial = session.turns
        self.assertEqual(len(initial), 2)
        self.assertTrue(all(turn.metrics is None for turn in initial))
        self.assertFalse(any(call.args[0] == "POST" for call in self.http.return_value.request.call_args_list))
        self.assertEqual(sum("Observed GGUF chat authorized" in str(call.args)
                             for call in handler.log_message.call_args_list), 1)

        handler._read_json_body.return_value = {"prompt": "¿Qué letras?", "max_tokens": 32}
        handler._handle_chat_turn(sid)
        self.assertEqual(handler._send_json.call_args.args[1]["error_code"], "CHAT_CONTEXT_EXCEEDED")
        self.assertEqual(session.turns, initial)
        handler._read_json_body.return_value = {"prompt": "¿Qué letras?", "max_tokens": 16}
        handler._handle_chat_turn(sid)
        self.assertEqual(handler._send_json.call_args.args[1]["turn_count"], 3)
        handler._read_json_body.return_value = {"prompt": "¿Las recuerdas?", "max_tokens": 16}
        handler._handle_chat_turn(sid)
        self.assertEqual(handler._send_json.call_args.args[1]["turn_count"], 4)

        calls = self.http.return_value.request.call_args_list
        generations = [json.loads(call.kwargs["body"])["messages"] for call in calls
                       if call.args == ("POST", "/v1/chat/completions")]
        first = {"role": "user", "content": "¿Qué letras?"}
        self.assertEqual(generations, [
            history + [first],
            history + [first, {"role": "assistant", "content": "Ñ y Z."},
                       {"role": "user", "content": "¿Las recuerdas?"}],
        ])
        counts = [json.loads(call.kwargs["body"])["messages"] for call in calls
                  if call.args == ("POST", "/v1/chat/completions/input_tokens")]
        self.assertEqual(counts, [generations[0], *generations])
        self.assertEqual(sum("Observed GGUF chat authorized" in str(call.args)
                             for call in handler.log_message.call_args_list), 4)
        handler._handle_chat_delete(sid)
        handler.send_response.assert_called_once_with(204)
        self.assertIsNone(registry.get(sid))
        self.assert_stopped()

    def test_restore_rejects_wrong_device_and_artifact_before_loading(self):
        handler, _, server = self.persistent_fixture(vulkan=True)
        request = handler._read_json_body.return_value
        request.update(initial_history=[], device_fingerprint="0" * 64)
        handler._handle_chat_create()
        self.assertEqual(handler._send_json.call_args.args[1]["error_code"], "CHAT_VULKAN_IDENTITY_MISMATCH")
        request.update(device_fingerprint=api._chat_device_fingerprint(server.vulkan_device), artifact_id="different")
        handler._handle_chat_create()
        self.assertEqual(handler._send_json.call_args.args[0], 404)
        self.popen.assert_not_called()

    def test_restore_requires_new_admission_and_releases_rejected_runtime(self):
        handler, registry, _ = self.persistent_fixture()
        handler._read_json_body.return_value["initial_history"] = [
            {"role": "user", "content": "antes"}, {"role": "assistant", "content": "sí"},
        ]
        with mock.patch("castlearq.api._check_admission", side_effect=api.ExecuteAdmissionDeniedError("denied")):
            handler._handle_chat_create()
        self.assertEqual(handler._send_json.call_args.args[0], 403)
        self.assertFalse(registry.has_observed_chat())
        self.assertFalse(any(call.args[0] == "POST" for call in self.http.return_value.request.call_args_list))
        self.assert_stopped()

    def test_vulkan_open_advertises_only_the_configured_content(self):
        handler, _, _ = self.persistent_fixture(vulkan=True)
        handler.path = "/v1/artifacts"
        handler._dispatch_get()
        self.assertEqual(handler._send_json.call_args.args[1]["artifacts"][0]["chat_vulkan"]["identifier"], "Vulkan0")
        handler._read_json_body.return_value["device"] = "Vulkan1"
        handler._handle_chat_create()
        self.assertEqual(handler._send_json.call_args.args[1]["error_code"], "CHAT_VULKAN_UNAVAILABLE")
        handler._read_json_body.return_value.update(device="Vulkan0", content_id="0" * 64)
        handler._handle_chat_create()
        self.assertEqual(handler._send_json.call_args.args[1]["error_code"], "CHAT_OBSERVED_UNAVAILABLE")
        self.popen.assert_not_called()

    def test_vulkan_open_fails_closed_without_offload(self):
        handler, registry, _ = self.persistent_fixture(vulkan=True)
        self.cpu_log = self.vulkan_logs.replace("29/29", "0/29")
        handler._handle_chat_create()
        status, payload = handler._send_json.call_args.args
        self.assertEqual((status, payload["error_code"]), (503, "CHAT_VULKAN_LOAD_FAILED"))
        self.assertFalse(registry.has_observed_chat())
        self.assert_stopped()

    def test_qwen35_vulkan_admits_after_verified_load_on_known_build(self):
        self.artifact.write_bytes(gguf_header("qwen35"))
        handler, registry, _ = self.persistent_fixture(vulkan=True)
        with mock.patch(
            "castlearq.gguf_evaluation._QWEN35_LLAMA_SERVER_SHA256",
            self.runtime_sha,
            create=True,
        ):
            handler._handle_chat_create()
        status, payload = handler._send_json.call_args.args
        self.assertEqual(status, 201, payload)
        self.assertTrue(registry.has_observed_chat())
        handler._handle_chat_delete(payload["session_id"])
        handler.send_response.assert_called_once_with(204)
        self.assert_stopped()

    def test_qwen35_vulkan_denies_unrecognized_executable_with_matching_version(self):
        self.artifact.write_bytes(gguf_header("qwen35"))
        handler, registry, _ = self.persistent_fixture(vulkan=True)
        handler._handle_chat_create()
        status, payload = handler._send_json.call_args.args
        self.assertEqual((status, payload["error_code"]), (403, "ADMISSION_INSUFFICIENT_EVIDENCE"))
        self.assertFalse(registry.has_observed_chat())
        self.assert_stopped()

    def test_qwen35_vulkan_denies_missing_offload_on_known_build(self):
        self.artifact.write_bytes(gguf_header("qwen35"))
        handler, registry, _ = self.persistent_fixture(vulkan=True)
        self.cpu_log = self.vulkan_logs.replace("29/29", "0/29")
        with mock.patch(
            "castlearq.gguf_evaluation._QWEN35_LLAMA_SERVER_SHA256",
            self.runtime_sha,
            create=True,
        ):
            handler._handle_chat_create()
        status, payload = handler._send_json.call_args.args
        self.assertEqual((status, payload["error_code"]), (503, "CHAT_VULKAN_LOAD_FAILED"))
        self.assertFalse(registry.has_observed_chat())
        self.assert_stopped()

    def test_qwen35_vulkan_preserves_explicit_incompatibility(self):
        self.artifact.write_bytes(gguf_header("qwen35"))
        handler, registry, _ = self.persistent_fixture(vulkan=True)
        knowledge = INITIAL_KNOWLEDGE_REGISTRY.add(
            replace(_QWEN35_VULKAN_ARCHITECTURE, state=KnowledgeState.UNSUPPORTED)
        )
        with (
            mock.patch("castlearq.gguf_evaluation._QWEN35_LLAMA_SERVER_SHA256", self.runtime_sha),
            mock.patch("castlearq.evaluate_compatibility.INITIAL_KNOWLEDGE_REGISTRY", knowledge),
        ):
            handler._handle_chat_create()
        status, payload = handler._send_json.call_args.args
        self.assertEqual((status, payload["error_code"]), (403, api.ERROR_CODE_MODEL_INCOMPATIBLE))
        self.assertFalse(registry.has_observed_chat())
        self.assert_stopped()

    def test_vulkan_turn_closes_on_changed_render_identity(self):
        handler, registry, _ = self.persistent_fixture(vulkan=True)
        handler._handle_chat_create()
        status, payload = handler._send_json.call_args.args
        self.assertEqual(status, 201, payload)
        sid = payload["session_id"]
        self.verify_vulkan_process.side_effect = observation.RuntimeObservationError("render node changed")
        handler._read_json_body.return_value = {"prompt": "test"}
        handler._handle_chat_turn(sid)
        self.assertEqual(handler._send_json.call_args.args[0], 503)
        self.assertEqual(registry.get(sid).session.turns, ())
        self.assertFalse(any(call.args[0] == "POST" for call in self.http.return_value.request.call_args_list))
        self.assert_stopped()

    def test_persistent_http_context_rejection_preserves_history_then_runtime_error_closes(self):
        handler, registry, _ = self.persistent_fixture()
        self.http.return_value.getresponse.side_effect = (
            self.response(200, {"status": "ok"}), self.response(200, {"input_tokens": 1000}),
            self.response(200, {"input_tokens": 20}), self.response(503, {}),
        )
        handler._handle_chat_create()
        status, data = handler._send_json.call_args.args
        self.assertEqual(status, 201, data)
        sid = data["session_id"]
        handler._read_json_body.return_value = {"prompt": "large"}
        handler._handle_chat_turn(sid)
        self.assertEqual(handler._send_json.call_args.args[1]["error_code"], "CHAT_CONTEXT_EXCEEDED")
        self.assertEqual(registry.get(sid).session.turns, ())
        self.assertIsNone(self.process.poll())
        handler._read_json_body.return_value = {"prompt": "short"}
        handler._handle_chat_turn(sid)
        self.assertEqual(handler._send_json.call_args.args[0], 503)
        self.assertEqual(registry.get(sid).session.turns, ())
        self.assertEqual(registry.get(sid).session.state.value, "failed")
        self.assert_stopped()
        registry.close_all()
        self.assertIsNone(registry.get(sid))

    def test_persistent_open_rejects_missing_template_before_loading(self):
        handler, registry, _ = self.persistent_fixture(template=False)
        handler._handle_chat_create()
        status, data = handler._send_json.call_args.args
        self.assertEqual(status, 422, data)
        self.assertIn("template", data["error"])
        self.assertEqual(len(registry), 0)
        self.popen.assert_not_called()

    def test_persistent_turn_refuses_substituted_process_and_cleans_own_group(self):
        handler, registry, _ = self.persistent_fixture()
        handler._handle_chat_create()
        status, data = handler._send_json.call_args.args
        self.assertEqual(status, 201, data)
        self.set_listener("99")
        handler._read_json_body.return_value = {"prompt": "blocked"}
        handler._handle_chat_turn(data["session_id"])
        self.assertEqual(handler._send_json.call_args.args[0], 503)
        self.assertEqual(registry.get(data["session_id"]).session.turns, ())
        self.assert_stopped()
        self.assertFalse(any(call.args[0] == "POST" for call in self.http.return_value.request.call_args_list))

    def test_persistent_open_unconfigured_is_explicit_and_passive(self):
        handler, registry, _ = self.persistent_fixture(pinned=False)
        handler._handle_chat_create()
        self.assertEqual(handler._send_json.call_args.args[1]["error_code"], "CHAT_OBSERVED_UNAVAILABLE")
        self.assertEqual(len(registry), 0)
        self.popen.assert_not_called()

    def test_persistent_turn_rejects_changed_artifact_and_revokes_process(self):
        handler, registry, _ = self.persistent_fixture()
        handler._handle_chat_create()
        status, opened = handler._send_json.call_args.args
        self.assertEqual(status, 201, opened)
        with self.artifact.open("ab") as file:
            file.write(b"changed")
        handler._read_json_body.return_value = {"prompt": "blocked"}
        handler._handle_chat_turn(opened["session_id"])
        self.assertEqual(handler._send_json.call_args.args[0], 403)
        self.assertEqual(registry.get(opened["session_id"]).session.turns, ())
        self.assert_stopped()
        self.assertFalse(any(c.args[0] == "POST" for c in self.http.return_value.request.call_args_list))

    def test_persistent_open_checks_content_and_cpu_before_loading(self):
        handler, registry, _ = self.persistent_fixture()
        request = handler._read_json_body.return_value.copy()
        for changed, expected in (({"content_id": "f"*64}, 422), ({"device": "GPU"}, 400)):
            with self.subTest(changed=changed):
                handler._read_json_body.return_value = {**request, **changed}
                handler._handle_chat_create()
                self.assertEqual(handler._send_json.call_args.args[0], expected)
        self.assertEqual(len(registry), 0)
        self.popen.assert_not_called()

    def test_persistent_expired_receipt_cannot_generate_without_new_health_evidence(self):
        _, _, server = self.persistent_fixture()
        target = self.target(server)
        self.http.return_value.getresponse.side_effect = (
            self.response(200, {"status": "ok"}),
            self.response(503, {}),
        )
        with server.observe(target, persistent_chat=True) as (receipt, _):
            with mock.patch.object(observation.time, "monotonic", return_value=receipt.observed_at + 121):
                with self.assertRaisesRegex(observation.RuntimeObservationError, "expired"):
                    receipt.complete_chat_on_observed_server(({"role": "user", "content": "hi"},), 32, 2)
                with self.assertRaisesRegex(observation.RuntimeObservationError, "Could not renew"):
                    receipt.chat_receipt_for(target)
        with self.assertRaises(observation.RuntimeObservationError):
            receipt.chat_receipt_for(target)
        self.assert_stopped()
        self.assertFalse(any(c.args[0] == "POST" for c in self.http.return_value.request.call_args_list))

    def cancellable_http_fixture(self, *, vulkan=False, restore=False, **options):
        handler, registry, server = self.persistent_fixture(vulkan=vulkan, **options)
        if restore:
            handler._read_json_body.return_value["initial_history"] = [
                {"role": "user", "content": "previo"}, {"role": "assistant", "content": "respuesta"},
            ]
            if vulkan:
                handler._read_json_body.return_value["device_fingerprint"] = api._chat_device_fingerprint(server.vulkan_device)
        handler._handle_chat_create()
        status, data = handler._send_json.call_args.args
        self.assertEqual(status, 201, data)
        self.assertIs(data["cancel_supported"], True)
        sid = data["session_id"]
        # A separate real handler shares the registry, not mutable request state.
        canceller = object.__new__(type(handler))
        canceller.headers = handler.headers
        canceller._send_json = mock.Mock()
        canceller.log_message = mock.Mock()
        canceller.log_error = mock.Mock()
        canceller._read_json_body = mock.Mock()
        return handler, canceller, registry, sid

    def test_cancel_interrupts_active_generation_discards_late_output_and_checks_operation(self):
        self.assert_cancel_discards_late_output()

    def test_vulkan_cancel_stops_own_runtime_and_discards_late_output(self):
        self.assert_cancel_discards_late_output(vulkan=True)

    def test_cancel_discards_late_output_but_keeps_restored_history(self):
        self.assert_cancel_discards_late_output(vulkan=True, restore=True)

    def assert_cancel_discards_late_output(self, *, vulkan=False, restore=False):
        turn, cancel, registry, sid = self.cancellable_http_fixture(vulkan=vulkan, restore=restore)
        initial = registry.get(sid).session.turns
        self.assertEqual(len(initial), 1 if restore else 0)
        operation = "11111111-1111-4111-8111-111111111111"
        stale_id = "22222222-2222-4222-8222-222222222222"
        generating = threading.Event()
        stopped = threading.Event()
        stop_in_progress = threading.Event()
        release_stop = threading.Event()
        responses = iter((
            self.response(200, {"input_tokens": 58}),
            self.response(200, {"choices": [{"message": {"content": "late"}}],
                                "usage": {"completion_tokens": 2}}),
        ))
        def runtime_response():
            response = next(responses)
            if "choices" in json.loads(response.read.return_value):
                generating.set()
                if not stopped.wait(4):
                    raise AssertionError("cancel did not terminate the owned runtime")
            return response

        def wait_process(timeout):
            stop_in_progress.set()
            if not release_stop.wait(4):
                raise AssertionError("test did not release shutdown")
            self.process.returncode = 0
            self.set_listener()
            stopped.set()
            return 0

        self.process.wait.side_effect = wait_process
        self.http.return_value.getresponse.side_effect = runtime_response
        turn._read_json_body.return_value = {"prompt": "Long answer", "operation_id": operation, "max_tokens": 512}
        turn_thread = threading.Thread(target=turn._handle_chat_turn, args=(sid,))
        turn_thread.start()
        try:
            self.assertTrue(generating.wait(3))
            cancel._read_json_body.return_value = {"operation_id": stale_id}
            cancel._handle_chat_cancel(sid)
            self.assertEqual(cancel._send_json.call_args.args[0], 409)
            observation.os.killpg.assert_not_called()
            cancel._read_json_body.return_value = {"operation_id": operation}
            cancel_thread = threading.Thread(target=cancel._handle_chat_cancel, args=(sid,))
            cancel_thread.start()
            try:
                self.assertTrue(stop_in_progress.wait(3))
                cancel._handle_chat_cancel(sid)
                self.assertEqual(cancel._send_json.call_args.args[0], 202)
                turn._handle_chat_delete(sid)
                self.assertEqual(turn._send_json.call_args.args[0], 409)
            finally:
                release_stop.set()
                cancel_thread.join(5)
            self.assertFalse(cancel_thread.is_alive())
            self.assertEqual(cancel._send_json.call_args.args, (200, {
                "operation_id": operation, "status": "cancelled", "session_status": "closed",
            }))
            cancel._handle_chat_cancel(sid)
            self.assertEqual(cancel._send_json.call_args.args[0], 200)
        finally:
            release_stop.set()
            turn_thread.join(5)
        self.assertFalse(turn_thread.is_alive())
        self.assertEqual(turn._send_json.call_args.args[1]["error_code"], "CHAT_TURN_INTERRUPTED")
        self.assertEqual(registry.get(sid).session.turns, initial)
        self.assertEqual(registry.get(sid).session.state.value, "closed")
        self.assert_stopped()
        turn._handle_chat_turn(sid)
        self.assertEqual(turn._send_json.call_args.args[0], 409)
        turn._handle_chat_delete(sid)
        self.assertIsNone(registry.get(sid))
        cancel._handle_chat_cancel(sid)
        self.assertEqual(cancel._send_json.call_args.args[0], 404)

    def test_natural_completion_beats_late_cancel_with_no_second_generation(self):
        turn, cancel, registry, sid = self.cancellable_http_fixture()
        operation = "11111111-1111-4111-8111-111111111111"
        cancel._read_json_body.return_value = {"operation_id": operation}
        cancel._handle_chat_cancel(sid)
        self.assertEqual(cancel._send_json.call_args.args[1]["operation_status"], "not_started")
        turn._read_json_body.return_value = {"prompt": "hello", "operation_id": operation}
        self.http.return_value.getresponse.side_effect = (
            self.response(200, {"input_tokens": 12}),
            self.response(200, {"choices": [{"message": {"content": "done"}}], "usage": {"completion_tokens": 2}}),
        )
        turn._handle_chat_turn(sid)
        self.assertEqual(turn._send_json.call_args.args[0], 200)
        cancel._handle_chat_cancel(sid)
        self.assertEqual(cancel._send_json.call_args.args[1]["operation_status"], "not_active")
        self.assertEqual(len(registry.get(sid).session.turns), 1)
        observation.os.killpg.assert_not_called()
        turn._handle_chat_turn(sid)
        self.assertEqual(turn._send_json.call_args.args[0], 409)
        turn._handle_chat_delete(sid)
        self.assert_stopped()

    def test_unconfirmed_stop_keeps_custody_for_retry_without_admitting_turns(self):
        turn, cancel, registry, sid = self.cancellable_http_fixture()
        operation = "11111111-1111-4111-8111-111111111111"
        active = threading.Event()
        return_response = threading.Event()
        turn._read_json_body.return_value = {"prompt": "long", "operation_id": operation}
        count = self.response(200, {"input_tokens": 12})
        responses = iter((count, None))
        def runtime_response():
            response = next(responses)
            if response is not None:
                return response
            active.set()
            return_response.wait(4)
            raise TimeoutError("observation connection timed out")

        self.http.return_value.getresponse.side_effect = runtime_response
        thread = threading.Thread(target=turn._handle_chat_turn, args=(sid,))
        thread.start()
        try:
            self.assertTrue(active.wait(3))
            cancel._read_json_body.return_value = {"operation_id": operation}
            with mock.patch.object(observation, "_stop_server", side_effect=observation.RuntimeObservationError("stop timed out")):
                cancel._handle_chat_cancel(sid)
                self.assertEqual(cancel._send_json.call_args.args[0], 503)
                return_response.set()
                thread.join(5)
                turn._handle_chat_delete(sid)
                self.assertEqual(turn._send_json.call_args.args[0], 503)
                self.assertIsNotNone(registry.get(sid))
                self.assertEqual(registry.get(sid).session.turns, ())
        finally:
            return_response.set()
            thread.join(5)
        turn._handle_chat_turn(sid)
        self.assertEqual(turn._send_json.call_args.args[0], 409)
        turn._handle_chat_delete(sid)
        self.assertIsNone(registry.get(sid))
        self.assert_stopped()

    def test_orderly_shutdown_stops_owned_runtime_and_revokes_observed_session(self):
        handler, _, registry, sid = self.cancellable_http_fixture()
        entry = registry.get(sid)
        self.assertIsNotNone(entry)
        registry.begin_shutdown()
        self.assertTrue(registry.is_closing())
        self.assertEqual(entry.session.state.value, "closed")
        handler._read_json_body.return_value = {"prompt": "blocked"}
        handler._handle_chat_turn(sid)
        self.assertEqual(handler._send_json.call_args.args[0], 503)
        self.assert_stopped()
        registry.close_all()
        self.assertIsNone(registry.get(sid))
        self.assertFalse(any(c.args[0] == "POST" for c in self.http.return_value.request.call_args_list))
