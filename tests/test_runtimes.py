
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

from castlearq.runtimes import (
    PromptInputMode,
    RuntimeCapability,
    RuntimeProbeResult,
    _detect_llama_capability,
    _extract_server_port,
    detect_backends,
    detect_runtimes,
)

_SERVER_PATH = "/usr/bin/llama-server"
_CLI_PATH = "/usr/bin/llama"


def _make_probe(version_result=None, help_result=None, server_help_result=None):
    def probe(command):
        command = tuple(command)
        if command == (_CLI_PATH, "cli", "--version"):
            return version_result or RuntimeProbeResult(0, "llama 0.9.0", "")
        if command == (_CLI_PATH, "cli", "--help"):
            return help_result or RuntimeProbeResult(
                0, "--model --prompt --single-turn", ""
            )
        if command == (_SERVER_PATH, "--help"):
            return server_help_result or RuntimeProbeResult(
                0, "--port PORT (default: 8080)\n--model FNAME\n", ""
            )
        return RuntimeProbeResult(1, "", "unknown command")
    return probe


class LlamaServerDetectionTests(unittest.TestCase):
    def test_detect_llama_server_without_cli(self):
        """Sin ejecutable llama, se detecta llama-server directamente."""
        cap = _detect_llama_capability(
            which=lambda name: _SERVER_PATH if name == "llama-server" else None,
            run=_make_probe(server_help_result=RuntimeProbeResult(
                0, "--port PORT (default: 8080)\n--model FNAME\n", ""
            )),
        )
        self.assertEqual(cap.name, "llama-server")
        self.assertTrue(cap.available)
        self.assertTrue(cap.is_server)
        self.assertEqual(cap.server_port, 8080)
        self.assertEqual(cap.executable_path, _SERVER_PATH)
        self.assertEqual(cap.compatibility_names, ("llama.cpp",))
        self.assertIn("GGUF", cap.supported_formats)
        self.assertTrue(cap.invocable)

    def test_detect_llama_cli_when_available(self):
        """CLI compatible disponible: se usa modo CLI, no server."""
        cap = _detect_llama_capability(
            which=lambda name: _CLI_PATH if name == "llama" else None,
            run=_make_probe(),
        )
        self.assertEqual(cap.name, "llama.cpp CLI")
        self.assertTrue(cap.available)
        self.assertFalse(cap.is_server)
        self.assertEqual(cap.executable_path, _CLI_PATH)
        self.assertTrue(cap.invocable)

    def test_detect_llama_cli_incompatible_then_server(self):
        """CLI presente pero incompatible (falta --prompt): fallback a server."""
        cap = _detect_llama_capability(
            which=lambda name: _CLI_PATH if name == "llama" else _SERVER_PATH,
            run=_make_probe(
                help_result=RuntimeProbeResult(0, "--model --version", ""),
                server_help_result=RuntimeProbeResult(
                    0, "--port PORT (default: 8080)\n--model FNAME\n", ""
                ),
            ),
        )
        self.assertEqual(cap.name, "llama-server")
        self.assertTrue(cap.available)
        self.assertTrue(cap.is_server)

    def test_detect_no_runtime_available(self):
        """Ni llama ni llama-server: no disponible, no server."""
        cap = _detect_llama_capability(which=lambda _: None)
        self.assertEqual(cap.name, "llama.cpp CLI")
        self.assertFalse(cap.available)
        self.assertFalse(cap.is_server)
        self.assertFalse(cap.invocable)
        self.assertIsNone(cap.executable_path)

    def test_detect_server_invalid_without_model(self):
        """llama-server sin --model no se considera servidor válido."""
        cap = _detect_llama_capability(
            which=lambda name: _SERVER_PATH if name == "llama-server" else None,
            run=_make_probe(server_help_result=RuntimeProbeResult(
                0, "--help --version\n", ""
            )),
        )
        self.assertFalse(cap.available)
        self.assertFalse(cap.is_server)

    def test_extract_server_port_from_help(self):
        """Extracción del puerto desde el texto de ayuda."""
        self.assertEqual(
            _extract_server_port("--port PORT (default: 9931)\n--model FNAME\n"),
            9931,
        )
        self.assertEqual(
            _extract_server_port("--port PORT (default: 8080)\n--model FNAME\n"),
            8080,
        )
        self.assertEqual(
            _extract_server_port("--model FNAME\n--verbose\n"),
            8080,
        )


if __name__ == "__main__":
    unittest.main()
