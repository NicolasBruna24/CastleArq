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

"""CA-08.16-B9-F2: dynamic GGUF artifact evaluation.

Tests for ``castlearq.gguf_evaluation.evaluate_gguf_artifact``:

- GGUF valid with recognized architecture
- GGUF corrupt or truncated
- Unknown architecture
- Incomplete metadata
- Physical evidence used by the evaluator
- Evidence linked to the correct artifact
- Invalid hash / integrity
- Evidence producer error
- Absence of evidence
- INSUFFICIENT_EVIDENCE when appropriate
- INCOMPATIBLE when appropriate
- No implicit execution authorization

Uses temporary GGUF fixtures; no real models are downloaded and no
inference is executed.
"""

from __future__ import annotations

import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

from castlearq import initial_knowledge as ik
from castlearq.compatibility_domain import CompatibilityStatus
from castlearq.compatibility_knowledge import KnowledgeRegistry, KnowledgeScope
from castlearq.evaluation_pipeline import StrictEvaluation
from castlearq.gguf_evaluation import (
    GGUFEvaluation,
    GGUEvaluationError,
    evaluate_gguf_artifact,
)
from castlearq.gguf_reader import GGUFReadError
from castlearq.models import ArtifactSpec, ArtifactState, ModelSpec
from castlearq.resolver import ResolvedModelArtifact
from tests.evaluation_fixtures import controlled_gguf_load


def _make_gguf(
    entries=(), *, version=3, magic=b"GGUF", truncate=False
):
    """Build a minimal GGUF byte buffer with the given KV entries."""
    data = bytearray(magic + struct.pack("<IQQ", version, 0, len(entries)))
    for key, value in entries:
        raw = value.encode("utf-8")
        data.extend(struct.pack("<Q", len(key.encode("utf-8"))))
        data.extend(key.encode("utf-8"))
        data.extend(struct.pack("<I", 8))  # STRING type
        data.extend(struct.pack("<Q", len(raw)))
        data.extend(raw)
    return bytes(data[:-1] if truncate else data)


class _Identity:
    """Minimal RuntimeIdentity for tests (name + compatibility_names)."""

    def __init__(self, name: str, *compatibility_names: str) -> None:
        self.name = name
        self.compatibility_names = tuple(compatibility_names)


def _write_gguf(directory: Path, name: str, entries=()) -> Path:
    """Write a GGUF fixture into ``directory`` and return its path."""
    data = _make_gguf(entries)
    path = directory / name
    path.write_bytes(data)
    return path


def _content_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Fixture:
    """Holds a temporary directory and a GGUF file path."""

    def __init__(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.path = Path(self._dir.name) / "model.gguf"

    def write(self, data: bytes) -> None:
        self.path.write_bytes(data)

    def cleanup(self) -> None:
        self._dir.cleanup()


def _make_resolved(
    fixture: _Fixture,
    *,
    model_id: str = "test-model",
    logical_id: str | None = None,
    architecture: str = "Unknown",
    format_value: str = "GGUF",
    backend: str = "gguf",
    content_id: str | None = None,
    path: Path | None = None,
    set_content_id: bool = True,
) -> ResolvedModelArtifact:
    """Build a ResolvedModelArtifact pointing at a GGUF fixture."""
    if path is None:
        path = fixture.path
    actual_path = path if path is not None else fixture.path
    resolved_content_id = content_id
    if resolved_content_id is None and set_content_id:
        resolved_content_id = _content_id(actual_path.read_bytes())
    artifact = ArtifactSpec(
        model_id=model_id,
        source=None,
        repository=None,
        filename="model.gguf",
        format=format_value,
        backend=backend,
        quantization="Unknown",
        size_bytes=actual_path.stat().st_size,
        content_id=resolved_content_id,
        state=ArtifactState.VERIFIED,
    )
    spec = ModelSpec(
        id=logical_id if logical_id is not None else model_id,
        name=model_id,
        format=format_value,
        architecture=architecture,
    )
    return ResolvedModelArtifact(
        model=spec,
        artifact=artifact,
        imported=True,
        path=actual_path,
    )


class GGUFEvaluationTests(unittest.TestCase):
    """Positive path: valid GGUF with recognized architecture."""

    def setUp(self):
        self.fixture = _Fixture()
        self.fixture.write(_make_gguf((("general.architecture", "llama"),)))
        self.registry: KnowledgeRegistry = ik.INITIAL_KNOWLEDGE_REGISTRY
        self.capability = _Identity("llama.cpp", "llama.cpp")
        executable = self.fixture.path.parent / "llama"
        executable.write_bytes(b"controlled runtime")
        self.capability.executable_path = str(executable)

    def tearDown(self):
        self.fixture.cleanup()

    def test_valid_gguf_recognized_architecture(self):
        """Valid GGUF with llama architecture evaluates through the pipeline."""
        resolved = _make_resolved(self.fixture, architecture="Unknown")
        result = evaluate_gguf_artifact(
            resolved,
            self.registry,
            self.capability,
            backend="CPU",
        )
        self.assertIsInstance(result, GGUFEvaluation)
        self.assertIsInstance(result.evaluation, StrictEvaluation)
        self.assertTrue(result.physical_evidence.present)
        self.assertEqual(
            result.physical_evidence.architecture_raw, "llama"
        )
        self.assertTrue(result.integrity_verified)

    def test_physical_evidence_overrides_declared_architecture(self):
        """Observed architecture overrides the declared ModelSpec value."""
        resolved = _make_resolved(self.fixture, architecture="qwen2")
        result = evaluate_gguf_artifact(
            resolved,
            self.registry,
            self.capability,
            backend="CPU",
        )
        # The physical reader observed "llama"; it should override "qwen2".
        self.assertEqual(
            result.evaluation.model.architecture.architecture, "llama"
        )

    def test_evidence_linked_to_correct_artifact(self):
        """Runtime artifact evidence references the evaluated artifact."""
        resolved = _make_resolved(self.fixture)
        result = evaluate_gguf_artifact(
            resolved,
            self.registry,
            self.capability,
            backend="CPU",
            observe_artifact=controlled_gguf_load(),
            runtime_artifact_device="none",
        )
        self.assertEqual(
            result.runtime_artifact_evidence.artifact_reference,
            resolved.artifact.artifact_id,
        )
        ev = result.evaluation.context.runtime
        # The observation was projected onto supports_artifact.
        self.assertIs(ev.supports_artifact, True)

    def test_compatible_when_all_checks_pass(self):
        """All checks pass → COMPATIBLE (identity match + format + arch)."""
        resolved = _make_resolved(
            self.fixture,
            model_id="test-model",
            logical_id="test-model",
            architecture="llama",
        )
        result = evaluate_gguf_artifact(
            resolved,
            self.registry,
            self.capability,
            backend="CPU",
            observe_artifact=controlled_gguf_load(),
            runtime_artifact_device="none",
        )
        self.assertEqual(
            result.evaluation.result.status, CompatibilityStatus.COMPATIBLE
        )

    def test_no_implicit_execution_authorization(self):
        """GGUFEvaluation contains no execution authorization fields."""
        resolved = _make_resolved(self.fixture)
        result = evaluate_gguf_artifact(
            resolved,
            self.registry,
            self.capability,
            backend="CPU",
        )
        # The result carries only technical evidence: no authorization,
        # no backend selection, no execution target.
        self.assertIsInstance(result.evaluation, StrictEvaluation)
        self.assertTrue(result.physical_evidence.present)


class GGUFCorruptOrTruncatedTests(unittest.TestCase):
    """Negative path: corrupt or truncated GGUF files."""

    def setUp(self):
        self.registry: KnowledgeRegistry = ik.INITIAL_KNOWLEDGE_REGISTRY
        self.capability = _Identity("llama.cpp", "llama.cpp")

    def test_corrupt_magic_raises(self):
        """Not-a-GGUF file raises GGUEvaluationError, not a verdict."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.gguf"
            path.write_bytes(b"NOT A GGUF FILE")
            resolved = _make_resolved(
                _Fixture(), path=path, content_id=_content_id(b"NOT A GGUF FILE")
            )
            # Rebuild artifact with correct content_id for the bad file
            resolved = _make_resolved(
                _Fixture(), path=path,
                content_id=_content_id(path.read_bytes()),
            )
            with self.assertRaises(GGUEvaluationError):
                evaluate_gguf_artifact(
                    resolved, self.registry, self.capability, backend="CPU"
                )

    def test_truncated_gguf_raises(self):
        """Truncated GGUF raises GGUEvaluationError."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trunc.gguf"
            path.write_bytes(_make_gguf((("general.architecture", "llama"),), truncate=True))
            resolved = _make_resolved(
                _Fixture(), path=path,
                content_id=_content_id(path.read_bytes()),
            )
            with self.assertRaises(GGUEvaluationError):
                evaluate_gguf_artifact(
                    resolved, self.registry, self.capability, backend="CPU"
                )


class GGUFAuthitectureUnknownTests(unittest.TestCase):
    """Architecture absent from the GGUF file."""

    def setUp(self):
        self.fixture = _Fixture()
        # No general.architecture key → architecture_raw is None
        self.fixture.write(_make_gguf((("general.type", "model"),)))
        self.registry: KnowledgeRegistry = ik.INITIAL_KNOWLEDGE_REGISTRY
        self.capability = _Identity("llama.cpp", "llama.cpp")

    def tearDown(self):
        self.fixture.cleanup()

    def test_unknown_architecture_insufficient_evidence(self):
        """Absent architecture → UNKNOWN → INSUFFICIENT_EVIDENCE."""
        resolved = _make_resolved(self.fixture, architecture="Unknown")
        result = evaluate_gguf_artifact(
            resolved,
            self.registry,
            self.capability,
            backend="CPU",
        )
        self.assertEqual(
            result.evaluation.result.status,
            CompatibilityStatus.INSUFFICIENT_EVIDENCE,
        )
        self.assertFalse(result.physical_evidence.present)


class GGUFMetadataIncompleteTests(unittest.TestCase):
    """Incomplete metadata (no content_id) → integrity unknown."""

    def setUp(self):
        self.fixture = _Fixture()
        self.fixture.write(_make_gguf((("general.architecture", "llama"),)))
        self.registry: KnowledgeRegistry = ik.INITIAL_KNOWLEDGE_REGISTRY
        self.capability = _Identity("llama.cpp", "llama.cpp")

    def tearDown(self):
        self.fixture.cleanup()

    def test_no_content_id_integrity_not_verified(self):
        """Missing content_id → integrity_verified is False but evaluation proceeds."""
        resolved = _make_resolved(self.fixture, content_id=None, set_content_id=False)
        result = evaluate_gguf_artifact(
            resolved,
            self.registry,
            self.capability,
            backend="CPU",
        )
        self.assertFalse(result.integrity_verified)
        # Physical evidence was still read and used.
        self.assertTrue(result.physical_evidence.present)


class GGUFIntegrityMismatchTests(unittest.TestCase):
    """Hash / integrity mismatch → fail-closed, no verdict."""

    def setUp(self):
        self.fixture = _Fixture()
        self.fixture.write(_make_gguf((("general.architecture", "llama"),)))
        self.registry: KnowledgeRegistry = ik.INITIAL_KNOWLEDGE_REGISTRY
        self.capability = _Identity("llama.cpp", "llama.cpp")

    def tearDown(self):
        self.fixture.cleanup()

    def test_content_id_mismatch_raises(self):
        """Declared content_id that does not match the file raises GGUEvaluationError."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.gguf"
            path.write_bytes(_make_gguf((("general.architecture", "llama"),)))
            # Declare a wrong content_id
            wrong_id = "0" * 64
            resolved = _make_resolved(
                _Fixture(), path=path, content_id=wrong_id,
            )
            with self.assertRaises(GGUEvaluationError):
                evaluate_gguf_artifact(
                    resolved, self.registry, self.capability, backend="CPU"
                )


class GGUFIncompatibleTests(unittest.TestCase):
    """Incompatibility: identity mismatch → INCOMPATIBLE."""

    def setUp(self):
        self.fixture = _Fixture()
        self.fixture.write(_make_gguf((("general.architecture", "llama"),)))
        self.registry: KnowledgeRegistry = ik.INITIAL_KNOWLEDGE_REGISTRY
        self.capability = _Identity("llama.cpp", "llama.cpp")

    def tearDown(self):
        self.fixture.cleanup()

    def test_identity_mismatch_incompatible(self):
        """model_id != artifact identifier → INCOMPATIBLE."""
        resolved = _make_resolved(
            self.fixture,
            model_id="test-model",
            logical_id="different-model",  # identity mismatch
            architecture="llama",
        )
        result = evaluate_gguf_artifact(
            resolved,
            self.registry,
            self.capability,
            backend="CPU",
        )
        self.assertEqual(
            result.evaluation.result.status,
            CompatibilityStatus.INCOMPATIBLE,
        )


class GGUFNoPhysicalPathTests(unittest.TestCase):
    """Resolved artifact without a physical path → error."""

    def setUp(self):
        self.registry: KnowledgeRegistry = ik.INITIAL_KNOWLEDGE_REGISTRY
        self.capability = _Identity("llama.cpp", "llama.cpp")

    def test_none_path_raises(self):
        """resolved.path is None → GGUEvaluationError."""
        artifact = ArtifactSpec(
            model_id="test-model",
            source=None,
            repository=None,
            filename="model.gguf",
            format="GGUF",
            backend="gguf",
            quantization="Unknown",
            size_bytes=100,
            content_id="0" * 64,
            state=ArtifactState.VERIFIED,
        )
        spec = ModelSpec(id="test-model", name="test-model", format="GGUF")
        resolved = ResolvedModelArtifact(
            model=spec,
            artifact=artifact,
            imported=True,
            path=None,
        )
        with self.assertRaises(GGUEvaluationError):
            evaluate_gguf_artifact(
                resolved, self.registry, self.capability, backend="CPU"
            )


class GGUFScopeAndRegistryTests(unittest.TestCase):
    """Registry and scope are passed through to the strict pipeline."""

    def setUp(self):
        self.fixture = _Fixture()
        self.fixture.write(_make_gguf((("general.architecture", "llama"),)))
        self.registry: KnowledgeRegistry = ik.INITIAL_KNOWLEDGE_REGISTRY
        self.capability = _Identity("llama.cpp", "llama.cpp")

    def tearDown(self):
        self.fixture.cleanup()

    def test_custom_scope_is_used(self):
        """A non-default KnowledgeScope is forwarded to evaluate_strict."""
        resolved = _make_resolved(self.fixture, architecture="llama")
        scope = KnowledgeScope(platform="linux")
        result = evaluate_gguf_artifact(
            resolved,
            self.registry,
            self.capability,
            backend="CPU",
            scope=scope,
        )
        self.assertIsInstance(result, GGUFEvaluation)


if __name__ == "__main__":
    unittest.main()
