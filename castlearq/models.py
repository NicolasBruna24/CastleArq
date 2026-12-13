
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

"""Data structures for model metadata and quantization estimates."""

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import re
@dataclass(frozen=True)
class Quantization:
    name: str
    bits_per_parameter: float
    quality: int
    recommended: bool = False
    memory_estimated: bool = True


class ArtifactState(str, Enum):
    NOT_DOWNLOADED = "not_downloaded"
    DOWNLOADING = "downloading"
    DOWNLOADED = "downloaded"
    VERIFIED = "verified"
    FAILED = "failed"


GGUF_SPLIT_NAME = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)-([0-9]{5})-of-([0-9]{5})\.gguf")
MAX_GGUF_SPLIT_FILES = 512
_GGUF_SPLIT_SUFFIX = re.compile(r"-[0-9]+-of-[0-9]+\.gguf$", re.IGNORECASE)


def looks_like_gguf_split(filename: str) -> bool:
    return _GGUF_SPLIT_SUFFIX.search(filename) is not None


@dataclass(frozen=True)
class GGUFPart:
    filename: str
    size_bytes: int
    declared_sha256: str | None
    content_id: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.filename, str) or not GGUF_SPLIT_NAME.fullmatch(self.filename)
            or ".." in self.filename or len(self.filename) > 250
            or type(self.size_bytes) is not int or self.size_bytes <= 0
            or not isinstance(self.content_id, str) or not re.fullmatch(r"[0-9a-f]{64}", self.content_id)
            or (self.declared_sha256 is not None and self.declared_sha256 != self.content_id)
        ):
            raise ValueError("Invalid GGUF split manifest entry")


def valid_gguf_split_names(names: tuple[str, ...]) -> bool:
    if not 2 <= len(names) <= MAX_GGUF_SPLIT_FILES:
        return False
    first = GGUF_SPLIT_NAME.fullmatch(names[0])
    if first is None:
        return False
    prefix = first[1]
    return names == tuple(
        f"{prefix}-{index:05d}-of-{len(names):05d}.gguf" for index in range(1, len(names) + 1)
    )


@dataclass(frozen=True)
class ArtifactSpec:
    model_id: str
    source: str | None
    repository: str | None
    filename: str
    format: str = "Unknown"
    backend: str | None = None

    def __post_init__(self) -> None:
        fmt = (self.format or "").strip()
        fmt_lower = fmt.lower()
        backend = self.backend

        # B9.41 + architectural decision: backend is explicit and independent
        # of format. No automatic inference from format to backend.
        # Decisions:
        # - backend=None stays None (no auto-derivation).
        # - When format is "Unknown" (default/declared absent), any explicit
        #   backend is accepted (the format does not constrain it).
        # - When format is known (GGUF, OpenVINO), explicit backend must be
        #   compatible; incompatible combos raise ValueError.
        if backend is None:
            # No auto-normalization: backend stays None.
            # Previously this auto-derived 'gguf' for GGUF format, which
            # broke the round-trip contract and the "no implicit inference"
            # decision. Backend=None means "unspecified".
            derived = None
        else:
            # Explicit backend: validate compatibility with format only
            # when the format is known (not "Unknown").
            if backend not in {"gguf", "openvino"}:
                raise ValueError(f"Invalid artifact backend: {backend}")
            # If format is "Unknown", any explicit backend is accepted.
            if fmt_lower == "unknown":
                derived = backend
            elif backend == "gguf" and fmt_lower != "gguf":
                raise ValueError(f"Backend {backend!r} incompatible with format {self.format!r}")
            elif backend == "openvino" and fmt_lower not in {"openvino ir", "openvino"}:
                raise ValueError(f"Backend {backend!r} incompatible with format {self.format!r}")
            else:
                derived = backend

        # frozen dataclass: use object.__setattr__
        object.__setattr__(self, "backend", derived)
        if self.gguf_parts:
            names = tuple(part.filename for part in self.gguf_parts)
            first = self.gguf_parts[0]
            if (
                self.backend != "gguf" or fmt_lower != "gguf" or self.source != "huggingface"
                or not self.provenance_addressed
                or not re.fullmatch(r"[0-9a-f]{40}", self.revision or "")
                or not valid_gguf_split_names(names)
                or (self.filename, *self.files) != names
                or self.content_id != first.content_id
                or self.size_bytes != first.size_bytes or self.sha256 != first.declared_sha256
                or self.file_checksums != {
                    part.filename: part.declared_sha256 for part in self.gguf_parts[1:]
                    if part.declared_sha256 is not None
                }
            ):
                raise ValueError("Inconsistent GGUF split manifest")

    quantization: str = "Unknown"
    download_url: str | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    state: ArtifactState = ArtifactState.NOT_DOWNLOADED
    # SHA-256 computed from local bytes, independent of the source checksum.
    #
    # This is NOT `sha256`. `sha256` is an integrity *declaration* to be
    # verified against the file; `content_id` is the identity CastleArq
    # computed. Storing the computed digest in `sha256` would make
    # `inspect_manifest` compare a digest against itself and report
    # VERIFIED, manufacturing a verification that never happened.
    content_id: str | None = None
    # B9.83: the optional declared remote revision the artifact was observed
    # at (a Hugging Face repository commit reference, or an equivalent
    # immutable upstream reference).
    #
    # It is *declared provenance metadata*, not an identity and not an
    # integrity proof. By the OD-1 human architectural decision recorded in
    # the roadmap register (19.7), it does not participate in `artifact_id`.
    # The provenance digest uses source|repository|filename|quantization.
    # Two artifacts that differ
    # only by revision therefore share an identity, and no existing stored
    # artifact is relocated.
    #
    # A revision is NOT the SHA-256 of the downloaded bytes and never
    # promotes `sha256` to a verified claim. Absence is `None`; it is never
    # fabricated and never defaulted to "main".
    revision: str | None = None
    # B126: optional related (auxiliary) files that belong to the same artifact.
    files: tuple[str, ...] = ()
    # B126.4: optional SHA-256 declarations for auxiliary files, keyed by
    # filename. Additive and optional; absent means no declared checksum.
    file_checksums: dict[str, str] = field(default_factory=dict)
    # A pinned download has a managed address before its local digest exists.
    # Persist this choice so the address remains stable when content is hashed.
    provenance_addressed: bool = False
    gguf_parts: tuple[GGUFPart, ...] = ()

    @property
    def is_split_gguf(self) -> bool:
        return (self.format or "").strip().lower() == "gguf" and (
            bool(self.gguf_parts) or looks_like_gguf_split(self.filename)
            or any(looks_like_gguf_split(filename) for filename in self.files)
        )

    @property
    def package_content_id(self) -> str | None:
        if not self.gguf_parts:
            return None
        digest = hashlib.sha256(b"CastleArq GGUF split v1\0")
        for part in self.gguf_parts:
            digest.update(part.filename.encode("ascii") + b"\0" + bytes.fromhex(part.content_id))
        return digest.hexdigest()

    @property
    def is_bundle(self) -> bool:
        return bool(self.files)

    @property
    def artifact_id(self) -> str:
        if self.content_id is not None and not self.provenance_addressed:
            return self.content_id
        value = "|".join(
            (
                self.source or "",
                self.repository or "",
                self.filename,
                self.quantization,
            )
        )
        return hashlib.sha256(value.encode("utf-8")).hexdigest()


DEFAULT_QUANTIZATIONS = (
    Quantization("Q2_K", 2.75, 1),
    Quantization("Q3_K_M", 3.5, 2),
    Quantization("Q4_K_M", 4.5, 3, recommended=True),
    Quantization("Q5_K_M", 5.5, 4),
    Quantization("Q6_K", 6.5, 5),
    Quantization("Q8_0", 8.5, 6),
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str = "Unknown"
    family: str = "Unknown"
    size_bytes: int | None = None
    format: str = "Unknown"
    id: str | None = None
    parameter_count_b: float | None = None
    task: str = "general-purpose"
    architecture: str = "Unknown"
    supported_runtimes: tuple[str, ...] = ("llama.cpp / llama.app",)
    supported_backends: tuple[str, ...] = ("Vulkan", "CPU")
    context_length: int | None = None
    quantizations: tuple[Quantization, ...] = DEFAULT_QUANTIZATIONS
    metadata_estimated: bool = True

    @property
    def model_id(self) -> str:
        return self.id or self.name
