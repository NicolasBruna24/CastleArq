# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License");
"""Minimal read-only GGUF header reader for physical artifact evidence."""

from __future__ import annotations

import hashlib
import os
import stat
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

_MAGIC = b"GGUF"
_MAX_U64 = (1 << 64) - 1
_TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_STRING = 8
_ARRAY = 9


class GGUFReadError(ValueError):
    """The input is not a safely readable GGUF header."""


@dataclass(frozen=True)
class GGUFArchitectureEvidence:
    architecture_raw: str | None
    architecture_provenance: str = "GGUF general.architecture"

    @property
    def present(self) -> bool:
        return self.architecture_raw is not None


class _Reader:
    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream

    def read(self, size: int) -> bytes:
        if size < 0 or size > _MAX_U64:
            raise GGUFReadError("unsafe GGUF length")
        try:
            data = self.stream.read(size)
        except (OSError, ValueError) as error:
            raise GGUFReadError("GGUF read failed") from error
        if len(data) != size:
            raise GGUFReadError("truncated GGUF")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        size = self.u64()
        if size > 1 << 20:
            raise GGUFReadError("unsafe GGUF string length")
        try:
            return self.read(size).decode("utf-8")
        except UnicodeDecodeError as error:
            raise GGUFReadError("invalid GGUF string") from error

    def value(self, value_type: int) -> object | None:
        if value_type in _TYPE_SIZES:
            return self.read(_TYPE_SIZES[value_type])
        if value_type == _STRING:
            return self.string()
        if value_type == _ARRAY:
            element_type = self.u32()
            count = self.u64()
            if element_type not in _TYPE_SIZES and element_type not in (_STRING, _ARRAY):
                raise GGUFReadError("unsupported GGUF metadata type")
            if count > 1 << 20:
                raise GGUFReadError("unsafe GGUF array length")
            return tuple(self.value(element_type) for _ in range(count))
        raise GGUFReadError("unsupported GGUF metadata type")


def read_architecture_evidence(path: str | Path) -> GGUFArchitectureEvidence:
    """Read only the exact GGUF `general.architecture` string."""
    return GGUFArchitectureEvidence(architecture_raw=_read_metadata_string(path, "general.architecture"))


def has_chat_template(path: str | Path) -> bool:
    """Check for the default chat template that llama.cpp loads from the GGUF."""
    template = _read_metadata_string(path, "tokenizer.chat_template")
    return bool(template and template.strip())


def chat_template_sha256(path: str | Path) -> str | None:
    """Identify the exact bytes of the model's default chat template."""
    template = _read_metadata_string(path, "tokenizer.chat_template")
    return hashlib.sha256(template.encode("utf-8")).hexdigest() if template else None


def read_context_length(path: str | Path) -> int | None:
    """Read the positive context length declared for this GGUF's architecture."""
    architecture = None
    declarations = {}
    for key, value_type, value in _metadata_fields(path):
        if key == "general.architecture":
            if architecture is not None or not isinstance(value, str):
                raise GGUFReadError("invalid GGUF architecture")
            architecture = value
        elif key.endswith(".context_length"):
            if key in declarations:
                raise GGUFReadError("duplicate GGUF context length")
            declarations[key] = (value_type, value)
    declaration = declarations.get(f"{architecture}.context_length") if architecture else None
    if declaration is None:
        return None
    value_type, value = declaration
    if value_type not in (4, 10):
        raise GGUFReadError("GGUF context length must be an unsigned integer")
    length = int.from_bytes(value, "little")
    if length <= 0:
        raise GGUFReadError("GGUF context length must be positive")
    return length


def read_split_metadata(path: str | Path, *, checkpoint=lambda: None) -> tuple[int, int, int | None]:
    """Read split fields without materializing unrelated GGUF metadata arrays."""
    values = {}
    keys = {"split.no", "split.count", "split.tensors.count"}
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise GGUFReadError("GGUF fragment must be a regular file")
            reader = _Reader(stream)
            bound = min(info.st_size, 256 * 1024 * 1024)
            if reader.read(4) != _MAGIC or reader.u32() not in (2, 3):
                raise GGUFReadError("Invalid GGUF split header")
            reader.u64()
            metadata_count = reader.u64()
            if metadata_count > 1 << 20:
                raise GGUFReadError("unsafe GGUF metadata count")
            for _ in range(metadata_count):
                checkpoint()
                key = reader.string()
                value_type = reader.u32()
                if key in keys:
                    if key in values or value_type not in (2, 4, 5, 10):
                        raise GGUFReadError("Invalid GGUF split metadata")
                    raw = reader.read(_TYPE_SIZES[value_type])
                    values[key] = int.from_bytes(raw, "little", signed=value_type == 5)
                else:
                    _skip_split_value(reader, value_type, bound, checkpoint)
                if stream.tell() > bound:
                    raise GGUFReadError("GGUF split metadata exceeds inspection bounds")
    except OSError as error:
        raise GGUFReadError("cannot open GGUF fragment") from error
    try:
        index, count = values["split.no"], values["split.count"]
    except KeyError as error:
        raise GGUFReadError("GGUF split index or count is missing") from error
    tensors = values.get("split.tensors.count")
    if count < 2 or not 0 <= index < count or (tensors is not None and tensors <= 0):
        raise GGUFReadError("Invalid GGUF split index or count")
    return index, count, tensors


def _skip_split_value(reader: _Reader, value_type: int, bound: int, checkpoint, depth: int = 0) -> None:
    if value_type in _TYPE_SIZES:
        length = _TYPE_SIZES[value_type]
    elif value_type == _STRING:
        length = reader.u64()
        if length > 1 << 20:
            raise GGUFReadError("unsafe GGUF string length")
    elif value_type == _ARRAY:
        element_type = reader.u32()
        count = reader.u64()
        if count > 1 << 20 or depth >= 4:
            raise GGUFReadError("unsafe GGUF array")
        if element_type in _TYPE_SIZES:
            length = count * _TYPE_SIZES[element_type]
        elif element_type in (_STRING, _ARRAY):
            for _ in range(count):
                checkpoint()
                _skip_split_value(reader, element_type, bound, checkpoint, depth + 1)
            return
        else:
            raise GGUFReadError("unsupported GGUF metadata type")
    else:
        raise GGUFReadError("unsupported GGUF metadata type")
    if length > bound - reader.stream.tell():
        raise GGUFReadError("GGUF split metadata exceeds inspection bounds")
    reader.stream.seek(length, os.SEEK_CUR)


def _read_metadata_string(path: str | Path, field: str) -> str | None:
    found = None
    for key, _, value in _metadata_fields(path):
        if key == field:
            if not isinstance(value, str):
                raise GGUFReadError(f"{field} is not a string")
            if found is not None:
                raise GGUFReadError(f"duplicate GGUF metadata: {field}")
            found = value
    return found


def _metadata_fields(path: str | Path) -> Iterator[tuple[str, int, object]]:
    try:
        with Path(path).open("rb") as stream:
            reader = _Reader(stream)
            if reader.read(4) != _MAGIC:
                raise GGUFReadError("invalid GGUF magic")
            version = reader.u32()
            if version not in (2, 3):
                raise GGUFReadError("unsupported GGUF version")
            reader.u64()
            metadata_count = reader.u64()
            if metadata_count > 1 << 20:
                raise GGUFReadError("unsafe GGUF metadata count")
            for _ in range(metadata_count):
                key = reader.string()
                value_type = reader.u32()
                yield key, value_type, reader.value(value_type)
    except OSError as error:
        raise GGUFReadError("cannot open GGUF") from error
