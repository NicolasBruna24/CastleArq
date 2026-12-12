# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License").

"""Integrity policy for one explicitly enrolled resident GGUF on Linux."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat
import struct
import sys
import threading

_HEX256 = re.compile(r"[0-9a-f]{64}")
_MAX_RECORD = 4096
_FIELDS = {"version", "path", "content_id", "size", "device", "inode", "algorithm", "verity_digest"}


class VerityError(OSError):
    """Fail-closed error whose messages do not expose configuration or paths."""


def _pin(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _trusted(info):
    if info.st_uid == 0 and stat.S_ISDIR(info.st_mode) and info.st_mode & stat.S_ISVTX:
        # A root-owned sticky directory cannot be used to unlink a trusted child.
        return True
    return info.st_uid in {0, os.geteuid()} and not info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)


@contextmanager
def _open_file(path: Path, *, trusted=False):
    """Walk from / with pinned directory descriptors and disallow symlinks."""
    if not path.is_absolute() or path.anchor != "/" or len(path.parts) < 2 or ".." in path.parts:
        raise VerityError("fs-verity requires a canonical absolute path")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    directory = os.open("/", flags | os.O_DIRECTORY)
    try:
        for part in path.parts[1:-1]:
            if trusted and not _trusted(os.fstat(directory)):
                raise VerityError("fs-verity registration directory is untrusted")
            child = os.open(part, flags | os.O_DIRECTORY, dir_fd=directory)
            os.close(directory)
            directory = child
        if trusted and not _trusted(os.fstat(directory)):
            raise VerityError("fs-verity registration directory is untrusted")
        fd = os.open(path.name, flags | os.O_NONBLOCK, dir_fd=directory)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or (trusted and not _trusted(info)):
                raise VerityError("fs-verity requires a trusted regular registration or a regular artifact")
            yield fd
        finally:
            os.close(fd)
    finally:
        os.close(directory)


def _measure(fd: int) -> str:
    if sys.platform != "linux":
        raise VerityError("fs-verity is unavailable on this platform")
    import fcntl

    # Linux FS_IOC_MEASURE_VERITY: _IOWR('f', 134, struct fsverity_digest).
    command = (3 << 30) | (4 << 16) | (ord("f") << 8) | 134
    expected_size = 32
    buffer = bytearray(struct.pack("=HH", 0, expected_size) + bytes(expected_size))
    try:
        fcntl.ioctl(fd, command, buffer, True)
    except OSError:
        # ENODATA, EOPNOTSUPP, EIO and invalid descriptors are denials.
        raise VerityError("fs-verity measurement failed") from None
    algorithm, size = struct.unpack_from("=HH", buffer)
    if (algorithm, size) != (1, expected_size):
        raise VerityError("fs-verity requires a SHA-256 measurement")
    return bytes(buffer[4:]).hex()



def _record_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate registration key")
    return fields


class ProtectedGGUF:
    """One explicit trust decision, supplied by the local operator at process start.

    A trusted CLI digest pins the registration bytes. Removal or replacement of
    the registration invalidates the running process's authority permanently.
    Re-enabling requires a new operator-approved process invocation.
    """

    def __init__(self, registration: Path, digest: str) -> None:
        if sys.platform != "linux" or not _HEX256.fullmatch(digest):
            raise VerityError("fs-verity requires Linux and a registration SHA-256 pin")
        self._registration = registration
        self._digest = digest
        self._revoked = threading.Event()
        try:
            raw, self._registration_pin = self._read_registration()
            fields = json.loads(raw, object_pairs_hook=_record_fields)
            if (
                type(fields) is not dict or fields.keys() != _FIELDS
                or type(fields["version"]) is not int or fields["version"] != 1
                or fields["algorithm"] != "sha256"
                or any(type(fields[k]) is not int or fields[k] <= 0 for k in ("size", "device", "inode"))
                or any(type(fields[k]) is not str or not _HEX256.fullmatch(fields[k])
                       for k in ("content_id", "verity_digest"))
                or fields["content_id"] == fields["verity_digest"]
                or type(fields["path"]) is not str
            ):
                raise ValueError()
            self.path = Path(fields["path"])
            if not self.path.is_absolute() or self.path.anchor != "/" or ".." in self.path.parts:
                raise ValueError()
            self.content_id = fields["content_id"]
            self._verity_digest = fields["verity_digest"]
            self._identity = fields["device"], fields["inode"], fields["size"]
        except (ValueError, OSError, RecursionError):
            raise VerityError("fs-verity registration rejected") from None

    def _read_registration(self):
        with _open_file(self._registration, trusted=True) as fd:
            before = os.fstat(fd)
            with os.fdopen(os.dup(fd), "rb") as stream:
                raw = stream.read(_MAX_RECORD + 1)
            if (
                _pin(before) != _pin(os.fstat(fd))
                or len(raw) != before.st_size or len(raw) > _MAX_RECORD
                or not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), self._digest)
            ):
                raise VerityError("fs-verity registration rejected")
            return raw, _pin(before)

    def check_authorized(self) -> None:
        if not self._revoked.is_set():
            try:
                _, pin = self._read_registration()
                if pin == self._registration_pin and not self._revoked.is_set():
                    return
            except OSError:
                pass
            self._revoked.set()
        raise VerityError("fs-verity registration is revoked")

    def _check_selection(self, path: Path, content_id: str | None) -> None:
        if path != self.path or content_id != self.content_id:
            raise VerityError("fs-verity artifact differs from registration")

    def verify_fd(self, fd: int, path: Path, content_id: str | None) -> tuple[int, int, int, int, int]:
        self._check_selection(path, content_id)
        self.check_authorized()
        try:
            info = os.fstat(fd)
            identity = _pin(info)
            if not stat.S_ISREG(info.st_mode) or identity[:3] != self._identity:
                raise VerityError("fs-verity artifact identity mismatch")
            if not hmac.compare_digest(_measure(fd), self._verity_digest):
                raise VerityError("fs-verity digest mismatch")
            with _open_file(path) as current:
                if _pin(os.fstat(current)) != identity:
                    raise VerityError("fs-verity artifact changed while verifying")
        except OSError:
            raise VerityError("fs-verity artifact rejected") from None
        self.check_authorized()
        return identity

    @contextmanager
    def open(self, path: Path, content_id: str | None):
        self._check_selection(path, content_id)
        with _open_file(path) as fd:
            yield fd, self.verify_fd(fd, path, content_id)

    def manifest(self, path: Path) -> dict:
        if path != self.path.with_name("manifest.json"):
            raise VerityError("fs-verity requires the enrolled artifact manifest")
        with _open_file(path) as fd, os.fdopen(os.dup(fd), "rb") as record:
            raw = record.read(65537)
        if len(raw) > 65536:
            raise VerityError("fs-verity manifest exceeds its size limit")
        try:
            fields = json.loads(raw, object_pairs_hook=_record_fields)
        except (ValueError, RecursionError):
            raise VerityError("fs-verity manifest rejected") from None
        if not isinstance(fields, dict):
            raise VerityError("fs-verity manifest rejected")
        return fields

    def check_manifest(self, artifact) -> None:
        if (
            artifact.backend != "gguf" or (artifact.format or "").lower() != "gguf"
            or artifact.is_bundle or artifact.file_checksums
            or artifact.size_bytes != self._identity[2]
            or (artifact.sha256 is not None and artifact.sha256.lower() != self.content_id)
        ):
            raise VerityError("fs-verity manifest rejected")
    def verify_manifest(self, path: Path, artifact) -> None:
        self.check_manifest(artifact)
        with self.open(path, artifact.content_id):
            pass


def enrollment(path: Path, content_id: str) -> dict:
    """Build offline evidence on an already protected inode; never enable verity."""
    if not _HEX256.fullmatch(content_id):
        raise VerityError("fs-verity enrollment requires a SHA-256 Content ID")
    with _open_file(path) as fd:
        initial = _pin(os.fstat(fd))
        verity_digest = _measure(fd)
        with os.fdopen(os.dup(fd), "rb") as stream:
            if not hmac.compare_digest(hashlib.file_digest(stream, "sha256").hexdigest(), content_id):
                raise VerityError("fs-verity enrollment Content ID mismatch")
        with _open_file(path) as current:
            if _pin(os.fstat(current)) != initial or _measure(fd) != verity_digest:
                raise VerityError("fs-verity enrollment artifact changed")
    device, inode, size = initial[:3]
    return dict(version=1, path=str(path), content_id=content_id, size=size,
                device=device, inode=inode, algorithm="sha256", verity_digest=verity_digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Describe an already protected GGUF for local enrollment")
    parser.add_argument("path", type=Path)
    parser.add_argument("content_id")
    args = parser.parse_args()
    try:
        print(json.dumps(enrollment(args.path, args.content_id), sort_keys=True))
    except OSError:
        parser.exit(2, "fs-verity enrollment rejected\n")
