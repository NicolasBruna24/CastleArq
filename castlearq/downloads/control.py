# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0.

"""Cooperative cancellation and a snapshot of one existing acquisition."""

from threading import Lock


class AcquisitionCancelled(Exception):
    """The worker has reached a cancellation checkpoint."""


class AcquisitionControl:
    def __init__(self) -> None:
        self._lock = Lock()
        self._cancel_requested = False
        self._committed = False
        self._progress = {
            "phase": "planning",
            "transferred_bytes": 0,
            "reused_bytes": 0,
            "total_bytes": None,
            "current_file": None,
            "completed_files": 0,
            "total_files": None,
            "verification": "pending",
            "registration": "pending",
        }

    def request_cancel(self) -> bool:
        with self._lock:
            if self._committed:
                return False
            self._cancel_requested = True
            return True

    def _check(self) -> None:
        if self._cancel_requested:
            raise AcquisitionCancelled()

    def checkpoint(self) -> None:
        with self._lock:
            self._check()

    def snapshot(self) -> dict:
        with self._lock:
            progress = {**self._progress, "cancel_requested": self._cancel_requested}
        total = progress["total_bytes"]
        observed = progress["transferred_bytes"] + progress["reused_bytes"]
        progress["percent"] = (
            min(100.0, round(observed * 100 / total, 2)) if total else None
        )
        return progress

    def declare(self, total_bytes: int | None, total_files: int) -> None:
        with self._lock:
            self._check()
            self._progress.update(total_bytes=total_bytes, total_files=total_files)

    def transfer(self, filename: str, *, reused: int = 0) -> None:
        with self._lock:
            self._check()
            self._progress.update(phase="transferring", current_file=filename, verification="pending")
            self._progress["reused_bytes"] += reused

    def received(self, count: int) -> None:
        with self._lock:
            self._progress["transferred_bytes"] += count
            self._check()

    def verifying(self) -> None:
        with self._lock:
            self._check()
            self._progress.update(phase="verifying", verification="in_progress")

    def verified_file(self) -> None:
        with self._lock:
            self._check()
            self._progress["completed_files"] += 1
            self._progress["verification"] = (
                "passed" if self._progress["completed_files"] == self._progress["total_files"]
                else "partial"
            )

    def begin_registration(self) -> None:
        with self._lock:
            self._check()
            self._committed = True
            self._progress.update(phase="registering", registration="in_progress", current_file=None)

    def finish(self, status: str) -> str:
        with self._lock:
            if self._cancel_requested and not self._committed:
                status = "cancelled"
            self._committed = True
            self._progress.update(phase=status, current_file=None)
            if status in ("succeeded", "reused"):
                self._progress.update(verification="passed", registration="registered")
                self._progress["completed_files"] = self._progress["total_files"]
            elif self._progress["registration"] == "in_progress":
                self._progress["registration"] = "failed"
            elif self._progress["verification"] == "in_progress":
                self._progress["verification"] = "interrupted" if status == "cancelled" else "failed"
            return status
