# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Private policy and supervisor for one opt-in observed GGUF turn."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from . import _generation_diagnostics as diagnostics

if TYPE_CHECKING:
    from .runtime_artifact_observer import VerifiedGGUFLoad

MIN_TOKENS = 1023
MAX_TOKENS = 2048
OPERATION_SECONDS = 240
EVIDENCE_SECONDS = 120
_PREPARATION = 45
_EXCHANGE = 175
_VERIFY = 8
_CLEANUP = 10
EGRESS = 2
_RENEW_LEAD = 35
_RENEW_MARGIN = 10
_INITIAL_EVIDENCE_AGE = 10
REASONING_MODES = ("model_default", "direct")


@dataclass(frozen=True)
class ProlongedChatPolicy:
    max_tokens: int
    reasoning_mode: str = "model_default"

    def __post_init__(self) -> None:
        if type(self.max_tokens) is not int or not MIN_TOKENS <= self.max_tokens <= MAX_TOKENS:
            raise ValueError("Observed chat pilot requires a generation maximum from 1023 to 2048")
        _validate_reasoning_mode(self.reasoning_mode)


@dataclass(frozen=True)
class _ExperimentalTarget:
    content_id: str = "e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520"
    executable_sha: str = "94befc7795b2b13aefe1d266c7fd7957f8cf20e99f2fedd77c5d344be4e92769"
    plugin_sha: str = "139111bedc364f68202bc422561aa44db9a8b446558ac7afd54958b158def27b"
    architecture: str = "qwen35"
    version: str = "0.3.0-dev (build 10666, commit 4e97ac86e)"
    device: str = "Vulkan0"
    pci: str = "0000:03:00.0"
    vendor: str = "8086"
    device_id: str = "e223"
    layers: int = 66
    slot: int = 16384
    model_id: str = "qwen3.8-27b"
    template_sha256: str = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"
    # The launcher dynamically loads the HTTP parser and Jinja implementation.
    direct_libraries: tuple[tuple[str, str], ...] = (
        ("libllama-server-impl.so", "7a46f2c81d04da04c3ebedd579516533e5054b9b93d21e8f16608889888b1043"),
        ("libllama-common.so.0.3.0", "fd18dc070a05ed6f529cf050f35e0f5f6ad85b84385480b25fd3776418188b48"),
    )


EXPERIMENTAL_TARGET = _ExperimentalTarget()


def _validate_reasoning_mode(mode: str) -> None:
    if type(mode) is not str or mode not in REASONING_MODES:
        raise ValueError("Observed chat reasoning mode must be model_default or direct")


def configure(
    max_tokens: int | None, timeout: int | None, legacy_timeout: int | None,
    *, reasoning_mode: str = "model_default",
) -> ProlongedChatPolicy | None:
    _validate_reasoning_mode(reasoning_mode)
    if max_tokens is None and timeout is None:
        if reasoning_mode == "direct":
            raise ValueError("Observed GGUF direct mode requires the prolonged chat pilot")
        return None
    if max_tokens is None or type(timeout) is not int or timeout != OPERATION_SECONDS or legacy_timeout is not None:
        raise ValueError("Observed chat pilot requires both pilot options with a 240 second deadline and no FIX-003 timeout")
    return ProlongedChatPolicy(max_tokens, reasoning_mode)


class ProlongedTurnError(RuntimeError):
    """A private, enumerated reason for refusing to publish a pilot turn."""

    def __init__(self, phase: str, reason: str) -> None:
        super().__init__("Observed GGUF pilot turn did not complete")
        self.phase = phase
        self.reason = reason


class ProlongedTurn:
    """The request thread supervises workers that can block on runtime or disk I/O."""

    def __init__(
        self, started: float, release: Callable[[], None], quarantine: Callable[[], None],
        disconnected: Callable[[], bool], *, clock: Callable[[], float] | None = None,
        direct_policy: ProlongedChatPolicy | None = None,
    ) -> None:
        self._clock = time.monotonic if clock is None else clock
        self._direct_policy = direct_policy
        self._started = started
        self._end = started + OPERATION_SECONDS
        self._prep_end = started + _PREPARATION
        self._phase_end = self._prep_end
        self._phase = "preparation"
        self._cv = threading.Condition()
        self._receipt: VerifiedGGUFLoad | None = None
        self._renew: Callable[[], VerifiedGGUFLoad] | None = None
        self._renew_at: float | None = None
        self._renew_until: float | None = None
        self._renew_pending = False
        self._interrupt: Callable[[], None] | None = None
        self._release = release
        self._quarantine = quarantine
        self._disconnected = disconnected
        self._workers = 0
        self._finished = False
        self._error: BaseException | None = None
        self._abort_end: float | None = None
        self._released = False
        self._cleanup_reported = False
        self._attempt = diagnostics.capture_attempt()

    def _check_locked(self) -> None:
        now = self._clock()
        if self._finished:
            raise ProlongedTurnError(self._phase, "operation_revoked")
        if now >= self._phase_end:
            reason = {"count": "count_timeout", "generation": "generation_timeout"}.get(self._phase, "operation_timeout")
            raise ProlongedTurnError(self._phase, reason)
        if self._renew_pending and self._renew_until is not None and now >= self._renew_until:
            raise ProlongedTurnError("renewal", "renewal_failed")
        if self._receipt is not None and not 0 <= now - self._receipt.observed_at < EVIDENCE_SECONDS:
            raise ProlongedTurnError("verification", "authorization_expired")

    def check(self, *, client: bool = False) -> None:
        with self._cv:
            self._check_locked()
            if client and self._disconnected():
                raise ProlongedTurnError(self._phase, "client_disconnected")

    def begin_count(self) -> float:
        with self._cv:
            self._check_locked()
            diagnostics.event("preparation", "completed", phase_ms=(self._clock() - self._started) * 1000)
            self._phase = "count"
            self._phase_end = min(self._clock() + 5, self._prep_end)
            return self._phase_end

    def verify_direct_policy(self, receipt: VerifiedGGUFLoad) -> None:
        if receipt.direct_policy != self._direct_policy:
            raise ProlongedTurnError("verification", "verification_failed")

    def begin_exchange(self, receipt: VerifiedGGUFLoad, renew: Callable[[], VerifiedGGUFLoad]) -> float:
        with self._cv:
            self._check_locked()
            self.verify_direct_policy(receipt)
            now = self._clock()
            if not 0 <= now - receipt.observed_at <= _INITIAL_EVIDENCE_AGE:
                raise ProlongedTurnError("verification", "authorization_expired")
            self._receipt = receipt
            self._phase = "generation"
            self._phase_end = min(now + _EXCHANGE, self._end - _VERIFY - _CLEANUP - EGRESS)
            expiry = receipt.observed_at + EVIDENCE_SECONDS
            if self._phase_end + _VERIFY >= expiry:
                self._renew = renew
                self._renew_at = expiry - _RENEW_LEAD
                self._renew_until = expiry - _RENEW_MARGIN
            self._cv.notify_all()
            return self._phase_end

    def begin_final(self, body_at: float) -> None:
        with self._cv:
            self._check_locked()
            self._phase = "verification"
            self._phase_end = min(body_at + _VERIFY, self._end - _CLEANUP - EGRESS)
            self._check_locked()
            # If renewal has not started, finishing early may still fit the
            # original receipt. Keep the renewal scheduled if it is needed.
            if not self._renew_pending and self._receipt is not None and (
                self._phase_end < self._receipt.observed_at + EVIDENCE_SECONDS
            ):
                self._renew_at = None
            self._cv.notify_all()

    def evidence(self, *, final: bool = False) -> VerifiedGGUFLoad:
        with self._cv:
            while True:
                self._check_locked()
                if not final or not self._renew_pending:
                    assert self._receipt is not None
                    return self._receipt
                self._cv.wait(min(0.05, max(0, self._phase_end - self._clock())))

    def bind_socket(self, interrupt: Callable[[], None] | None) -> None:
        with self._cv:
            if interrupt is not None:
                self._check_locked()
            self._interrupt = interrupt

    def controls(self, receipt: VerifiedGGUFLoad) -> bool:
        with self._cv:
            return not self._finished and self._receipt is receipt

    def publish(self, receipt: VerifiedGGUFLoad, commit: Callable[[], None]) -> None:
        with self._cv:
            self._check_locked()
            if self._phase != "verification" or self._renew_pending or self._receipt is not receipt:
                raise ProlongedTurnError("verification", "verification_failed")
            commit()
            self._finished = True
            self._cv.notify_all()

    def reject_context(self, error: BaseException, restore: Callable[[], None]) -> None:
        with self._cv:
            self._check_locked()
            if self._phase != "count":
                self.revoke(error)
                return
            restore()
            self._error = error
            self._finished = True
            self._cv.notify_all()

    def _worker(self, name: str, work: Callable[[], None]) -> None:
        """Called with the condition held so workers are counted before they run."""
        def run() -> None:
            with diagnostics.use_attempt(self._attempt):
                try:
                    work()
                finally:
                    with self._cv:
                        self._workers -= 1
                        self._cv.notify_all()

        self._workers += 1
        try:
            threading.Thread(target=run, name=name, daemon=True).start()
        except BaseException:
            self._workers -= 1
            raise

    def _stop(self) -> None:
        try:
            self._release()
        except BaseException:
            self._quarantine()
        else:
            with self._cv:
                self._released = True

    def revoke(self, error: BaseException, claim: Callable[[], bool] | None = None) -> bool:
        with self._cv:
            if self._finished or (claim is not None and not claim()):
                return False
            self._finished = True
            self._error = error
            self._abort_end = min(self._clock() + _CLEANUP, self._end - EGRESS)
            phase = error.phase if isinstance(error, ProlongedTurnError) else self._phase
            reason = error.reason if isinstance(error, ProlongedTurnError) else (
                "verification_failed" if phase in ("preparation", "verification") else "internal_error"
            )
            with diagnostics.use_attempt(self._attempt):
                report = diagnostics.claim_failure(reason)
            try:
                self._worker("gguf-pilot-cleanup", self._stop)
            except BaseException:
                self._quarantine()
            if self._interrupt is not None:
                try:
                    self._interrupt()
                except OSError:
                    pass
            self._cv.notify_all()
        if report:
            with diagnostics.use_attempt(self._attempt):
                diagnostics.event(phase, "failure", reason)
        return True

    def cleanup(self) -> bool:
        with self._cv:
            if self._abort_end is None:
                return False
            while self._workers and self._clock() < self._abort_end:
                self._cv.wait(min(0.05, max(0, self._abort_end - self._clock())))
            if self._workers or not self._released:
                self._quarantine()
                if not self._cleanup_reported:
                    self._cleanup_reported = True
                    reason = "workers_quarantined" if self._released else "cleanup_unconfirmed"
                    with diagnostics.use_attempt(self._attempt):
                        diagnostics.event("cleanup", "failure", reason)
            return self._released

    def _renew_evidence(self) -> None:
        try:
            assert self._renew is not None
            started = self._clock()
            successor = self._renew()
            with self._cv:
                self._check_locked()
                previous = self._receipt
                now = self._clock()
                if previous is None or not (
                    previous.observed_at < successor.observed_at <= now
                    and successor.observed_at < previous.observed_at + EVIDENCE_SECONDS
                    and successor.observed_at + EVIDENCE_SECONDS > self._phase_end + _VERIFY
                    and successor.target == previous.target
                    and successor.executable_sha256 == previous.executable_sha256
                    and successor._artifact_identity == previous._artifact_identity
                    and successor._executable_identity == previous._executable_identity
                    and successor.direct_policy == previous.direct_policy
                ):
                    raise ProlongedTurnError("renewal", "renewal_failed")
                self._receipt = successor
                self._renew_pending = False
                self._cv.notify_all()
            diagnostics.event("renewal", "completed", phase_ms=(self._clock() - started) * 1000)
        except BaseException:
            self.revoke(ProlongedTurnError("renewal", "renewal_failed"))

    def run(self, work: Callable[[], None]) -> None:
        def execute() -> None:
            try:
                self.check()
                work()
                self.revoke(ProlongedTurnError(self._phase, "internal_error"))
            except BaseException as error:
                self.revoke(error)

        with self._cv:
            try:
                if not self._finished:
                    self._worker("gguf-pilot-turn", execute)
                while not self._finished:
                    self._check_locked()
                    if self._disconnected():
                        raise ProlongedTurnError(self._phase, "client_disconnected")
                    if self._renew_at is not None and self._clock() >= self._renew_at:
                        self._renew_at = None
                        self._renew_pending = True
                        self._worker("gguf-pilot-renewal", self._renew_evidence)
                    self._cv.wait(0.05)
            except ProlongedTurnError as error:
                self.revoke(error)
            except BaseException:
                self.revoke(ProlongedTurnError(self._phase, "internal_error"))
            error = self._error
        if error is not None:
            raise error
