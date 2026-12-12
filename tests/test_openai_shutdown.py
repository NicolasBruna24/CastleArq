"""Shutdown ownership checks using a synthetic loopback child, without inference."""

import json
import os
from pathlib import Path
import queue
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest

from castlearq import _openai_compat as compat, api
from castlearq import runtime_artifact_observer as observer


_LISTENER = """
import socket
with socket.socket() as server:
    server.bind(("127.0.0.1", 0))
    server.listen()
    print(server.getsockname()[1], flush=True)
    while True:
        with server.accept()[0]:
            pass
"""


class OwnedRuntime:
    def __init__(self, directory):
        self.resources = tempfile.TemporaryDirectory(dir=directory)
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", _LISTENER],
            stdout=subprocess.PIPE, text=True, start_new_session=True,
        )
        self.birth = observer._process_birth(observer._PROC_ROOT / str(self.process.pid))
        self.port = int(self.process.stdout.readline())
        self.closed = threading.Event()
        self.close_calls = 0
        self.reject_identity = False

    def close(self):
        self.close_calls += 1
        birth = "different-birth" if self.reject_identity else self.birth
        observer._stop_server(self.process, pilot_birth=birth)
        assert not observer._server_listeners(self.port)
        self.resources.cleanup()
        self.closed.set()

    def assert_released(self):
        assert self.closed.is_set()
        assert self.process.poll() is not None
        assert not (observer._PROC_ROOT / str(self.process.pid)).exists()
        assert not observer._server_group_alive(self.process.pid)
        with pytest.raises(ProcessLookupError):
            os.killpg(self.process.pid, 0)
        assert not Path(self.resources.name).exists()
        assert_port_released(self.port)


def assert_port_released(port):
    assert not observer._server_listeners(port)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))


def wait_for(predicate):
    until = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < until, "condition did not become true"
        threading.Event().wait(0.005)


@pytest.fixture
def child(tmp_path):
    runtime = OwnedRuntime(tmp_path)
    try:
        yield runtime
    finally:
        observer._stop_server(runtime.process, pilot_birth=runtime.birth)
        runtime.process.stdout.close()
        runtime.resources.cleanup()


class SlotHarness:
    def __init__(self, child, *, stage=None):
        self.stage = stage
        self.child = child
        self.at_barrier = threading.Event()
        self.proceed = threading.Event()
        self.quarantined = threading.Event()
        self.verified = threading.Event()
        self.reoffer_finished = threading.Event()
        self.reoffer_started = threading.Event()
        self.reoffer_check = None
        self.preparations = 0
        self.opening = api._ObservedOpening(
            child, "demo", None, time.monotonic(), self.verify,
            lambda: None, self.sanitize, self.reoffer,
        )
        self.slot = compat._RuntimeSlot(
            self.open, self.quarantined.is_set, self.quarantined.set, resident=True,
        )

    def barrier(self, stage):
        if self.stage == stage:
            self.at_barrier.set()
            assert self.proceed.wait(8), "test did not release its barrier"

    def open(self, check):
        self.preparations += 1
        self.barrier("initial")
        return self.opening

    def verify(self):
        if self.reoffer_started.is_set():
            self.barrier("before_ready")
        self.verified.set()

    def sanitize(self, check, _end):
        self.barrier("sanitation")
        check()

    def reoffer(self, check, _end):
        self.reoffer_check = check
        self.reoffer_started.set()
        try:
            for step in ("reoffer_start", "hash", "process", "authorization"):
                check()
                self.barrier(step)
            check()
            return time.monotonic()
        finally:
            self.reoffer_finished.set()

    def reserve(self):
        wait_for(self.slot.offers_model)
        return self.slot.claim()

    def finish_turn(self):
        reservation = self.reserve()
        self.slot.starts_turn(reservation)
        self.slot.sanitize(reservation, lambda: None, time.monotonic() + 4)
        self.slot.release(reservation, SimpleNamespace(sanitized=True, retired=False), delivered=True)


def run_thread(call):
    result = queue.Queue()

    def run():
        try:
            call()
        except BaseException as error:
            result.put(error)
        else:
            result.put(None)

    thread = threading.Thread(target=run)
    thread.start()
    return thread, result


def assert_unavailable(slot):
    assert not slot.offers_model()
    with pytest.raises(compat._Rejected) as error:
        slot.claim()
    assert error.value.problem.status == 503


@pytest.mark.parametrize("stage", ["reoffer_start", "hash", "process", "authorization", "before_ready"])
def test_shutdown_retires_runtime_while_reoffer_is_blocked(child, stage):
    harness = SlotHarness(child, stage=stage)
    server = compat.OpenAIServer(
        ("127.0.0.1", 0), slot=harness.slot, key_digest=bytes(32),
        model="demo", max_tokens=128, message_bytes=65536,
    )
    listener = server.server_port
    harness.slot.start()
    closing = None
    try:
        harness.finish_turn()
        assert harness.at_barrier.wait(5)
        assert child.process.poll() is None
        closing, result = run_thread(server.server_close)
        assert harness.slot.closing.wait(5)
        assert_unavailable(harness.slot)
        assert child.closed.wait(2), "the owned listener survived while shutdown waited for reoffer"
        child.assert_released()
        assert closing.is_alive()
        harness.proceed.set()
        closing.join(5)
        assert not closing.is_alive()
        assert result.get_nowait() is None
        assert_unavailable(harness.slot)
        assert not harness.slot._worker.is_alive()
        assert harness.slot._opening is None and harness.preparations == 1
        assert child.close_calls == 1
        assert_port_released(listener)
    finally:
        harness.proceed.set()
        if closing is not None:
            closing.join(6)
        harness.slot.begin_shutdown()
        harness.slot._worker.join(5)
        server.server_close()


def test_shutdown_times_out_worker_after_retiring_runtime(child, monkeypatch):
    monkeypatch.setattr(compat, "_RETIRE_WINDOW", 0.5)
    harness = SlotHarness(child, stage="hash")
    harness.slot.start()
    try:
        harness.finish_turn()
        assert harness.at_barrier.wait(5)
        harness.slot.begin_shutdown()
        with pytest.raises(observer.RuntimeObservationError, match="shutdown was not confirmed"):
            harness.slot.finish_shutdown()
        assert harness.quarantined.is_set() and harness.slot._worker.is_alive()
        live = child.process.poll() is None
        listening = bool(observer._server_listeners(child.port))
        print(f"after_shutdown_timeout child_live={live} listener_present={listening}")
        assert not live and not listening
        child.assert_released()
        assert_unavailable(harness.slot)
    finally:
        harness.proceed.set()
        harness.slot.begin_shutdown()
        harness.slot._worker.join(5)
        assert not harness.slot._worker.is_alive()
    assert harness.slot._opening is None and harness.preparations == 1
    assert_unavailable(harness.slot)


@pytest.mark.parametrize("stage", ["initial", "reserved", "generating", "sanitation", "ready", "reoffered"])
def test_shutdown_reaps_runtime_across_slot_lifecycle(child, stage):
    harness = SlotHarness(child, stage=stage)
    slot = harness.slot
    slot.start()
    turn = None
    try:
        reservation = None
        if stage == "initial":
            assert harness.at_barrier.wait(5)
        elif stage == "reoffered":
            harness.finish_turn()
            assert harness.reoffer_finished.wait(5)
            wait_for(slot.offers_model)
        elif stage == "ready":
            wait_for(slot.offers_model)
        else:
            reservation = harness.reserve()
            if stage != "reserved":
                slot.starts_turn(reservation)
            if stage == "sanitation":
                def sanitize():
                    def check():
                        if not slot.has_authority(reservation):
                            raise observer.RuntimeObservationError("closed")

                    slot.sanitize(reservation, check, time.monotonic() + 4)

                turn, result = run_thread(sanitize)
                assert harness.at_barrier.wait(5)

        slot.begin_shutdown()
        assert_unavailable(slot)
        if reservation is not None:
            assert not slot.has_authority(reservation)
            if stage == "reserved":
                with pytest.raises(compat.ChatTurnInterrupted):
                    slot.starts_turn(reservation)
            if turn is not None:
                harness.proceed.set()
                turn.join(5)
                assert not turn.is_alive()
                assert isinstance(result.get_nowait(), observer.RuntimeObservationError)
            slot.release(reservation, SimpleNamespace(retired=False, sanitized=False))

        harness.proceed.set()
        slot.finish_shutdown()
        child.assert_released()
        assert child.close_calls == 1 and harness.preparations == 1
        assert not harness.quarantined.is_set()
        assert not slot._worker.is_alive()
    finally:
        harness.proceed.set()
        if turn is not None:
            turn.join(5)
        slot.begin_shutdown()
        if reservation is not None:
            slot.release(reservation, SimpleNamespace(retired=False, sanitized=False))
        slot._worker.join(5)


def test_shutdown_failed_identity_retains_quarantined_opening(child, caplog):
    harness = SlotHarness(child, stage="hash")
    slot = harness.slot
    server = compat.OpenAIServer(
        ("127.0.0.1", 0), slot=slot, key_digest=bytes(32),
        model="demo", max_tokens=128, message_bytes=65536,
    )
    child.reject_identity = True
    slot.start()
    closing = None
    try:
        harness.finish_turn()
        assert harness.at_barrier.wait(5)
        closing, result = run_thread(server.server_close)
        wait_for(harness.quarantined.is_set)
        harness.proceed.set()
        closing.join(5)
        assert isinstance(result.get_nowait(), observer.RuntimeObservationError)
        assert_unavailable(slot)
        assert not slot._worker.is_alive()
        assert server._slot is slot and slot._opening is harness.opening
        assert child.process.poll() is None and child.close_calls == 1
        assert observer._server_listeners(child.port)
        with pytest.raises(observer.RuntimeObservationError, match="shutdown was not confirmed"):
            server.server_close()
        assert child.close_calls == 1
        assert "different-birth" not in caplog.text
        assert_port_released(server.server_port)
    finally:
        harness.proceed.set()
        if closing is not None:
            closing.join(5)
        slot.begin_shutdown()
        slot._worker.join(5)


def test_shutdown_serializes_two_listener_closes(child):
    harness = SlotHarness(child, stage="hash")
    slot = harness.slot
    server = compat.OpenAIServer(
        ("127.0.0.1", 0), slot=slot, key_digest=bytes(32),
        model="demo", max_tokens=128, message_bytes=65536,
    )
    slot.start()
    closers = []
    try:
        harness.finish_turn()
        assert harness.at_barrier.wait(5)
        closers.append(run_thread(server.server_close))
        assert slot.closing.wait(5)
        closers.append(run_thread(server.server_close))
        assert child.closed.wait(3)
        harness.proceed.set()
        for thread, result in closers:
            thread.join(5)
            assert not thread.is_alive()
            assert result.get_nowait() is None
        child.assert_released()
        assert child.close_calls == 1 and not slot._worker.is_alive()
    finally:
        harness.proceed.set()
        for thread, _ in closers:
            thread.join(5)
        server.server_close()


def _serve_until_sigterm(directory):
    """Run api.serve's real SIGTERM path with a synthetic observed opening."""
    from unittest.mock import patch

    owned = OwnedRuntime(directory)
    harness = SlotHarness(owned)
    slot = harness.slot
    ready_file = Path(directory) / "ready.json"
    server = compat.OpenAIServer(
        ("127.0.0.1", 0), slot=slot, key_digest=bytes(32),
        model="demo", max_tokens=128, message_bytes=65536,
    )

    def reoffer(check, _end):
        payload = {
            "core_port": server.server_port,
            "runtime_pid": owned.process.pid,
            "runtime_birth": owned.birth,
            "runtime_port": owned.port,
            "runtime_temp": owned.resources.name,
        }
        pending = ready_file.with_suffix(".tmp")
        pending.write_text(json.dumps(payload))
        pending.rename(ready_file)
        assert slot.closing.wait(5)
        assert owned.closed.wait(5)
        check()
        raise AssertionError("shutdown reoffer retained authority")

    harness.opening = api._ObservedOpening(
        owned, "demo", None, time.monotonic(), harness.verify, lambda: None, harness.sanitize, reoffer,
    )
    turn, result = run_thread(harness.finish_turn)
    try:
        with patch.object(api, "build_server", return_value=server):
            code = api.serve(server_load_observer=object())
        assert code == 0 and not slot._worker.is_alive()
        owned.assert_released()
        turn.join(5)
        assert result.get_nowait() is None
    finally:
        observer._stop_server(owned.process, pilot_birth=owned.birth)
        owned.process.stdout.close()
        owned.resources.cleanup()


def test_sigterm_to_core_retires_own_reoffering_child(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from tests.test_openai_shutdown import _serve_until_sigterm; _serve_until_sigterm(sys.argv[2])"
    )
    core = subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", script, str(repo), str(tmp_path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    ready = tmp_path / "ready.json"
    try:
        wait_for(lambda: ready.is_file() or core.poll() is not None)
        assert ready.is_file() and core.poll() is None
        owned = json.loads(ready.read_text())
        assert observer._server_listeners(owned["runtime_port"])
        core.send_signal(signal.SIGTERM)
        _, errors = core.communicate(timeout=12)
        assert core.returncode == 0, errors
        assert not (observer._PROC_ROOT / str(owned["runtime_pid"])).exists()
        assert not Path(owned["runtime_temp"]).exists()
        for port in (owned["runtime_port"], owned["core_port"]):
            assert_port_released(port)
    finally:
        if core.poll() is None:
            core.send_signal(signal.SIGTERM)
            try:
                core.communicate(timeout=12)
            except subprocess.TimeoutExpired:
                core.kill()
                core.communicate()
        if ready.is_file():
            data = json.loads(ready.read_text())
            pid = data["runtime_pid"]
            child_proc = observer._PROC_ROOT / str(pid)
            try:
                birth = observer._process_birth(child_proc)
            except FileNotFoundError:
                pass
            else:
                if birth == data["runtime_birth"] and os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGTERM)
                    wait_for(lambda: not observer._server_group_alive(pid))
