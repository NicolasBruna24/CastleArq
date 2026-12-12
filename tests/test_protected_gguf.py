"""Protected resident policy with the synthetic runtime and real descriptors."""
from dataclasses import replace
import errno
import hashlib
import json
import os
import threading

import pytest
from castlearq import _verity, _prolonged_chat as pilot, gguf_evaluation, main, model_store
from castlearq import runtime_artifact_observer as observation
from castlearq.execution import ArtifactExecutionPreflight
from tests.test_generation_diagnostics import runtime
from tests.test_prolonged_chat import open_pilot
from tests.test_openai_compat import adapter, _CHAT, is_ready, post_body, request, wait_for

_DIGEST = "a" * 64


def registration(path, cid, record):
    st = path.stat()
    raw = json.dumps(dict(version=1, path=str(path), content_id=cid, size=st.st_size,
                          device=st.st_dev, inode=st.st_ino, algorithm="sha256",
                          verity_digest=_DIGEST)).encode()
    record.write_bytes(raw)
    record.chmod(0o600)
    return _verity.ProtectedGGUF(record, hashlib.sha256(raw).hexdigest())


@pytest.fixture
def enrolled(tmp_path, monkeypatch):
    path = tmp_path / "fixture.gguf"
    path.write_bytes(b"protected fixture")
    cid = hashlib.sha256(path.read_bytes()).hexdigest()
    record = tmp_path / "record.json"
    monkeypatch.setattr(_verity, "_measure", lambda _: _DIGEST)
    return path, cid, record, registration(path, cid, record)


def test_registration_pin_and_sticky_revocation(enrolled):
    path, cid, record, policy = enrolled
    raw = record.read_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    with policy.open(path, cid) as (fd, identity):
        assert identity[:2] == (path.stat().st_dev, path.stat().st_ino)
        renamed = record.with_suffix(".old")
        record.rename(renamed)
        record.write_bytes(raw)
        record.chmod(0o600)
        with pytest.raises(_verity.VerityError, match="revoked"):
            policy.verify_fd(fd, path, cid)
        record.unlink()
        renamed.rename(record)
        with pytest.raises(_verity.VerityError, match="revoked"):
            policy.check_authorized()
    with pytest.raises(OSError):
        os.fstat(fd)
    record.write_bytes(raw + b" ")
    with pytest.raises(_verity.VerityError, match="registration rejected"):
        _verity.ProtectedGGUF(record, pin)
    record.unlink()
    with pytest.raises(_verity.VerityError, match="registration rejected"):
        _verity.ProtectedGGUF(record, pin)


def test_digest_and_current_path_are_required(enrolled, monkeypatch):
    path, cid, _, policy = enrolled
    with pytest.raises(_verity.VerityError, match="differs"):
        with policy.open(path, "b" * 64):
            pytest.fail("wrong Content ID accepted")
    monkeypatch.setattr(_verity, "_measure", lambda _: "b" * 64)
    with pytest.raises(_verity.VerityError, match="artifact rejected"):
        with policy.open(path, cid):
            pytest.fail("wrong verity digest accepted")
    monkeypatch.setattr(_verity, "_measure", lambda _: _DIGEST)
    with policy.open(path, cid) as (fd, _):
        data = path.read_bytes()
        path.rename(path.with_suffix(".old"))
        path.write_bytes(data)
        with pytest.raises(_verity.VerityError, match="artifact rejected"):
            policy.verify_fd(fd, path, cid)
    path.unlink()
    path.symlink_to(path.with_suffix(".old"))
    with pytest.raises(OSError):
        with policy.open(path, cid):
            pytest.fail("symlink accepted")


def test_offline_inscription_recomputes_content_id(enrolled):
    path, cid, _, _ = enrolled
    entry = _verity.enrollment(path, cid)
    assert entry["content_id"] == cid and entry["verity_digest"] == _DIGEST
    assert entry["inode"] == path.stat().st_ino
    with pytest.raises(_verity.VerityError, match="Content ID"):
        _verity.enrollment(path, "b" * 64)


@pytest.mark.parametrize("error", [errno.ENODATA, errno.EOPNOTSUPP, errno.EIO, errno.EBADF])
def test_ioctl_errors_cannot_fall_back(enrolled, monkeypatch, error):
    import fcntl
    path, cid, _, policy = enrolled
    monkeypatch.setattr(_verity, "_measure", _real_measure)

    def failed(*args):
        raise OSError(error, "synthetic error")

    monkeypatch.setattr(fcntl, "ioctl", failed)
    with pytest.raises(_verity.VerityError, match="artifact rejected"):
        with policy.open(path, cid):
            pytest.fail("ioctl denial fell back")


_real_measure = _verity._measure


def test_cli_pair_is_scoped_to_resident(capsys):
    assert main.serve_command(openai_verity_registration=("ignored", "a" * 64)) == 2
    assert "requires --openai-resident" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["protected", "full"])
def test_equal_resident_turns_keep_gates_reservations_and_fresh_receipts(kind, runtime, adapter, monkeypatch):
    measures, hashes, receipts, preflights = [], [], [], []

    def factory(artifact):
        return registration(artifact, runtime.content_id, runtime.executable.parent / "operator.json")

    def measure(fd):
        pin = os.fstat(fd)
        assert (pin.st_dev, pin.st_ino) == (runtime.artifact.stat().st_dev, runtime.artifact.stat().st_ino)
        measures.append(threading.current_thread().name)
        return _DIGEST

    monkeypatch.setattr(_verity, "_measure", measure)
    for module, name in ((observation, "_fingerprint_file"), (gguf_evaluation, "_sha256_file"),
                         (model_store, "_sha256")):
        original = getattr(module, name)

        def counted(path, original=original):
            if path == runtime.artifact:
                hashes.append(threading.current_thread().name)
            return original(path)
        monkeypatch.setattr(module, name, counted)

    validate = ArtifactExecutionPreflight.validate

    def preflight(owner, artifact):
        result = validate(owner, artifact)
        preflights.append(threading.current_thread().name)
        return result

    monkeypatch.setattr(ArtifactExecutionPreflight, "validate", preflight)
    publish = pilot.ProlongedTurn.publish

    def published(owner, receipt, commit):
        publish(owner, receipt, commit)
        receipts.append(receipt)

    monkeypatch.setattr(pilot.ProlongedTurn, "publish", published)
    fd = None
    with adapter(resident=True, protected_factory=factory if kind == "protected" else None) as (server, state, _):
        if kind == "protected":
            (fd,) = runtime.popen.call_args.kwargs["pass_fds"]
            assert state.argv[state.argv.index("--model")+1] == f"/proc/self/fd/{fd}"
            assert measures.count("openai-runtime-owner") == 4 and not hashes
        else:
            assert "pass_fds" not in runtime.popen.call_args.kwargs and not measures
        for expected in range(1, 3):
            assert request(server, "POST", _CHAT, post_body())[0] == 200
            wait_for(lambda: is_ready(server))
            if kind == "protected":
                assert measures.count("gguf-pilot-turn") == 4 * expected
                assert measures.count("openai-runtime-owner") == 4 * (expected + 1)
                assert not hashes
            else:
                assert hashes.count("gguf-pilot-turn") == 3 * expected
                assert hashes.count("openai-runtime-owner") == 3 * (expected + 1)
            assert preflights.count("gguf-pilot-turn") == expected
            assert preflights.count("openai-runtime-owner") == expected + 1
        assert len(state.processes) == 1 and len(receipts) == 2 and receipts[0] is not receipts[1]
        assert server._slot._generation == 2
    if fd is not None:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_revocation_during_reoffer_cannot_publish_late_ready(runtime, adapter, monkeypatch):
    record = []
    entered, release = threading.Event(), threading.Event()
    owner_count = 0

    def factory(artifact):
        path = runtime.executable.parent / "operator.json"
        record.append(path)
        return registration(artifact, runtime.content_id, path)

    def measure(fd):
        nonlocal owner_count
        if threading.current_thread().name == "openai-runtime-owner":
            owner_count += 1
            if owner_count == 5:
                entered.set()
                assert release.wait(4)
        return _DIGEST

    monkeypatch.setattr(_verity, "_measure", measure)
    with adapter(resident=True, allow_quarantine=True, protected_factory=factory) as (server, state, _):
        try:
            assert request(server, "POST", _CHAT, post_body())[0] == 200
            assert entered.wait(4)
            assert not is_ready(server)
            record[0].unlink()
        finally:
            release.set()
        wait_for(lambda: state.processes[0].poll() is not None)
        assert not is_ready(server)
        assert request(server, "POST", _CHAT, post_body())[0] == 503


def test_revocation_during_sanitation_blocks_public_success(runtime, adapter, monkeypatch):
    record = []

    def factory(artifact):
        path = runtime.executable.parent / "operator.json"
        record.append(path)
        return registration(artifact, runtime.content_id, path)

    monkeypatch.setattr(_verity, "_measure", lambda _: _DIGEST)
    with adapter(resident=True, allow_quarantine=True, protected_factory=factory) as (server, state, _):
        def controls(path):
            if path.endswith("action=erase") and record[0].exists():
                record[0].unlink()
            return None
        state.controls = controls
        assert request(server, "POST", _CHAT, post_body())[0] == 503
        wait_for(lambda: state.processes[0].poll() is not None)
        assert not is_ready(server)


def test_invalid_mmap_is_not_load_evidence(tmp_path):
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"data")
    info = artifact.stat()
    identity = (info.st_dev, info.st_ino, info.st_size)
    device = f"{os.major(info.st_dev):x}:{os.minor(info.st_dev):x}"
    maps = tmp_path / "maps"
    for access,inode,expected in (("rw-s",info.st_ino,False),("r--s",info.st_ino+1,False),
                                  ("r--s",info.st_ino,True)):
        maps.write_text(f"01-ff {access} 0 {device} {inode} {artifact}\n")
        assert observation._has_mapped_artifact(tmp_path, artifact, identity, readonly=True) is expected


def test_linux_ioctl_enforces_algorithm_and_structure(tmp_path, monkeypatch):
    import fcntl
    import struct

    def ioctl(fd, command, payload, mutate):
        assert os.fstat(fd).st_size == 1
        assert command == 0xC0046686 and mutate and len(payload) == 36
        assert struct.unpack_from("=HH", payload) == (0, 32)
        struct.pack_into("=HH", payload, 0, 2, 32)
        return 0

    path = tmp_path / "fixture.gguf"
    path.write_bytes(b"x")
    monkeypatch.setattr(fcntl, "ioctl", ioctl)
    with path.open("rb") as file, pytest.raises(_verity.VerityError, match="SHA-256 measurement"):
        _real_measure(file.fileno())


def test_launch_exception_closes_pinned_descriptor(runtime, monkeypatch):
    _, _, observer, _, _ = open_pilot(runtime, monkeypatch, reasoning_mode="direct", create=False)
    observer._resident_options_available = True
    policy = registration(runtime.artifact, runtime.content_id, runtime.executable.parent / "operator.json")
    monkeypatch.setattr(_verity, "_measure", lambda _: _DIGEST)
    protected_target = replace(runtime.vulkan_target(observer), artifact_architecture="qwen35", protected=policy)
    seen = []

    def failed(args, *, pass_fds, **kwargs):
        (fd,) = pass_fds
        assert os.fstat(fd).st_ino == runtime.artifact.stat().st_ino
        assert args[2] == f"/proc/self/fd/{fd}"
        seen.append(fd)
        raise OSError(errno.EIO, "launch failed")

    runtime.popen.side_effect = failed
    direct = pilot.ProlongedChatPolicy(2048, "direct")
    with pytest.raises(OSError, match="launch failed"):
        with observer.observe(protected_target, persistent_chat=True, context_size=16384, prolonged_chat=True,
                              direct_policy=direct, opening_check=lambda: None, resident=True):
            pytest.fail("a failed launch issued a receipt")
    with pytest.raises(OSError):
        os.fstat(seen[0])


@pytest.mark.parametrize(("fault", "error"), [
    ("managed-path", "Missing Vulkan load and readiness markers"),
    ("other-descriptor", "Missing Vulkan load and readiness markers"),
    ("partial-reference", "Missing Vulkan load and readiness markers"),
    ("duplicate-opening", "Missing Vulkan load and readiness markers"),
    ("missing-ready", "Missing Vulkan load and readiness markers"),
    ("wrong-inode", "readiness lacks matching Vulkan process or artifact evidence"),
    ("partial-offload", "requires verified full offload"),
])
def test_protected_load_rejects_inconsistent_readiness_and_retires(runtime, monkeypatch, fault, error):
    _, _, observer, _, _ = open_pilot(runtime, monkeypatch, reasoning_mode="direct", create=False)
    observer._resident_options_available = True
    policy = registration(runtime.artifact, runtime.content_id, runtime.executable.parent / "operator.json")
    monkeypatch.setattr(_verity, "_measure", lambda _: _DIGEST)
    target = replace(runtime.vulkan_target(observer), artifact_architecture="qwen35", protected=policy)
    spawn = runtime.popen.side_effect
    inherited = []

    def spawn_with_fault(args, *, stdout, pass_fds, **kwargs):
        child = spawn(args, stdout=stdout, pass_fds=pass_fds, **kwargs)
        (fd,) = pass_fds
        inherited.append(fd)
        reference = f"/proc/self/fd/{fd}"
        assert args[args.index("--model") + 1] == reference
        log_fd = stdout.fileno()
        log = os.pread(log_fd, 64 * 1024, 0).decode()
        opening = f"srv load_model: loading model '{reference}'\n"
        assert log.startswith(opening)
        if fault == "managed-path":
            log = log.replace(reference, str(runtime.artifact))
        elif fault == "other-descriptor":
            log = log.replace(reference, f"/proc/self/fd/{fd + 1}")
        elif fault == "partial-reference":
            log = log.replace(reference, reference + "0")
        elif fault == "duplicate-opening":
            log = opening + log
        elif fault == "missing-ready":
            log = log.replace("srv llama_server: model loaded", "")
        elif fault == "wrong-inode":
            maps = runtime.proc / str(child.pid) / "maps"
            mapping, *libraries = maps.read_text().splitlines()
            fields = mapping.split(maxsplit=5)
            assert fields[5] == str(runtime.artifact)
            fields[4] = str(int(fields[4]) + 1)
            maps.write_text("\n".join([" ".join(fields), *libraries]) + "\n")
        elif fault == "partial-offload":
            log = log.replace("offloaded 66/66", "offloaded 65/66")
        os.ftruncate(log_fd, 0)
        os.pwrite(log_fd, log.encode(), 0)
        return child

    runtime.popen.side_effect = spawn_with_fault
    with pytest.raises(observation.RuntimeObservationError, match=error):
        with observer.observe(target, persistent_chat=True, context_size=16384, prolonged_chat=True,
                              direct_policy=pilot.ProlongedChatPolicy(2048, "direct"),
                              opening_check=lambda: None, resident=True):
            pytest.fail("invalid availability evidence issued a receipt")
    assert runtime.popen.call_count == 1 and runtime.process.poll() == 0
    assert not observation._server_listeners(observer._port)
    with pytest.raises(OSError) as closed:
        os.fstat(inherited[0])
    assert closed.value.errno == errno.EBADF


def test_protected_resolution_does_not_probe_unverified_legacy_metadata(enrolled, monkeypatch):
    path, cid, _, policy = enrolled
    manifest = path.with_name("manifest.json")
    manifest.write_text(json.dumps(dict(model_id="demo", filename=path.name, format="GGUF",
                                        size_bytes=path.stat().st_size, content_id=cid)))

    def deny_metadata(*args):
        pytest.fail("legacy metadata read preceded protected verification")

    monkeypatch.setattr(model_store, "read_architecture_evidence", deny_metadata)
    store = model_store.ModelStore(path.parent, protected_gguf=policy)
    assert store.inspect_manifest(manifest, verify=True).state.value == "failed"
