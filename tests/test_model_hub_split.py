"""Exercise staged GGUF acquisitions and their HTTP lifecycle with synthetic bytes."""

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import struct
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from unittest.mock import patch

import pytest

from castlearq import api, main, model_hub_http
from castlearq.application_wiring import compose_acquisition_service, compose_catalog_query_service
from castlearq.discovery_selection import DiscoveredSelectionError, select_gguf_files
from castlearq.downloads import Downloader, DownloadPlanner
from castlearq.downloads.control import AcquisitionCancelled, AcquisitionControl
from castlearq.execution import ArtifactExecutionPreflight, ArtifactPreflightError
from castlearq.gguf_reader import read_split_metadata
from castlearq.model_store import ModelStore
from castlearq.models import ArtifactState
from castlearq.sources.huggingface_discovery import HuggingFaceDiscoveryProvider
from tests.test_model_hub_http import listener, request

PREFIX = "/v1/model-hub"
REPO = "owner/synthetic-split"
REV = "a" * 40
OTHER = "b" * 40
NAMES = ("fixture-Q4_K_M-00001-of-00002.gguf", "fixture-Q4_K_M-00002-of-00002.gguf")
ENTRY = {"repository": REPO, "filename": NAMES[0], "revision": REV}
PAUSE_AFTER = 48


def fragment(index, *, count=2, tensors=2, fill=b"a"):
    def text(value):
        return struct.pack("<Q", len(value)) + value

    integers = ((b"split.no", 2, "H", index), (b"split.count", 2, "H", count),
                (b"split.tensors.count", 5, "i", tensors))
    metadata = text(b"general.architecture") + struct.pack("<I", 8) + text(b"qwen2")
    for key, kind, encoding, number in integers:
        metadata += text(key) + struct.pack("<I" + encoding, kind, number)
    return b"GGUF" + struct.pack("<IQQ", 3, 0, 4) + metadata + fill * 400


@contextmanager
def split_upstream():
    state = SimpleNamespace(
        data={REV: [fragment(0), fragment(1)], OTHER: [fragment(0, fill=b"b"), fragment(1, fill=b"b")]},
        space=16384, requests=[], declarations={}, pause=False, pause_file=NAMES[1],
        started=threading.Event(), release=threading.Event(), invalid_range=False,
    )
    state.release.set()
    base = "/api/models/" + REPO

    class Upstream(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == base or path.startswith(base + "/revision/"):
                revision = REV if path == base else path.rsplit("/", 1)[-1]
                return self.send_bytes(json.dumps({
                    "sha": revision, "cardData": {"license": "apache-2.0"},
                    "gguf": {"architecture": "qwen2"},
                }).encode())
            if path.startswith(base + "/tree/"):
                revision = path.rsplit("/", 1)[-1]
                return self.send_bytes(json.dumps(state.declarations.get(
                    revision, [
                        {"path": name, "type": "file", "size": len(data), "lfs": {"oid": sha256(data).hexdigest()}}
                        for name, data in zip(NAMES, state.data[revision])
                    ],
                )).encode())
            if path.startswith("/" + REPO + "/resolve/"):
                revision, name = path.rsplit("/", 2)[1:]
                data = state.data[revision][NAMES.index(name)]
                header = self.headers.get("Range")
                state.requests.append((revision, name, header))
                offset = int(header.removeprefix("bytes=").removesuffix("-")) if header else 0
                if state.invalid_range:
                    offset = 0
                code = 206 if offset else 200
                self.send_response(code)
                self.send_header("Content-Length", str(len(data) - offset))
                if offset:
                    self.send_header("Content-Range", f"bytes {offset}-{len(data) - 1}/{len(data)}")
                self.end_headers()
                try:
                    if state.pause and name == state.pause_file and not header:
                        self.wfile.write(data[:PAUSE_AFTER])
                        self.wfile.flush()
                        state.started.set()
                        state.release.wait(8)
                        offset = PAUSE_AFTER
                    self.wfile.write(data[offset:])
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            self.send_error(404)

        def send_bytes(self, data):
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    with listener(ThreadingHTTPServer(("127.0.0.1", 0), Upstream)) as port:
        try:
            yield port, state
        finally:
            state.release.set()


@contextmanager
def split_core(root, upstream, *, space=lambda _: 16384, timeout=2):
    store = ModelStore(Path(root) / "models")

    def source(url, timeout, headers=None):
        target = urlsplit(url)
        assert target.scheme == "https" and target.netloc == "huggingface.co"
        local = f"http://127.0.0.1:{upstream}{target.path}"
        if target.query:
            local += "?" + target.query
        return urlopen(Request(local, headers=headers or {}), timeout=timeout)

    def metadata(url, timeout):
        with source(url, timeout) as response:
            return response.read(), dict(response.headers)

    discovery = HuggingFaceDiscoveryProvider(transport=metadata)

    def acquisition(*, model_store):
        return compose_acquisition_service(
            model_store=model_store, discovery_provider=discovery,
            planner_factory=lambda: DownloadPlanner(model_store, space),
            downloader_factory=lambda store: Downloader(store, opener=source, timeout=timeout, chunk_size=64),
        )

    with (
        patch.object(model_hub_http, "compose_catalog_query_service",
                     lambda: compose_catalog_query_service(discovery_provider=discovery)),
        patch.object(model_hub_http, "compose_acquisition_service", acquisition),
        listener(api.build_server(model_store=store)) as port,
    ):
        yield SimpleNamespace(port=port, store=store, discovery=discovery)


@pytest.fixture
def network(tmp_path, monkeypatch):
    for name in ("IDENTITY_REGISTRY", "ACQUISITION_BINDINGS", "ADMITTED_MODELS"):
        monkeypatch.setenv(f"CASTLEARQ_{name}_ROOT", str(tmp_path / name))
    with split_upstream() as (upstream, state):
        yield tmp_path, upstream, state


@pytest.fixture
def hub(network):
    root, upstream, state = network
    with split_core(root, upstream, space=lambda _: state.space) as core:
        core.state = state
        try:
            yield core
        finally:
            state.release.set()


def post(hub, route, selection=ENTRY):
    return request(hub.port, PREFIX + route, method="POST", body=selection)


def start(hub, selection=ENTRY):
    status, result = post(hub, "/acquisitions", selection)
    assert status == 202
    return result["status_path"]


def progress(hub, path):
    code, value = request(hub.port, path)
    assert code == 200
    return value


def poll(hub, path, until=None):
    if until is None:
        until = lambda value: value["status"] not in {"running", "cancelling"}
    for _ in range(200):
        result = progress(hub, path)
        if until(result):
            return result
        time.sleep(0.01)
    pytest.fail("Acquisition did not reach the expected state")


def test_split_cancel_restart_resume_register_and_reuse(network):
    root, upstream, state = network
    state.pause = True
    state.release.clear()
    expected = sum(map(len, state.data[REV]))
    path = None
    try:
        with split_core(root, upstream) as core:
            inspect = urlencode({"repository": REPO, "filename": NAMES[0]})
            code, inspection = request(core.port, PREFIX + "/repository?" + inspect)
            assert code == 200
            assert inspection["selection"]["required_disk_bytes"]["value"] == expected
            assert [item["filename"] for item in inspection["split_sets"][0]["files"]] == list(NAMES)
            code, plan = post(core, "/plan")
            assert code == 200 and plan["plan"]["required_disk_bytes"] == expected
            path = start(core)
            in_flight = poll(core, path, lambda x: x["progress"]["transferred_bytes"] > len(state.data[REV][0]))
            assert in_flight["progress"]["current_file"] == NAMES[1]
            assert in_flight["progress"]["completed_files"] == 1
            assert in_flight["progress"]["phase"] == "transferring"
            second_read = progress(core, path)["progress"]
            assert second_read["transferred_bytes"] >= in_flight["progress"]["transferred_bytes"]
            assert second_read["percent"] >= in_flight["progress"]["percent"]
            assert start(core) == path
            status, cancelling = request(core.port, path + "/cancel", method="POST")
            assert status == 202 and cancelling["status"] == "cancelling"
            state.release.set()
            cancelled = poll(core, path)
            assert cancelled["status"] == "cancelled"
            assert cancelled["progress"]["registration"] == "pending"
            assert request(core.port, path + "/cancel", method="POST")[0] == 200
            assert request(core.port, "/v1/artifacts")[1]["artifacts"] == []
    finally:
        state.release.set()

    state.pause = False
    with split_core(root, upstream, space=lambda _: expected - len(state.data[REV][0])) as restarted:
        assert request(restarted.port, path)[0] == 404
        assert request(restarted.port, path + "/cancel", method="POST")[0] == 404
        code, plan = post(restarted, "/plan")
        preserved = len(state.data[REV][0]) + PAUSE_AFTER
        assert code == 200 and plan["plan"]["status"] == "ready"
        assert plan["plan"]["remaining_disk_bytes"] == expected - preserved
        new_path = start(restarted)
        finished = poll(restarted, new_path)
        assert finished["status"] == "succeeded"
        assert finished["progress"]["reused_bytes"] == preserved
        assert finished["progress"]["transferred_bytes"] == expected - preserved
        assert finished["progress"]["completed_files"] == 2
        assert finished["progress"]["registration"] == "registered"
        assert finished["progress"]["verification"] == "passed"
        assert state.requests[-1] == (REV, NAMES[1], f"bytes={PAUSE_AFTER}-")
        assert len(state.requests) == 3
        store_entry, = restarted.store.list_artifacts(verify=True)
        assert store_entry.state is ArtifactState.VERIFIED
        assert not list(restarted.store.root.rglob("*.part"))
        artifact = request(restarted.port, "/v1/artifacts")[1]["artifacts"][0]
        assert artifact["split"]["entrypoint"] == NAMES[0]
        assert [part["content_id"] for part in artifact["split"]["files"]] == [
            sha256(data).hexdigest() for data in state.data[REV]
        ]
        assert artifact["split"]["package_content_id"] == finished["result"]["package_content_id"]
        assert not artifact["split"]["execution_available"]
        reused = poll(restarted, start(restarted))
        assert reused["status"] == "reused"
        assert reused["result"]["bytes_downloaded"] == 0 and len(state.requests) == 3


def test_progress_unknown_size_is_explicit(hub):
    hub.state.declarations[REV] = [{"path": "single.gguf", "type": "file"}]
    result = poll(hub, start(hub, {**ENTRY, "filename": "single.gguf"}))
    assert result["status"] == "blocked"
    assert result["progress"]["total_bytes"] is None
    assert result["progress"]["percent"] is None
    assert result["result"]["error_code"] == "MODEL_HUB_INSUFFICIENT_EVIDENCE"


def test_cancel_during_verification(hub, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    hash_file = Downloader._sha256_partial

    def pause(self, name, fd, *, checkpoint=None):
        if name.startswith(NAMES[0]) and checkpoint:
            entered.set()
            assert release.wait(3)
        return hash_file(self, name, fd, checkpoint=checkpoint)

    monkeypatch.setattr(Downloader, "_sha256_partial", pause)
    operation = start(hub)
    try:
        assert entered.wait(3)
        assert progress(hub, operation)["progress"]["phase"] == "verifying"
        status, _ = request(hub.port, operation + "/cancel", method="POST")
        assert status == 202
    finally:
        release.set()
    cancelled = poll(hub, operation)
    assert cancelled["status"] == "cancelled"
    assert cancelled["progress"]["verification"] == "interrupted"
    assert not hub.store.list_artifacts()
    assert len(list(hub.store.root.rglob("*.part"))) == 1


def test_cancel_after_registration_claim_loses_race(hub, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    publish = ModelStore.publish_staged

    def pause(self, key, directory, spec):
        entered.set()
        assert release.wait(3)
        return publish(self, key, directory, spec)

    monkeypatch.setattr(ModelStore, "publish_staged", pause)
    operation = start(hub)
    try:
        assert entered.wait(3)
        assert progress(hub, operation)["progress"]["registration"] == "in_progress"
        assert not hub.store.list_artifacts()
        code, refused = request(hub.port, operation + "/cancel", method="POST")
        assert code == 409 and refused["error_code"] == "MODEL_HUB_CANCEL_TOO_LATE"
    finally:
        release.set()
    assert poll(hub, operation)["status"] == "succeeded"
    assert len(hub.store.list_artifacts()) == 1


def test_partial_from_different_revision_is_never_appended(hub):
    state = hub.state
    state.pause = True
    state.release.clear()
    operation = start(hub)
    try:
        poll(hub, operation, lambda x: x["progress"]["transferred_bytes"] > len(state.data[REV][0]))
        assert request(hub.port, operation + "/cancel", method="POST")[0] == 202
    finally:
        state.release.set()
    assert poll(hub, operation)["status"] == "cancelled"
    state.pause = False
    result = poll(hub, start(hub, {**ENTRY, "revision": OTHER}))
    assert result["status"] == "succeeded"
    assert result["progress"]["reused_bytes"] == 0
    assert state.requests[-2:] == [(OTHER, name, None) for name in NAMES]


def test_invalid_remote_range_leaves_partial_and_no_manifest(hub):
    state = hub.state
    state.pause = True
    state.release.clear()
    operation = start(hub)
    try:
        poll(hub, operation, lambda x: x["progress"]["transferred_bytes"] > len(state.data[REV][0]))
        assert request(hub.port, operation + "/cancel", method="POST")[0] == 202
    finally:
        state.release.set()
    assert poll(hub, operation)["status"] == "cancelled"
    state.pause = False
    state.invalid_range = True
    failed = poll(hub, start(hub))
    assert failed["status"] == "failed"
    assert failed["result"]["error_code"] == "MODEL_HUB_RESUME_NOT_SUPPORTED"
    assert not hub.store.list_artifacts()
    staging, = hub.store.root.rglob("*.part")
    assert staging.stat().st_size == PAUSE_AFTER


@pytest.mark.parametrize("change", ["missing", "duplicate", "contradictory_count", "mixed_revision",
                                    "mixed_repo", "unknown_size"])
def test_invalid_split_declarations_are_rejected(hub, change):
    variant, = hub.discovery.inspect_revision(REPO, REV)
    first, second = variant.artifacts
    if change == "missing":
        files = (first,)
    elif change == "duplicate":
        files = (first, second, second)
    else:
        overrides = {
            "contradictory_count": {"filename": NAMES[1].replace("of-00002", "of-00003")},
            "mixed_revision": {"revision": OTHER},
            "mixed_repo": {"repository": "owner/other"},
            "unknown_size": {"declared_size": None},
        }
        files = (first, replace(second, **overrides[change]))
    with pytest.raises(DiscoveredSelectionError):
        select_gguf_files((replace(variant, artifacts=files),), filename=NAMES[0], revision=REV)


@pytest.mark.parametrize("kind,value", [("wrong_index", 0), ("wrong_count", 3), ("wrong_tensors", 4)])
def test_inconsistent_gguf_headers_fail_before_registration(hub, kind, value):
    if kind == "wrong_index":
        hub.state.data[REV][1] = fragment(value)
    elif kind == "wrong_count":
        hub.state.data[REV][1] = fragment(1, count=value)
    else:
        hub.state.data[REV][1] = fragment(1, tensors=value)
    result = poll(hub, start(hub))
    assert result["status"] == "failed"
    assert result["result"]["error_code"] == "MODEL_HUB_INVALID_GGUF_SPLIT"
    assert not hub.store.list_artifacts()


def test_checksum_mismatch_never_registers_a_fragment(hub):
    hub.state.declarations[REV] = [
        {"path": name, "size": len(data), "lfs": {"oid": sha256(data).hexdigest() if index == 0 else "0" * 64}}
        for index, (name, data) in enumerate(zip(NAMES, hub.state.data[REV]))
    ]
    result = poll(hub, start(hub))
    assert result["status"] == "failed"
    assert result["result"]["error_code"] == "MODEL_HUB_CHECKSUM_MISMATCH"
    assert result["progress"]["verification"] == "failed"
    assert not hub.store.list_artifacts()


def test_aggregate_disk_space_is_checked(hub):
    hub.state.space = len(hub.state.data[REV][0])
    code, plan = post(hub, "/plan")
    assert code == 200 and plan["plan"]["reason"] == "insufficient_space"
    result = poll(hub, start(hub))
    assert result["result"]["error_code"] == "MODEL_HUB_INSUFFICIENT_SPACE"
    assert not hub.state.requests


def test_missing_post_registration_fragment_is_unusable(hub, capsys):
    result = poll(hub, start(hub))
    assert result["status"] == "succeeded"
    entry, = hub.store.list_artifacts(verify=True)
    artifact = entry.artifact
    assert main.validate_command(artifact.model_id, store=hub.store, as_json=True) == 0
    assert json.loads(capsys.readouterr().out)["payload"]["checks"]["integrity"] == "passed"
    (entry.manifest_path.parent / NAMES[1]).unlink()
    assert hub.store.list_artifacts()[0].state is ArtifactState.NOT_DOWNLOADED
    assert hub.store.list_artifacts(verify=True)[0].state is ArtifactState.NOT_DOWNLOADED
    with pytest.raises(ArtifactPreflightError, match="Split GGUF execution"):
        ArtifactExecutionPreflight(hub.store).validate(artifact)


def test_regression_progress_controller_registration_order():
    control = AcquisitionControl()
    control.declare(80, 1)
    control.transfer("model.gguf", reused=10)
    control.received(20)
    assert control.snapshot()["percent"] == 37.5
    control.verifying()
    control.verified_file()
    control.begin_registration()
    assert not control.request_cancel()
    assert control.finish("succeeded") == "succeeded"


def test_staged_file_without_declared_checksum_restarts_from_zero(hub):
    state = hub.state
    state.declarations[REV] = [
        {"path": NAMES[0], "size": len(state.data[REV][0])},
        {"path": NAMES[1], "size": len(state.data[REV][1]), "lfs": {"oid": sha256(state.data[REV][1]).hexdigest()}},
    ]
    state.pause = True
    state.release.clear()
    operation = start(hub)
    try:
        poll(hub, operation, lambda x: x["progress"]["transferred_bytes"] > len(state.data[REV][0]))
        assert request(hub.port, operation + "/cancel", method="POST")[0] == 202
    finally:
        state.release.set()
    assert poll(hub, operation)["status"] == "cancelled"
    state.pause = False
    result = poll(hub, start(hub))
    assert result["status"] == "succeeded" and result["result"]["source_checksum"] == "unknown"
    assert result["progress"]["reused_bytes"] == PAUSE_AFTER
    assert state.requests[-2:] == [(REV, NAMES[0], None), (REV, NAMES[1], f"bytes={PAUSE_AFTER}-")]


def test_split_header_checks_cancellation_while_skipping_array_values(tmp_path):
    def text(value):
        return struct.pack("<Q", len(value)) + value

    sample = fragment(0)
    array = text(b"tokenizer.fixture_array") + struct.pack("<IIQ", 9, 8, 8) + text(b"token") * 8
    path = tmp_path / NAMES[0]
    path.write_bytes(sample[:16] + struct.pack("<Q", 5) + array + sample[24:])
    assert read_split_metadata(path) == (0, 2, 2)
    calls = 0

    def checkpoint():
        nonlocal calls
        calls += 1
        if calls == 4:
            raise AcquisitionCancelled()

    with pytest.raises(AcquisitionCancelled):
        read_split_metadata(path, checkpoint=checkpoint)
