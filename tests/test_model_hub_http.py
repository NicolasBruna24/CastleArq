"""Native Model Hub requests over loopback with controlled upstream fixtures."""

from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from unittest.mock import patch

import pytest

import castlearq.evaluate_compatibility as evaluation
from castlearq import api, main, model_hub_http
from castlearq.application_wiring import compose_acquisition_service, compose_catalog_query_service
from castlearq.downloads import Downloader, DownloadPlanner
from castlearq.model_store import ModelStore
from castlearq.models import ArtifactState
from castlearq.runtimes import PromptInputMode, RuntimeCapability
from castlearq.sources.huggingface_discovery import HuggingFaceDiscoveryProvider
from castlearq.sources.huggingface_transport import HuggingFaceRedirects
from tests.test_b967_imported_execution_flow import MODEL


PREFIX = "/v1/model-hub"
REPOSITORY = "owner/model-gguf"
REVISION = "a" * 40
OTHER_REVISION = "b" * 40
FILENAME = "model-Q4_K_M.gguf"
CHECKSUM = sha256(MODEL).hexdigest()
SELECTED = {"repository": REPOSITORY, "filename": FILENAME, "revision": REVISION}
PIN = f"/{REPOSITORY}/resolve/{REVISION}/{FILENAME}"
REMOTE = "/api/models/" + REPOSITORY


@contextmanager
def listener(server):
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.03})
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@contextmanager
def controlled_hub(root: Path):
    """Real Core and upstream HTTP listeners. Only their outbound wiring is substituted."""
    state = SimpleNamespace(
        size=len(MODEL), checksum=CHECKSUM, license="apache-2.0", main=REVISION, meta=[],
        transfers=[], space=4096, release=threading.Event(), started=threading.Event(),
    )
    state.release.set()
    store = ModelStore(root / "models")

    class FixtureServer(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            headers = {}
            if url.path == PIN:
                state.transfers.append(self.path)
                state.started.set()
                if not state.release.wait(timeout=8):
                    self.send_error(503)
                    return
                raw = MODEL
            else:
                state.meta.append(self.path)
                if url.path == "/api/models":
                    second = url.query == "cursor=fixture-next"
                    payload = [{"id": "owner/second" if second else REPOSITORY, "tags": ["gguf"]}]
                    if not second:
                        headers["Link"] = '<https://huggingface.co/api/models?cursor=fixture-next>; rel="next"'
                elif url.path in (REMOTE, f"{REMOTE}/revision/{REVISION}"):
                    payload = {
                        "sha": state.main if url.path == REMOTE else REVISION,
                        "author": "owner", "gguf": {"architecture": "qwen2"},
                        "cardData": {"license": state.license},
                    }
                elif url.path in (f"{REMOTE}/tree/{REVISION}", f"{REMOTE}/tree/{OTHER_REVISION}"):
                    payload = [{"type": "file", "path": FILENAME, "size": state.size}]
                    if state.checksum is not None:
                        payload[0]["lfs"] = {"oid": state.checksum}
                else:
                    self.send_error(404)
                    return
                raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_):
            pass

    with listener(ThreadingHTTPServer(("127.0.0.1", 0), FixtureServer)) as upstream:
        def fixture_request(url, timeout, headers=None):
            target = urlsplit(url)
            assert target.scheme == "https" and target.netloc == "huggingface.co"
            path = target.path + ("?" + target.query if target.query else "")
            request = Request(f"http://127.0.0.1:{upstream}{path}", headers=headers or {})
            return urlopen(request, timeout=timeout)

        def remote_metadata(url, timeout):
            with fixture_request(url, timeout) as response:
                return response.read(), dict(response.headers)

        provider = HuggingFaceDiscoveryProvider(transport=remote_metadata)

        def acquisition(*, model_store):
            return compose_acquisition_service(
                model_store=model_store, discovery_provider=provider,
                planner_factory=lambda: DownloadPlanner(model_store, lambda _: state.space),
                downloader_factory=lambda store: Downloader(store, opener=fixture_request),
            )

        cap = RuntimeCapability(
            name="llama.cpp CLI", executable_path="/fixture/runtime-never-launched",
            version="controlled", supported_formats=("GGUF",), supported_backends=("CPU",),
            prompt_input_modes=(PromptInputMode.ARGUMENT,), supports_one_shot=True,
            available=True, compatibility_names=("llama.cpp",),
        )
        with (
            patch.object(model_hub_http, "compose_catalog_query_service",
                         lambda: compose_catalog_query_service(discovery_provider=provider)),
            patch.object(model_hub_http, "compose_acquisition_service", acquisition),
            patch.object(evaluation, "detect_llama_capability", lambda: cap),
            patch.object(evaluation, "_observe_gguf_load", side_effect=AssertionError("No loads")),
            patch("castlearq.application_wiring.production_capability_provider", lambda: cap),
            patch.object(api, "execute_model", side_effect=AssertionError("No executions")) as execute,
            listener(api.build_server(model_store=store)) as port,
        ):
            try:
                yield SimpleNamespace(port=port, store=store, state=state, execute=execute)
            finally:
                state.release.set()


@pytest.fixture
def http_hub(tmp_path, monkeypatch):
    for name in ("IDENTITY_REGISTRY", "ACQUISITION_BINDINGS", "ADMITTED_MODELS"):
        monkeypatch.setenv(f"CASTLEARQ_{name}_ROOT", str(tmp_path / name))
    with controlled_hub(tmp_path) as hub:
        yield hub


def request(port, path, *, method="GET", body=None, headers=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    headers = dict(headers or {})
    if body is not None:
        headers.setdefault("Content-Type", "application/json")
        if not isinstance(body, str):
            body = json.dumps(body)
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, json.load(response)
    finally:
        connection.close()


def post(hub, suffix, selection=SELECTED, **options):
    return request(hub.port, PREFIX + suffix, method="POST", body=selection, **options)


def terminal(port, path):
    for _ in range(100):
        http_status, record = request(port, path)
        assert http_status == 200
        if record["status"] != "running":
            return record
        time.sleep(0.02)
    pytest.fail("Acquisition did not reach a terminal state")


def test_complete_http_journey(http_hub, tmp_path):
    hub = http_hub
    status, first = request(hub.port, PREFIX + "/search?query=gguf&limit=1")
    assert status == 200 and first["candidates"][0]["repository"] == REPOSITORY
    search = urlencode({"query": "gguf", "limit": 1, "cursor": first["next_cursor"]})
    status, second = request(hub.port, PREFIX + "/search?" + search)
    assert status == 200 and second["candidates"][0]["repository"] == "owner/second"
    assert second["next_cursor"] is None
    inspect = urlencode({"repository": REPOSITORY, "filename": FILENAME})
    status, inspected = request(hub.port, PREFIX + "/repository?" + inspect)
    assert status == 200
    selection = inspected["selection"]
    assert inspected["variants"][0]["artifacts"][0]["filename"] == FILENAME
    assert selection["revision"]["value"] == REVISION
    assert selection["license"]["value"] == "apache-2.0"
    assert selection["declared_sha256"]["value"] == CHECKSUM

    hub.state.main = OTHER_REVISION
    status, planned = post(hub, "/plan")
    assert status == 200 and planned["plan"]["status"] == "ready"
    assert planned["selection"]["revision"]["value"] == REVISION
    assert planned["plan"]["required_disk_bytes"] == len(MODEL)
    assert not hub.store.root.exists()
    assert not (tmp_path / "IDENTITY_REGISTRY").exists()

    status, started = post(hub, "/acquisitions")
    assert status == 202
    acquired = terminal(hub.port, started["status_path"])
    assert acquired["status"] == "succeeded"
    result = acquired["result"]
    assert result["source_checksum"] == "verified" and result["content_id"] == CHECKSUM
    assert result["selection"]["revision"]["value"] == REVISION
    assert hub.state.transfers == [PIN]
    assert hub.state.meta.count(REMOTE) == 1

    status, inventory = request(hub.port, "/v1/artifacts")
    assert status == 200 and len(inventory["artifacts"]) == 1
    entry = inventory["artifacts"][0]
    assert entry["artifact_id"] == result["artifact_id"] and entry["content_id"] == CHECKSUM
    assert hub.store.list_artifacts(verify=True)[0].state is ArtifactState.VERIFIED

    status, repeated = post(hub, "/acquisitions")
    assert status == 202 and repeated["operation_id"] != started["operation_id"]
    reused = terminal(hub.port, repeated["status_path"])
    assert reused["status"] == "reused" and reused["result"]["bytes_downloaded"] == 0
    assert hub.state.transfers == [PIN]

    status, refused = request(hub.port, "/v1/run", method="POST", body={
        "model_id": entry["model_id"], "artifact_id": entry["artifact_id"],
        "content_id": CHECKSUM, "backend": "CPU", "prompt": "Controlled admission check.",
        "max_tokens": 4,
    })
    assert status == 422 and "denied" in refused["error"].lower()
    hub.execute.assert_not_called()


def test_incomplete_metadata_is_explicit(http_hub):
    hub = http_hub
    hub.state.license = None
    hub.state.checksum = None
    hub.state.size = None
    status, result = post(hub, "/plan")
    assert status == 200 and result["plan"]["status"] == "unknown"
    selection = result["selection"]
    for name in ("license", "declared_sha256", "required_disk_bytes"):
        assert selection[name]["status"] == "unknown"
    assert selection["compatibility_estimate"]["status"] == "insufficient_evidence"
    status, started = post(hub, "/acquisitions")
    assert status == 202
    record = terminal(hub.port, started["status_path"])
    assert record["status"] == "blocked"
    assert record["result"]["error_code"] == "MODEL_HUB_INSUFFICIENT_EVIDENCE"
    assert not hub.state.transfers


@pytest.mark.parametrize("problem,reason", [
    ("space", "MODEL_HUB_INSUFFICIENT_SPACE"), ("checksum", "MODEL_HUB_CHECKSUM_MISMATCH"),
])
def test_blocked_or_failed_operation_has_no_usable_entry(http_hub, problem, reason):
    hub = http_hub
    if problem == "space":
        hub.state.space = 0
        status, result = post(hub, "/plan")
        assert status == 200 and result["plan"]["reason"] == "insufficient_space"
    else:
        hub.state.checksum = "f" * 64
    status, started = post(hub, "/acquisitions")
    assert status == 202
    record = terminal(hub.port, started["status_path"])
    assert record["status"] == ("blocked" if problem == "space" else "failed")
    assert record["result"]["error_code"] == reason
    assert hub.store.list_artifacts() == []


@pytest.mark.parametrize("overrides", [
    {"revision": "main"}, {"revision": 12}, {"repository": "https://untrusted.invalid/model"},
    {"repository": "owner/../model"}, {"filename": "../model.gguf"},
    {"filename": "%2e%2e%2fmodel.gguf"}, {"filename": "/model.gguf"},
    {"filename": "C:\\model.gguf"}, {"filename": "file\x00.gguf"},
    {"provider": "other"}, {"url": "http://127.0.0.1:99/model.gguf"},
    {"headers": {"Authorization": "private-test-marker"}},
])
def test_invalid_selection_never_reaches_upstream(http_hub, overrides):
    status, result = post(http_hub, "/acquisitions", {**SELECTED, **overrides})
    assert status == 400 and result["error_code"] == "REQUEST_INVALID"
    assert "private-test-marker" not in json.dumps(result)
    assert not http_hub.state.meta and not http_hub.state.transfers


def test_protocol_and_local_origin_guards(http_hub, capsys):
    hub = http_hub
    for headers in ({"Host": "untrusted.example"}, {"Origin": "https://untrusted.example"}):
        status, result = post(hub, "/acquisitions", headers=headers)
        assert status == 403 and result["error_code"] == "MODEL_HUB_FORBIDDEN"
    assert post(hub, "/plan", headers={"Content-Type": "text/plain"})[0] == 415
    assert post(hub, "/plan", "x" * 4097)[0] == 413
    assert post(hub, "/plan", '{"revision":"main","revision":"duplicated"}')[0] == 400
    status, result = request(hub.port, PREFIX + "/search?query=gguf&query=sensitive_marker")
    assert status == 400
    assert "sensitive_marker" not in json.dumps(result)
    assert "sensitive_marker" not in capsys.readouterr().err
    assert request(hub.port, PREFIX + "/acquisitions/" + "0" * 32)[0] == 404


def test_duplicate_concurrent_start_joins_active_acquisition(http_hub):
    hub = http_hub
    hub.state.release.clear()
    try:
        status, first = post(hub, "/acquisitions")
        assert status == 202 and hub.state.started.wait(timeout=3)
        status, duplicate = post(hub, "/acquisitions")
        assert status == 202 and duplicate["operation_id"] == first["operation_id"]
        status, conflict = post(hub, "/acquisitions", {**SELECTED, "revision": OTHER_REVISION})
        assert status == 409 and conflict["error_code"] == "MODEL_HUB_BUSY"
        assert request(hub.port, PREFIX + "/search?query=gguf")[0] == 200
        status, inventory = request(hub.port, "/v1/artifacts")
        assert status == 200 and not inventory["artifacts"]
    finally:
        hub.state.release.set()
    assert terminal(hub.port, first["status_path"])["status"] == "succeeded"
    assert hub.state.transfers == [PIN]


@pytest.mark.parametrize("destination", [
    "http://huggingface.co" + PIN, "https://127.0.0.1/file",
    "https://huggingface.co.evil.example/file", "https://user:password@huggingface.co" + PIN,
    "https://huggingface.co:444" + PIN, "https://huggingface.co" + PIN.replace(REVISION, "main"),
    "https://[::1]/file",
])
def test_each_download_redirect_checks_destination(destination):
    original = Request("https://huggingface.co" + PIN)
    policy = HuggingFaceRedirects(download_path=PIN)
    with pytest.raises(URLError, match="destination refused"):
        policy.redirect_request(original, None, 302, "", {}, destination)


def test_download_redirect_allows_documented_storage_but_metadata_cannot_follow():
    original = Request("https://huggingface.co" + PIN)
    storage = "https://cas-bridge.xethub.hf.co/xet-bridge/fixture?signature=private"
    assert HuggingFaceRedirects(download_path=PIN).redirect_request(
        original, None, 302, "", {}, storage
    ).full_url == storage
    with pytest.raises(URLError):
        HuggingFaceRedirects(download_path=None).redirect_request(
            Request("https://huggingface.co/api/models"), None, 302, "", {}, storage
        )


def test_cli_consumes_same_selection_preview(http_hub, monkeypatch, capsys):
    hub = http_hub
    monkeypatch.setattr(main, "_compose_inspection_discovery",
                        lambda: model_hub_http.compose_catalog_query_service().discovery_provider)
    assert main.inspect_command(REPOSITORY, filename=FILENAME, as_json=True) == 0
    cli_selection = json.loads(capsys.readouterr().out)["payload"]
    status, http = request(hub.port, PREFIX + "/repository?" + urlencode({
        "repository": REPOSITORY, "filename": FILENAME,
    }))
    assert status == 200 and cli_selection == http["selection"]
