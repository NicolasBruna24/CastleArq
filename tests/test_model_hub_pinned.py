"""Exact selection through public discovery, acquisition, and local admission."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from castlearq import main
from castlearq.acquisition_service import AcquisitionError, AcquisitionStatus, ModelAcquisitionService
from castlearq.catalog_query_service import ModelCatalogQueryService
from castlearq.downloads import Downloader, DownloadPlanner
from castlearq.hardware import MemoryInfo
from castlearq.model_store import ModelStore
from castlearq.models import ArtifactState
from castlearq.sources.huggingface_discovery import HuggingFaceDiscoveryProvider
from tests.test_b967_imported_execution_flow import MODEL
from tests.test_downloader import Response, resume_response


REPOSITORY = "owner/model-gguf"
REVISION = "a" * 40
NEW_REVISION = "b" * 40
FILENAME = "model-Q4_K_M.gguf"
CHECKSUM = hashlib.sha256(MODEL).hexdigest()
API = "https://huggingface.co/api"
MODELS = f"{API}/models"
REPO_API = f"{MODELS}/{REPOSITORY}"


@pytest.fixture
def hub(tmp_path):
    """Use real Core boundaries with controlled public metadata and bytes."""
    store = ModelStore(tmp_path / "store")
    metadata = {
        "sha": REVISION,
        "cardData": {"license": "apache-2.0"},
        "gguf": {"architecture": "qwen2"},
    }
    file = {"path": FILENAME, "type": "file", "size": len(MODEL), "lfs": {"oid": CHECKSUM}}
    requests = []

    def transport(url, timeout):
        requests.append(url)
        if url == REPO_API:
            value = metadata
        elif url == f"{REPO_API}/revision/{REVISION}":
            value = dict(metadata, sha=REVISION)
        elif url == f"{REPO_API}/tree/{REVISION}?recursive=true":
            value = [file, dict(file, path="another-Q4_K_M.gguf")]
        elif url == f"{MODELS}?limit=1&full=true&search=small":
            return json.dumps([{"id": REPOSITORY}]).encode(), {
                "Link": f'<{MODELS}?cursor=next>; rel="next"'
            }
        elif url == f"{MODELS}?cursor=next":
            value = [{"id": "owner/second"}]
        else:
            raise AssertionError(f"Unexpected metadata request: {url}")
        return json.dumps(value).encode(), {}

    provider = HuggingFaceDiscoveryProvider(transport=transport)
    opener = Mock(side_effect=lambda url, timeout: Response([MODEL]))
    planner = DownloadPlanner(store, lambda path: 1024)
    service = ModelAcquisitionService(
        provider, lambda repository: "model-id", lambda model_id: ("huggingface", REPOSITORY),
        planner, Downloader(store, opener=opener), store,
    )
    return SimpleNamespace(
        store=store, metadata=metadata, file=file, provider=provider, service=service,
        requests=requests, opener=opener,
    )


def acquire(hub):
    return hub.service.acquire_pinned(
        "model-id", repository=REPOSITORY, filename=FILENAME, revision=REVISION,
    )


def test_paginated_search_uses_provider_cursor(hub):
    query = ModelCatalogQueryService(hub.provider)
    first = query.query("small", limit=1)
    assert [hit.repository for hit in first.candidates] == [REPOSITORY]
    assert first.next_cursor
    second = query.query("small", limit=1, cursor=first.next_cursor)
    assert [hit.repository for hit in second.candidates] == ["owner/second"]
    assert second.next_cursor is None


def test_inspection_then_pinned_download_survives_main_moving(hub, monkeypatch, capsys):
    monkeypatch.setattr(main, "detect_hardware", lambda: SimpleNamespace(memory=MemoryInfo(4096)))
    assert main.inspect_command(REPOSITORY, filename=FILENAME, discovery=hub.provider, as_json=True) == 0
    selected = json.loads(capsys.readouterr().out)["payload"]
    assert selected["filename"] == FILENAME
    assert selected["license"]["value"] == "apache-2.0"
    assert selected["revision"]["value"] == REVISION
    assert selected["required_disk_bytes"]["value"] == len(MODEL)
    assert selected["compatibility_estimate"]["weights_screen"] == "weights_fit"

    hub.metadata["sha"] = NEW_REVISION
    outcome = acquire(hub)
    assert hub.requests.count(REPO_API) == 1
    assert f"{REPO_API}/revision/{REVISION}" in hub.requests
    hub.opener.assert_called_once_with(
        f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{FILENAME}", 30.0
    )
    assert outcome.status is AcquisitionStatus.READY
    assert outcome.verified
    assert outcome.content_id == CHECKSUM
    stored, = hub.store.list_artifacts(verify=True)
    assert stored.state is ArtifactState.VERIFIED
    assert stored.artifact.revision == REVISION
    assert stored.artifact.content_id == stored.artifact.sha256 == CHECKSUM
    assert stored.artifact.provenance_addressed
    assert stored.artifact.download_url.endswith(f"/resolve/{REVISION}/{FILENAME}")
    assert stored.artifact.artifact_id == outcome.artifact_id
    assert stored.manifest_path.parent.name == outcome.artifact_id

    reused = acquire(hub)
    assert reused.status is AcquisitionStatus.ALREADY_DOWNLOADED
    assert reused.content_id == CHECKSUM
    assert reused.bytes_downloaded == 0
    assert hub.opener.call_count == 1


def test_insufficient_metadata_and_unknown_license(hub, capsys):
    hub.metadata.pop("cardData")
    hub.metadata.pop("sha")
    hub.file.pop("size")
    hub.file.pop("lfs")
    provider = HuggingFaceDiscoveryProvider(transport=lambda url, timeout: (
        json.dumps(hub.metadata if url == REPO_API else [hub.file]).encode(), {}
    ))
    assert main.inspect_command(REPOSITORY, filename=FILENAME, discovery=provider, as_json=True) == 0
    selected = json.loads(capsys.readouterr().out)["payload"]
    for key in ("revision", "license", "declared_sha256", "required_disk_bytes"):
        assert selected[key]["status"] == "unknown"
    assert selected["compatibility_estimate"]["status"] == "insufficient_evidence"
    assert selected["compatibility_estimate"]["weights_screen"] == "insufficient_evidence"


def test_download_without_declared_checksum_reports_local_identity_only(hub):
    hub.file.pop("lfs")
    outcome = acquire(hub)
    assert outcome.status is AcquisitionStatus.READY
    assert not outcome.verified
    manifest = json.loads(hub.store.list_artifacts()[0].manifest_path.read_text())
    assert manifest["content_id"] == CHECKSUM
    assert manifest["sha256"] is None


@pytest.mark.parametrize("filename", ["missing.gguf", "model-00001-of-00002.gguf"])
def test_selection_refusal_never_downloads(hub, filename):
    if "-of-" in filename:
        hub.file["path"] = filename
    with pytest.raises(AcquisitionError, match="matches|single-file"):
        hub.service.acquire_pinned(
            "model-id", repository=REPOSITORY, filename=filename, revision=REVISION,
        )
    hub.opener.assert_not_called()


def test_insufficient_space_blocks_before_transfer(hub):
    hub.service.planner.disk_usage_provider = lambda path: len(MODEL) - 1
    result = acquire(hub)
    assert result.status is AcquisitionStatus.BLOCKED
    assert result.reasons == ("Insufficient available disk space",)
    hub.opener.assert_not_called()
    assert not hub.store.list_artifacts()


def test_checksum_mismatch_leaves_no_usable_artifact(hub):
    hub.file["lfs"]["oid"] = "0" * 64
    result = acquire(hub)
    assert result.failure_status == "checksum_mismatch"
    assert not hub.store.list_artifacts()
    assert len(list(hub.store.root.rglob("*.part"))) == 1
    assert not list(hub.store.root.rglob("*.gguf"))


def test_initial_short_transfer_is_never_registered(hub):
    hub.opener.return_value = Response([MODEL[:10]])
    hub.opener.side_effect = None
    result = acquire(hub)
    assert result.failure_status == "size_mismatch"
    assert not hub.store.list_artifacts()
    assert not list(hub.store.root.rglob("*.gguf"))


def test_existing_partial_is_invisible_until_verified_resume(hub):
    hub.file["lfs"]["oid"] = "0" * 64
    assert acquire(hub).failure_status == "checksum_mismatch"
    partial, = hub.store.root.rglob("*.part")
    partial.write_bytes(MODEL[:10])
    assert not hub.store.list_artifacts()
    hub.file["lfs"]["oid"] = CHECKSUM
    hub.opener.side_effect = lambda url, timeout, headers: resume_response(
        [MODEL[10:]], 10, len(MODEL) - 1, len(MODEL)
    )
    result = acquire(hub)
    assert result.status is AcquisitionStatus.READY
    assert hub.opener.call_args.args[2] == {"Range": "bytes=10-"}
    assert not partial.exists()


def test_pinned_file_cannot_execute_without_admission(hub, monkeypatch, capsys):
    assert acquire(hub).succeeded
    compose = main.compose_execute_model_dependencies
    dependencies = compose(model_store=hub.store)
    runner = Mock()
    dependencies = replace(dependencies, runner=runner)
    monkeypatch.setattr(main, "compose_execute_model_dependencies", lambda **kwargs: dependencies)
    assert main.execute_command(
        "model-id", "Reply with OK.", backend="CPU", model_store=hub.store
    ) == 1
    assert "denied" in capsys.readouterr().err.lower()
    assert not runner.mock_calls
