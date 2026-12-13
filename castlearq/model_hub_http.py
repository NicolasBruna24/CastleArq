# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0.

"""Native HTTP Model Hub adapter and its bounded acquisition lifecycle."""

from __future__ import annotations

import json
import re
import threading
import time
from urllib.parse import parse_qsl
from uuid import uuid4

from . import json_output
from .acquisition_resolution import AcquisitionBindingError
from .acquisition_service import AcquisitionError, AcquisitionErrorCategory, AcquisitionStatus
from .application_wiring import compose_acquisition_service, compose_catalog_query_service
from .catalog_query_service import CatalogQueryError, CatalogQueryErrorCategory
from .discovery import DiscoveryError, ModelCandidate
from .discovery_selection import DiscoveredSelectionError, _validate_selector_filename, available_gguf_splits
from .downloads.control import AcquisitionCancelled, AcquisitionControl
from .downloads.planner import DownloadPlanStatus
from .identity_admission import IdentityAdmissionError
from .model_hub import (
    ArtifactSelection, acquire_selected, artifact_metadata, preview_selection, select_preview,
)
from .sources.huggingface_discovery import _validate_repository

PREFIX = "/v1/model-hub"
_ACQUISITIONS = PREFIX + "/acquisitions"
_MAX_BODY = 4096
_MAX_QUERY = 12288
_RETAINED_RESULTS = 32
_SHA = re.compile(r"[0-9a-fA-F]{40}")
_OPERATION_ID = re.compile(r"[0-9a-f]{32}")
_FAILURES = {
    AcquisitionErrorCategory.DISCOVERY_FAILED: (502, "MODEL_HUB_UPSTREAM_FAILED", "Remote model metadata unavailable"),
    AcquisitionErrorCategory.SELECTION_FAILED: (422, "MODEL_HUB_SELECTION_FAILED", "Exact GGUF selection unavailable"),
    AcquisitionErrorCategory.MODEL_NOT_RESOLVABLE: (409, "MODEL_HUB_IDENTITY_CONFLICT", "Model identity or binding conflicts"),
    AcquisitionErrorCategory.IDENTITY_UNRESOLVED: (409, "MODEL_HUB_IDENTITY_CONFLICT", "Model identity or binding conflicts"),
    AcquisitionErrorCategory.PLANNING_FAILED: (422, "MODEL_HUB_PLAN_BLOCKED", "Selected artifact cannot be planned"),
    AcquisitionErrorCategory.PERSISTENCE_FAILED: (500, "MODEL_HUB_STORAGE_FAILED", "Artifact registration failed"),
}


class _RequestError(ValueError):
    pass


def _error(code: str, message: str) -> dict:
    return {"error_code": code, "error": message}


def _params(pairs, allowed) -> dict:
    result = {}
    for key, value in pairs:
        if key in result or key not in allowed:
            raise _RequestError("Unknown or repeated parameter")
        result[key] = value
    return result


def _repository(value: object) -> str:
    try:
        _validate_repository(value)
    except DiscoveryError as error:
        raise _RequestError("Expected a Hugging Face owner/name repository") from error
    return value


def _filename(value: object) -> str:
    try:
        filename = _validate_selector_filename(value)
        if (
            filename != value or len(filename.encode("utf-8")) > 250
            or not filename.lower().endswith(".gguf") or "%" in filename
        ):
            raise ValueError
    except (DiscoveredSelectionError, ValueError) as error:
        raise _RequestError("Expected an exact, single-component GGUF filename") from error
    return filename


def _revision(value: object) -> str:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise _RequestError("Expected a 40-character commit SHA")
    return value.lower()


def _selection(body: object) -> ArtifactSelection:
    if not isinstance(body, dict) or set(body) - {"provider", "repository", "filename", "revision"}:
        raise _RequestError("Expected provider, repository, filename and revision")
    if body.get("provider", "huggingface") != "huggingface":
        raise _RequestError("Only the Hugging Face provider is supported")
    return ArtifactSelection(
        _repository(body.get("repository")), _filename(body.get("filename")),
        _revision(body.get("revision")),
    )


def _request_payload(selection: ArtifactSelection) -> dict:
    return {
        "provider": "huggingface", "repository": selection.repository,
        "filename": selection.filename, "revision": selection.revision,
    }


def _candidate(candidate: ModelCandidate) -> dict:
    license_id = getattr(candidate, "declared_license", None)
    return {
        "provider": candidate.provider_id,
        "repository": candidate.repository,
        "display_name": candidate.display_name,
        "author": candidate.author,
        "description": candidate.description,
        "tags": list(candidate.tags),
        "declared_architecture": candidate.declared_architecture,
        "has_gguf": candidate.has_gguf,
        "license": (
            json_output.known(license_id) if license_id is not None
            else json_output.unknown("not_observed")
        ),
    }


def _operation_error(error: Exception) -> tuple[int, str, str]:
    if isinstance(error, AcquisitionError):
        return _FAILURES.get(error.category, (502, "MODEL_HUB_ACQUISITION_FAILED", "Acquisition failed"))
    if isinstance(error, (IdentityAdmissionError, AcquisitionBindingError)):
        return 409, "MODEL_HUB_IDENTITY_CONFLICT", "Model identity or binding conflicts"
    return 500, "MODEL_HUB_INTERNAL_ERROR", "Model Hub operation failed"


class ModelHubHTTP:
    def __init__(self, store) -> None:
        self._store = store
        self._queries = threading.BoundedSemaphore(4)
        self._lock = threading.Lock()
        self._active = None
        self._results: dict[str, dict] = {}
        self._closed = False

    def close(self) -> None:
        with self._lock:
            self._closed = True
            active = self._active
        if active is not None:
            active[3].request_cancel()
            active[2].join()

    def dispatch(self, handler, method: str, path: str, query: str) -> None:
        handler.close_connection = True
        try:
            status, payload = self._dispatch(handler, method, path, query)
        except _RequestError as error:
            status, payload = 400, _error("REQUEST_INVALID", str(error))
        except CatalogQueryError as error:
            if error.category is CatalogQueryErrorCategory.INVALID_CURSOR:
                status, payload = 400, _error("MODEL_HUB_INVALID_CURSOR", "Invalid search cursor")
            else:
                status, payload = 502, _error("MODEL_HUB_UPSTREAM_FAILED", "Remote model search unavailable")
        except DiscoveryError:
            status, payload = 502, _error("MODEL_HUB_UPSTREAM_FAILED", "Remote model metadata unavailable")
        except DiscoveredSelectionError:
            status, payload = 422, _error("MODEL_HUB_SELECTION_FAILED", "Exact GGUF selection unavailable")
        except Exception as error:
            status, code, message = _operation_error(error)
            payload = _error(code, message)
        if payload is not None:
            handler._send_json(status, payload)

    def _dispatch(self, handler, method, path, query) -> tuple[int, dict | None]:
        if len(query) > _MAX_QUERY:
            return 414, _error("REQUEST_INVALID", "Model Hub query is too large")
        if method == "POST" and path.startswith(_ACQUISITIONS + "/") and path.endswith("/cancel"):
            if (
                query or handler.headers.get_all("Transfer-Encoding")
                or handler.headers.get_all("Content-Length", []) not in ([], ["0"])
            ):
                raise _RequestError("Cancellation takes no query or request body")
            operation = path.removeprefix(_ACQUISITIONS + "/").removesuffix("/cancel")
            return self._cancel(operation)
        if method == "GET" and path.startswith(_ACQUISITIONS + "/"):
            if query:
                raise _RequestError("This operation takes no query parameters")
            return self._get_operation(path.removeprefix(_ACQUISITIONS + "/"))
        if method == "GET" and path in (PREFIX + "/search", PREFIX + "/repository"):
            if not self._queries.acquire(blocking=False):
                return 429, _error("MODEL_HUB_BUSY", "Too many active catalog requests")
            try:
                fields = self._query_parts(query)
                return 200, self._search(fields) if path.endswith("/search") else self._inspect(fields)
            finally:
                self._queries.release()
        if method == "POST" and path in (PREFIX + "/plan", _ACQUISITIONS):
            if query:
                raise _RequestError("This operation takes no query parameters")
            body = self._read_selection(handler)
            if body is None:
                return 0, None
            selection = _selection(body)
            if path == _ACQUISITIONS:
                return self._start(selection)
            if not self._queries.acquire(blocking=False):
                return 429, _error("MODEL_HUB_BUSY", "Too many active catalog requests")
            try:
                return 200, self._plan(selection)
            finally:
                self._queries.release()
        return 404, _error("ROUTE_NOT_FOUND", "not found")

    @staticmethod
    def _query_parts(query: str) -> list:
        try:
            return parse_qsl(query, keep_blank_values=True, max_num_fields=4,
                             strict_parsing=True, errors="strict")
        except ValueError as error:
            raise _RequestError("Invalid query parameters") from error

    @staticmethod
    def _read_selection(handler):
        if handler.headers.get_content_type() != "application/json":
            handler._send_json(415, _error("REQUEST_INVALID", "Content-Type must be application/json"))
            return None
        length = handler.headers.get("Content-Length", "")
        if re.fullmatch(r"[0-9]+", length) and (len(length) > 6 or int(length) > _MAX_BODY):
            handler._send_json(413, _error("REQUEST_INVALID", "Model Hub request body is too large"))
            return None
        raw = handler._read_body(deadline=time.monotonic() + 5)
        if raw is None:
            if not getattr(handler, "_body_error_sent", False):
                raise _RequestError("Request body is required")
            return None
        try:
            body = json.loads(raw.decode("utf-8"), object_pairs_hook=lambda pairs: _params(
                pairs, {"provider", "repository", "filename", "revision"}
            ))
        except _RequestError:
            raise
        except (ValueError, RecursionError) as error:
            raise _RequestError("Invalid JSON") from error
        if body is None:
            raise _RequestError("Expected a JSON object")
        return body

    @staticmethod
    def _search(fields: list) -> dict:
        params = _params(fields, {"query", "limit", "cursor"})
        query = params.get("query", "")
        cursor = params.get("cursor")
        limit = params.get("limit", "20")
        if not query.strip() or len(query) > 256 or any(ord(char) < 32 for char in query):
            raise _RequestError("Expected a search query of 1 to 256 characters")
        if not re.fullmatch(r"[0-9]{1,3}", limit) or not 1 <= int(limit) <= 100:
            raise _RequestError("Expected a limit between 1 and 100")
        if cursor is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,8192}", cursor):
            raise _RequestError("Invalid search cursor")
        result = compose_catalog_query_service().query(query, limit=int(limit), cursor=cursor)
        return {"candidates": [_candidate(item) for item in result.candidates], "next_cursor": result.next_cursor}

    @staticmethod
    def _inspect(fields: list) -> dict:
        params = _params(fields, {"repository", "filename", "revision"})
        repository = _repository(params.get("repository"))
        filename = _filename(params["filename"]) if "filename" in params else None
        revision = _revision(params["revision"]) if "revision" in params else None
        provider = compose_catalog_query_service().discovery_provider
        variants = provider.inspect_revision(repository, revision) if revision else provider.inspect(repository)
        result = {
            "provider": "huggingface", "repository": repository,
            "metadata": _candidate(variants[0].candidate) if variants else None,
            "variants": [
                {
                    "quantization": variant.declared_quantization,
                    "artifacts": [artifact_metadata(artifact) for artifact in variant.artifacts],
                }
                for variant in variants
            ],
        }
        splits = available_gguf_splits(variants)
        if splits:
            result["split_sets"] = [
                {
                    "entrypoint": parts[0].filename, "quantization": parts[0].declared_quantization,
                    "size_bytes": sum(part.declared_size for part in parts),
                    "files": [artifact_metadata(part) for part in parts],
                }
                for parts in splits
            ]
        if filename is not None:
            result["selection"] = preview_selection(*select_preview(variants, filename, revision=revision))
        return result

    def _plan(self, selection: ArtifactSelection) -> dict:
        service = compose_acquisition_service(model_store=self._store)
        plan, artifact, candidate = service.plan_pinned(
            repository=selection.repository, filename=selection.filename, revision=selection.revision,
        )
        insufficient_space = (
            plan.remaining_bytes is not None and plan.available_bytes is not None
            and plan.remaining_bytes > plan.available_bytes
        )
        reason = {
            DownloadPlanStatus.BLOCKED: "insufficient_space" if insufficient_space else "selection_blocked",
            DownloadPlanStatus.UNKNOWN: "insufficient_evidence",
        }.get(plan.status)
        return {
            "selection": preview_selection(artifact, candidate),
            "plan": {
                "status": plan.status.value, "reason": reason, "existing": plan.existing,
                "required_disk_bytes": plan.required_bytes, "available_disk_bytes": plan.available_bytes,
                "remaining_disk_bytes": 0 if plan.status is DownloadPlanStatus.ALREADY_DOWNLOADED else plan.remaining_bytes,
                "model_id": plan.artifact.model_id, "artifact_id": plan.artifact.artifact_id,
            },
        }

    def _start(self, selection: ArtifactSelection) -> tuple[int, dict]:
        with self._lock:
            if self._closed:
                return 503, _error("MODEL_HUB_UNAVAILABLE", "Model Hub is shutting down")
            if self._active is not None:
                operation, current_selection, _, control = self._active
                if current_selection == selection:
                    return 202, self._record_with_progress(self._results[operation], control)
                return 409, _error("MODEL_HUB_BUSY", "Another acquisition is active")
            if len(self._results) >= _RETAINED_RESULTS:
                del self._results[next(iter(self._results))]
            operation = uuid4().hex
            record = {
                "operation_id": operation, "status": "running",
                "status_path": f"{_ACQUISITIONS}/{operation}",
                "request": _request_payload(selection),
            }
            control = AcquisitionControl()
            worker = threading.Thread(target=self._run, args=(operation, selection, control))
            self._results[operation] = record
            self._active = operation, selection, worker, control
            try:
                worker.start()
            except RuntimeError:
                del self._results[operation]
                self._active = None
                return 503, _error("MODEL_HUB_UNAVAILABLE", "Cannot start acquisition")
            return 202, self._record_with_progress(record, control)

    @staticmethod
    def _record_with_progress(record: dict, control: AcquisitionControl) -> dict:
        progress = control.snapshot()
        return dict(record, progress=progress, status="cancelling" if progress["cancel_requested"] else "running")

    def _cancel(self, operation: str) -> tuple[int, dict]:
        if not _OPERATION_ID.fullmatch(operation):
            raise _RequestError("Invalid acquisition operation ID")
        with self._lock:
            record = self._results.get(operation)
            if record is None:
                return 404, _error("MODEL_HUB_OPERATION_NOT_FOUND", "Acquisition operation not found")
            if record["status"] == "cancelled":
                return 200, record
            if self._active is not None and self._active[0] == operation:
                control = self._active[3]
                if control.request_cancel():
                    return 202, self._record_with_progress(record, control)
            return 409, _error("MODEL_HUB_CANCEL_TOO_LATE", "Acquisition is registering or already finished")

    def _get_operation(self, operation: str) -> tuple[int, dict]:
        if not _OPERATION_ID.fullmatch(operation):
            raise _RequestError("Invalid acquisition operation ID")
        with self._lock:
            record = self._results.get(operation)
            if record is None:
                return 404, _error("MODEL_HUB_OPERATION_NOT_FOUND", "Acquisition operation not found")
            if self._active is not None and self._active[0] == operation:
                return 200, self._record_with_progress(record, self._active[3])
            return 200, record

    def _run(self, operation: str, selection: ArtifactSelection, control: AcquisitionControl) -> None:
        try:
            service = compose_acquisition_service(model_store=self._store)
            outcome = acquire_selected(service, selection, control=control)
            status = {
                AcquisitionStatus.ALREADY_DOWNLOADED: "reused",
                AcquisitionStatus.READY: "succeeded",
            }.get(outcome.status, outcome.status.value)
            result = {
                "model_id": outcome.model_id,
                "artifact_id": outcome.artifact_id,
                "content_id": outcome.content_id,
                "bytes_downloaded": outcome.bytes_downloaded,
                "integrity": "local_sha256_recorded" if outcome.content_id else "unverified",
                "source_checksum": (
                    "verified" if outcome.verified else "unknown" if outcome.succeeded else "unverified"
                ),
            }
            if outcome.selection is not None:
                result["selection"] = artifact_metadata(outcome.selection)
            if len(outcome.selected_files) > 1:
                result["files"] = [artifact_metadata(item) for item in outcome.selected_files]
                result["package_content_id"] = outcome.package_content_id
            if not outcome.succeeded:
                code = (outcome.failure_status or
                        ("insufficient_space" if outcome.reasons == ("Insufficient available disk space",)
                         else "plan_blocked"))
                result.update(_error("MODEL_HUB_" + code.upper(), "Acquisition could not be completed"))
        except AcquisitionCancelled:
            status, result = "cancelled", {}
        except Exception as error:
            _, code, message = _operation_error(error)
            status, result = "failed", _error(code, message)
        with self._lock:
            status = control.finish(status)
            if status == "cancelled":
                result = _error("MODEL_HUB_CANCELLED", "Acquisition was cancelled before registration")
            self._results[operation] = dict(
                self._results[operation], status=status, result=result, progress=control.snapshot(),
            )
            self._active = None
