# Copyright 2026 Nicolas Bruna
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Línea C: contrato de POST /v1/chat/sessions con artifact_id y content_id.

Pruebas para verificar que la creación de sesiones de chat acepta selectores
de artefacto opcionales y los propaga para conservar la identidad inequívoca
del artefacto durante la sesión.
"""

from __future__ import annotations

import pytest

from castlearq.api import (
    ChatSessionRequestDTO,
    parse_chat_session_request,
)


def test_chat_session_request_dto_accepts_artifact_id_and_content_id():
    """El DTO de creación de sesión acepta artifact_id y content_id opcionales."""
    dto = ChatSessionRequestDTO(
        model_id="tinyllama-e2e",
        artifact_id="art-123",
        content_id="content-456",
    )
    assert dto.model_id == "tinyllama-e2e"
    assert dto.artifact_id == "art-123"
    assert dto.content_id == "content-456"


def test_chat_session_request_dto_without_selectors_preserves_compatibility():
    """Los clientes antiguos que no envían selectores siguen funcionando."""
    dto = ChatSessionRequestDTO(model_id="tinyllama-e2e")
    assert dto.artifact_id is None
    assert dto.content_id is None
    assert dto.device == "CPU"


def test_parse_chat_session_request_parses_selectors():
    """El parsing extrae artifact_id y content_id del cuerpo JSON."""
    payload = {
        "model_id": "tinyllama-e2e",
        "filename": "model.gguf",
        "device": "CPU",
        "artifact_id": "art-123",
        "content_id": "content-456",
    }
    request = parse_chat_session_request(payload)
    assert request.artifact_id == "art-123"
    assert request.content_id == "content-456"


def test_parse_chat_session_request_without_selectors():
    """Sin selectores, los campos son None (compatibilidad hacia atrás)."""
    payload = {"model_id": "tinyllama-e2e"}
    request = parse_chat_session_request(payload)
    assert request.artifact_id is None
    assert request.content_id is None


def test_parse_chat_session_request_rejects_empty_artifact_id():
    """artifact_id vacío es rechazado."""
    payload = {"model_id": "tinyllama-e2e", "artifact_id": ""}
    try:
        parse_chat_session_request(payload)
    except ValueError as error:
        assert "artifact_id" in str(error)
    else:
        raise AssertionError("expected ValueError for empty artifact_id")


def test_parse_chat_session_request_rejects_empty_content_id():
    """content_id vacío es rechazado."""
    payload = {"model_id": "tinyllama-e2e", "content_id": "   "}
    try:
        parse_chat_session_request(payload)
    except ValueError as error:
        assert "content_id" in str(error)
    else:
        raise AssertionError("expected ValueError for empty content_id")


def test_parse_chat_session_request_rejects_non_string_artifact_id():
    """artifact_id no string es rechazado."""
    payload = {"model_id": "tinyllama-e2e", "artifact_id": 123}
    try:
        parse_chat_session_request(payload)
    except ValueError as error:
        assert "artifact_id" in str(error)
    else:
        raise AssertionError("expected ValueError for non-string artifact_id")


def test_parse_chat_session_request_rejects_unknown_fields():
    """Campos desconocidos siguen siendo rechazados."""
    payload = {"model_id": "tinyllama-e2e", "unknown_field": "value"}
    try:
        parse_chat_session_request(payload)
    except ValueError as error:
        assert "unknown_field" in str(error)
    else:
        raise AssertionError("expected ValueError for unknown field")


def test_context_shape_is_optional_and_strict():
    payload = {"model_id": "demo", "mode": "observed_gguf", "device": "CPU", "content_id": "hash"}
    assert parse_chat_session_request(payload).context_size is None
    for value in (1024, 2048, 4096):
        assert parse_chat_session_request(payload | {"context_size": value}).context_size == value
    for invalid in (0, -1, None, True, False, 1.5, 2048.0, "1024", [1024]):
        with pytest.raises(ValueError, match="context_size"):
            parse_chat_session_request(payload | {"context_size": invalid})
    with pytest.raises(ValueError, match="context_size"):
        parse_chat_session_request({"model_id": "demo", "context_size": 1024})
