# Copyright 2026 Nicolas Bruna
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Neutral admission type shared by execution services.

This module exists so that ``execute_model`` and ``run_service`` can both
depend on a common definition of ``EvaluationAdmission`` without either
module importing the other. The policy's private issuer binds an immutable
provenance seal to the exact admission instance. There is no registry or
cross-instance seal transfer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import weakref

_PROVENANCE_ISSUER: object = object()


@dataclass(frozen=True, slots=True, init=False)
class _AdmissionProvenance:
    """Per-instance immutable seal binding issuance to one admission.

    This is an in-process integrity marker, not a cryptographic boundary
    against arbitrary Python code.
    """

    status: str
    verdict: str | None
    content_id: str | None
    _admission_ref: weakref.ReferenceType[EvaluationAdmission]

    def __init__(
        self,
        status: str,
        verdict: str | None,
        *,
        admission: EvaluationAdmission,
        _issuer: object,
    ) -> None:
        if _issuer is not _PROVENANCE_ISSUER:
            raise ValueError("admission provenance can only be issued internally")
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "verdict", verdict)
        object.__setattr__(self, "content_id", admission.content_id)
        object.__setattr__(self, "_admission_ref", weakref.ref(admission))

    def belongs_to(self, admission: EvaluationAdmission) -> bool:
        """Whether this seal was issued for this exact admission instance."""
        return self._admission_ref() is admission


def _issue_evaluation_admission(
    status: str,
    verdict: str | None,
    content_id: str | None = None,
) -> EvaluationAdmission:
    """Create an admission and seal bound to that exact instance.

    ``content_id`` binds the admission to the concrete evaluated content.
    When not ``None``, the admission can only be reused for an artifact
    carrying the same ``content_id``.
    """
    admission = EvaluationAdmission(status=status, verdict=verdict)
    if content_id is not None:
        object.__setattr__(admission, "content_id", content_id)
    provenance = _AdmissionProvenance(
        status,
        verdict,
        admission=admission,
        _issuer=_PROVENANCE_ISSUER,
    )
    object.__setattr__(admission, "_admission_provenance", provenance)
    return admission


@dataclass(frozen=True)
class EvaluationAdmission:
    """Advisory evaluation signal: a summary copy, never the result object.

    ``status`` is the B9.15/B9.16 outcome (``"evaluated"`` or ``"blocked"``)
    and ``verdict`` the strict verdict name. Admission can deny execution; it
    can never authorize it on its own (B9.19 section 7).

    ``_admission_provenance`` is a per-instance immutable mark set by the
    evaluation policy. It binds provenance to this exact object and its
    status, verdict, and content identity. ``dataclasses.replace()`` creates a
    new, unissued object and is rejected. ``copy.copy()`` and ``copy.deepcopy()`` return
    this immutable instance itself, so supported copies retain authorization
    without transferring it. The field is not part of equality or repr.
    """

    status: str
    verdict: str | None = None
    content_id: str | None = field(
        default=None, init=False, repr=True, compare=True
    )
    _admission_provenance: _AdmissionProvenance | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __copy__(self) -> EvaluationAdmission:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> EvaluationAdmission:
        memo[id(self)] = self
        return self
