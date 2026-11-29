# Copyright 2026 Nicolas Bruna
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""B9.10: application of EvaluationPolicy to the admission seam.

Adapts an ``EvaluateModelCompatibilityResult`` into an ``EvaluationAdmission``
by applying the operational policy (:func:`castlearq.evaluation_policy.decide`).
The final admission is minted directly from that decision; no provisional
admission projection makes a competing policy decision.

Diagnostics of policy (``policy_id``, ``reasons``, ``evaluation``) remain
separate from ``EvaluationAdmission`` in :class:`PolicyDiagnostics`.  They are
never incorporated into the admission container nor into the HTTP rejection
body.

Purity: this module imports neither the CLI (``main``) nor the HTTP layer
(``api``) nor the execution use case (``execute_model``).  ``evaluation_policy``
and ``evaluate_compatibility`` do not import this module, so there are no
import cycles.
"""

from __future__ import annotations

from dataclasses import dataclass

from .admission import EvaluationAdmission, _issue_evaluation_admission
from .evaluation_policy import (
    DecisionVerdict,
    EvaluationOrigin,
    EvaluationPolicyConfig,
    PolicyReason,
    decide,
)
from .evaluate_compatibility import (
    EvaluateModelCompatibilityResult,
)
from .evaluation_pipeline import StrictEvaluation


@dataclass(frozen=True)
class PolicyDiagnostics:
    """Diagnostics of the policy decision, kept separate from admission.

    ``policy_id``, ``reasons`` and ``evaluation`` are not part of
    ``EvaluationAdmission`` and must never be incorporated into the admission
    container or into the HTTP rejection body.
    """

    policy_id: str
    reasons: tuple[PolicyReason, ...]
    evaluation: StrictEvaluation


@dataclass(frozen=True)
class PolicyAdmissionOutcome:
    """Result of applying the policy to one compatibility result."""

    admission: EvaluationAdmission
    policy_diagnostics: PolicyDiagnostics | None = None


def apply_policy_to_admission(
    result: EvaluateModelCompatibilityResult | None,
    policy: EvaluationPolicyConfig | None = None,
) -> PolicyAdmissionOutcome:
    """Apply policy once, then mint the final admission from that decision.

    ``decide()`` is only invoked when the result carries a real evaluation:
    ``result is not None``, ``result.status == "evaluated"`` and
    ``result.evaluation is not None``. Blocked or unevaluated results keep
    a fail-closed admission and are never
    rehabilitated by the policy.

    No provisional admission verdict is computed before policy. This keeps
    UNKNOWN handling and the final admission decision in one authority.

    Decision mapping:

    - ``ALLOW`` -> ``compatible_with_conditions`` when
      ``evaluation.result.conditions`` is non-empty, else ``compatible``.
    - ``DENY`` -> ``blocked``.
    - ``ESCALATE`` -> ``insufficient_evidence``.
    """
    # Fail-closed: no real evaluation -> no policy decision.
    if result is None:
        return PolicyAdmissionOutcome(
            admission=_mint_admission("blocked", None),
            policy_diagnostics=None,
        )

    status = getattr(result, "status", None)
    if status != "evaluated":
        return PolicyAdmissionOutcome(
            admission=_mint_admission(str(status or "blocked"), None),
            policy_diagnostics=None,
        )

    evaluation = getattr(result, "evaluation", None)
    if evaluation is None:
        return PolicyAdmissionOutcome(
            admission=_mint_admission("evaluated", None),
            policy_diagnostics=None,
        )

    origin = getattr(result, "origin", EvaluationOrigin.CATALOG)
    if not isinstance(origin, EvaluationOrigin):
        # An invalid/missing origin cannot request the local-import tolerance.
        origin = EvaluationOrigin.CATALOG
    decision = decide(evaluation, policy, origin=origin)

    if decision.verdict is DecisionVerdict.ALLOW:
        has_conditions = bool(decision.evaluation.result.conditions)
        final_verdict = (
            "compatible_with_conditions" if has_conditions else "compatible"
        )
    elif decision.verdict is DecisionVerdict.DENY:
        final_verdict = "blocked"
    else:  # DecisionVerdict.ESCALATE
        final_verdict = "insufficient_evidence"

    admission = _mint_admission(
        "evaluated", final_verdict, content_id=getattr(result, "artifact", None) and result.artifact.content_id
    )

    diagnostics = PolicyDiagnostics(
        policy_id=decision.policy_id,
        reasons=decision.reasons,
        evaluation=decision.evaluation,
    )
    return PolicyAdmissionOutcome(
        admission=admission,
        policy_diagnostics=diagnostics,
    )


def _mint_admission(
    status: str, verdict: str | None, content_id: str | None = None
) -> EvaluationAdmission:
    """Mint an admission with the internal evaluation-flow provenance.

    ``content_id`` binds the admission to the concrete evaluated content.
    """
    return _issue_evaluation_admission(status, verdict, content_id=content_id)
