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

"""B9.10: evaluation policy boundary -- pure operational decisions.

Establishes the boundary between factual compatibility evaluation
(:class:`~castlearq.evaluation_pipeline.StrictEvaluation`) and operational
authorization (:class:`EvaluationDecision`).

The core architectural boundary is:
    Evaluation = "What does the available evidence say?"
    Policy     = "What operational decision should be made from that evidence?"

Ratified decisions:
- D-10.1: Default mapping:
    COMPATIBLE            -> ALLOW
    INCOMPATIBLE          -> DENY
    INSUFFICIENT_EVIDENCE -> ESCALATE
    CONFLICT              -> DENY
- D-10.2: Catalog models lack cryptographic hashes, causing
    "artifact-model identity" to evaluate to UNKNOWN. A policy configuration
    may explicitly declare ``allow_unknown_identity=True`` (waiver). The
    underlying evaluation check is NEVER modified (remains UNKNOWN); only the
    policy verdict yields ALLOW, recorded with reason ``WAIVER_IDENTITY_UNKNOWN``.
- D-10.3: Frozen configuration (:class:`EvaluationPolicyConfig`) + pure decision
    function (:func:`decide`), returning frozen :class:`EvaluationDecision`.
- D-10.4: ESCALATE is a terminal policy verdict. It performs no I/O, no retry,
    no user prompt, no override, and no execution.

Precedence:
    CONFLICT (DENY)
        > FAILED / INCOMPATIBLE (DENY)
        > UNKNOWN / INSUFFICIENT_EVIDENCE (ESCALATE, or ALLOW if explicitly waived)
        > COMPATIBLE (ALLOW)

Purity: zero I/O, zero subprocess, zero legacy imports, no mutation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from .compatibility_domain import CheckStatus, CompatibilityCheck, CompatibilityStatus

if TYPE_CHECKING:  # pragma: no cover
    from .evaluation_pipeline import StrictEvaluation


class DecisionVerdict(str, Enum):
    """Operational verdict emitted by an evaluation policy."""

    ALLOW = "allow"
    DENY = "deny"
    ESCALATE = "escalate"


class EvaluationOrigin(str, Enum):
    """Trusted origin of the artifact being evaluated.

    The application derives this from ``ResolvedModelArtifact``. It is not a
    caller-provided switch for relaxing policy.
    """

    CATALOG = "catalog"
    LOCAL_IMPORT = "local_import"


# Stable policy reason codes
REASON_COMPATIBLE_PASS = "COMPATIBLE_PASS"
REASON_UNSUPPORTED_CHECK = "UNSUPPORTED_CHECK"
REASON_INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
REASON_BLOCKED_BY_CONFLICT = "BLOCKED_BY_CONFLICT"
REASON_WAIVER_IDENTITY_UNKNOWN = "WAIVER_IDENTITY_UNKNOWN"
REASON_IMPORTED_IDENTITY_UNKNOWN = "IMPORTED_IDENTITY_UNKNOWN_TOLERATED"

#: Default name of the strict identity check in B9.3
IDENTITY_CHECK_NAME = "artifact-model identity"


@dataclass(frozen=True)
class PolicyReason:
    """Factual, immutable explanation for a policy verdict.

    Contains only declarative codes and messages; never runner instances,
    execution commands, or file system paths.
    """

    code: str
    message: str
    check_name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError("code must be a non-empty string")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("message must be a non-empty string")
        if self.check_name is not None and (
            not isinstance(self.check_name, str) or not self.check_name.strip()
        ):
            raise ValueError("check_name must be a non-empty string or None")


@dataclass(frozen=True)
class EvaluationPolicyConfig:
    """Frozen policy configuration governing the operational decision.

    Explicitly represents any policy toggles such as specific UNKNOWN waivers.
    """

    policy_id: str = "strict-v2-import-aware"
    allow_unknown_identity: bool = False
    allow_imported_identity_unknown: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError("policy_id must be a non-empty string")
        if not isinstance(self.allow_unknown_identity, bool):
            raise ValueError("allow_unknown_identity must be a bool")
        if not isinstance(self.allow_imported_identity_unknown, bool):
            raise ValueError("allow_imported_identity_unknown must be a bool")


@dataclass(frozen=True)
class EvaluationDecision:
    """Frozen operational decision derived strictly from a StrictEvaluation.

    Preserves the complete upstream ``evaluation`` verbatim with full
    traceability. Contains no execution targets, no legacy score, and no
    heuristic recommendations.
    """

    verdict: DecisionVerdict
    evaluation: "StrictEvaluation"
    reasons: tuple[PolicyReason, ...]
    policy_id: str
    origin: EvaluationOrigin = EvaluationOrigin.CATALOG

    def __post_init__(self) -> None:
        if not isinstance(self.verdict, DecisionVerdict):
            raise ValueError("verdict must be a DecisionVerdict")
        if not isinstance(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError("policy_id must be a non-empty string")
        if not isinstance(self.origin, EvaluationOrigin):
            raise ValueError("origin must be an EvaluationOrigin")
        if not isinstance(self.reasons, tuple):
            raise ValueError("reasons must be a tuple")
        for reason in self.reasons:
            if not isinstance(reason, PolicyReason):
                raise ValueError("reasons must contain PolicyReason instances only")


def decide(
    evaluation: "StrictEvaluation",
    policy: EvaluationPolicyConfig | None = None,
    *,
    origin: EvaluationOrigin = EvaluationOrigin.CATALOG,
) -> EvaluationDecision:
    """Apply an operational policy to a StrictEvaluation deterministically.

    Pure: does not mutate ``evaluation``, performs no I/O, and enforces
    deterministic precedence:
        1. CONFLICT in knowledge projection -> DENY (BLOCKED_BY_CONFLICT)
        2. Any check FAILED -> DENY (UNSUPPORTED_CHECK)
        3. Checks UNKNOWN:
           - A local import may tolerate identity UNKNOWN when it is the ONLY
             unknown and the contextual policy option is enabled.
           - Otherwise, the pre-existing explicit identity waiver applies only
             when it is the ONLY unknown.
           - All other UNKNOWN checks emit ESCALATE.
        4. All checks PASSED -> ALLOW (COMPATIBLE_PASS)
    """
    if policy is None:
        policy = EvaluationPolicyConfig()
    if not isinstance(origin, EvaluationOrigin):
        raise ValueError("origin must be an EvaluationOrigin")

    reasons: list[PolicyReason] = []

    # 1. CONFLICT check (highest precedence). A malformed non-empty conflict
    # collection is denied too; it must never be treated as no conflict.
    projection = getattr(evaluation, "projection", None)
    conflicts = getattr(projection, "conflicts", None)
    if isinstance(conflicts, (tuple, list)) and conflicts:
        reasons.append(
            PolicyReason(
                code=REASON_BLOCKED_BY_CONFLICT,
                message=(
                    f"Operational authorization denied: knowledge projection carries "
                    f"{len(conflicts)} conflicting assertion(s)."
                ),
            )
        )
        return EvaluationDecision(
            verdict=DecisionVerdict.DENY,
            evaluation=evaluation,
            reasons=tuple(reasons),
            policy_id=policy.policy_id,
            origin=origin,
        )

    strict_result = getattr(evaluation, "result", None)
    checks = getattr(strict_result, "checks", ())
    if not isinstance(checks, (tuple, list)):
        checks = ()
    # Read valid factual failures before completeness validation so an
    # incomplete result cannot mask a FAILED check.
    failed_checks = tuple(
        check
        for check in checks
        if isinstance(check, CompatibilityCheck)
        and check.status is CheckStatus.FAILED
    )

    # 2. FAILED checks -> DENY
    if failed_checks:
        for check in failed_checks:
            reasons.append(
                PolicyReason(
                    code=REASON_UNSUPPORTED_CHECK,
                    message=f"Check failed: {check.name} (observed: {check.observed!r}, expected: {check.expected!r})",
                    check_name=check.name,
                )
            )
        return EvaluationDecision(
            verdict=DecisionVerdict.DENY,
            evaluation=evaluation,
            reasons=tuple(reasons),
            policy_id=policy.policy_id,
            origin=origin,
        )

    # A complete, internally consistent strict result is required before any
    # UNKNOWN tolerance can be considered. Missing, duplicate, extra, or
    # contradictory checks escalate; absence never acts as a pass.
    from .evaluation_pipeline import has_complete_strict_checks

    if not has_complete_strict_checks(evaluation):
        reasons.append(
            PolicyReason(
                code=REASON_INSUFFICIENT_EVIDENCE,
                message=(
                    "The strict evaluation is incomplete or inconsistent; "
                    "its check set cannot authorize execution."
                ),
            )
        )
        return EvaluationDecision(
            verdict=DecisionVerdict.ESCALATE,
            evaluation=evaluation,
            reasons=tuple(reasons),
            policy_id=policy.policy_id,
            origin=origin,
        )

    unknown_checks = tuple(
        check for check in strict_result.checks
        if check.status is CheckStatus.UNKNOWN
    )
    strict_status = strict_result.status
    if strict_status == CompatibilityStatus.INCOMPATIBLE:
        reasons.append(
            PolicyReason(
                code=REASON_UNSUPPORTED_CHECK,
                message=(
                    "The strict evaluation is incompatible even though no "
                    "individual FAILED check was supplied."
                ),
            )
        )
        return EvaluationDecision(
            verdict=DecisionVerdict.DENY,
            evaluation=evaluation,
            reasons=tuple(reasons),
            policy_id=policy.policy_id,
            origin=origin,
        )

    # 3. UNKNOWN checks -> ESCALATE (or ALLOW if explicitly waived)
    if unknown_checks:
        # Check if ONLY the identity check is unknown and policy permits waiver
        identity_is_only_unknown = (
            len(unknown_checks) == 1
            and unknown_checks[0].name == IDENTITY_CHECK_NAME
        )
        imported_identity_tolerance = (
            origin is EvaluationOrigin.LOCAL_IMPORT
            and policy.allow_imported_identity_unknown
            and identity_is_only_unknown
        )
        general_identity_waiver = (
            policy.allow_unknown_identity and identity_is_only_unknown
        )
        if imported_identity_tolerance or general_identity_waiver:
            imported_rule = imported_identity_tolerance
            reasons.append(
                PolicyReason(
                    code=(
                        REASON_IMPORTED_IDENTITY_UNKNOWN
                        if imported_rule
                        else REASON_WAIVER_IDENTITY_UNKNOWN
                    ),
                    message=(
                        (
                            "Permitted local-import execution while check "
                            f"'{IDENTITY_CHECK_NAME}' remains UNKNOWN."
                            if imported_rule
                            else "Permitted execution under policy waiver for check "
                            f"'{IDENTITY_CHECK_NAME}' (observed: None). Evaluator "
                            "status remains UNKNOWN."
                        )
                    ),
                    check_name=IDENTITY_CHECK_NAME,
                )
            )
            return EvaluationDecision(
                verdict=DecisionVerdict.ALLOW,
                evaluation=evaluation,
                reasons=tuple(reasons),
                policy_id=policy.policy_id,
                origin=origin,
            )

        # Otherwise, insufficient evidence escalates
        for check in unknown_checks:
            reasons.append(
                PolicyReason(
                    code=REASON_INSUFFICIENT_EVIDENCE,
                    message=f"Check has insufficient evidence (unknown): {check.name}",
                    check_name=check.name,
                )
            )
        return EvaluationDecision(
            verdict=DecisionVerdict.ESCALATE,
            evaluation=evaluation,
            reasons=tuple(reasons),
            policy_id=policy.policy_id,
            origin=origin,
        )

    if strict_status not in {
        CompatibilityStatus.COMPATIBLE,
        CompatibilityStatus.COMPATIBLE_WITH_CONDITIONS,
    }:
        reasons.append(
            PolicyReason(
                code=REASON_INSUFFICIENT_EVIDENCE,
                message=(
                    "The strict evaluation is not compatible and carries no "
                    "specific UNKNOWN check that policy can tolerate."
                ),
            )
        )
        return EvaluationDecision(
            verdict=DecisionVerdict.ESCALATE,
            evaluation=evaluation,
            reasons=tuple(reasons),
            policy_id=policy.policy_id,
            origin=origin,
        )

    # 4. All checks PASSED and COMPATIBLE -> ALLOW
    reasons.append(
        PolicyReason(
            code=REASON_COMPATIBLE_PASS,
            message="All compatibility checks passed with sufficient evidence.",
        )
    )
    return EvaluationDecision(
        verdict=DecisionVerdict.ALLOW,
        evaluation=evaluation,
        reasons=tuple(reasons),
        policy_id=policy.policy_id,
        origin=origin,
    )
