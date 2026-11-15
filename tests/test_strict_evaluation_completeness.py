"""Admission requires the evaluator's complete, unambiguous check set."""

from __future__ import annotations

from dataclasses import replace
import unittest

from castlearq.compatibility_domain import (
    CheckStatus,
    CompatibilityStatus,
)
from castlearq.evaluation_pipeline import StrictEvaluation
from castlearq.evaluation_policy import (
    DecisionVerdict,
    EvaluationOrigin,
    decide,
)
from tests.evaluation_fixtures import strict_evaluation


class StrictEvaluationCompletenessTests(unittest.TestCase):
    def test_complete_all_passes_is_authorizable(self) -> None:
        decision = decide(strict_evaluation())
        self.assertIs(decision.verdict, DecisionVerdict.ALLOW)

    def test_only_import_identity_unknown_is_tolerated_and_preserved(self) -> None:
        evaluation = strict_evaluation(
            check_overrides={"artifact-model identity": CheckStatus.UNKNOWN}
        )
        decision = decide(evaluation, origin=EvaluationOrigin.LOCAL_IMPORT)
        self.assertIs(decision.verdict, DecisionVerdict.ALLOW)
        self.assertIs(
            decision.evaluation.result.checks[0].status, CheckStatus.UNKNOWN
        )
        self.assertIs(
            decision.evaluation.result.status,
            CompatibilityStatus.INSUFFICIENT_EVIDENCE,
        )

    def test_missing_identity_check_escalates_instead_of_treating_absence_as_pass(self) -> None:
        evaluation = strict_evaluation(
            check_overrides={"artifact-model identity": CheckStatus.UNKNOWN}
        )
        incomplete = replace(
            evaluation,
            result=replace(
                evaluation.result,
                checks=tuple(
                    check for check in evaluation.result.checks
                    if check.name != "artifact-model identity"
                ),
            ),
        )
        decision = decide(incomplete, origin=EvaluationOrigin.LOCAL_IMPORT)
        self.assertIs(decision.verdict, DecisionVerdict.ESCALATE)

    def test_duplicate_check_escalates(self) -> None:
        evaluation = strict_evaluation()
        duplicate = replace(
            evaluation,
            result=replace(
                evaluation.result,
                checks=(*evaluation.result.checks, evaluation.result.checks[0]),
            ),
        )
        self.assertIs(decide(duplicate).verdict, DecisionVerdict.ESCALATE)

    def test_extra_check_escalates(self) -> None:
        evaluation = strict_evaluation(
            check_overrides={"artifact-model identity": CheckStatus.UNKNOWN}
        )
        extra = replace(
            evaluation,
            result=replace(
                evaluation.result,
                checks=(
                    *evaluation.result.checks,
                    replace(
                        evaluation.result.checks[0],
                        name="unrecognized check",
                        status=CheckStatus.UNKNOWN,
                    ),
                ),
            ),
        )
        self.assertIs(
            decide(extra, origin=EvaluationOrigin.LOCAL_IMPORT).verdict,
            DecisionVerdict.ESCALATE,
        )

    def test_required_capability_check_is_conditional_and_mandatory(self) -> None:
        complete = strict_evaluation(required_capabilities=("vision",))
        self.assertIn(
            "model capability: vision",
            {check.name for check in complete.result.checks},
        )
        self.assertIs(decide(complete).verdict, DecisionVerdict.ALLOW)
        missing = replace(
            complete,
            result=replace(
                complete.result,
                checks=tuple(
                    check for check in complete.result.checks
                    if check.name != "model capability: vision"
                ),
            ),
        )
        self.assertIs(decide(missing).verdict, DecisionVerdict.ESCALATE)

    def test_failed_check_keeps_deny_precedence_even_when_another_check_is_missing(self) -> None:
        evaluation = strict_evaluation(
            check_overrides={"artifact format support": CheckStatus.FAILED}
        )
        incomplete = replace(
            evaluation,
            result=replace(
                evaluation.result,
                checks=tuple(
                    check for check in evaluation.result.checks
                    if check.name != "artifact-model identity"
                ),
            ),
        )
        self.assertIs(decide(incomplete).verdict, DecisionVerdict.DENY)

    def test_non_strict_synthetic_object_escalates(self) -> None:
        evaluation = strict_evaluation()
        synthetic = replace(evaluation, result=evaluation.result)
        # A valid StrictEvaluation remains valid; a duck-typed wrapper does not.
        self.assertIs(decide(synthetic).verdict, DecisionVerdict.ALLOW)
        self.assertIs(
            decide(type("Synthetic", (), {
                "projection": evaluation.projection,
                "result": evaluation.result,
            })()).verdict,
            DecisionVerdict.ESCALATE,
        )


if __name__ == "__main__":
    unittest.main()
