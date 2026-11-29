"""Regression coverage for immutable EvaluationAdmission provenance."""

from __future__ import annotations

import copy
from dataclasses import replace
import unittest

from castlearq.admission import EvaluationAdmission, _AdmissionProvenance
from castlearq.compatibility_domain import CheckStatus
from castlearq.evaluate_compatibility import to_admission
from castlearq.evaluation_admission import apply_policy_to_admission
from castlearq.execution_preparation import (
    AdmissionDeniedError,
    require_evaluation_admission,
)
from tests.evaluation_fixtures import evaluated_result


class AdmissionProvenanceIntegrityTests(unittest.TestCase):
    def _compatible(self):
        return to_admission(evaluated_result("model-compatible"))

    def _insufficient(self):
        return to_admission(
            evaluated_result(
                "model-unknown",
                check_overrides={
                    "artifact-model identity": CheckStatus.UNKNOWN,
                },
            )
        )

    def _denied(self):
        return to_admission(
            evaluated_result(
                "model-denied",
                check_overrides={"artifact format support": CheckStatus.FAILED},
            )
        )

    def _assert_gate_rejects(self, admission):
        with self.assertRaises(AdmissionDeniedError):
            require_evaluation_admission(admission)

    def test_issued_admission_and_supported_copy_aliases_are_accepted(self):
        admission = self._compatible()
        require_evaluation_admission(admission)
        self.assertIs(copy.copy(admission), admission)
        self.assertIs(copy.deepcopy(admission), admission)
        require_evaluation_admission(copy.copy(admission))
        require_evaluation_admission(copy.deepcopy(admission))

    def test_dataclasses_replace_copy_is_unissued_and_rejected(self):
        admission = self._compatible()
        replaced_copy = replace(admission)
        self.assertIsNot(replaced_copy, admission)
        self._assert_gate_rejects(replaced_copy)

    def test_original_insufficient_and_denied_admissions_are_rejected(self):
        self._assert_gate_rejects(self._insufficient())
        self._assert_gate_rejects(self._denied())

    def test_exact_previous_snapshot_bypass_is_rejected(self):
        insufficient = self._insufficient()
        self.assertEqual(insufficient.verdict, "insufficient_evidence")
        # The provenance field is init=False, so replace cannot transfer it.
        with self.assertRaisesRegex((TypeError, ValueError), r"_admission_provenance.*init=False"):
            replace(
                insufficient,
                verdict="compatible",
                _admission_provenance=self._compatible()._admission_provenance,
            )
        self._assert_gate_rejects(replace(insufficient, verdict="compatible"))

    def test_denied_cannot_be_elevated(self):
        denied = self._denied()
        self.assertEqual(denied.verdict, "blocked")
        self._assert_gate_rejects(replace(denied, verdict="compatible"))

    def test_verdict_only_modification_is_rejected(self):
        admission = self._compatible()
        self._assert_gate_rejects(replace(admission, verdict="blocked"))
        object.__setattr__(admission, "verdict", "blocked")
        self._assert_gate_rejects(admission)

    def test_status_only_modification_is_rejected(self):
        admission = self._compatible()
        self._assert_gate_rejects(replace(admission, status="blocked"))
        object.__setattr__(admission, "status", "blocked")
        self._assert_gate_rejects(admission)

    def test_status_and_verdict_modified_together_are_rejected(self):
        blocked = apply_policy_to_admission(None).admission
        self.assertEqual((blocked.status, blocked.verdict), ("blocked", None))
        self._assert_gate_rejects(
            replace(blocked, status="evaluated", verdict="compatible")
        )
        object.__setattr__(blocked, "status", "evaluated")
        object.__setattr__(blocked, "verdict", "compatible")
        self._assert_gate_rejects(blocked)

    def test_provenance_substitution_is_rejected(self):
        insufficient = self._insufficient()
        denied = self._denied()
        substituted = replace(insufficient, verdict="compatible")
        # Exercise the real gate against a transferred seal even if a caller
        # bypasses the dataclass API with low-level Python mutation.
        object.__setattr__(substituted, "_admission_provenance", denied._admission_provenance)
        self._assert_gate_rejects(substituted)

    def test_compatible_seal_cannot_transfer_to_another_compatible_admission(self):
        source = self._compatible()
        recipient = replace(self._compatible())
        object.__setattr__(recipient, "_admission_provenance", source._admission_provenance)
        self._assert_gate_rejects(recipient)

    def test_compatible_seal_cannot_transfer_to_different_status(self):
        source = self._compatible()
        recipient = apply_policy_to_admission(None).admission
        object.__setattr__(recipient, "_admission_provenance", source._admission_provenance)
        self._assert_gate_rejects(recipient)

    def test_seal_cannot_transfer_with_status_or_verdict_auxiliary_fields(self):
        source = self._compatible()
        recipient = self._insufficient()
        with self.assertRaisesRegex((TypeError, ValueError), r"_admission_provenance.*init=False"):
            replace(
                recipient,
                verdict="compatible",
                _admission_provenance=source._admission_provenance,
            )
        unissued = replace(recipient, verdict="compatible")
        object.__setattr__(unissued, "_admission_provenance", source._admission_provenance)
        self._assert_gate_rejects(unissued)

    def test_manual_admission_without_provenance_is_rejected(self):
        self._assert_gate_rejects(
            EvaluationAdmission("evaluated", "compatible")
        )
        compatible = self._compatible()
        with self.assertRaises(TypeError):
            EvaluationAdmission(
                "evaluated",
                "compatible",
                _admission_provenance=compatible._admission_provenance,
            )

    def test_provenance_cannot_be_manually_constructed_without_issuer(self):
        admission = self._compatible()
        with self.assertRaises(TypeError):
            _AdmissionProvenance(
                "evaluated", "compatible", admission=admission
            )
        with self.assertRaises(ValueError):
            _AdmissionProvenance(
                "evaluated",
                "compatible",
                admission=admission,
                _issuer=object(),
            )


if __name__ == "__main__":
    unittest.main()
