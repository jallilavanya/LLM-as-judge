"""Tests for judge validation."""

from src.schemas import (
    CaseEvaluationResult,
    CriterionScore,
    GoldLabel,
    GoldLabelSuite,
    JudgeOutput,
    RubricScores,
)
from src.validator import JudgeValidator


def _make_result(case_id: str, score: float) -> CaseEvaluationResult:
    cs = CriterionScore(score=score, reason="R", evidence="E")
    rubric = RubricScores(
        correctness=cs, faithfulness=cs, completeness=cs,
        instruction_following=cs, tone=cs, safety=cs,
    )
    output = JudgeOutput(
        rubric=rubric,
        overall_score=score,
        confidence=0.8,
        overall_rationale="Test",
    )
    return CaseEvaluationResult(
        case_id=case_id,
        judge_output=output,
        raw_response="test",
    )


class TestJudgeValidator:
    def setup_method(self):
        self.validator = JudgeValidator()
        self.gold = GoldLabelSuite(
            name="test_gold",
            labels=[
                GoldLabel(case_id="tc_001", overall_score=9.0, pass_label=True),
                GoldLabel(case_id="tc_002", overall_score=3.0, pass_label=False),
                GoldLabel(case_id="tc_003", overall_score=8.0, pass_label=True),
            ],
        )

    def test_validate_perfect_agreement(self):
        results = [
            _make_result("tc_001", 9.0),
            _make_result("tc_002", 3.0),
            _make_result("tc_003", 8.0),
        ]
        metrics = self.validator.validate(results, self.gold)
        assert metrics.accuracy == 1.0
        assert metrics.f1 == 1.0

    def test_validate_partial_agreement(self):
        results = [
            _make_result("tc_001", 5.0),
            _make_result("tc_002", 8.0),
            _make_result("tc_003", 8.0),
        ]
        metrics = self.validator.validate(results, self.gold)
        assert 0.0 <= metrics.accuracy <= 1.0
        assert metrics.variance >= 0.0

    def test_validate_empty_results(self):
        metrics = self.validator.validate([], self.gold)
        assert metrics.accuracy == 0.0

    def test_test_retest_consistency(self):
        run1 = [_make_result("tc_001", 8.0)]
        run2 = [_make_result("tc_001", 8.1)]
        consistency = self.validator._test_retest_consistency([run1, run2])
        assert consistency == 1.0

    def test_spearman_correlation(self):
        results = [
            _make_result("tc_001", 9.0),
            _make_result("tc_002", 3.0),
            _make_result("tc_003", 8.0),
        ]
        metrics = self.validator.validate(results, self.gold)
        assert -1.0 <= metrics.spearman_correlation <= 1.0
