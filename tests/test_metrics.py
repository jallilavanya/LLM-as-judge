"""Tests for metrics computation."""

from src.metrics import MetricsCalculator
from src.schemas import (
    AggregateMetrics,
    BiasMetrics,
    CaseEvaluationResult,
    CriterionScore,
    JudgeOutput,
    RubricScores,
)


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


class TestMetricsCalculator:
    def setup_method(self):
        self.calc = MetricsCalculator()

    def test_aggregate_metrics(self):
        results = [_make_result(f"tc_{i}", 6.0 + i * 0.5) for i in range(5)]
        agg = self.calc.compute_aggregate(results)
        assert agg.total_cases == 5
        assert agg.mean_score > 0
        assert 0 <= agg.pass_rate <= 1

    def test_empty_results(self):
        agg = self.calc.compute_aggregate([])
        assert agg.total_cases == 0

    def test_declare_winner_clear_winner(self):
        scores_a = [9.0, 8.5, 9.5, 8.0, 9.0]
        scores_b = [5.0, 4.5, 5.5, 4.0, 5.0]
        winner = self.calc.declare_winner(scores_a, scores_b, "A", "B")
        assert winner.model_a_mean > winner.model_b_mean
        assert winner.winner in ("A", "B", "tie", "inconclusive")

    def test_declare_winner_empty(self):
        winner = self.calc.declare_winner([], [])
        assert winner.winner == "inconclusive"

    def test_criterion_averages(self):
        results = [_make_result("1", 8.0), _make_result("2", 6.0)]
        avgs = self.calc.compute_criterion_averages(results)
        assert "correctness" in avgs
        assert avgs["correctness"] == 7.0

    def test_create_evaluation_run(self):
        results = [_make_result("1", 8.0)]
        agg = AggregateMetrics(mean_score=8.0, total_cases=1)
        run = self.calc.create_evaluation_run("test", "pointwise", results, agg)
        assert run.run_id is not None
        assert run.suite_name == "test"

    def test_agreement_matrix(self):
        results_a = [_make_result(f"a_{i}", 8.0) for i in range(3)]
        results_b = [_make_result(f"b_{i}", 7.0) for i in range(3)]
        matrix = self.calc.compute_agreement_matrix(results_a, results_b)
        assert matrix.shape == (6, 6)
