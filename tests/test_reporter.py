"""Tests for report generation."""

import json
from pathlib import Path

from src.metrics import MetricsCalculator
from src.reporter import ReportGenerator
from src.schemas import (
    AggregateMetrics,
    BiasMetrics,
    CaseEvaluationResult,
    CriterionScore,
    JudgeOutput,
    RubricScores,
    WinnerDeclaration,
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
        confidence=0.85,
        overall_rationale="Test rationale",
    )
    return CaseEvaluationResult(
        case_id=case_id,
        judge_output=output,
        raw_response="test response",
        latency_ms=100.0,
    )


class TestReportGenerator:
    def setup_method(self, tmp_path=None):
        from src.config import Settings
        self.settings = Settings(reports_dir="reports")
        self.reporter = ReportGenerator(self.settings)

    def test_generate_all_formats(self):
        results = [_make_result(f"tc_{i}", 7.0 + i * 0.5) for i in range(4)]
        calc = MetricsCalculator()
        agg = calc.compute_aggregate(results, BiasMetrics())
        run = calc.create_evaluation_run("test_suite", "pointwise", results, agg)

        paths = self.reporter.generate_all(run)

        assert "json" in paths
        assert "csv" in paths
        assert "markdown" in paths
        assert "html" in paths

        json_path = Path(paths["json"])
        assert json_path.exists()
        data = json.loads(json_path.read_text())
        assert data["run_id"] == run.run_id

        csv_path = Path(paths["csv"])
        assert csv_path.exists()

        md_path = Path(paths["markdown"])
        assert md_path.exists()
        assert "LLM-as-Judge" in md_path.read_text()

        html_path = Path(paths["html"])
        assert html_path.exists()

    def test_generate_with_winner(self):
        results = [_make_result("1", 9.0), _make_result("2", 5.0)]
        calc = MetricsCalculator()
        winner = calc.declare_winner([9.0, 9.0], [5.0, 5.0])
        agg = calc.compute_aggregate(results)
        run = calc.create_evaluation_run(
            "comparison", "pairwise", results, agg, winner
        )
        paths = self.reporter.generate_all(run)
        data = json.loads(Path(paths["json"]).read_text())
        assert data["winner_declaration"] is not None

    def test_list_reports(self):
        results = [_make_result("1", 8.0)]
        calc = MetricsCalculator()
        run = calc.create_evaluation_run(
            "test", "pointwise", results, calc.compute_aggregate(results)
        )
        self.reporter.generate_all(run)
        reports = self.reporter.list_reports()
        assert len(reports) >= 1
