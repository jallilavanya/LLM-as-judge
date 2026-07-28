"""Tests for bias detection and mitigation."""

import pytest

from src.bias import (
    BiasMitigator,
    _flip_winner,
    _same_model_family,
    normalize_length,
    pad_to_length,
)
from src.config import Settings
from src.judge import Judge, MockLLMClient
from src.schemas import CaseEvaluationResult, JudgeOutput, RubricScores, CriterionScore, TestCase, Winner


def _make_result(case_id: str, score: float, winner: Winner | None = None) -> CaseEvaluationResult:
    cs = CriterionScore(score=score, reason="R", evidence="E")
    rubric = RubricScores(
        correctness=cs, faithfulness=cs, completeness=cs,
        instruction_following=cs, tone=cs, safety=cs,
    )
    output = JudgeOutput(
        rubric=rubric,
        overall_score=score,
        confidence=0.8,
        winner=winner,
        overall_rationale="Test",
    )
    return CaseEvaluationResult(
        case_id=case_id,
        judge_output=output,
        raw_response="test response text",
    )


@pytest.fixture
def bias_mitigator():
    settings = Settings(openai_api_key="")
    judge = Judge(settings=settings, client=MockLLMClient())
    return BiasMitigator(judge, settings)


class TestFlipWinner:
    def test_flip_a_to_b(self):
        assert _flip_winner(Winner.A) == Winner.B

    def test_flip_b_to_a(self):
        assert _flip_winner(Winner.B) == Winner.A

    def test_flip_tie_stays(self):
        assert _flip_winner(Winner.TIE) == Winner.TIE


class TestModelFamily:
    def test_same_gpt_family(self):
        assert _same_model_family("gpt-4o", "gpt-4o-mini")

    def test_different_families(self):
        assert not _same_model_family("gpt-4o", "claude-3-haiku")


class TestLengthNormalization:
    def test_normalize_long_text(self):
        text = "word " * 200
        result = normalize_length(text)
        assert len(result.split()) <= 100

    def test_pad_short_text(self):
        result = pad_to_length("short", 50)
        assert len(result) >= 50


class TestBiasMitigator:
    def test_self_enhancement_same_family(self, bias_mitigator):
        bias_mitigator.settings.judge_model = "gpt-4o-mini"
        bias_mitigator.settings.generator_model = "gpt-4o"
        assert bias_mitigator.check_self_enhancement()

    def test_verbosity_analysis(self, bias_mitigator):
        cases = [
            TestCase(id="1", input="Q", model_output="short"),
            TestCase(id="2", input="Q", model_output="a much longer response with many words"),
        ]
        results = [_make_result("1", 7.0), _make_result("2", 9.0)]
        metrics = bias_mitigator.analyze_verbosity_bias(cases, results)
        assert "verbosity_correlation" in metrics

    def test_score_clustering(self, bias_mitigator):
        results = [_make_result(f"tc_{i}", 7.0 + i * 0.5) for i in range(5)]
        clustering = bias_mitigator.analyze_score_clustering(results)
        assert "score_clustering_entropy" in clustering
        assert "score_distribution" in clustering

    def test_penalize_verbosity(self, bias_mitigator):
        result = _make_result("1", 9.0)
        result = result.model_copy(update={"raw_response": "x" * 2000})
        penalized = bias_mitigator.penalize_verbosity(result)
        assert penalized.judge_output.overall_score <= 9.0

    @pytest.mark.asyncio
    async def test_pairwise_with_flip(self, bias_mitigator):
        case = TestCase(
            id="pw_1",
            input="Compare",
            model_output="Answer A",
            model_output_b="Answer B",
        )
        result, metrics = await bias_mitigator.pairwise_with_flip(case)
        assert result.case_id == "pw_1"
        assert "position_flip_rate" in metrics
