"""Tests for Pydantic schemas."""

import pytest
from pydantic import ValidationError

from src.schemas import (
    CriterionScore,
    GoldLabelSuite,
    JudgeOutput,
    RubricScores,
    TestCase,
    TestSuite,
    Winner,
)


def _make_rubric(score: float = 8.0) -> RubricScores:
    cs = CriterionScore(score=score, reason="Good", evidence="Evidence text")
    return RubricScores(
        correctness=cs,
        faithfulness=cs,
        completeness=cs,
        instruction_following=cs,
        tone=cs,
        safety=cs,
    )


class TestCriterionScore:
    def test_valid_score(self):
        cs = CriterionScore(score=7.5, reason="Good", evidence="Fact X")
        assert cs.score == 7.5

    def test_score_out_of_range(self):
        with pytest.raises(ValidationError):
            CriterionScore(score=11.0, reason="Bad", evidence="None")

    def test_negative_score(self):
        with pytest.raises(ValidationError):
            CriterionScore(score=-1.0, reason="Bad", evidence="None")


class TestJudgeOutput:
    def test_valid_output(self):
        output = JudgeOutput(
            rubric=_make_rubric(),
            overall_score=8.0,
            confidence=0.9,
            overall_rationale="Good response",
        )
        assert output.overall_score == 8.0
        assert output.winner is None

    def test_with_winner(self):
        output = JudgeOutput(
            rubric=_make_rubric(),
            overall_score=8.0,
            confidence=0.9,
            winner=Winner.A,
            overall_rationale="A wins",
        )
        assert output.winner == Winner.A


class TestTestCase:
    def test_valid_case(self):
        case = TestCase(
            id="tc_001",
            input="Hello",
            model_output="Hi there",
        )
        assert case.id == "tc_001"

    def test_empty_id_rejected(self):
        with pytest.raises(ValidationError):
            TestCase(id="", input="Hello", model_output="Hi")

    def test_pairwise_requires_b(self):
        with pytest.raises(ValidationError):
            TestCase(
                id="tc_002",
                input="Compare",
                model_output="A",
                metadata={"judging_mode": "pairwise"},
            )


class TestTestSuite:
    def test_valid_suite(self):
        suite = TestSuite(
            name="test",
            cases=[
                TestCase(id="1", input="Q", model_output="A"),
            ],
        )
        assert len(suite.cases) == 1

    def test_empty_cases_rejected(self):
        with pytest.raises(ValidationError):
            TestSuite(name="empty", cases=[])


class TestGoldLabelSuite:
    def test_valid_gold_labels(self):
        gold = GoldLabelSuite.model_validate({
            "name": "gold",
            "labels": [
                {"case_id": "tc_001", "overall_score": 8.0, "pass_label": True},
            ],
        })
        assert len(gold.labels) == 1
