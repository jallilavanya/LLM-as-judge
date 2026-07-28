"""Tests for judge module."""

import pytest

from src.config import JudgingMode, Settings
from src.judge import Judge, MockLLMClient, create_llm_client, estimate_cost
from src.schemas import TestCase


@pytest.fixture
def test_case():
    return TestCase(
        id="tc_test",
        input="What is the capital of France?",
        model_output="Paris",
        expected_output="Paris",
    )


@pytest.fixture
def judge():
    settings = Settings(
        openai_api_key="",
        llm_provider="openai",
    )
    return Judge(settings=settings, client=MockLLMClient())


class TestMockLLMClient:
    @pytest.mark.asyncio
    async def test_mock_returns_json(self):
        client = MockLLMClient()
        response = await client.complete("Evaluate this")
        assert "overall_score" in response.content
        assert response.latency_ms > 0


class TestJudge:
    @pytest.mark.asyncio
    async def test_evaluate_pointwise(self, judge, test_case):
        result = await judge.evaluate(test_case, JudgingMode.POINTWISE)
        assert result.case_id == "tc_test"
        assert result.judge_output.overall_score > 0
        assert result.judge_output.rubric.correctness.score > 0

    @pytest.mark.asyncio
    async def test_evaluate_pairwise(self, judge, test_case):
        case = test_case.model_copy(update={"model_output_b": "London"})
        result = await judge.evaluate(case, JudgingMode.PAIRWISE)
        assert result.judge_output.winner is not None

    @pytest.mark.asyncio
    async def test_evaluate_suite(self, judge, test_case):
        results = await judge.evaluate_suite([test_case, test_case])
        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_evaluate_logs_metadata(self, judge, test_case):
        result = await judge.evaluate(test_case)
        assert result.token_usage is not None
        assert result.latency_ms >= 0


class TestEstimateCost:
    def test_known_model(self):
        cost = estimate_cost("gpt-4o-mini", 1000, 500)
        assert cost > 0

    def test_unknown_model_uses_default(self):
        cost = estimate_cost("unknown-model", 1000, 500)
        assert cost > 0


class TestCreateLLMClient:
    def test_no_api_key_returns_mock(self):
        settings = Settings(openai_api_key="")
        client = create_llm_client(settings)
        assert isinstance(client, MockLLMClient)

    def test_placeholder_key_returns_mock(self):
        settings = Settings(openai_api_key="your_openai_api_key_here")
        client = create_llm_client(settings)
        assert isinstance(client, MockLLMClient)
