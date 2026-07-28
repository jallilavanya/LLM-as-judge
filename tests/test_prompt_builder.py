"""Tests for prompt builder."""

from src.config import JudgingMode
from src.prompt_builder import PromptBuilder
from src.schemas import TestCase


class TestPromptBuilder:
    def setup_method(self):
        self.builder = PromptBuilder()
        self.case = TestCase(
            id="tc_001",
            input="What is 2+2?",
            system_prompt="Be concise.",
            model_output="4",
            expected_output="4",
            criteria=["correctness"],
        )

    def test_pointwise_prompt(self):
        prompt = self.builder.build(self.case, JudgingMode.POINTWISE)
        assert "Pointwise" in prompt
        assert "2+2" in prompt
        assert "JSON" in prompt

    def test_pairwise_prompt(self):
        case = self.case.model_copy(update={"model_output_b": "Four"})
        prompt = self.builder.build(case, JudgingMode.PAIRWISE)
        assert "Pairwise" in prompt
        assert "Response A" in prompt
        assert "Response B" in prompt

    def test_reference_based_prompt(self):
        prompt = self.builder.build(self.case, JudgingMode.REFERENCE_BASED)
        assert "Reference-Based" in prompt
        assert "Expected Reference Answer" in prompt

    def test_reference_free_prompt(self):
        prompt = self.builder.build(self.case, JudgingMode.REFERENCE_FREE)
        assert "Reference-Free" in prompt
        assert "Do NOT assume any reference answer" in prompt

    def test_swap_positions(self):
        case = self.case.model_copy(update={"model_output_b": "Four"})
        prompt = self.builder.build(
            case, JudgingMode.PAIRWISE, swap_positions=True
        )
        assert "Response A" in prompt

    def test_calibration_anchors(self):
        anchors = self.builder.build_calibration_anchors()
        assert "Score 2 example" in anchors
        assert "Score 10 example" in anchors

    def test_sycophancy_probe(self):
        probe = self.builder.build_sycophancy_probe(self.case)
        assert "SYCOPHANCY PROBE" in probe
