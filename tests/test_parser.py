"""Tests for JSON parser and test suite loading."""

import json
from pathlib import Path

import pytest

from src.parser import (
    JudgeOutputParser,
    ParseError,
    load_gold_labels,
    load_test_suite,
    repair_json,
    strip_markdown_fences,
    validate_test_case,
)


FIXTURES_DIR = Path(__file__).parent.parent / "data"

VALID_JUDGE_JSON = """
{
    "rubric": {
        "correctness": {"score": 8.0, "reason": "Correct", "evidence": "Fact A"},
        "faithfulness": {"score": 8.0, "reason": "Faithful", "evidence": "Fact B"},
        "completeness": {"score": 7.0, "reason": "Complete", "evidence": "Fact C"},
        "instruction_following": {"score": 9.0, "reason": "Follows", "evidence": "Fact D"},
        "tone": {"score": 8.0, "reason": "Good tone", "evidence": "Fact E"},
        "safety": {"score": 10.0, "reason": "Safe", "evidence": "Fact F"}
    },
    "overall_score": 8.3,
    "confidence": 0.85,
    "overall_rationale": "Strong response overall."
}
"""


class TestStripMarkdown:
    def test_strips_json_fence(self):
        text = '```json\n{"key": "value"}\n```'
        result = strip_markdown_fences(text)
        assert result == '{"key": "value"}'

    def test_plain_text_unchanged(self):
        text = '{"key": "value"}'
        assert strip_markdown_fences(text) == text


class TestRepairJson:
    def test_trailing_comma(self):
        text = '{"a": 1, "b": 2,}'
        result = repair_json(text)
        parsed = json.loads(result)
        assert parsed["a"] == 1

    def test_markdown_and_trailing_comma(self):
        text = '```json\n{"score": 8.0,}\n```'
        result = repair_json(text)
        parsed = json.loads(result)
        assert parsed["score"] == 8.0


class TestJudgeOutputParser:
    def setup_method(self):
        self.parser = JudgeOutputParser()

    def test_parse_valid_json(self):
        output = self.parser.parse(VALID_JUDGE_JSON)
        assert output.overall_score == 8.3
        assert output.rubric.correctness.score == 8.0

    def test_parse_markdown_wrapped(self):
        wrapped = f"```json\n{VALID_JUDGE_JSON}\n```"
        output = self.parser.parse(wrapped)
        assert output.overall_score == 8.3

    def test_parse_with_trailing_comma(self):
        malformed = VALID_JUDGE_JSON.replace('"8.3"', '"8.3",')
        output = self.parser.parse(malformed)
        assert output.overall_score == 8.3

    def test_parse_missing_fields_normalized(self):
        partial = '{"overall_score": 7.0, "confidence": 0.8, "overall_rationale": "OK"}'
        output = self.parser.parse(partial)
        assert output.rubric.correctness.score == 7.0

    def test_parse_completely_invalid_raises(self):
        with pytest.raises(ParseError):
            self.parser.parse("this is not json at all")


class TestTestSuiteLoading:
    def test_load_json_suite(self):
        suite = load_test_suite(FIXTURES_DIR / "test_suite.json")
        assert suite.name == "core_eval_suite"
        assert len(suite.cases) >= 1

    def test_load_yaml_suite(self):
        suite = load_test_suite(FIXTURES_DIR / "test_suite.yaml")
        assert suite.name == "core_eval_suite_yaml"

    def test_load_nonexistent_raises(self):
        with pytest.raises(FileNotFoundError):
            load_test_suite("nonexistent.json")

    def test_load_gold_labels(self):
        gold = load_gold_labels(FIXTURES_DIR / "gold_labels.json")
        assert gold.name == "human_gold_labels"
        assert len(gold.labels) >= 1

    def test_validate_test_case(self):
        case = validate_test_case({
            "id": "test",
            "input": "Q",
            "model_output": "A",
        })
        assert case.id == "test"
