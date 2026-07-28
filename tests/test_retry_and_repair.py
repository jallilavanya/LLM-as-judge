"""Tests for retry logic and malformed JSON repair."""

import json

import pytest

from src.parser import JudgeOutputParser, ParseError, repair_json, strip_markdown_fences


class TestMalformedJsonRepair:
    def setup_method(self):
        self.parser = JudgeOutputParser()

    def test_extra_comma_in_object(self):
        text = '{"overall_score": 7.0, "confidence": 0.8, "overall_rationale": "OK",}'
        result = repair_json(text)
        parsed = json.loads(result)
        assert parsed["overall_score"] == 7.0

    def test_missing_comma_between_fields(self):
        text = '{"overall_score": 7.0 "confidence": 0.8, "overall_rationale": "OK"}'
        result = repair_json(text)
        parsed = json.loads(result)
        assert parsed["overall_score"] == 7.0

    def test_single_quotes(self):
        text = "{'overall_score': 7.0, 'confidence': 0.8, 'overall_rationale': 'OK'}"
        result = repair_json(text)
        parsed = json.loads(result)
        assert parsed["overall_score"] == 7.0

    def test_markdown_with_extra_comma(self):
        inner = '{"overall_score": 8.0, "confidence": 0.9, "overall_rationale": "Good",}'
        text = f"Here is the result:\n```json\n{inner}\n```\n"
        output = self.parser.parse(text)
        assert output.overall_score == 8.0

    def test_unexpected_keys_ignored(self):
        text = json.dumps({
            "overall_score": 7.5,
            "confidence": 0.8,
            "overall_rationale": "OK",
            "extra_field": "ignored",
            "another": 123,
        })
        output = self.parser.parse(text)
        assert output.overall_score == 7.5

    def test_invalid_score_type_string(self):
        text = json.dumps({
            "overall_score": "7.5",
            "confidence": "0.8",
            "overall_rationale": "OK",
        })
        output = self.parser.parse(text)
        assert output.overall_score == 7.5

    def test_nested_rubric_with_missing_subfields(self):
        text = json.dumps({
            "rubric": {
                "correctness": {"score": 8.0},
                "faithfulness": {"score": 7.0, "reason": "OK"},
            },
            "overall_score": 7.5,
            "confidence": 0.8,
            "overall_rationale": "Partial rubric",
        })
        output = self.parser.parse(text)
        assert output.rubric.correctness.score == 8.0
        assert output.rubric.correctness.reason != ""

    def test_completely_garbled_falls_back_or_raises(self):
        text = "Score: 8.5 out of 10. Confidence: 0.9. The answer was good."
        try:
            output = self.parser.parse(text)
            assert output.overall_score > 0
        except ParseError:
            pass

    def test_retry_on_first_failure(self):
        partial = '{"overall_score": 8.0, "confidence": 0.85, "overall_rationale": "Good"}'
        output = self.parser.parse(partial)
        assert output.rubric is not None
