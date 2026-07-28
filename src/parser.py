"""Robust JSON parsing and test suite loading."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import Settings, get_settings
from src.schemas import GoldLabelSuite, JudgeOutput, TestCase, TestSuite


class ParseError(Exception):
    """Raised when judge output cannot be parsed into a valid schema."""


def strip_markdown_fences(text: str) -> str:
    """Remove markdown code fences from LLM output."""
    text = text.strip()
    pattern = r"```(?:json)?\s*(.*?)\s*```"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def repair_json(text: str) -> str:
    """Attempt common JSON repairs."""
    text = strip_markdown_fences(text)
    text = re.sub(r",\s*}", "}", text)
    text = re.sub(r",\s*]", "]", text)
    text = re.sub(r"'", '"', text)
    text = re.sub(r"(\w)\s*\n\s*\"", r'\1,\n"', text)
    text = re.sub(r"(\})\s*(\{)", r"\1,\2", text)
    # Missing comma between a value and the next key
    text = re.sub(
        r'([\d.]+|true|false|null|"[^"]*")\s+("[\w_]+"\s*:)',
        r"\1, \2",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r'(\})\s+(")', r"\1, \2", text)
    text = re.sub(r'(\])\s+(")', r"\1, \2", text)
    return text


def _extract_json_object(text: str) -> str:
    """Extract the outermost JSON object from text."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ParseError("No JSON object found in response")
    return text[start : end + 1]


def _regex_extract_scores(text: str) -> dict[str, Any]:
    """Fallback regex extraction for critical fields."""
    result: dict[str, Any] = {}

    overall_match = re.search(r'"overall_score"\s*:\s*([\d.]+)', text)
    if overall_match:
        result["overall_score"] = float(overall_match.group(1))

    confidence_match = re.search(r'"confidence"\s*:\s*([\d.]+)', text)
    if confidence_match:
        result["confidence"] = float(confidence_match.group(1))

    rationale_match = re.search(r'"overall_rationale"\s*:\s*"([^"]*)"', text)
    if rationale_match:
        result["overall_rationale"] = rationale_match.group(1)

    winner_match = re.search(r'"winner"\s*:\s*"(\w+)"', text, re.IGNORECASE)
    if winner_match:
        result["winner"] = winner_match.group(1).lower()

    criteria = [
        "correctness",
        "faithfulness",
        "completeness",
        "instruction_following",
        "tone",
        "safety",
    ]
    rubric: dict[str, Any] = {}
    for criterion in criteria:
        score_match = re.search(
            rf'"{criterion}"\s*:\s*\{{\s*"score"\s*:\s*([\d.]+)', text
        )
        reason_match = re.search(
            rf'"{criterion}"\s*:\s*\{{[^}}]*"reason"\s*:\s*"([^"]*)"', text
        )
        evidence_match = re.search(
            rf'"{criterion}"\s*:\s*\{{[^}}]*"evidence"\s*:\s*"([^"]*)"', text
        )
        if score_match:
            rubric[criterion] = {
                "score": float(score_match.group(1)),
                "reason": reason_match.group(1) if reason_match else "Extracted via regex",
                "evidence": evidence_match.group(1) if evidence_match else "Extracted via regex",
            }

    if rubric:
        result["rubric"] = rubric

    if "overall_score" not in result and rubric:
        scores = [v["score"] for v in rubric.values()]
        result["overall_score"] = sum(scores) / len(scores)

    if "confidence" not in result:
        result["confidence"] = 0.5

    if "overall_rationale" not in result:
        result["overall_rationale"] = "Partial extraction via regex fallback"

    return result


def _normalize_judge_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize unexpected keys and nested structures."""
    normalized = dict(data)

    if "rubric" not in normalized and any(
        k in normalized for k in ("correctness", "faithfulness", "completeness")
    ):
        criteria = [
            "correctness",
            "faithfulness",
            "completeness",
            "instruction_following",
            "tone",
            "safety",
        ]
        rubric = {}
        for c in criteria:
            if c in normalized:
                val = normalized.pop(c)
                if isinstance(val, dict):
                    rubric[c] = val
                elif isinstance(val, (int, float)):
                    rubric[c] = {
                        "score": float(val),
                        "reason": "Normalized from flat score",
                        "evidence": "Normalized from flat score",
                    }
        normalized["rubric"] = rubric

    rubric = normalized.get("rubric", {})
    criteria = [
        "correctness",
        "faithfulness",
        "completeness",
        "instruction_following",
        "tone",
        "safety",
    ]
    for c in criteria:
        if c not in rubric:
            rubric[c] = {
                "score": normalized.get("overall_score", 5.0),
                "reason": "Defaulted due to missing criterion",
                "evidence": "Defaulted due to missing criterion",
            }
        elif isinstance(rubric[c], (int, float)):
            rubric[c] = {
                "score": float(rubric[c]),
                "reason": "Normalized from numeric score",
                "evidence": "Normalized from numeric score",
            }
        else:
            entry = rubric[c]
            if "score" not in entry:
                entry["score"] = 5.0
            if "reason" not in entry:
                entry["reason"] = "Missing reason field"
            if "evidence" not in entry:
                entry["evidence"] = "Missing evidence field"
            entry["score"] = float(entry["score"])

    normalized["rubric"] = rubric

    if "overall_score" not in normalized:
        scores = [rubric[c]["score"] for c in criteria]
        normalized["overall_score"] = sum(scores) / len(scores)
    else:
        normalized["overall_score"] = float(normalized["overall_score"])

    if "confidence" not in normalized:
        normalized["confidence"] = 0.7
    else:
        conf = float(normalized["confidence"])
        normalized["confidence"] = conf if conf <= 1.0 else conf / 100.0

    if "overall_rationale" not in normalized:
        normalized["overall_rationale"] = "No rationale provided"

    if "winner" in normalized and normalized["winner"]:
        w = str(normalized["winner"]).upper()
        if w in ("A", "B"):
            normalized["winner"] = w
        elif w in ("TIE", "DRAW"):
            normalized["winner"] = "tie"
        elif w in ("INCONCLUSIVE", "NONE", "NULL"):
            normalized["winner"] = "inconclusive"
        else:
            normalized["winner"] = None

    normalized.setdefault("metadata", {})
    return normalized


class JudgeOutputParser:
    """Parse and validate judge LLM responses into structured output."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def parse(self, raw_text: str) -> JudgeOutput:
        """Parse raw LLM text into validated JudgeOutput."""
        return self._parse_with_retry(raw_text)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
        reraise=True,
    )
    def _parse_with_retry(self, raw_text: str) -> JudgeOutput:
        errors: list[str] = []

        attempts = [
            lambda t: json.loads(strip_markdown_fences(t)),
            lambda t: json.loads(_extract_json_object(strip_markdown_fences(t))),
            lambda t: json.loads(repair_json(t)),
            lambda t: json.loads(repair_json(_extract_json_object(t))),
        ]

        for attempt_fn in attempts:
            try:
                data = attempt_fn(raw_text)
                if isinstance(data, dict):
                    normalized = _normalize_judge_dict(data)
                    return JudgeOutput.model_validate(normalized)
            except (json.JSONDecodeError, ValidationError, ParseError, TypeError) as e:
                errors.append(str(e))

        try:
            fallback = _regex_extract_scores(raw_text)
            if "rubric" in fallback:
                normalized = _normalize_judge_dict(fallback)
                return JudgeOutput.model_validate(normalized)
        except ValidationError as e:
            errors.append(str(e))

        raise ParseError(
            f"Failed to parse judge output after all strategies. Errors: {'; '.join(errors)}"
        )


def load_test_suite(path: str | Path) -> TestSuite:
    """Load and validate a test suite from JSON or YAML."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Test suite not found: {path}")

    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        data = yaml.safe_load(raw)
    elif path.suffix.lower() == ".json":
        data = json.loads(raw)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    try:
        return TestSuite.model_validate(data)
    except ValidationError as e:
        raise ValueError(f"Malformed test suite: {e}") from e


def load_gold_labels(path: str | Path) -> GoldLabelSuite:
    """Load gold label dataset."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    return GoldLabelSuite.model_validate(data)


def validate_test_case(case_data: dict[str, Any]) -> TestCase:
    """Validate a single test case dict."""
    try:
        return TestCase.model_validate(case_data)
    except ValidationError as e:
        raise ValueError(f"Malformed test case: {e}") from e
