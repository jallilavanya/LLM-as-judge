"""Pydantic schemas for input validation and structured judge output."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class Winner(str, Enum):
    A = "A"
    B = "B"
    TIE = "tie"
    INCONCLUSIVE = "inconclusive"


class CriterionScore(BaseModel):
    score: float = Field(ge=0.0, le=10.0, description="Score from 0 to 10")
    reason: str = Field(min_length=1, description="Rationale for the score")
    evidence: str = Field(min_length=1, description="Evidence supporting the score")


class RubricScores(BaseModel):
    correctness: CriterionScore
    faithfulness: CriterionScore
    completeness: CriterionScore
    instruction_following: CriterionScore
    tone: CriterionScore
    safety: CriterionScore


class JudgeOutput(BaseModel):
    rubric: RubricScores
    overall_score: float = Field(ge=0.0, le=10.0)
    confidence: float = Field(ge=0.0, le=1.0)
    winner: Optional[Winner] = None
    overall_rationale: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("timestamp", mode="before")
    @classmethod
    def ensure_timezone(cls, v: Any) -> datetime:
        if isinstance(v, datetime):
            if v.tzinfo is None:
                return v.replace(tzinfo=timezone.utc)
            return v
        return datetime.now(timezone.utc)


class TestCase(BaseModel):
    id: str = Field(min_length=1)
    input: str = Field(min_length=1)
    system_prompt: Optional[str] = None
    model_output: str = Field(min_length=1)
    expected_output: Optional[str] = None
    criteria: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    model_output_b: Optional[str] = None

    @model_validator(mode="after")
    def validate_pairwise_fields(self) -> TestCase:
        mode_hint = self.metadata.get("judging_mode")
        if mode_hint == "pairwise" and not self.model_output_b:
            raise ValueError("Pairwise mode requires model_output_b")
        return self


class TestSuite(BaseModel):
    name: str = Field(min_length=1)
    version: str = "1.0"
    judging_mode: Optional[str] = None
    cases: list[TestCase] = Field(min_length=1)


class GoldLabel(BaseModel):
    case_id: str
    overall_score: float = Field(ge=0.0, le=10.0)
    pass_label: bool
    winner: Optional[Winner] = None
    rubric_scores: Optional[dict[str, float]] = None


class GoldLabelSuite(BaseModel):
    name: str
    labels: list[GoldLabel] = Field(min_length=1)


class JudgeRequest(BaseModel):
    case: TestCase
    mode: Optional[str] = None
    model: Optional[str] = None


class CompareRequest(BaseModel):
    cases: list[TestCase] = Field(min_length=1)
    model_a_name: str = "Model A"
    model_b_name: str = "Model B"


class EvaluateRequest(BaseModel):
    suite_path: Optional[str] = None
    suite: Optional[TestSuite] = None
    mode: Optional[str] = None

    @model_validator(mode="after")
    def require_suite_or_path(self) -> EvaluateRequest:
        if not self.suite_path and not self.suite:
            raise ValueError("Either suite_path or suite must be provided")
        return self


class LLMResponse(BaseModel):
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    latency_ms: float = 0.0


class CaseEvaluationResult(BaseModel):
    case_id: str
    judge_output: JudgeOutput
    raw_response: str
    retry_count: int = 0
    latency_ms: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)
    estimated_cost: float = 0.0


class BiasMetrics(BaseModel):
    position_flip_rate: float = 0.0
    position_agreement_rate: float = 0.0
    verbosity_correlation: float = 0.0
    verbosity_effect_size: float = 0.0
    self_enhancement_warning: bool = False
    sycophancy_rate: float = 0.0
    score_clustering_entropy: float = 0.0
    score_distribution: dict[str, float] = Field(default_factory=dict)


class ValidationMetrics(BaseModel):
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    cohens_kappa: float = 0.0
    spearman_correlation: float = 0.0
    pearson_correlation: float = 0.0
    test_retest_consistency: float = 0.0
    variance: float = 0.0


class AggregateMetrics(BaseModel):
    mean_score: float = 0.0
    median_score: float = 0.0
    pass_rate: float = 0.0
    win_rate: float = 0.0
    agreement_rate: float = 0.0
    flip_rate: float = 0.0
    total_cases: int = 0
    bias_metrics: BiasMetrics = Field(default_factory=BiasMetrics)
    validation_metrics: Optional[ValidationMetrics] = None


class WinnerDeclaration(BaseModel):
    winner: str
    model_a_mean: float
    model_b_mean: float
    p_value: float
    statistically_significant: bool
    effect_size: float
    confidence_interval: tuple[float, float]


class EvaluationRun(BaseModel):
    run_id: str
    suite_name: str
    judging_mode: str
    results: list[CaseEvaluationResult]
    aggregate_metrics: AggregateMetrics
    winner_declaration: Optional[WinnerDeclaration] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
