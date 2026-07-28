"""Evaluation metrics computation and statistical winner declaration."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import numpy as np
from scipy import stats

from src.config import Settings, get_settings
from src.schemas import (
    AggregateMetrics,
    BiasMetrics,
    CaseEvaluationResult,
    EvaluationRun,
    ValidationMetrics,
    Winner,
    WinnerDeclaration,
)


class MetricsCalculator:
    """Compute aggregate evaluation metrics."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def compute_aggregate(
        self,
        results: list[CaseEvaluationResult],
        bias_metrics: BiasMetrics | None = None,
        validation_metrics: ValidationMetrics | None = None,
    ) -> AggregateMetrics:
        if not results:
            return AggregateMetrics()

        scores = [r.judge_output.overall_score for r in results]
        threshold = self.settings.pass_threshold

        winners = [r.judge_output.winner for r in results if r.judge_output.winner]
        a_wins = sum(1 for w in winners if w == Winner.A)
        win_rate = a_wins / len(winners) if winners else 0.0

        flip_rates = []
        agreement_rates = []
        for r in results:
            pb = r.judge_output.metadata.get("position_bias", {})
            if "flip_rate" in pb:
                flip_rates.append(pb["flip_rate"])
            if "agreement" in pb:
                agreement_rates.append(1.0 if pb["agreement"] else 0.0)

        return AggregateMetrics(
            mean_score=float(np.mean(scores)),
            median_score=float(np.median(scores)),
            pass_rate=sum(1 for s in scores if s >= threshold) / len(scores),
            win_rate=win_rate,
            agreement_rate=float(np.mean(agreement_rates)) if agreement_rates else 0.0,
            flip_rate=float(np.mean(flip_rates)) if flip_rates else 0.0,
            total_cases=len(results),
            bias_metrics=bias_metrics or BiasMetrics(),
            validation_metrics=validation_metrics,
        )

    def declare_winner(
        self,
        model_a_scores: list[float],
        model_b_scores: list[float],
        model_a_name: str = "Model A",
        model_b_name: str = "Model B",
        alpha: float = 0.05,
    ) -> WinnerDeclaration:
        if not model_a_scores or not model_b_scores:
            return WinnerDeclaration(
                winner="inconclusive",
                model_a_mean=0.0,
                model_b_mean=0.0,
                p_value=1.0,
                statistically_significant=False,
                effect_size=0.0,
                confidence_interval=(0.0, 0.0),
            )

        mean_a = float(np.mean(model_a_scores))
        mean_b = float(np.mean(model_b_scores))

        if len(model_a_scores) >= 2 and len(model_b_scores) >= 2:
            _, p_value = stats.mannwhitneyu(
                model_a_scores, model_b_scores, alternative="two-sided"
            )
        else:
            p_value = 1.0

        pooled_std = float(
            np.sqrt((np.var(model_a_scores) + np.var(model_b_scores)) / 2)
        )
        effect_size = (mean_a - mean_b) / pooled_std if pooled_std > 0 else 0.0

        diff = mean_a - mean_b
        se = pooled_std * np.sqrt(1 / len(model_a_scores) + 1 / len(model_b_scores))
        ci_low = diff - 1.96 * se if se > 0 else diff
        ci_high = diff + 1.96 * se if se > 0 else diff

        significant = p_value < alpha
        if significant:
            winner = model_a_name if mean_a > mean_b else model_b_name
        elif abs(mean_a - mean_b) < 0.1:
            winner = "tie"
        else:
            winner = "inconclusive"

        return WinnerDeclaration(
            winner=winner,
            model_a_mean=mean_a,
            model_b_mean=mean_b,
            p_value=float(p_value),
            statistically_significant=significant,
            effect_size=float(effect_size),
            confidence_interval=(float(ci_low), float(ci_high)),
        )

    def create_evaluation_run(
        self,
        suite_name: str,
        judging_mode: str,
        results: list[CaseEvaluationResult],
        aggregate_metrics: AggregateMetrics,
        winner_declaration: WinnerDeclaration | None = None,
        run_id: str | None = None,
    ) -> EvaluationRun:
        return EvaluationRun(
            run_id=run_id or str(uuid.uuid4()),
            suite_name=suite_name,
            judging_mode=judging_mode,
            results=results,
            aggregate_metrics=aggregate_metrics,
            winner_declaration=winner_declaration,
            created_at=datetime.now(timezone.utc),
        )

    def compute_criterion_averages(
        self, results: list[CaseEvaluationResult]
    ) -> dict[str, float]:
        if not results:
            return {}

        criteria = [
            "correctness",
            "faithfulness",
            "completeness",
            "instruction_following",
            "tone",
            "safety",
        ]
        averages: dict[str, float] = {}
        for criterion in criteria:
            scores = [
                getattr(r.judge_output.rubric, criterion).score for r in results
            ]
            averages[criterion] = float(np.mean(scores))
        return averages

    def compute_agreement_matrix(
        self,
        results_a: list[CaseEvaluationResult],
        results_b: list[CaseEvaluationResult],
    ) -> np.ndarray:
        n = min(len(results_a), len(results_b))
        if n == 0:
            return np.array([[]])

        matrix = np.zeros((6, 6))
        criteria = [
            "correctness",
            "faithfulness",
            "completeness",
            "instruction_following",
            "tone",
            "safety",
        ]

        for i, c1 in enumerate(criteria):
            for j, c2 in enumerate(criteria):
                scores_a = [
                    getattr(r.judge_output.rubric, c1).score for r in results_a[:n]
                ]
                scores_b = [
                    getattr(r.judge_output.rubric, c2).score for r in results_b[:n]
                ]
                corr, _ = stats.pearsonr(scores_a, scores_b)
                matrix[i, j] = corr if not np.isnan(corr) else 0.0

        return matrix
