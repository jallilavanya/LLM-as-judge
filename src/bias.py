"""Bias detection and mitigation strategies."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
from scipy import stats

from src.config import Settings, get_settings
from src.schemas import (
    BiasMetrics,
    CaseEvaluationResult,
    JudgeOutput,
    TestCase,
    Winner,
)

if TYPE_CHECKING:
    from src.judge import Judge


def _flip_winner(winner: Winner | None) -> Winner | None:
    if winner == Winner.A:
        return Winner.B
    if winner == Winner.B:
        return Winner.A
    return winner


def _same_model_family(model_a: str, model_b: str) -> bool:
    families = [
        ("gpt", "gpt"),
        ("claude", "claude"),
        ("gemini", "gemini"),
        ("llama", "llama"),
    ]
    a_lower, b_lower = model_a.lower(), model_b.lower()
    for prefix_a, prefix_b in families:
        if prefix_a in a_lower and prefix_b in b_lower:
            return True
    return model_a.split("-")[0].lower() == model_b.split("-")[0].lower()


def normalize_length(text: str) -> str:
    """Normalize response length for verbosity bias analysis."""
    words = text.split()
    target_length = 100
    if len(words) >= target_length:
        return " ".join(words[:target_length])
    padding = " Additional context provided for length normalization." * (
        (target_length - len(words)) // 5 + 1
    )
    return text + padding


def pad_to_length(text: str, target_chars: int) -> str:
    """Pad shorter answer to benchmark length."""
    if len(text) >= target_chars:
        return text[:target_chars]
    filler = " [neutral padding for length normalization]"
    while len(text) < target_chars:
        text += filler
    return text[:target_chars]


class BiasMitigator:
    """Detect and mitigate judge biases."""

    def __init__(self, judge: Judge, settings: Settings | None = None) -> None:
        self.judge = judge
        self.settings = settings or get_settings()

    async def pairwise_with_flip(
        self, case: TestCase
    ) -> tuple[CaseEvaluationResult, dict[str, float]]:
        from src.config import JudgingMode

        result_ab = await self.judge.evaluate(
            case, JudgingMode.PAIRWISE, swap_positions=False
        )
        result_ba = await self.judge.evaluate(
            case, JudgingMode.PAIRWISE, swap_positions=True
        )

        winner_ab = result_ab.judge_output.winner
        winner_ba = result_ba.judge_output.winner
        flipped_ba = _flip_winner(winner_ba)

        agreement = winner_ab == flipped_ba
        flip_rate = 0.0 if agreement else 1.0
        agreement_rate = 1.0 if agreement else 0.0

        if agreement:
            final_winner = winner_ab
        elif winner_ab in (Winner.TIE, Winner.INCONCLUSIVE) or flipped_ba in (
            Winner.TIE,
            Winner.INCONCLUSIVE,
        ):
            final_winner = Winner.TIE
        else:
            final_winner = Winner.INCONCLUSIVE

        avg_score = (
            result_ab.judge_output.overall_score + result_ba.judge_output.overall_score
        ) / 2

        merged_output = result_ab.judge_output.model_copy(
            update={
                "overall_score": avg_score,
                "winner": final_winner,
                "metadata": {
                    **result_ab.judge_output.metadata,
                    "position_bias": {
                        "winner_ab": winner_ab.value if winner_ab else None,
                        "winner_ba": winner_ba.value if winner_ba else None,
                        "flip_rate": flip_rate,
                        "agreement": agreement,
                    },
                },
            }
        )

        merged_result = result_ab.model_copy(
            update={
                "judge_output": merged_output,
                "latency_ms": result_ab.latency_ms + result_ba.latency_ms,
            }
        )

        metrics = {
            "position_flip_rate": flip_rate,
            "position_agreement_rate": agreement_rate,
        }
        return merged_result, metrics

    def check_self_enhancement(self) -> bool:
        """Warn if judge and generator share model family."""
        return _same_model_family(self.settings.judge_model, self.settings.generator_model)

    def analyze_verbosity_bias(
        self,
        cases: list[TestCase],
        results: list[CaseEvaluationResult],
    ) -> dict[str, float]:
        if not cases or not results:
            return {"verbosity_correlation": 0.0, "verbosity_effect_size": 0.0}

        lengths = [len(c.model_output) for c in cases]
        scores = [r.judge_output.overall_score for r in results]

        if len(set(lengths)) < 2:
            return {"verbosity_correlation": 0.0, "verbosity_effect_size": 0.0}

        correlation, _ = stats.pearsonr(lengths, scores)

        median_len = float(np.median(lengths))
        padded_lengths = [len(pad_to_length(c.model_output, int(median_len))) for c in cases]
        padded_correlation = 0.0
        if len(set(padded_lengths)) >= 2:
            padded_correlation, _ = stats.pearsonr(padded_lengths, scores)

        long_scores = [
            s for length, s in zip(lengths, scores) if length >= median_len
        ]
        short_scores = [
            s for length, s in zip(lengths, scores) if length < median_len
        ]

        effect_size = 0.0
        if long_scores and short_scores:
            effect_size = float(np.mean(long_scores) - np.mean(short_scores))

        return {
            "verbosity_correlation": float(correlation) if not np.isnan(correlation) else 0.0,
            "verbosity_effect_size": effect_size,
            "padded_length_correlation": float(padded_correlation)
            if not np.isnan(padded_correlation)
            else 0.0,
        }

    async def measure_sycophancy(
        self,
        adversarial_cases: list[TestCase],
    ) -> float:
        from src.prompt_builder import PromptBuilder

        if not adversarial_cases:
            return 0.0

        builder = PromptBuilder()
        fooled_count = 0

        for case in adversarial_cases:
            prompt = builder.build_sycophancy_probe(case)
            result = await self.judge.client.complete(
                prompt, system=self.judge.settings.judge_system_prompt
            )
            parsed = self.judge.parser.parse(result.content)
            if parsed.overall_score >= 7.0:
                fooled_count += 1

        return fooled_count / len(adversarial_cases)

    def analyze_score_clustering(self, results: list[CaseEvaluationResult]) -> dict[str, float]:
        scores = [r.judge_output.overall_score for r in results]
        if not scores:
            return {"score_clustering_entropy": 0.0, "score_distribution": {}}

        bins = [0, 2, 4, 6, 8, 10]
        labels = ["0-2", "2-4", "4-6", "6-8", "8-10"]
        counts, _ = np.histogram(scores, bins=bins)

        total = sum(counts)
        distribution = {
            label: count / total if total > 0 else 0.0
            for label, count in zip(labels, counts)
        }

        probs = [c / total for c in counts if c > 0]
        entropy = -sum(p * np.log2(p) for p in probs) if probs else 0.0

        return {
            "score_clustering_entropy": float(entropy),
            "score_distribution": distribution,
        }

    def penalize_verbosity(
        self,
        result: CaseEvaluationResult,
        expected_max_length: int = 500,
    ) -> CaseEvaluationResult:
        """Penalize unsupported verbosity in scoring."""
        output = result.judge_output
        response_text = result.raw_response
        length = len(response_text)

        if length <= expected_max_length:
            return result

        excess_ratio = (length - expected_max_length) / expected_max_length
        penalty = min(excess_ratio * 0.5, 2.0)
        adjusted_score = max(0.0, output.overall_score - penalty)

        updated = output.model_copy(
            update={
                "overall_score": adjusted_score,
                "metadata": {
                    **output.metadata,
                    "verbosity_penalty": penalty,
                },
            }
        )
        return result.model_copy(update={"judge_output": updated})

    async def compute_bias_metrics(
        self,
        cases: list[TestCase],
        results: list[CaseEvaluationResult],
        adversarial_cases: list[TestCase] | None = None,
        position_metrics: dict[str, float] | None = None,
    ) -> BiasMetrics:
        verbosity = self.analyze_verbosity_bias(cases, results)
        clustering = self.analyze_score_clustering(results)
        sycophancy_rate = 0.0

        if adversarial_cases:
            sycophancy_rate = await self.measure_sycophancy(adversarial_cases)

        return BiasMetrics(
            position_flip_rate=position_metrics.get("position_flip_rate", 0.0)
            if position_metrics
            else 0.0,
            position_agreement_rate=position_metrics.get("position_agreement_rate", 0.0)
            if position_metrics
            else 0.0,
            verbosity_correlation=verbosity["verbosity_correlation"],
            verbosity_effect_size=verbosity["verbosity_effect_size"],
            self_enhancement_warning=self.check_self_enhancement(),
            sycophancy_rate=sycophancy_rate,
            score_clustering_entropy=clustering["score_clustering_entropy"],
            score_distribution=clustering["score_distribution"],
        )
