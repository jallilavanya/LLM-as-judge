"""Compare two models/prompts with statistical winner declaration."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bias import BiasMitigator
from src.config import JudgingMode, get_settings
from src.judge import Judge
from src.logger import setup_logger
from src.metrics import MetricsCalculator
from src.parser import load_test_suite
from src.reporter import ReportGenerator


async def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two models")
    parser.add_argument(
        "--suite",
        default="data/test_suite.json",
        help="Path to test suite with pairwise cases",
    )
    parser.add_argument("--model-a", default="Model A", help="Name of model A")
    parser.add_argument("--model-b", default="Model B", help="Name of model B")
    args = parser.parse_args()

    settings = get_settings()
    setup_logger(settings)

    suite = load_test_suite(args.suite)
    judge = Judge(settings)
    bias_mitigator = BiasMitigator(judge, settings)

    results = []
    position_metrics_list = []

    for case in suite.cases:
        if settings.position_bias_mitigation and case.model_output_b:
            result, pos_metrics = await bias_mitigator.pairwise_with_flip(case)
            position_metrics_list.append(pos_metrics)
        else:
            result = await judge.evaluate(case, JudgingMode.PAIRWISE)
        results.append(result)

    scores_a = [r.judge_output.overall_score for r in results]
    scores_b = [
        10.0 - r.judge_output.overall_score for r in results
    ]

    metrics_calc = MetricsCalculator(settings)
    winner = metrics_calc.declare_winner(
        scores_a, scores_b, args.model_a, args.model_b
    )

    avg_pos = {}
    if position_metrics_list:
        avg_pos = {
            "position_flip_rate": sum(
                m.get("position_flip_rate", 0) for m in position_metrics_list
            )
            / len(position_metrics_list),
            "position_agreement_rate": sum(
                m.get("position_agreement_rate", 0) for m in position_metrics_list
            )
            / len(position_metrics_list),
        }

    bias_metrics = await bias_mitigator.compute_bias_metrics(
        suite.cases, results, position_metrics=avg_pos
    )
    aggregate = metrics_calc.compute_aggregate(results, bias_metrics)

    print("\n=== Model Comparison Results ===")
    print(f"Model A ({args.model_a}) Mean: {winner.model_a_mean:.4f}")
    print(f"Model B ({args.model_b}) Mean: {winner.model_b_mean:.4f}")
    print(f"Winner:                      {winner.winner}")
    print(f"p-value:                     {winner.p_value:.4f}")
    print(f"Statistically Significant:   {winner.statistically_significant}")
    print(f"Effect Size:                 {winner.effect_size:.4f}")
    print(f"Confidence Interval:         {winner.confidence_interval}")

    run = metrics_calc.create_evaluation_run(
        suite_name=f"{suite.name}_comparison",
        judging_mode="pairwise",
        results=results,
        aggregate_metrics=aggregate,
        winner_declaration=winner,
    )

    reporter = ReportGenerator(settings)
    paths = reporter.generate_all(run)
    print(f"\nReport saved to: {paths.get('json', '')}")


if __name__ == "__main__":
    asyncio.run(main())
