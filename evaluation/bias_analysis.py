"""Run bias analysis on evaluation datasets."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bias import BiasMitigator
from src.config import get_settings
from src.judge import Judge
from src.logger import setup_logger
from src.metrics import MetricsCalculator
from src.parser import load_test_suite
from src.reporter import ReportGenerator


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run bias analysis")
    parser.add_argument(
        "--suite",
        default="data/test_suite.json",
        help="Path to test suite",
    )
    parser.add_argument(
        "--adversarial",
        default="data/adversarial_suite.json",
        help="Path to adversarial suite",
    )
    args = parser.parse_args()

    settings = get_settings()
    setup_logger(settings)

    suite = load_test_suite(args.suite)
    adversarial = load_test_suite(args.adversarial)

    judge = Judge(settings)
    bias_mitigator = BiasMitigator(judge, settings)

    results = await judge.evaluate_suite(suite.cases)

    if settings.verbosity_bias_mitigation:
        results = [bias_mitigator.penalize_verbosity(r) for r in results]

    bias_metrics = await bias_mitigator.compute_bias_metrics(
        suite.cases, results, adversarial.cases
    )

    print("\n=== Bias Analysis Results ===")
    print(f"Position Flip Rate:       {bias_metrics.position_flip_rate:.4f}")
    print(f"Position Agreement Rate:  {bias_metrics.position_agreement_rate:.4f}")
    print(f"Verbosity Correlation:    {bias_metrics.verbosity_correlation:.4f}")
    print(f"Verbosity Effect Size:    {bias_metrics.verbosity_effect_size:.4f}")
    print(f"Self-Enhancement Warning: {bias_metrics.self_enhancement_warning}")
    print(f"Sycophancy Rate:          {bias_metrics.sycophancy_rate:.4f}")
    print(f"Score Clustering Entropy: {bias_metrics.score_clustering_entropy:.4f}")
    print(f"Score Distribution:       {bias_metrics.score_distribution}")

    metrics_calc = MetricsCalculator(settings)
    aggregate = metrics_calc.compute_aggregate(results, bias_metrics)
    run = metrics_calc.create_evaluation_run(
        suite_name=f"{suite.name}_bias_analysis",
        judging_mode=settings.judging_mode.value,
        results=results,
        aggregate_metrics=aggregate,
    )

    reporter = ReportGenerator(settings)
    paths = reporter.generate_all(run)
    print(f"\nReport saved to: {paths.get('json', '')}")


if __name__ == "__main__":
    asyncio.run(main())
