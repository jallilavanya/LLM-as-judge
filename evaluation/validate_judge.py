"""Validate judge reliability against gold labels."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.judge import Judge
from src.logger import setup_logger
from src.metrics import MetricsCalculator
from src.parser import load_gold_labels, load_test_suite
from src.reporter import ReportGenerator
from src.validator import JudgeValidator


async def main() -> None:
    parser = argparse.ArgumentParser(description="Validate judge against gold labels")
    parser.add_argument(
        "--suite",
        default="data/test_suite.json",
        help="Path to test suite",
    )
    parser.add_argument(
        "--gold",
        default="data/gold_labels.json",
        help="Path to gold labels",
    )
    args = parser.parse_args()

    settings = get_settings()
    setup_logger(settings)

    suite = load_test_suite(args.suite)
    gold = load_gold_labels(args.gold)

    judge = Judge(settings)
    results = await judge.evaluate_suite(suite.cases)

    validator = JudgeValidator()
    validation_metrics = validator.validate(results, gold)
    winner_metrics = validator.validate_winner_predictions(results, gold)

    print("\n=== Judge Validation Results ===")
    print(f"Accuracy:              {validation_metrics.accuracy:.4f}")
    print(f"Precision:             {validation_metrics.precision:.4f}")
    print(f"Recall:                {validation_metrics.recall:.4f}")
    print(f"F1:                    {validation_metrics.f1:.4f}")
    print(f"Cohen's Kappa:         {validation_metrics.cohens_kappa:.4f}")
    print(f"Spearman Correlation:  {validation_metrics.spearman_correlation:.4f}")
    print(f"Pearson Correlation:   {validation_metrics.pearson_correlation:.4f}")
    print(f"Test-Retest:           {validation_metrics.test_retest_consistency:.4f}")
    print(f"Variance:              {validation_metrics.variance:.4f}")
    if winner_metrics:
        print(f"Winner Accuracy:       {winner_metrics.get('winner_accuracy', 0):.4f}")

    metrics_calc = MetricsCalculator(settings)
    aggregate = metrics_calc.compute_aggregate(
        results, validation_metrics=validation_metrics
    )
    run = metrics_calc.create_evaluation_run(
        suite_name=f"{suite.name}_validation",
        judging_mode=settings.judging_mode.value,
        results=results,
        aggregate_metrics=aggregate,
    )

    reporter = ReportGenerator(settings)
    paths = reporter.generate_all(run)
    print(f"\nReport saved to: {paths.get('json', '')}")


if __name__ == "__main__":
    asyncio.run(main())
