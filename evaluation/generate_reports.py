"""Generate evaluation reports from a test suite."""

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
    parser = argparse.ArgumentParser(description="Generate evaluation reports")
    parser.add_argument(
        "--suite",
        default="data/test_suite.json",
        help="Path to test suite (JSON or YAML)",
    )
    parser.add_argument(
        "--mode",
        default=None,
        help="Judging mode override",
    )
    args = parser.parse_args()

    settings = get_settings()
    setup_logger(settings)

    suite = load_test_suite(args.suite)
    mode_str = args.mode or suite.judging_mode or settings.judging_mode.value
    mode = JudgingMode(mode_str)

    judge = Judge(settings)
    bias_mitigator = BiasMitigator(judge, settings)

    results = []
    for case in suite.cases:
        if mode == JudgingMode.PAIRWISE and settings.position_bias_mitigation and case.model_output_b:
            result, _ = await bias_mitigator.pairwise_with_flip(case)
        else:
            result = await judge.evaluate(case, mode)

        if settings.verbosity_bias_mitigation:
            result = bias_mitigator.penalize_verbosity(result)

        results.append(result)

    bias_metrics = await bias_mitigator.compute_bias_metrics(suite.cases, results)
    metrics_calc = MetricsCalculator(settings)
    aggregate = metrics_calc.compute_aggregate(results, bias_metrics)

    run = metrics_calc.create_evaluation_run(
        suite_name=suite.name,
        judging_mode=mode.value,
        results=results,
        aggregate_metrics=aggregate,
    )

    reporter = ReportGenerator(settings)
    paths = reporter.generate_all(run)

    print("\n=== Report Generation Complete ===")
    print(f"Run ID:       {run.run_id}")
    print(f"Suite:        {suite.name}")
    print(f"Mode:         {mode.value}")
    print(f"Cases:        {len(results)}")
    print(f"Mean Score:   {aggregate.mean_score:.2f}")
    print(f"Pass Rate:    {aggregate.pass_rate:.1%}")
    print(f"\nReports:")
    for fmt, path in paths.items():
        print(f"  {fmt}: {path}")


if __name__ == "__main__":
    asyncio.run(main())
