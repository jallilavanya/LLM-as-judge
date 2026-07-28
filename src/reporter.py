"""Report generation with JSON, CSV, Markdown, HTML exports and visualizations."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jinja2 import Template

from src.config import Settings, get_settings
from src.schemas import (
    AggregateMetrics,
    CaseEvaluationResult,
    EvaluationRun,
    WinnerDeclaration,
)


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>LLM-as-Judge Report - {{ run_id }}</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }
        .container { max-width: 1200px; margin: auto; background: white; padding: 30px; border-radius: 8px; }
        h1 { color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }
        h2 { color: #555; margin-top: 30px; }
        table { border-collapse: collapse; width: 100%; margin: 15px 0; }
        th, td { border: 1px solid #ddd; padding: 10px; text-align: left; }
        th { background: #4CAF50; color: white; }
        tr:nth-child(even) { background: #f9f9f9; }
        .metric { display: inline-block; margin: 10px 20px 10px 0; padding: 15px; background: #e8f5e9; border-radius: 5px; }
        .metric-value { font-size: 24px; font-weight: bold; color: #2e7d32; }
        .winner { background: #fff3e0; padding: 15px; border-radius: 5px; margin: 15px 0; }
        img { max-width: 100%; margin: 15px 0; }
    </style>
</head>
<body>
<div class="container">
    <h1>LLM-as-Judge Evaluation Report</h1>
    <p><strong>Run ID:</strong> {{ run_id }}</p>
    <p><strong>Suite:</strong> {{ suite_name }}</p>
    <p><strong>Mode:</strong> {{ judging_mode }}</p>
    <p><strong>Generated:</strong> {{ created_at }}</p>

    <h2>Aggregate Metrics</h2>
    <div class="metric"><div class="metric-value">{{ "%.2f"|format(mean_score) }}</div>Mean Score</div>
    <div class="metric"><div class="metric-value">{{ "%.2f"|format(median_score) }}</div>Median Score</div>
    <div class="metric"><div class="metric-value">{{ "%.1f%%"|format(pass_rate * 100) }}</div>Pass Rate</div>
    <div class="metric"><div class="metric-value">{{ total_cases }}</div>Total Cases</div>

    {% if winner_declaration %}
    <div class="winner">
        <h2>Winner Declaration</h2>
        <p><strong>Winner:</strong> {{ winner_declaration.winner }}</p>
        <p><strong>Statistically Significant:</strong> {{ winner_declaration.statistically_significant }}</p>
        <p><strong>p-value:</strong> {{ "%.4f"|format(winner_declaration.p_value) }}</p>
    </div>
    {% endif %}

    <h2>Charts</h2>
    {% for chart in charts %}
    <img src="{{ chart }}" alt="Chart"/>
    {% endfor %}

    <h2>Per-Case Results</h2>
    <table>
        <tr><th>Case ID</th><th>Overall Score</th><th>Confidence</th><th>Winner</th><th>Latency (ms)</th></tr>
        {% for case in cases %}
        <tr>
            <td>{{ case.case_id }}</td>
            <td>{{ "%.2f"|format(case.overall_score) }}</td>
            <td>{{ "%.2f"|format(case.confidence) }}</td>
            <td>{{ case.winner or "N/A" }}</td>
            <td>{{ "%.1f"|format(case.latency_ms) }}</td>
        </tr>
        {% endfor %}
    </table>
</div>
</body>
</html>
"""


class ReportGenerator:
    """Generate evaluation reports in multiple formats."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.reports_dir = Path(self.settings.reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate_all(self, run: EvaluationRun) -> dict[str, str]:
        run_dir = self.reports_dir / run.run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        paths: dict[str, str] = {}

        json_path = run_dir / "report.json"
        self._write_json(run, json_path)
        paths["json"] = str(json_path)

        csv_path = run_dir / "results.csv"
        self._write_csv(run.results, csv_path)
        paths["csv"] = str(csv_path)

        md_path = run_dir / "report.md"
        self._write_markdown(run, md_path)
        paths["markdown"] = str(md_path)

        chart_paths = self._generate_charts(run, run_dir)
        paths["charts"] = str(run_dir / "charts")

        html_path = run_dir / "report.html"
        self._write_html(run, html_path, chart_paths)
        paths["html"] = str(html_path)

        return paths

    def _write_json(self, run: EvaluationRun, path: Path) -> None:
        path.write_text(
            json.dumps(run.model_dump(mode="json"), indent=2, default=str),
            encoding="utf-8",
        )

    def _write_csv(self, results: list[CaseEvaluationResult], path: Path) -> None:
        rows = []
        for r in results:
            row: dict[str, Any] = {
                "case_id": r.case_id,
                "overall_score": r.judge_output.overall_score,
                "confidence": r.judge_output.confidence,
                "winner": r.judge_output.winner.value if r.judge_output.winner else "",
                "latency_ms": r.latency_ms,
                "retry_count": r.retry_count,
                "estimated_cost": r.estimated_cost,
            }
            for criterion in [
                "correctness",
                "faithfulness",
                "completeness",
                "instruction_following",
                "tone",
                "safety",
            ]:
                cs = getattr(r.judge_output.rubric, criterion)
                row[f"{criterion}_score"] = cs.score
                row[f"{criterion}_reason"] = cs.reason
            rows.append(row)

        pd.DataFrame(rows).to_csv(path, index=False)

    def _write_markdown(self, run: EvaluationRun, path: Path) -> None:
        agg = run.aggregate_metrics
        lines = [
            f"# LLM-as-Judge Evaluation Report",
            "",
            f"**Run ID:** {run.run_id}",
            f"**Suite:** {run.suite_name}",
            f"**Mode:** {run.judging_mode}",
            f"**Generated:** {run.created_at.isoformat()}",
            "",
            "## Aggregate Metrics",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Mean Score | {agg.mean_score:.2f} |",
            f"| Median Score | {agg.median_score:.2f} |",
            f"| Pass Rate | {agg.pass_rate:.1%} |",
            f"| Win Rate | {agg.win_rate:.1%} |",
            f"| Agreement Rate | {agg.agreement_rate:.1%} |",
            f"| Flip Rate | {agg.flip_rate:.1%} |",
            f"| Total Cases | {agg.total_cases} |",
            "",
            "## Bias Metrics",
            "",
            f"- Position Flip Rate: {agg.bias_metrics.position_flip_rate:.2f}",
            f"- Position Agreement: {agg.bias_metrics.position_agreement_rate:.2f}",
            f"- Verbosity Correlation: {agg.bias_metrics.verbosity_correlation:.2f}",
            f"- Sycophancy Rate: {agg.bias_metrics.sycophancy_rate:.2f}",
            f"- Self-Enhancement Warning: {agg.bias_metrics.self_enhancement_warning}",
            "",
        ]

        if run.winner_declaration:
            wd = run.winner_declaration
            lines.extend([
                "## Winner Declaration",
                "",
                f"- **Winner:** {wd.winner}",
                f"- **Model A Mean:** {wd.model_a_mean:.2f}",
                f"- **Model B Mean:** {wd.model_b_mean:.2f}",
                f"- **p-value:** {wd.p_value:.4f}",
                f"- **Significant:** {wd.statistically_significant}",
                "",
            ])

        lines.extend(["## Per-Case Results", ""])
        for r in run.results:
            lines.append(
                f"- **{r.case_id}**: score={r.judge_output.overall_score:.2f}, "
                f"confidence={r.judge_output.confidence:.2f}"
            )

        path.write_text("\n".join(lines), encoding="utf-8")

    def _write_html(
        self,
        run: EvaluationRun,
        path: Path,
        chart_paths: list[str],
    ) -> None:
        agg = run.aggregate_metrics
        template = Template(HTML_TEMPLATE)
        html = template.render(
            run_id=run.run_id,
            suite_name=run.suite_name,
            judging_mode=run.judging_mode,
            created_at=run.created_at.isoformat(),
            mean_score=agg.mean_score,
            median_score=agg.median_score,
            pass_rate=agg.pass_rate,
            total_cases=agg.total_cases,
            winner_declaration=run.winner_declaration,
            charts=[Path(c).name for c in chart_paths],
            cases=[
                {
                    "case_id": r.case_id,
                    "overall_score": r.judge_output.overall_score,
                    "confidence": r.judge_output.confidence,
                    "winner": r.judge_output.winner.value if r.judge_output.winner else None,
                    "latency_ms": r.latency_ms,
                }
                for r in run.results
            ],
        )
        path.write_text(html, encoding="utf-8")

    def _generate_charts(
        self, run: EvaluationRun, run_dir: Path
    ) -> list[str]:
        charts_dir = run_dir / "charts"
        charts_dir.mkdir(exist_ok=True)
        paths: list[str] = []

        scores = [r.judge_output.overall_score for r in run.results]
        if scores:
            paths.append(self._plot_score_distribution(scores, charts_dir))
            paths.append(self._plot_score_histogram(scores, charts_dir))

        agg = run.aggregate_metrics
        if agg.bias_metrics.score_distribution:
            paths.append(
                self._plot_bias_distribution(agg.bias_metrics.score_distribution, charts_dir)
            )

        paths.append(self._plot_criterion_scores(run.results, charts_dir))
        paths.append(self._plot_confidence_vs_score(run.results, charts_dir))

        if agg.flip_rate > 0 or agg.agreement_rate > 0:
            paths.append(self._plot_flip_rate(agg, charts_dir))

        if agg.bias_metrics.verbosity_correlation != 0:
            paths.append(
                self._plot_verbosity_bias(run.results, agg.bias_metrics.verbosity_correlation, charts_dir)
            )

        paths.append(self._plot_correlation_heatmap(run.results, charts_dir))
        paths.append(self._plot_agreement_matrix(run.results, charts_dir))

        return paths

    def _plot_score_distribution(self, scores: list[float], charts_dir: Path) -> str:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.boxplot(scores, orientation="vertical")
        ax.set_title("Score Distribution")
        ax.set_ylabel("Overall Score")
        path = charts_dir / "score_distribution.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def _plot_score_histogram(self, scores: list[float], charts_dir: Path) -> str:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(scores, bins=10, edgecolor="black", alpha=0.7, color="#4CAF50")
        ax.set_title("Score Histogram")
        ax.set_xlabel("Overall Score")
        ax.set_ylabel("Frequency")
        path = charts_dir / "score_histogram.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def _plot_bias_distribution(
        self, distribution: dict[str, float], charts_dir: Path
    ) -> str:
        fig, ax = plt.subplots(figsize=(8, 5))
        labels = list(distribution.keys())
        values = list(distribution.values())
        ax.bar(labels, values, color="#FF9800")
        ax.set_title("Score Clustering Distribution")
        ax.set_ylabel("Proportion")
        path = charts_dir / "score_clustering.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def _plot_criterion_scores(
        self, results: list[CaseEvaluationResult], charts_dir: Path
    ) -> str:
        criteria = [
            "correctness",
            "faithfulness",
            "completeness",
            "instruction_following",
            "tone",
            "safety",
        ]
        averages = []
        for c in criteria:
            scores = [getattr(r.judge_output.rubric, c).score for r in results]
            averages.append(np.mean(scores))

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(criteria, averages, color="#2196F3")
        ax.set_title("Average Scores by Criterion")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 10)
        plt.xticks(rotation=45, ha="right")
        path = charts_dir / "criterion_scores.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def _plot_confidence_vs_score(
        self, results: list[CaseEvaluationResult], charts_dir: Path
    ) -> str:
        scores = [r.judge_output.overall_score for r in results]
        confidences = [r.judge_output.confidence for r in results]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(scores, confidences, alpha=0.7, color="#9C27B0")
        ax.set_title("Judge Consistency: Confidence vs Score")
        ax.set_xlabel("Overall Score")
        ax.set_ylabel("Confidence")
        path = charts_dir / "judge_consistency.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def _plot_flip_rate(self, agg: AggregateMetrics, charts_dir: Path) -> str:
        fig, ax = plt.subplots(figsize=(6, 5))
        labels = ["Agreement", "Flip"]
        values = [agg.agreement_rate, agg.flip_rate]
        ax.bar(labels, values, color=["#4CAF50", "#F44336"])
        ax.set_title("Position Bias: Agreement vs Flip Rate")
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1)
        path = charts_dir / "flip_rate.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def _plot_verbosity_bias(
        self,
        results: list[CaseEvaluationResult],
        correlation: float,
        charts_dir: Path,
    ) -> str:
        lengths = [len(r.raw_response) for r in results]
        scores = [r.judge_output.overall_score for r in results]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(lengths, scores, alpha=0.7, color="#FF5722")
        ax.set_title(f"Verbosity Bias (r={correlation:.3f})")
        ax.set_xlabel("Response Length (chars)")
        ax.set_ylabel("Overall Score")
        path = charts_dir / "verbosity_bias.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def _plot_correlation_heatmap(
        self, results: list[CaseEvaluationResult], charts_dir: Path
    ) -> str:
        criteria = [
            "correctness",
            "faithfulness",
            "completeness",
            "instruction_following",
            "tone",
            "safety",
        ]
        n = len(criteria)
        matrix = np.zeros((n, n))

        for i, c1 in enumerate(criteria):
            for j, c2 in enumerate(criteria):
                s1 = [getattr(r.judge_output.rubric, c1).score for r in results]
                s2 = [getattr(r.judge_output.rubric, c2).score for r in results]
                if len(s1) > 1:
                    corr = np.corrcoef(s1, s2)[0, 1]
                    matrix[i, j] = corr if not np.isnan(corr) else 0.0

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(matrix, cmap="RdYlGn", vmin=-1, vmax=1)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(criteria, rotation=45, ha="right")
        ax.set_yticklabels(criteria)
        ax.set_title("Criterion Correlation Heatmap")
        fig.colorbar(im)
        path = charts_dir / "correlation_heatmap.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def _plot_agreement_matrix(
        self, results: list[CaseEvaluationResult], charts_dir: Path
    ) -> str:
        """Plot inter-criterion agreement matrix across evaluated cases."""
        criteria = [
            "correctness",
            "faithfulness",
            "completeness",
            "instruction_following",
            "tone",
            "safety",
        ]
        n = len(criteria)
        matrix = np.zeros((n, n))

        for i, c1 in enumerate(criteria):
            for j, c2 in enumerate(criteria):
                s1 = [getattr(r.judge_output.rubric, c1).score for r in results]
                s2 = [getattr(r.judge_output.rubric, c2).score for r in results]
                if len(s1) > 1 and len(set(s1)) > 1 and len(set(s2)) > 1:
                    corr = np.corrcoef(s1, s2)[0, 1]
                    matrix[i, j] = corr if not np.isnan(corr) else 0.0
                elif i == j:
                    matrix[i, j] = 1.0

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(criteria, rotation=45, ha="right")
        ax.set_yticklabels(criteria)
        ax.set_title("Agreement Matrix (Criterion Correlation)")
        fig.colorbar(im)
        path = charts_dir / "agreement_matrix.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def list_reports(self) -> list[dict[str, str]]:
        reports = []
        for run_dir in self.reports_dir.iterdir():
            if run_dir.is_dir():
                json_path = run_dir / "report.json"
                if json_path.exists():
                    data = json.loads(json_path.read_text(encoding="utf-8"))
                    reports.append({
                        "run_id": data.get("run_id", run_dir.name),
                        "suite_name": data.get("suite_name", ""),
                        "created_at": data.get("created_at", ""),
                        "path": str(run_dir),
                    })
        return reports
