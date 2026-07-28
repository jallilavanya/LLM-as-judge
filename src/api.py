"""FastAPI application for the LLM-as-Judge evaluation pipeline."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from src.bias import BiasMitigator
from src.config import JudgingMode, Settings, get_settings
from src.judge import Judge, create_llm_client
from src.metrics import MetricsCalculator
from src.parser import load_test_suite
from src.reporter import ReportGenerator
from src.schemas import (
    CompareRequest,
    EvaluateRequest,
    JudgeRequest,
    TestCase,
)
from src.validator import JudgeValidator

app = FastAPI(
    title="LLM-as-Judge Evaluation Pipeline",
    description="Automated LLM evaluation with bias mitigation and statistical comparison",
    version="1.0.0",
)


@lru_cache
def get_judge_service() -> Judge:
    return Judge()


@lru_cache
def get_metrics_service() -> MetricsCalculator:
    return MetricsCalculator()


@lru_cache
def get_report_service() -> ReportGenerator:
    return ReportGenerator()


@lru_cache
def get_validator_service() -> JudgeValidator:
    return JudgeValidator()


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "llm-as-judge"}


@app.post("/judge")
async def judge_single(
    request: JudgeRequest,
    judge: Judge = Depends(get_judge_service),
) -> dict[str, Any]:
    mode = JudgingMode(request.mode) if request.mode else None
    try:
        result = await judge.evaluate(request.case, mode)
        return result.model_dump(mode="json")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/compare")
async def compare_models(
    request: CompareRequest,
    judge: Judge = Depends(get_judge_service),
    metrics: MetricsCalculator = Depends(get_metrics_service),
    reporter: ReportGenerator = Depends(get_report_service),
) -> dict[str, Any]:
    settings = get_settings()
    bias_mitigator = BiasMitigator(judge, settings)

    results: list = []
    position_metrics_list: list[dict[str, float]] = []

    for case in request.cases:
        if settings.position_bias_mitigation and case.model_output_b:
            result, pos_metrics = await bias_mitigator.pairwise_with_flip(case)
            position_metrics_list.append(pos_metrics)
        else:
            result = await judge.evaluate(case, JudgingMode.PAIRWISE)
        results.append(result)

    scores_a = [r.judge_output.overall_score for r in results]
    scores_b = [
        r.judge_output.metadata.get("model_b_score", r.judge_output.overall_score)
        for r in results
    ]

    winner = metrics.declare_winner(
        scores_a,
        scores_b,
        request.model_a_name,
        request.model_b_name,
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
        request.cases, results, position_metrics=avg_pos
    )
    aggregate = metrics.compute_aggregate(results, bias_metrics)
    run = metrics.create_evaluation_run(
        suite_name="comparison",
        judging_mode="pairwise",
        results=results,
        aggregate_metrics=aggregate,
        winner_declaration=winner,
    )
    report_paths = reporter.generate_all(run)

    return {
        "run_id": run.run_id,
        "winner_declaration": winner.model_dump(),
        "aggregate_metrics": aggregate.model_dump(),
        "results": [r.model_dump(mode="json") for r in results],
        "report_paths": report_paths,
    }


@app.post("/evaluate")
async def evaluate_suite(
    request: EvaluateRequest,
    judge: Judge = Depends(get_judge_service),
    metrics: MetricsCalculator = Depends(get_metrics_service),
    reporter: ReportGenerator = Depends(get_report_service),
) -> dict[str, Any]:
    settings = get_settings()

    if request.suite:
        suite = request.suite
    elif request.suite_path:
        suite = load_test_suite(request.suite_path)
    else:
        raise HTTPException(status_code=400, detail="No suite provided")

    mode_str = request.mode or suite.judging_mode or settings.judging_mode.value
    mode = JudgingMode(mode_str)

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
    aggregate = metrics.compute_aggregate(results, bias_metrics)
    run = metrics.create_evaluation_run(
        suite_name=suite.name,
        judging_mode=mode.value,
        results=results,
        aggregate_metrics=aggregate,
    )
    report_paths = reporter.generate_all(run)

    return {
        "run_id": run.run_id,
        "suite_name": suite.name,
        "judging_mode": mode.value,
        "aggregate_metrics": aggregate.model_dump(),
        "results_count": len(results),
        "report_paths": report_paths,
    }


@app.get("/metrics")
async def get_metrics(
    run_id: str | None = None,
    reporter: ReportGenerator = Depends(get_report_service),
) -> dict[str, Any]:
    if run_id:
        report_path = reporter.reports_dir / run_id / "report.json"
        if not report_path.exists():
            raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
        import json

        data = json.loads(report_path.read_text(encoding="utf-8"))
        return {"run_id": run_id, "metrics": data.get("aggregate_metrics", {})}

    reports = reporter.list_reports()
    return {"reports": reports}


@app.get("/reports")
async def list_reports(
    reporter: ReportGenerator = Depends(get_report_service),
) -> dict[str, Any]:
    return {"reports": reporter.list_reports()}


@app.get("/reports/{run_id}")
async def get_report(
    run_id: str,
    reporter: ReportGenerator = Depends(get_report_service),
) -> JSONResponse:
    report_path = reporter.reports_dir / run_id / "report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail=f"Report {run_id} not found")

    import json

    data = json.loads(report_path.read_text(encoding="utf-8"))
    return JSONResponse(content=data)
