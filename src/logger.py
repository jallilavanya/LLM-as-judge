"""Structured logging configuration using Loguru."""

import sys
from pathlib import Path
from typing import Any

from loguru import logger

from src.config import Settings, get_settings


def setup_logger(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    log_dir = Path(settings.logs_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.add(
        sys.stderr,
        level=settings.log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
    )
    logger.add(
        log_dir / "judge_{time:YYYY-MM-DD}.log",
        rotation="00:00",
        retention="30 days",
        level=settings.log_level,
        serialize=True,
    )


def log_judge_call(
    *,
    case_id: str,
    model: str,
    prompt: str,
    raw_response: str,
    parsed_response: dict[str, Any] | None,
    retry_count: int,
    latency_ms: float,
    token_usage: dict[str, int] | None = None,
    estimated_cost: float | None = None,
    model_config: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    payload = {
        "case_id": case_id,
        "model": model,
        "model_config": model_config or {},
        "prompt": prompt,
        "raw_response": raw_response,
        "parsed_response": parsed_response,
        "retry_count": retry_count,
        "latency_ms": latency_ms,
        "token_usage": token_usage or {},
        "estimated_cost": estimated_cost,
        "error": error,
    }
    if error:
        logger.error("Judge call failed: {}", payload)
    else:
        logger.info("Judge call completed: {}", payload)


setup_logger()
