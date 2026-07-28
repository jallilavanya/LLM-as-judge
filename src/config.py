"""Application configuration loaded from environment variables."""

from enum import Enum
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


class JudgingMode(str, Enum):
    POINTWISE = "pointwise"
    PAIRWISE = "pairwise"
    REFERENCE_BASED = "reference_based"
    REFERENCE_FREE = "reference_free"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: LLMProvider = LLMProvider.OPENAI
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""

    judge_model: str = "gpt-4o-mini"
    generator_model: str = "gpt-4o-mini"
    judge_temperature: float = 0.0
    judge_max_tokens: int = 2048
    judge_timeout: int = 60
    judge_retry_count: int = 3
    judge_system_prompt: str = (
        "You are an expert LLM evaluator. Return only valid JSON matching the required schema."
    )

    judging_mode: JudgingMode = JudgingMode.POINTWISE
    ensemble_judges: bool = False
    ensemble_models: str = ""

    position_bias_mitigation: bool = True
    verbosity_bias_mitigation: bool = True
    score_calibration: bool = True

    pass_threshold: float = 7.0
    reports_dir: str = "reports"
    logs_dir: str = "logs"
    log_level: str = "INFO"

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @property
    def ensemble_model_list(self) -> list[str]:
        return [m.strip() for m in self.ensemble_models.split(",") if m.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
