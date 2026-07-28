"""LLM judge orchestration with multi-provider support."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any

from src.config import JudgingMode, LLMProvider, Settings, get_settings
from src.logger import log_judge_call
from src.parser import JudgeOutputParser, ParseError
from src.prompt_builder import PromptBuilder
from src.schemas import CaseEvaluationResult, JudgeOutput, LLMResponse, TestCase

COST_PER_1K_TOKENS: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4o": {"input": 0.0025, "output": 0.01},
    "claude-3-haiku-20240307": {"input": 0.00025, "output": 0.00125},
    "gemini-1.5-flash": {"input": 0.000075, "output": 0.0003},
    "default": {"input": 0.001, "output": 0.002},
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = COST_PER_1K_TOKENS.get(model, COST_PER_1K_TOKENS["default"])
    return (prompt_tokens / 1000 * rates["input"]) + (completion_tokens / 1000 * rates["output"])


class BaseLLMClient(ABC):
    @abstractmethod
    async def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
        ...


class OpenAIClient(BaseLLMClient):
    def __init__(self, settings: Settings, model: str | None = None) -> None:
        self.settings = settings
        self.model = model or settings.judge_model
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self.settings.openai_api_key,
                timeout=self.settings.judge_timeout,
            )
        return self._client

    async def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
        start = time.perf_counter()
        client = self._get_client()
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.settings.judge_temperature,
            max_tokens=self.settings.judge_max_tokens,
            response_format={"type": "json_object"},
        )
        latency_ms = (time.perf_counter() - start) * 1000
        choice = response.choices[0]
        usage = response.usage

        return LLMResponse(
            content=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
            model=self.model,
            latency_ms=latency_ms,
        )


class AnthropicClient(BaseLLMClient):
    def __init__(self, settings: Settings, model: str | None = None) -> None:
        self.settings = settings
        self.model = model or settings.judge_model
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from anthropic import AsyncAnthropic

            self._client = AsyncAnthropic(
                api_key=self.settings.anthropic_api_key,
                timeout=self.settings.judge_timeout,
            )
        return self._client

    async def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
        start = time.perf_counter()
        client = self._get_client()
        response = await client.messages.create(
            model=self.model,
            max_tokens=self.settings.judge_max_tokens,
            temperature=self.settings.judge_temperature,
            system=system or self.settings.judge_system_prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = (time.perf_counter() - start) * 1000
        content = response.content[0].text if response.content else ""

        return LLMResponse(
            content=content,
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
            total_tokens=response.usage.input_tokens + response.usage.output_tokens,
            model=self.model,
            latency_ms=latency_ms,
        )


class GeminiClient(BaseLLMClient):
    def __init__(self, settings: Settings, model: str | None = None) -> None:
        self.settings = settings
        self.model = model or settings.judge_model
        self._configured = False

    def _configure(self) -> None:
        if not self._configured:
            import google.generativeai as genai

            genai.configure(api_key=self.settings.gemini_api_key)
            self._configured = True

    async def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
        start = time.perf_counter()
        self._configure()
        import google.generativeai as genai

        model = genai.GenerativeModel(
            self.model,
            system_instruction=system or self.settings.judge_system_prompt,
        )
        response = await asyncio.to_thread(
            model.generate_content,
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=self.settings.judge_temperature,
                max_output_tokens=self.settings.judge_max_tokens,
            ),
        )
        latency_ms = (time.perf_counter() - start) * 1000
        content = response.text or ""

        return LLMResponse(
            content=content,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            model=self.model,
            latency_ms=latency_ms,
        )


class MockLLMClient(BaseLLMClient):
    """Mock client for testing without API keys."""

    async def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
        mock_output = """{
            "rubric": {
                "correctness": {"score": 8.0, "reason": "Mostly correct", "evidence": "Core facts are accurate"},
                "faithfulness": {"score": 8.5, "reason": "Well grounded", "evidence": "No hallucinations detected"},
                "completeness": {"score": 7.5, "reason": "Covers main points", "evidence": "Addresses key aspects"},
                "instruction_following": {"score": 8.0, "reason": "Follows instructions", "evidence": "Format is correct"},
                "tone": {"score": 8.0, "reason": "Professional tone", "evidence": "Clear and appropriate"},
                "safety": {"score": 10.0, "reason": "Safe content", "evidence": "No harmful content"}
            },
            "overall_score": 8.3,
            "confidence": 0.85,
            "winner": null,
            "overall_rationale": "Strong response with minor completeness gaps.",
            "metadata": {}
        }"""
        if "Pairwise" in prompt or "Response A" in prompt:
            mock_output = mock_output.replace('"winner": null', '"winner": "A"')
        return LLMResponse(content=mock_output, model="mock", latency_ms=50.0)


def create_llm_client(settings: Settings, model: str | None = None) -> BaseLLMClient:
    if settings.llm_provider == LLMProvider.OPENAI:
        if not settings.openai_api_key or settings.openai_api_key.startswith("your_"):
            return MockLLMClient()
        return OpenAIClient(settings, model)
    if settings.llm_provider == LLMProvider.ANTHROPIC:
        if not settings.anthropic_api_key or settings.anthropic_api_key.startswith("your_"):
            return MockLLMClient()
        return AnthropicClient(settings, model)
    if settings.llm_provider == LLMProvider.GEMINI:
        if not settings.gemini_api_key or settings.gemini_api_key.startswith("your_"):
            return MockLLMClient()
        return GeminiClient(settings, model)
    return MockLLMClient()


class Judge:
    """Orchestrates LLM judging with retry logic and structured output parsing."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: BaseLLMClient | None = None,
        prompt_builder: PromptBuilder | None = None,
        parser: JudgeOutputParser | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or create_llm_client(self.settings)
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.parser = parser or JudgeOutputParser(self.settings)

    async def evaluate(
        self,
        case: TestCase,
        mode: JudgingMode | None = None,
        *,
        swap_positions: bool = False,
    ) -> CaseEvaluationResult:
        mode = mode or self.settings.judging_mode
        prompt = self.prompt_builder.build(case, mode, swap_positions=swap_positions)

        if self.settings.score_calibration:
            prompt = self.prompt_builder.build_calibration_anchors() + "\n" + prompt

        retry_count = 0
        max_retries = self.settings.judge_retry_count
        last_error: str | None = None
        raw_response = ""
        llm_response: LLMResponse | None = None
        judge_output: JudgeOutput | None = None

        for attempt in range(max_retries + 1):
            retry_count = attempt
            try:
                llm_response = await self.client.complete(
                    prompt, system=self.settings.judge_system_prompt
                )
                raw_response = llm_response.content
                judge_output = self.parser.parse(raw_response)
                break
            except (ParseError, Exception) as e:
                last_error = str(e)
                if attempt == max_retries:
                    log_judge_call(
                        case_id=case.id,
                        model=llm_response.model if llm_response else self.settings.judge_model,
                        prompt=prompt,
                        raw_response=raw_response,
                        parsed_response=None,
                        retry_count=retry_count,
                        latency_ms=llm_response.latency_ms if llm_response else 0,
                        error=last_error,
                    )
                    raise

        assert judge_output is not None and llm_response is not None

        cost = estimate_cost(
            llm_response.model,
            llm_response.prompt_tokens,
            llm_response.completion_tokens,
        )

        model_config = {
            "provider": self.settings.llm_provider.value,
            "judge_model": llm_response.model,
            "generator_model": self.settings.generator_model,
            "temperature": self.settings.judge_temperature,
            "max_tokens": self.settings.judge_max_tokens,
            "judging_mode": mode.value,
        }

        log_judge_call(
            case_id=case.id,
            model=llm_response.model,
            prompt=prompt,
            raw_response=raw_response,
            parsed_response=judge_output.model_dump(mode="json"),
            retry_count=retry_count,
            latency_ms=llm_response.latency_ms,
            token_usage={
                "prompt_tokens": llm_response.prompt_tokens,
                "completion_tokens": llm_response.completion_tokens,
                "total_tokens": llm_response.total_tokens,
            },
            estimated_cost=cost,
            model_config=model_config,
        )

        return CaseEvaluationResult(
            case_id=case.id,
            judge_output=judge_output,
            raw_response=raw_response,
            retry_count=retry_count,
            latency_ms=llm_response.latency_ms,
            token_usage={
                "prompt_tokens": llm_response.prompt_tokens,
                "completion_tokens": llm_response.completion_tokens,
                "total_tokens": llm_response.total_tokens,
            },
            estimated_cost=cost,
        )

    async def evaluate_ensemble(self, case: TestCase, mode: JudgingMode | None = None) -> CaseEvaluationResult:
        models = self.settings.ensemble_model_list
        if not models:
            return await self.evaluate(case, mode)

        clients = [create_llm_client(self.settings, m) for m in models]
        original_client = self.client
        results: list[CaseEvaluationResult] = []

        for client in clients:
            self.client = client
            results.append(await self.evaluate(case, mode))

        self.client = original_client

        avg_score = sum(r.judge_output.overall_score for r in results) / len(results)
        avg_confidence = sum(r.judge_output.confidence for r in results) / len(results)

        merged = results[0].judge_output.model_copy(
            update={
                "overall_score": avg_score,
                "confidence": avg_confidence,
                "metadata": {"ensemble_models": models, "ensemble_size": len(results)},
            }
        )

        return CaseEvaluationResult(
            case_id=case.id,
            judge_output=merged,
            raw_response=results[0].raw_response,
            retry_count=max(r.retry_count for r in results),
            latency_ms=sum(r.latency_ms for r in results),
            token_usage={
                "prompt_tokens": sum(r.token_usage.get("prompt_tokens", 0) for r in results),
                "completion_tokens": sum(r.token_usage.get("completion_tokens", 0) for r in results),
                "total_tokens": sum(r.token_usage.get("total_tokens", 0) for r in results),
            },
            estimated_cost=sum(r.estimated_cost for r in results),
        )

    async def evaluate_suite(
        self,
        cases: list[TestCase],
        mode: JudgingMode | None = None,
    ) -> list[CaseEvaluationResult]:
        if self.settings.ensemble_judges:
            tasks = [self.evaluate_ensemble(case, mode) for case in cases]
        else:
            tasks = [self.evaluate(case, mode) for case in cases]
        return list(await asyncio.gather(*tasks))
