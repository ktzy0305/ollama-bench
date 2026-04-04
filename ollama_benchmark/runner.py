from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Literal

from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.schemas import (
    BenchmarkRunResult,
    ChatMessage,
    ChatRequest,
    GenerateRequest,
    TimingResult,
)
from ollama_benchmark.utils.system_stats import SystemStatsCollector


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig, client: OllamaClient) -> None:
        self.config = config
        self.client = client
        self._stats = SystemStatsCollector()
        self._version: str | None = None

    def set_version(self, version: str | None) -> None:
        self._version = version

    def _build_generate_request(
        self, prompt: str, extra_options: dict[str, Any]
    ) -> GenerateRequest:
        options: dict[str, Any] = {
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "top_p": self.config.top_p,
        }
        if self.config.disable_thinking:
            options["think"] = False
        options.update(extra_options)
        return GenerateRequest(
            model=self.config.model,
            prompt=prompt,
            stream=True,
            options=options,
        )

    def _build_chat_request(
        self, prompt: str, extra_options: dict[str, Any]
    ) -> ChatRequest:
        """Wrap a user prompt as a single-turn chat request for /api/chat."""
        options: dict[str, Any] = {
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "top_p": self.config.top_p,
        }
        if self.config.disable_thinking:
            options["think"] = False
        options.update(extra_options)
        return ChatRequest(
            model=self.config.model,
            messages=[ChatMessage(role="user", content=prompt)],
            stream=True,
            options=options,
        )

    def run_once(
        self,
        prompt: str,
        benchmark_name: str,
        category: str,
        prompt_label: str,
        extra_options: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pre_run_hook: Callable[[], None] | None = None,
        mode: Literal["generate", "chat"] = "generate",
    ) -> BenchmarkRunResult:
        if pre_run_hook is not None:
            pre_run_hook()

        stats_before = self._stats.snapshot()
        extra = extra_options or {}

        error: str | None = None
        timing: TimingResult | None = None
        try:
            if mode == "chat":
                timing = self.client.chat_streaming(
                    self._build_chat_request(prompt, extra)
                )
            else:
                timing = self.client.generate_streaming(
                    self._build_generate_request(prompt, extra)
                )
        except Exception as exc:
            error = str(exc)
            timing = TimingResult(
                ttft_seconds=0.0,
                total_seconds=0.0,
                tokens_generated=0,
                tokens_per_second=0.0,
                prompt_tokens=0,
            )

        stats_after = self._stats.snapshot()
        combined_stats = stats_before.model_copy(
            update={"rss_mb_after": stats_after.rss_mb_before}
        )

        run_metadata = {"thinking_enabled": not self.config.disable_thinking}
        run_metadata.update(metadata or {})

        return BenchmarkRunResult(
            benchmark_name=benchmark_name,
            category=category,
            timestamp=datetime.now(timezone.utc).isoformat(),
            model=self.config.model,
            ollama_version=self._version,
            prompt_label=prompt_label,
            timing=timing,
            system_stats=combined_stats,
            metadata=run_metadata,
            error=error,
        )

    def run_repeated(
        self,
        prompt: str,
        n: int,
        benchmark_name: str,
        category: str,
        prompt_label: str,
        warmup: int = 1,
        extra_options: dict[str, Any] | None = None,
        pre_run_hook: Callable[[], None] | None = None,
        mode: Literal["generate", "chat"] = "generate",
    ) -> list[BenchmarkRunResult]:
        extra = extra_options or {}

        # Warmup runs (discarded)
        for _ in range(warmup):
            try:
                if mode == "chat":
                    self.client.chat_streaming(self._build_chat_request(prompt, extra))
                else:
                    self.client.generate_streaming(
                        self._build_generate_request(prompt, extra)
                    )
            except Exception:
                pass

        # Measured runs
        return [
            self.run_once(
                prompt=prompt,
                benchmark_name=benchmark_name,
                category=category,
                prompt_label=prompt_label,
                extra_options=extra_options,
                pre_run_hook=pre_run_hook,
                mode=mode,
            )
            for _ in range(n)
        ]
