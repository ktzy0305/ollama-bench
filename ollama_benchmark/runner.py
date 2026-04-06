import uuid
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
            "num_ctx": self.config.num_ctx,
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
        self,
        prompt: str,
        extra_options: dict[str, Any],
        cache_bust: bool = False,
    ) -> ChatRequest:
        """Wrap a user prompt as a single-turn chat request for /api/chat.

        Args:
            prompt (str): The user message content.
            extra_options (dict[str, Any]): Additional Ollama options to merge.
            cache_bust (bool): When True, prepend a unique nonce system message
                so that Ollama's KV-prefix cache is invalidated for this run.
                This prevents repeated identical prompts from reusing cached
                prefill state, which would make later runs artificially fast and
                can cause reasoning-token bleed on models like phi4-mini-reasoning.

        Returns:
            ChatRequest: The constructed chat request.
        """
        options: dict[str, Any] = {
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "top_p": self.config.top_p,
            "num_ctx": self.config.num_ctx,
        }
        if self.config.disable_thinking:
            options["think"] = False
        options.update(extra_options)

        messages: list[ChatMessage] = []
        if cache_bust:
            # A unique system message changes the token sequence so Ollama must
            # recompute the full KV prefill even when the user prompt is identical.
            nonce = uuid.uuid4().hex
            messages.append(
                ChatMessage(role="system", content=f"[benchmark-run-id: {nonce}]")
            )
        messages.append(ChatMessage(role="user", content=prompt))

        return ChatRequest(
            model=self.config.model,
            messages=messages,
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
        cache_bust: bool = False,
    ) -> BenchmarkRunResult:
        """Run a single benchmark request and return its result.

        Args:
            prompt (str): The user prompt text.
            benchmark_name (str): Identifier for the benchmark type.
            category (str): Result category label.
            prompt_label (str): Human-readable prompt label for reporting.
            extra_options (dict[str, Any] | None): Extra Ollama model options.
            metadata (dict[str, Any] | None): Additional metadata to attach.
            pre_run_hook (Callable[[], None] | None): Optional callable invoked
                before the request (e.g. to unload the model for cold-start).
            mode (Literal["generate", "chat"]): Which Ollama endpoint to use.
            cache_bust (bool): When True, prepend a unique nonce system message
                to invalidate Ollama's KV-prefix cache for this run.

        Returns:
            BenchmarkRunResult: The timing, system stats, and metadata for this run.
        """
        if pre_run_hook is not None:
            pre_run_hook()

        stats_before = self._stats.snapshot()
        extra = extra_options or {}

        error: str | None = None
        timing: TimingResult | None = None
        try:
            if mode == "chat":
                timing = self.client.chat_streaming(
                    self._build_chat_request(prompt, extra, cache_bust=cache_bust)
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

        run_metadata = {
            "thinking_enabled": not self.config.disable_thinking,
            "cache_bust": cache_bust,
        }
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
        cache_bust: bool = False,
    ) -> list[BenchmarkRunResult]:
        """Run a prompt n times and return only the measured results.

        Args:
            prompt (str): The user prompt text.
            n (int): Number of measured runs to collect.
            benchmark_name (str): Identifier for the benchmark type.
            category (str): Result category label.
            prompt_label (str): Human-readable prompt label for reporting.
            warmup (int): Number of discarded warmup runs before measurement.
            extra_options (dict[str, Any] | None): Extra Ollama model options.
            pre_run_hook (Callable[[], None] | None): Called before each measured run.
            mode (Literal["generate", "chat"]): Which Ollama endpoint to use.
            cache_bust (bool): When True, inject a unique nonce system message per
                run (warmup and measured) to invalidate Ollama's KV-prefix cache.
                This is critical for reasoning models like phi4-mini-reasoning where
                cached prefill state bleeds reasoning tokens into subsequent runs.

        Returns:
            list[BenchmarkRunResult]: One result per measured run.
        """
        extra = extra_options or {}

        # Warmup runs (discarded) — also cache-busted so they don't seed the
        # cache for the first measured run.
        for _ in range(warmup):
            try:
                if mode == "chat":
                    self.client.chat_streaming(
                        self._build_chat_request(prompt, extra, cache_bust=cache_bust)
                    )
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
                cache_bust=cache_bust,
            )
            for _ in range(n)
        ]
