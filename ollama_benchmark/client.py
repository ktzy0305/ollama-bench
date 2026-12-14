import json
import time

import httpx

from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.schemas import (
    ChatRequest,
    ChatStreamChunk,
    GenerateRequest,
    StreamChunk,
    TimingResult,
)


class OllamaClient:
    def __init__(self, config: BenchmarkConfig) -> None:
        self._base_url = config.base_url.rstrip("/")
        self._timeout = config.request_timeout

    @staticmethod
    def _tokens_per_second(count: int | None, duration_ns: int | None) -> float:
        if count is None or duration_ns is None or duration_ns <= 0:
            return 0.0
        return count / (duration_ns / 1e9)

    def health_check(self) -> bool:
        """Return True if Ollama is reachable."""
        try:
            resp = httpx.get(f"{self._base_url}/api/tags", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    def get_version(self) -> str | None:
        """Return Ollama version string, or None on failure."""
        try:
            resp = httpx.get(f"{self._base_url}/api/version", timeout=5.0)
            resp.raise_for_status()
            return resp.json().get("version")
        except Exception:
            return None

    def list_models(self) -> list[str]:
        """Return the names of all locally available models."""
        try:
            resp = httpx.get(f"{self._base_url}/api/tags", timeout=5.0)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", [])]
        except Exception:
            return []

    def is_model_available(self, model: str) -> bool:
        """Return True if the model is already pulled locally."""
        available = self.list_models()
        # Match on full name or base name without tag (e.g. "llama3.2:3b" or "llama3.2")
        return any(
            m == model or m.split(":")[0] == model.split(":")[0] for m in available
        )

    def pull_model(self, model: str) -> None:
        """Pull a model, streaming progress lines to stdout."""
        with httpx.Client(timeout=None) as client:
            with client.stream(
                "POST",
                f"{self._base_url}/api/pull",
                json={"name": model, "stream": True},
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    status = data.get("status", "")
                    completed = data.get("completed")
                    total = data.get("total")
                    if completed and total:
                        pct = completed / total * 100
                        print(f"\r  {status}: {pct:.1f}%", end="", flush=True)
                    elif status:
                        print(f"\r  {status:<60}", end="", flush=True)
                print()  # newline after progress

    def unload_model(self, model: str) -> None:
        """Force the model out of memory by setting keep_alive to 0."""
        payload = {
            "model": model,
            "prompt": "",
            "stream": False,
            "keep_alive": "0",
        }
        try:
            httpx.post(
                f"{self._base_url}/api/generate",
                json=payload,
                timeout=self._timeout,
            )
        except Exception:
            pass  # Best-effort unload; model may not have been loaded

    def generate_streaming(self, request: GenerateRequest) -> TimingResult:
        """
        Send a streaming generate request and return precise timing measurements.

        TTFT is measured from the moment the request is sent to the arrival of
        the first non-empty response chunk.
        """
        payload = request.model_dump()
        url = f"{self._base_url}/api/generate"

        accumulated_text = ""
        ttft_seconds: float | None = None
        tokens_generated = 0
        tokens_per_second = 0.0
        decode_tokens_per_second = 0.0
        prefill_tokens_per_second = 0.0
        prompt_tokens = 0
        load_duration_seconds: float | None = None

        t0 = time.perf_counter()
        t_end = t0  # fallback: overwritten by the done chunk; guards against streams that end without one

        with httpx.Client(timeout=self._timeout) as client:
            with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    try:
                        data = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue

                    chunk = StreamChunk.model_validate(data)

                    # Record TTFT on first non-empty response token.
                    # Always update t_end so the stream-end time is captured
                    # even when the final done=True chunk is never sent (e.g.
                    # phi4-mini-reasoning on the Ollama 0.20.0 MLX backend).
                    t_end = time.perf_counter()

                    if ttft_seconds is None and chunk.response:
                        ttft_seconds = t_end - t0

                    accumulated_text += chunk.response

                    if chunk.done:
                        if chunk.eval_count is not None:
                            tokens_generated = chunk.eval_count
                        decode_tokens_per_second = self._tokens_per_second(
                            chunk.eval_count, chunk.eval_duration
                        )
                        tokens_per_second = decode_tokens_per_second
                        prefill_tokens_per_second = self._tokens_per_second(
                            chunk.prompt_eval_count, chunk.prompt_eval_duration
                        )
                        if chunk.prompt_eval_count is not None:
                            prompt_tokens = chunk.prompt_eval_count
                        if chunk.load_duration is not None:
                            load_duration_seconds = chunk.load_duration / 1e9
                        break

        total_seconds = t_end - t0
        if ttft_seconds is None:
            ttft_seconds = total_seconds

        return TimingResult(
            ttft_seconds=ttft_seconds,
            total_seconds=total_seconds,
            tokens_generated=tokens_generated,
            tokens_per_second=tokens_per_second,
            decode_tokens_per_second=decode_tokens_per_second,
            prefill_tokens_per_second=prefill_tokens_per_second,
            prompt_tokens=prompt_tokens,
            load_duration_seconds=load_duration_seconds,
            raw_response_text=accumulated_text,
        )

    def chat_streaming(self, request: ChatRequest) -> TimingResult:
        """
        Send a streaming /api/chat request and return precise timing measurements.

        Uses the chat endpoint so the model receives properly role-formatted
        messages rather than a raw prompt string. This is required for
        instruction-tuned models (including reasoning models) to follow
        structured-output and coding task instructions reliably.

        TTFT is measured to the first non-empty content token in the assistant
        message. Thinking tokens from reasoning models arrive in
        chunk.message.thinking and are excluded from the visible response text.
        """
        payload = request.model_dump()
        url = f"{self._base_url}/api/chat"

        accumulated_text = ""
        accumulated_thinking = ""
        ttft_seconds: float | None = None
        thinking_ttft_seconds: float | None = None
        tokens_generated = 0
        tokens_per_second = 0.0
        decode_tokens_per_second = 0.0
        prefill_tokens_per_second = 0.0
        prompt_tokens = 0
        load_duration_seconds: float | None = None

        t0 = time.perf_counter()
        t_end = (
            t0  # updated on every chunk; guards against streams without a done chunk
        )

        with httpx.Client(timeout=self._timeout) as client:
            with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    try:
                        data = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue

                    chunk = ChatStreamChunk.model_validate(data)
                    t_end = time.perf_counter()

                    thinking = chunk.message.thinking or ""
                    content = chunk.message.content

                    # Track time to first thinking token (reasoning chain starts).
                    if thinking_ttft_seconds is None and thinking:
                        thinking_ttft_seconds = t_end - t0

                    # Track time to first visible content token (user sees output).
                    if ttft_seconds is None and content:
                        ttft_seconds = t_end - t0

                    accumulated_thinking += thinking
                    accumulated_text += content

                    if chunk.done:
                        if chunk.eval_count is not None:
                            tokens_generated = chunk.eval_count
                        decode_tokens_per_second = self._tokens_per_second(
                            chunk.eval_count, chunk.eval_duration
                        )
                        tokens_per_second = decode_tokens_per_second
                        prefill_tokens_per_second = self._tokens_per_second(
                            chunk.prompt_eval_count, chunk.prompt_eval_duration
                        )
                        if chunk.prompt_eval_count is not None:
                            prompt_tokens = chunk.prompt_eval_count
                        if chunk.load_duration is not None:
                            load_duration_seconds = chunk.load_duration / 1e9
                        break

        total_seconds = t_end - t0
        if ttft_seconds is None:
            ttft_seconds = total_seconds

        # Estimate thinking token count from character length when Ollama does
        # not expose a separate thinking eval_count (rough ~4 chars/token).
        thinking_tokens = len(accumulated_thinking) // 4 if accumulated_thinking else 0

        return TimingResult(
            ttft_seconds=ttft_seconds,
            total_seconds=total_seconds,
            tokens_generated=tokens_generated,
            tokens_per_second=tokens_per_second,
            decode_tokens_per_second=decode_tokens_per_second,
            prefill_tokens_per_second=prefill_tokens_per_second,
            prompt_tokens=prompt_tokens,
            load_duration_seconds=load_duration_seconds,
            raw_response_text=accumulated_text,
            thinking_ttft_seconds=thinking_ttft_seconds,
            thinking_tokens=thinking_tokens,
            thinking_text=accumulated_thinking,
        )
