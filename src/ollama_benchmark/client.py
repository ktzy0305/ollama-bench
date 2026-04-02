from __future__ import annotations

import json
import time

import httpx

from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.models import GenerateRequest, StreamChunk, TimingResult


class OllamaClient:
    def __init__(self, config: BenchmarkConfig) -> None:
        self._base_url = config.base_url.rstrip("/")
        self._timeout = config.request_timeout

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
        prompt_tokens = 0
        load_duration_seconds: float | None = None

        t0 = time.perf_counter()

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

                    # Record TTFT on first token
                    if ttft_seconds is None and chunk.response:
                        ttft_seconds = time.perf_counter() - t0

                    accumulated_text += chunk.response

                    if chunk.done:
                        t_end = time.perf_counter()
                        if chunk.eval_count is not None:
                            tokens_generated = chunk.eval_count
                        if chunk.eval_duration and chunk.eval_duration > 0:
                            tokens_per_second = chunk.eval_count / (
                                chunk.eval_duration / 1e9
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
            prompt_tokens=prompt_tokens,
            load_duration_seconds=load_duration_seconds,
            raw_response_text=accumulated_text,
        )
