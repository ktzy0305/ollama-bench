"""
Integration tests — require a live Ollama instance at localhost:11434
with the configured model available.

Run with:
    pytest tests/integration/ -v
"""

import pytest

from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.schemas import GenerateRequest


@pytest.fixture
def config() -> BenchmarkConfig:
    return BenchmarkConfig(model="llama3.2:3b", request_timeout=60.0)


@pytest.fixture
def client(config: BenchmarkConfig) -> OllamaClient:
    return OllamaClient(config)


class TestOllamaClientIntegration:
    def test_health_check(self, client):
        assert client.health_check() is True

    def test_get_version(self, client):
        version = client.get_version()
        assert version is not None
        assert isinstance(version, str)
        assert len(version) > 0

    def test_generate_streaming_returns_valid_timing(self, client, config):
        request = GenerateRequest(
            model=config.model,
            prompt="What is 2 + 2? Answer with just the number.",
            options={"temperature": 0, "seed": 42, "num_predict": 10},
        )
        timing = client.generate_streaming(request)

        assert timing.ttft_seconds > 0
        assert timing.total_seconds >= timing.ttft_seconds
        assert timing.tokens_generated > 0
        assert timing.tokens_per_second > 0
        assert timing.decode_tokens_per_second > 0
        assert timing.prefill_tokens_per_second > 0
        assert len(timing.raw_response_text) > 0

    def test_unload_model_does_not_raise(self, client, config):
        # Unload should be best-effort and not raise
        client.unload_model(config.model)
