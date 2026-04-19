import pytest

from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import BenchmarkConfig


@pytest.fixture
def client() -> OllamaClient:
    return OllamaClient(BenchmarkConfig(model="test-model"))


def test_tokens_per_second_returns_zero_for_missing_values(client: OllamaClient):
    assert client._tokens_per_second(None, 1_000_000_000) == 0.0
    assert client._tokens_per_second(10, None) == 0.0
    assert client._tokens_per_second(10, 0) == 0.0


def test_tokens_per_second_computes_tokens_per_second(client: OllamaClient):
    assert client._tokens_per_second(400, 2_000_000_000) == pytest.approx(200.0)
