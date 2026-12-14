from unittest.mock import MagicMock, patch

import pytest

from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.schemas import TimingResult
from ollama_benchmark.runner import BenchmarkRunner


def _make_timing() -> TimingResult:
    return TimingResult(
        ttft_seconds=0.5,
        total_seconds=2.0,
        tokens_generated=50,
        tokens_per_second=25.0,
        decode_tokens_per_second=25.0,
        prefill_tokens_per_second=100.0,
        prompt_tokens=20,
    )


@pytest.fixture
def config() -> BenchmarkConfig:
    return BenchmarkConfig(model="test-model", warmup_runs=0, variance_repetitions=3)


@pytest.fixture
def mock_client(config: BenchmarkConfig) -> MagicMock:
    client = MagicMock()
    client.get_version.return_value = "0.18.3"
    client.generate_streaming.return_value = _make_timing()
    return client


class TestBenchmarkRunner:
    def test_run_once_returns_result(self, config, mock_client):
        runner = BenchmarkRunner(config, mock_client)
        result = runner.run_once(
            prompt="test prompt",
            benchmark_name="test_bench",
            category="test",
            prompt_label="test_label",
        )
        assert result.benchmark_name == "test_bench"
        assert result.timing.ttft_seconds == pytest.approx(0.5)
        assert result.error is None

    def test_run_once_calls_pre_run_hook(self, config, mock_client):
        runner = BenchmarkRunner(config, mock_client)
        hook = MagicMock()
        runner.run_once(
            prompt="test",
            benchmark_name="b",
            category="c",
            prompt_label="l",
            pre_run_hook=hook,
        )
        hook.assert_called_once()

    def test_run_once_captures_error(self, config, mock_client):
        mock_client.generate_streaming.side_effect = RuntimeError("connection refused")
        runner = BenchmarkRunner(config, mock_client)
        result = runner.run_once(
            prompt="test",
            benchmark_name="b",
            category="c",
            prompt_label="l",
        )
        assert result.error is not None
        assert "connection refused" in result.error

    def test_run_repeated_returns_n_results(self, config, mock_client):
        runner = BenchmarkRunner(config, mock_client)
        results = runner.run_repeated(
            prompt="test",
            n=5,
            benchmark_name="b",
            category="c",
            prompt_label="l",
            warmup=0,
        )
        assert len(results) == 5

    def test_run_once_stores_metadata(self, config, mock_client):
        runner = BenchmarkRunner(config, mock_client)
        result = runner.run_once(
            prompt="test",
            benchmark_name="b",
            category="c",
            prompt_label="l",
            metadata={"custom_key": "custom_value"},
        )
        assert result.metadata.get("custom_key") == "custom_value"
