"""
Integration tests for the coding benchmark.
Requires a live Ollama instance.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from ollama_benchmark.benchmarks import coding
from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.validators.coding import run_tests_against_code

_TESTS_DIR = Path(__file__).parent.parent.parent / "benchmarks" / "prompts" / "coding"


@pytest.fixture
def config() -> BenchmarkConfig:
    return BenchmarkConfig(model="llama3.2:3b", request_timeout=60.0)


@pytest.fixture
def client(config: BenchmarkConfig) -> OllamaClient:
    return OllamaClient(config)


class TestCodingValidationHarness:
    """Test the coding validator in isolation with known-good solutions."""

    def test_reverse_string_harness_passes(self):
        good_code = """
```python
def reverse_string(s: str) -> str:
    result = ""
    for ch in s:
        result = ch + result
    return result
```
"""
        test_file = _TESTS_DIR / "reverse_string" / "tests.py"
        result = run_tests_against_code(good_code, test_file, timeout_seconds=15.0)
        assert result.syntax_valid is True
        assert result.tests_failed == 0
        assert result.tests_passed > 0

    def test_two_sum_harness_passes(self):
        good_code = """
```python
def two_sum(nums: list[int], target: int) -> list[int]:
    seen = {}
    for i, n in enumerate(nums):
        complement = target - n
        if complement in seen:
            return [seen[complement], i]
        seen[n] = i
    return []
```
"""
        test_file = _TESTS_DIR / "two_sum" / "tests.py"
        result = run_tests_against_code(good_code, test_file, timeout_seconds=15.0)
        assert result.syntax_valid is True
        assert result.tests_failed == 0
        assert result.tests_passed > 0

    def test_syntax_error_is_caught(self):
        bad_code = "```python\ndef broken(\n    pass\n```"
        test_file = _TESTS_DIR / "reverse_string" / "tests.py"
        result = run_tests_against_code(bad_code, test_file, timeout_seconds=15.0)
        assert result.syntax_valid is False


class TestCodingBenchmarkIntegration:
    def test_run_returns_results(self, config, client):
        results = coding.run(config, client)
        assert len(results) > 0

    def test_results_have_coding_metadata(self, config, client):
        results = coding.run(config, client)
        for r in results:
            assert "syntax_valid" in r.metadata
            assert "tests_passed" in r.metadata
            assert "tests_failed" in r.metadata
