"""
Integration tests for the JSON schema benchmark.
Requires a live Ollama instance.
"""
from __future__ import annotations

import pytest

from ollama_benchmark.benchmarks import json_schema
from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import BenchmarkConfig


@pytest.fixture
def config() -> BenchmarkConfig:
    return BenchmarkConfig(model="llama3.2:3b", request_timeout=60.0)


@pytest.fixture
def client(config: BenchmarkConfig) -> OllamaClient:
    return OllamaClient(config)


class TestJsonSchemaBenchmarkIntegration:
    def test_run_returns_results(self, config, client):
        results = json_schema.run(config, client)
        assert len(results) > 0

    def test_results_have_validation_metadata(self, config, client):
        results = json_schema.run(config, client)
        for r in results:
            assert "parse_success" in r.metadata
            assert "schema_valid" in r.metadata

    def test_parse_success_rate_above_threshold(self, config, client):
        results = json_schema.run(config, client)
        successful = [r for r in results if r.metadata.get("parse_success")]
        rate = len(successful) / len(results) if results else 0
        # Smoke test: expect at least 40% parse success for a capable model
        assert rate >= 0.4, f"Parse success rate too low: {rate:.0%}"
