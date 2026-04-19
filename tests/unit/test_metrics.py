import pytest

from ollama_benchmark.metrics import (
    compute_aggregate,
    compute_decode_tps_stats,
    compute_latency_stats,
    compute_prefill_tps_stats,
    compute_tps_stats,
    compute_ttft_stats,
)
from ollama_benchmark.schemas import TimingResult


def _make_timing(
    ttft: float,
    tps: float,
    latency: float,
    *,
    prefill_tps: float = 0.0,
) -> TimingResult:
    return TimingResult(
        ttft_seconds=ttft,
        total_seconds=latency,
        tokens_generated=int(tps * latency),
        tokens_per_second=tps,
        decode_tokens_per_second=tps,
        prefill_tokens_per_second=prefill_tps,
        prompt_tokens=10,
    )


class TestComputeAggregate:
    def test_mean(self):
        results = [_make_timing(1.0, 10.0, 2.0), _make_timing(2.0, 20.0, 3.0)]
        stats = compute_aggregate(results, "ttft_seconds")
        assert stats.mean == pytest.approx(1.5)

    def test_median_odd(self):
        results = [
            _make_timing(1.0, 10.0, 2.0),
            _make_timing(3.0, 10.0, 4.0),
            _make_timing(2.0, 10.0, 3.0),
        ]
        stats = compute_aggregate(results, "ttft_seconds")
        assert stats.median == pytest.approx(2.0)

    def test_p95(self):
        results = [_make_timing(float(i), 10.0, float(i) + 1) for i in range(1, 21)]
        stats = compute_aggregate(results, "ttft_seconds")
        # p95 index = int(0.95 * 20) - 1 = 18, so sorted[18] = 19.0
        assert stats.p95 == pytest.approx(19.0)

    def test_min_max(self):
        results = [
            _make_timing(1.5, 10.0, 2.0),
            _make_timing(0.5, 10.0, 1.5),
            _make_timing(2.5, 10.0, 3.0),
        ]
        stats = compute_aggregate(results, "ttft_seconds")
        assert stats.min == pytest.approx(0.5)
        assert stats.max == pytest.approx(2.5)

    def test_single_item(self):
        results = [_make_timing(1.0, 20.0, 2.0)]
        stats = compute_aggregate(results, "ttft_seconds")
        assert stats.mean == pytest.approx(1.0)
        assert stats.stddev == pytest.approx(0.0)
        assert stats.count == 1

    def test_empty(self):
        stats = compute_aggregate([], "ttft_seconds")
        assert stats.count == 0
        assert stats.mean == 0.0


class TestConvenienceWrappers:
    def test_ttft_stats(self):
        results = [_make_timing(0.5, 10.0, 1.0), _make_timing(1.5, 10.0, 2.0)]
        stats = compute_ttft_stats(results)
        assert stats.mean == pytest.approx(1.0)

    def test_tps_stats(self):
        results = [_make_timing(1.0, 10.0, 2.0), _make_timing(1.0, 30.0, 2.0)]
        stats = compute_tps_stats(results)
        assert stats.mean == pytest.approx(20.0)

    def test_decode_tps_stats(self):
        results = [_make_timing(1.0, 12.0, 2.0), _make_timing(1.0, 18.0, 2.0)]
        stats = compute_decode_tps_stats(results)
        assert stats.mean == pytest.approx(15.0)

    def test_prefill_tps_stats(self):
        results = [
            _make_timing(1.0, 10.0, 2.0, prefill_tps=100.0),
            _make_timing(1.0, 10.0, 2.0, prefill_tps=200.0),
        ]
        stats = compute_prefill_tps_stats(results)
        assert stats.mean == pytest.approx(150.0)

    def test_latency_stats(self):
        results = [_make_timing(1.0, 10.0, 2.0), _make_timing(1.0, 10.0, 4.0)]
        stats = compute_latency_stats(results)
        assert stats.mean == pytest.approx(3.0)
