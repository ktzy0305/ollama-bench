import statistics

from ollama_benchmark.schemas import AggregateStats, TimingResult


def compute_aggregate(results: list[TimingResult], field: str) -> AggregateStats:
    """Compute aggregate statistics for a named field across a list of TimingResults."""
    values = [getattr(r, field) for r in results]
    if not values:
        return AggregateStats(
            mean=0.0, median=0.0, p95=0.0, stddev=0.0, min=0.0, max=0.0, count=0
        )

    sorted_vals = sorted(values)
    p95_idx = max(0, int(0.95 * len(sorted_vals)) - 1)
    stddev = statistics.stdev(values) if len(values) > 1 else 0.0

    return AggregateStats(
        mean=statistics.mean(values),
        median=statistics.median(values),
        p95=sorted_vals[p95_idx],
        stddev=stddev,
        min=min(values),
        max=max(values),
        count=len(values),
    )


def compute_ttft_stats(results: list[TimingResult]) -> AggregateStats:
    return compute_aggregate(results, "ttft_seconds")


def compute_tps_stats(results: list[TimingResult]) -> AggregateStats:
    return compute_aggregate(results, "tokens_per_second")


def compute_decode_tps_stats(results: list[TimingResult]) -> AggregateStats:
    return compute_aggregate(results, "decode_tokens_per_second")


def compute_prefill_tps_stats(results: list[TimingResult]) -> AggregateStats:
    return compute_aggregate(results, "prefill_tokens_per_second")


def compute_latency_stats(results: list[TimingResult]) -> AggregateStats:
    return compute_aggregate(results, "total_seconds")
