from collections import defaultdict

from ollama_benchmark.metrics import (
    compute_decode_tps_stats,
    compute_latency_stats,
    compute_prefill_tps_stats,
    compute_ttft_stats,
    compute_tps_stats,
)
from ollama_benchmark.schemas import AggregateStats, BenchmarkRunResult


def aggregate_run_results(
    results: list[BenchmarkRunResult],
) -> dict[str, AggregateStats]:
    """
    Group results by benchmark_name and compute aggregate stats for
    ttft, prefill tps, decode tps, legacy tps, and total latency.

    Returns a dict keyed by "{benchmark_name}.{metric}".
    """
    grouped: dict[str, list[BenchmarkRunResult]] = defaultdict(list)
    for r in results:
        if r.error is None:
            grouped[r.benchmark_name].append(r)

    aggregates: dict[str, AggregateStats] = {}
    for name, runs in grouped.items():
        timings = [r.timing for r in runs]
        aggregates[f"{name}.ttft"] = compute_ttft_stats(timings)
        aggregates[f"{name}.prefill_tps"] = compute_prefill_tps_stats(timings)
        aggregates[f"{name}.decode_tps"] = compute_decode_tps_stats(timings)
        aggregates[f"{name}.tps"] = compute_tps_stats(timings)
        aggregates[f"{name}.latency"] = compute_latency_stats(timings)

    return aggregates


def format_summary_table(aggregates: dict[str, AggregateStats]) -> str:
    """Return a terminal-friendly summary table."""
    if not aggregates:
        return "No results to summarize."

    header = f"{'Benchmark':<45} {'Mean':>8} {'Median':>8} {'P95':>8} {'StdDev':>8} {'Min':>8} {'Max':>8} {'N':>4}"
    separator = "-" * len(header)
    lines = [header, separator]

    visible_keys = [
        key
        for key in sorted(aggregates)
        if not (key.endswith(".tps") and f"{key[:-4]}.decode_tps" in aggregates)
    ]

    for key in visible_keys:
        s = aggregates[key]
        lines.append(
            f"{key:<45} {s.mean:>8.3f} {s.median:>8.3f} {s.p95:>8.3f} "
            f"{s.stddev:>8.3f} {s.min:>8.3f} {s.max:>8.3f} {s.count:>4}"
        )

    return "\n".join(lines)
