from pathlib import Path

from ollama_benchmark.reporting.export import export_csv
from ollama_benchmark.reporting.summary import aggregate_run_results, format_summary_table
from ollama_benchmark.schemas import BenchmarkRunResult, SystemStats, TimingResult


def _make_result() -> BenchmarkRunResult:
    return BenchmarkRunResult(
        benchmark_name="warm_latency",
        category="warm_latency",
        timestamp="2026-04-19T00:00:00Z",
        model="test-model",
        prompt_label="test",
        timing=TimingResult(
            ttft_seconds=0.2,
            total_seconds=1.0,
            tokens_generated=50,
            tokens_per_second=50.0,
            decode_tokens_per_second=50.0,
            prefill_tokens_per_second=200.0,
            prompt_tokens=40,
        ),
        system_stats=SystemStats(
            rss_mb_before=100.0,
            rss_mb_after=110.0,
            cpu_percent=10.0,
            memory_percent=20.0,
        ),
    )


def test_aggregate_run_results_includes_prefill_and_decode_tps():
    aggregates = aggregate_run_results([_make_result()])

    assert aggregates["warm_latency.prefill_tps"].mean == 200.0
    assert aggregates["warm_latency.decode_tps"].mean == 50.0
    assert aggregates["warm_latency.tps"].mean == 50.0


def test_export_csv_includes_prefill_and_decode_columns(tmp_path: Path):
    output_path = tmp_path / "results.csv"

    export_csv([_make_result()], output_path)

    csv_text = output_path.read_text(encoding="utf-8")
    assert "decode_tokens_per_second" in csv_text
    assert "prefill_tokens_per_second" in csv_text
    assert "50.0" in csv_text
    assert "200.0" in csv_text


def test_format_summary_table_hides_legacy_tps_alias():
    table = format_summary_table(aggregate_run_results([_make_result()]))

    assert "warm_latency.decode_tps" in table
    assert "warm_latency.prefill_tps" in table
    assert "warm_latency.tps" not in table
