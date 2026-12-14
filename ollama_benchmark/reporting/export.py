import csv
from pathlib import Path

from ollama_benchmark.schemas import BenchmarkRunResult, BenchmarkSummary


def ensure_results_dirs(base_dir: str | Path) -> tuple[Path, Path]:
    """Create results/raw/ and results/summaries/ and return their paths."""
    base = Path(base_dir)
    raw = base / "raw"
    summaries = base / "summaries"
    raw.mkdir(parents=True, exist_ok=True)
    summaries.mkdir(parents=True, exist_ok=True)
    return raw, summaries


def export_json(summary: BenchmarkSummary, output_path: str | Path) -> None:
    Path(output_path).write_text(summary.model_dump_json(indent=2), encoding="utf-8")


def export_csv(results: list[BenchmarkRunResult], output_path: str | Path) -> None:
    fieldnames = [
        "benchmark_name",
        "category",
        "timestamp",
        "model",
        "ollama_version",
        "prompt_label",
        "ttft_seconds",
        "total_seconds",
        "tokens_generated",
        "decode_tokens_per_second",
        "prefill_tokens_per_second",
        "tokens_per_second",
        "prompt_tokens",
        "load_duration_seconds",
        "rss_mb_before",
        "rss_mb_after",
        "cpu_percent",
        "memory_percent",
        "error",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "benchmark_name": r.benchmark_name,
                    "category": r.category,
                    "timestamp": r.timestamp,
                    "model": r.model,
                    "ollama_version": r.ollama_version,
                    "prompt_label": r.prompt_label,
                    "ttft_seconds": r.timing.ttft_seconds,
                    "total_seconds": r.timing.total_seconds,
                    "tokens_generated": r.timing.tokens_generated,
                    "decode_tokens_per_second": r.timing.decode_tokens_per_second,
                    "prefill_tokens_per_second": r.timing.prefill_tokens_per_second,
                    "tokens_per_second": r.timing.tokens_per_second,
                    "prompt_tokens": r.timing.prompt_tokens,
                    "load_duration_seconds": r.timing.load_duration_seconds,
                    "rss_mb_before": r.system_stats.rss_mb_before,
                    "rss_mb_after": r.system_stats.rss_mb_after,
                    "cpu_percent": r.system_stats.cpu_percent,
                    "memory_percent": r.system_stats.memory_percent,
                    "error": r.error,
                }
            )
