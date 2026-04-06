import argparse
import sys
import uuid
from datetime import datetime, timezone

from ollama_benchmark.benchmarks import (
    cold_start,
    coding,
    json_schema,
    long_context,
    output_scaling,
    prompt_scaling,
    variance,
    warm_latency,
)
from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import load_config
from ollama_benchmark.schemas import BenchmarkRunResult, BenchmarkSummary
from ollama_benchmark.reporting.export import (
    ensure_results_dirs,
    export_csv,
    export_json,
)
from ollama_benchmark.reporting.summary import (
    aggregate_run_results,
    format_summary_table,
)

CATEGORIES = [
    "cold_start",
    "warm_latency",
    "prompt_scaling",
    "output_scaling",
    "variance",
    "json_schema",
    "coding",
    "long_context",
]

_RUNNER_MAP = {
    "cold_start": cold_start.run,
    "warm_latency": warm_latency.run,
    "prompt_scaling": prompt_scaling.run,
    "output_scaling": output_scaling.run,
    "variance": variance.run,
    "json_schema": json_schema.run,
    "coding": coding.run,
    "long_context": long_context.run,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ollama benchmark suite for Apple Silicon",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=CATEGORIES + ["all"],
        default=["all"],
        metavar="CATEGORY",
        help=f"Benchmark categories to run. Choices: all, {', '.join(CATEGORIES)}",
    )
    parser.add_argument(
        "--model", default=None, help="Override model (e.g. llama3.2:3b)"
    )
    parser.add_argument(
        "--config", default=None, help="Path to YAML config override file"
    )
    parser.add_argument(
        "--output-dir", default="results", help="Results output directory"
    )
    parser.add_argument(
        "--repetitions", type=int, default=None, help="Override repetition count"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check that Ollama is reachable and exit",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Pass think=false to models that support thinking mode (e.g. Qwen3)",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=None,
        help=(
            "Override KV cache context window size (num_ctx). "
            "Defaults to 8192. Ollama's own default is 4096 on < 24 GB systems "
            "and 32768 on >= 24 GB systems."
        ),
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.model:
        config.model = args.model
    if args.repetitions:
        config.variance_repetitions = args.repetitions
    if args.disable_thinking:
        config.disable_thinking = True
    if args.num_ctx:
        config.num_ctx = args.num_ctx
    config.results_dir = args.output_dir

    client = OllamaClient(config)

    print(f"Connecting to Ollama at {config.base_url} ...")
    if not client.health_check():
        print(f"ERROR: Ollama not reachable at {config.base_url}", file=sys.stderr)
        sys.exit(1)

    ollama_version = client.get_version()
    print(f"Ollama version : {ollama_version or 'unknown'}")
    print(f"Model          : {config.model}")
    print(f"Repetitions    : {config.variance_repetitions}")
    print(f"num_ctx        : {config.num_ctx}")
    print(f"Thinking       : {'disabled' if config.disable_thinking else 'enabled (model default)'}")

    if not client.is_model_available(config.model):
        print(f"\nModel '{config.model}' is not pulled locally.")
        if sys.stdin.isatty():
            answer = input("Pull it now? [y/N] ").strip().lower()
        else:
            answer = "n"
        if answer == "y":
            print(f"Pulling {config.model} ...")
            client.pull_model(config.model)
            print("Pull complete.")
        else:
            print("Aborting.")
            sys.exit(1)

    if args.dry_run:
        print("Dry run OK.")
        return

    categories = args.categories
    if "all" in categories:
        categories = CATEGORIES

    all_results: list[BenchmarkRunResult] = []

    for category in categories:
        print(f"\n{'=' * 60}")
        print(f"Running: {category}")
        print(f"{'=' * 60}")
        try:
            results = _RUNNER_MAP[category](config, client)
            all_results.extend(results)
        except Exception as exc:
            print(f"  FAILED with exception: {exc}")

    if not all_results:
        print("\nNo results collected.")
        return

    aggregates = aggregate_run_results(all_results)
    suite_run_id = str(uuid.uuid4())
    summary = BenchmarkSummary(
        suite_run_id=suite_run_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        config=config.__dict__,
        ollama_version=ollama_version,
        results=all_results,
        aggregates=aggregates,
    )

    _, summaries_dir = ensure_results_dirs(config.results_dir)
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = summaries_dir / f"summary_{run_ts}.json"
    csv_path = summaries_dir / f"results_{run_ts}.csv"

    export_json(summary, json_path)
    export_csv(all_results, csv_path)

    print(f"\n{'=' * 60}")
    print("RESULTS SUMMARY")
    print(f"{'=' * 60}")
    print(format_summary_table(aggregates))
    print(f"\nJSON : {json_path}")
    print(f"CSV  : {csv_path}")


if __name__ == "__main__":
    main()
