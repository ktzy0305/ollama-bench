from pathlib import Path

from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.schemas import BenchmarkRunResult
from ollama_benchmark.runner import BenchmarkRunner
from ollama_benchmark.utils.prompts import load_prompt

_PROMPTS_DIR = Path(__file__).parent.parent.parent / "benchmarks" / "prompts"


def run(config: BenchmarkConfig, client: OllamaClient) -> list[BenchmarkRunResult]:
    """
    Repeated-run variance benchmark.

    Runs the same prompt many times with the model warm to measure
    performance consistency. Feeds into p95, stddev, min/max analysis.
    """
    prompt_path = _PROMPTS_DIR / "warm_latency" / "short_prompt.yaml"
    spec = load_prompt(prompt_path)

    runner = BenchmarkRunner(config, client)
    runner.set_version(client.get_version())

    # Extra warmup to fully stabilise before variance measurement
    results = runner.run_repeated(
        prompt=spec.prompt,
        n=config.variance_repetitions,
        benchmark_name="variance",
        category="variance",
        prompt_label=spec.label,
        warmup=2,
        mode="chat",
        cache_bust=config.cache_bust_between_runs,
    )

    for i, r in enumerate(results):
        status = "OK" if r.error is None else f"ERROR: {r.error}"
        print(
            f"  variance run {i + 1}/{len(results)}: "
            f"ttft={r.timing.ttft_seconds:.3f}s  "
            f"tps={r.timing.tokens_per_second:.1f}  [{status}]"
        )

    return results
