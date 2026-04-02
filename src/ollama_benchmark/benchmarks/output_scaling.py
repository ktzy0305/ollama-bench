from pathlib import Path

from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.models import BenchmarkRunResult
from ollama_benchmark.runner import BenchmarkRunner
from ollama_benchmark.utils.prompts import load_prompt

_PROMPTS_DIR = Path(__file__).parent.parent.parent.parent / "benchmarks" / "prompts"


def run(config: BenchmarkConfig, client: OllamaClient) -> list[BenchmarkRunResult]:
    """
    Output-length scaling benchmark.

    Uses a fixed input prompt and varies the requested output length to
    separate prefill cost from sustained decode throughput.
    """
    base_prompt_path = _PROMPTS_DIR / "output_scaling" / "base.yaml"
    if base_prompt_path.exists():
        spec = load_prompt(base_prompt_path)
        prompt = spec.prompt
    else:
        prompt = config.fixed_input_prompt

    runner = BenchmarkRunner(config, client)
    runner.set_version(client.get_version())

    all_results: list[BenchmarkRunResult] = []

    for num_tokens in config.output_scaling_sizes:
        results = runner.run_repeated(
            prompt=prompt,
            n=3,
            benchmark_name=f"output_scaling_{num_tokens}t",
            category="output_scaling",
            prompt_label=f"output_scaling_{num_tokens}t",
            warmup=1,
            extra_options={"num_predict": num_tokens},
        )

        for r in results:
            r.metadata.update(
                {
                    "num_predict": num_tokens,
                    "actual_tokens": r.timing.tokens_generated,
                }
            )

        all_results.extend(results)
        print(f"  output_scaling {num_tokens}t: {len(results)} runs completed")

    return all_results
