import time
from pathlib import Path

from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.models import BenchmarkRunResult
from ollama_benchmark.runner import BenchmarkRunner
from ollama_benchmark.utils.prompts import load_prompt

_PROMPTS_DIR = Path(__file__).parent.parent.parent.parent / "benchmarks" / "prompts"


def run(config: BenchmarkConfig, client: OllamaClient) -> list[BenchmarkRunResult]:
    """
    Cold-start latency benchmark.

    Unloads the model before each run so that TTFT includes model loading time.

    Args:
        config (BenchmarkConfig): The benchmark configuration.
        client (OllamaClient): The Ollama client instance.

    Returns:
        list[BenchmarkRunResult]: A list of benchmark run results, one for each repetition.
    """
    prompt_path = _PROMPTS_DIR / "cold_start" / "basic_chat.yaml"
    spec = load_prompt(prompt_path)

    runner = BenchmarkRunner(config, client)
    runner.set_version(client.get_version())

    results: list[BenchmarkRunResult] = []

    for i in range(config.variance_repetitions):

        def unload_and_wait() -> None:
            client.unload_model(config.model)
            time.sleep(2)

        result = runner.run_once(
            prompt=spec.prompt,
            benchmark_name="cold_start",
            category="cold_start",
            prompt_label=spec.label,
            metadata={"run_index": i, "note": "includes_model_load"},
            pre_run_hook=unload_and_wait,
        )
        results.append(result)
        status = "OK" if result.error is None else f"ERROR: {result.error}"
        print(
            f"  cold_start run {i + 1}/{config.variance_repetitions}: "
            f"ttft={result.timing.ttft_seconds:.3f}s  [{status}]"
        )

    return results
