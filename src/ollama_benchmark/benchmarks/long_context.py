from pathlib import Path

from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.models import BenchmarkRunResult
from ollama_benchmark.runner import BenchmarkRunner
from ollama_benchmark.utils.prompts import load_prompts_dir

_PROMPTS_DIR = Path(__file__).parent.parent.parent.parent / "benchmarks" / "prompts"


def _answer_found(response: str, expected: str) -> bool:
    """Case-insensitive substring check for the expected answer."""
    return expected.lower() in response.lower()


def run(config: BenchmarkConfig, client: OllamaClient) -> list[BenchmarkRunResult]:
    """
    Long-context retrieval benchmark.

    Each prompt contains a planted fact. The model must retrieve that fact
    from the context. Accuracy is scored by checking whether the expected
    answer appears in the response.
    """
    lc_dir = _PROMPTS_DIR / "long_context"
    specs = load_prompts_dir(lc_dir)

    if not specs:
        print("  long_context: no prompt files found, skipping")
        return []

    runner = BenchmarkRunner(config, client)
    runner.set_version(client.get_version())

    all_results: list[BenchmarkRunResult] = []

    for spec in specs:
        correct = 0
        n_runs = 3

        for i in range(n_runs):
            result = runner.run_once(
                prompt=spec.prompt,
                benchmark_name=f"long_context_{spec.label}",
                category="long_context",
                prompt_label=spec.label,
            )

            found = False
            if spec.expected_answer and result.error is None:
                found = _answer_found(
                    result.timing.raw_response_text, spec.expected_answer
                )
                if found:
                    correct += 1

            result.metadata.update(
                {
                    "run_index": i,
                    "expected_answer": spec.expected_answer,
                    "answer_found": found,
                    "fact_position": spec.metadata.get("fact_position"),
                    "approximate_tokens": spec.metadata.get("approximate_tokens"),
                }
            )
            all_results.append(result)

        print(f"  long_context {spec.label}: accuracy={correct}/{n_runs}")

    return all_results
