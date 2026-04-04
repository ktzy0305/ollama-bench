from __future__ import annotations

from pathlib import Path

from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.schemas import BenchmarkRunResult
from ollama_benchmark.runner import BenchmarkRunner
from ollama_benchmark.validators.coding import run_tests_against_code

_PROMPTS_DIR = Path(__file__).parent.parent.parent / "benchmarks" / "prompts"
_CODING_TASKS = ["reverse_string", "two_sum"]


def run(config: BenchmarkConfig, client: OllamaClient) -> list[BenchmarkRunResult]:
    """
    Short coding task benchmark.

    For each task, prompts the model to write a function, then evaluates
    the generated code by running its pytest unit tests.
    """
    runner = BenchmarkRunner(config, client)
    runner.set_version(client.get_version())

    all_results: list[BenchmarkRunResult] = []

    for task_name in _CODING_TASKS:
        task_dir = _PROMPTS_DIR / "coding" / task_name
        prompt_path = task_dir / "prompt.md"
        test_path = task_dir / "tests.py"

        if not prompt_path.exists():
            print(f"  coding {task_name}: prompt file not found, skipping")
            continue
        if not test_path.exists():
            print(f"  coding {task_name}: test file not found, skipping")
            continue

        prompt_text = prompt_path.read_text(encoding="utf-8").strip()
        n_attempts = 3

        passed_attempts = 0

        for i in range(n_attempts):
            result = runner.run_once(
                prompt=prompt_text,
                benchmark_name=f"coding_{task_name}",
                category="coding",
                prompt_label=task_name,
                # Use temperature=0 for deterministic code generation
                extra_options={"temperature": 0, "seed": config.seed + i},
                mode="chat",
            )

            validation = run_tests_against_code(
                result.timing.raw_response_text,
                test_path,
                timeout_seconds=config.coding_exec_timeout,
            )

            if validation.tests_passed > 0 and validation.tests_failed == 0:
                passed_attempts += 1

            result.metadata.update(
                {
                    "attempt": i,
                    "syntax_valid": validation.syntax_valid,
                    "tests_passed": validation.tests_passed,
                    "tests_failed": validation.tests_failed,
                    "tests_total": validation.tests_total,
                    "timeout_expired": validation.timeout_expired,
                    "validation_error": validation.error,
                }
            )
            all_results.append(result)

        print(
            f"  coding {task_name}: {passed_attempts}/{n_attempts} attempts passed all tests"
        )

    return all_results
