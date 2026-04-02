from pathlib import Path

from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.models import BenchmarkRunResult
from ollama_benchmark.runner import BenchmarkRunner
from ollama_benchmark.utils.prompts import load_prompt
from ollama_benchmark.utils.tokenizer import count_tokens, pad_to_token_count

_PROMPTS_DIR = Path(__file__).parent.parent.parent.parent / "benchmarks" / "prompts"

_SIZE_TO_FILE = {
    256: "256t.yaml",
    2048: "2k.yaml",
    8192: "8k.yaml",
}


def run(config: BenchmarkConfig, client: OllamaClient) -> list[BenchmarkRunResult]:
    """
    Prompt-length scaling benchmark.

    For each target input size, pads the base prompt to reach approximately
    that many tokens, then measures TTFT and decode speed with a fixed
    output length.
    """
    runner = BenchmarkRunner(config, client)
    runner.set_version(client.get_version())

    all_results: list[BenchmarkRunResult] = []

    for target_tokens in config.prompt_scaling_sizes:
        yaml_file = _SIZE_TO_FILE.get(target_tokens, f"{target_tokens}t.yaml")
        prompt_path = _PROMPTS_DIR / "prompt_scaling" / yaml_file

        if prompt_path.exists():
            spec = load_prompt(prompt_path)
            base_prompt = spec.prompt
            label = spec.label
        else:
            base_prompt = "Summarize the following text in one sentence:\n\n"
            label = f"prompt_scaling_{target_tokens}t"

        padded_prompt = pad_to_token_count(base_prompt, target_tokens)
        actual_tokens = count_tokens(padded_prompt)

        results = runner.run_repeated(
            prompt=padded_prompt,
            n=3,
            benchmark_name=f"prompt_scaling_{target_tokens}t",
            category="prompt_scaling",
            prompt_label=label,
            warmup=1,
            extra_options={"num_predict": config.fixed_output_tokens},
        )

        for r in results:
            r.metadata.update(
                {
                    "prompt_tokens_target": target_tokens,
                    "prompt_tokens_actual": actual_tokens,
                }
            )

        all_results.extend(results)
        print(
            f"  prompt_scaling {target_tokens}t (actual={actual_tokens}): "
            f"{len(results)} runs completed"
        )

    return all_results
