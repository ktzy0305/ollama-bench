from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class BenchmarkConfig:
    # Connection
    base_url: str = "http://localhost:11434"

    # Model
    model: str = "llama3.2:3b"

    # Sampling
    temperature: float = 0.0
    seed: int = 42
    top_p: float = 1.0

    # Repetitions
    warmup_runs: int = 1
    variance_repetitions: int = 10

    # Timeouts (seconds)
    request_timeout: float = 120.0
    coding_exec_timeout: float = 10.0

    # Prompt scaling: approximate input token sizes
    prompt_scaling_sizes: list[int] = field(default_factory=lambda: [256, 2048, 8192])

    # Output scaling: max_tokens per run
    output_scaling_sizes: list[int] = field(
        default_factory=lambda: [32, 128, 512, 1024]
    )

    # Fixed output tokens for prompt-scaling benchmark
    fixed_output_tokens: int = 64

    # Fixed input prompt for output-scaling benchmark
    fixed_input_prompt: str = "Explain the concept of recursion in one paragraph."

    # Context window size passed to Ollama as num_ctx.
    # Ollama defaults to 2048 if not set.  Reasoning models (e.g.
    # phi4-mini-reasoning) consume context budget on hidden thinking tokens
    # that are not reflected in prompt_tokens / tokens_generated, so a small
    # num_ctx causes context overflow and incoherent output even when the
    # visible token counts look safe.  Set this high enough to accommodate
    # prompt + thinking chain + desired output for every benchmark.
    # 8192 is a safe floor for 18 GB Apple Silicon; long_context benchmarks
    # may benefit from 16384 if the model supports it.
    num_ctx: int = 8192

    # Disable thinking mode for models that support it (e.g. Qwen3)
    disable_thinking: bool = False

    # Inject a unique nonce system message before each measured run so that
    # Ollama's KV-prefix cache is invalidated between runs.  This prevents
    # cache hits from making repeated identical prompts artificially fast and
    # stops reasoning-token state from bleeding across runs on models such as
    # phi4-mini-reasoning.  Warmup runs are also nonce-busted so they don't
    # seed the cache for measured runs.
    cache_bust_between_runs: bool = True

    # Results directory
    results_dir: str = "results"


def load_config(path: str | None = None) -> BenchmarkConfig:
    """Return a BenchmarkConfig, optionally overlaid with values from a YAML file."""
    config = BenchmarkConfig()
    if path is None:
        return config

    overlay: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
    for key, value in overlay.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config
