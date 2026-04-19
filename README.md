<div align="center">
  <img src="./assets/ollama-bench-logo.png" alt="Ollama Logo" width="auto" height="100">

  <p style="font-weight: bold; text-align: center">A reproducible benchmark suite for comparing Ollama versions on Apple Silicon.</p>
  <div>
    <img src="https://img.shields.io/badge/python-%3E%3D3.12-blue"/>
    <img src="https://img.shields.io/badge/license-MIT-green"/>
    <img src="https://img.shields.io/badge/Platforms-MacOS-lightgrey"/>
  </div>
  <p>Built to evaluate both engine performance and model capability on memory-constrained consumer hardware (tested on Apple M3 Pro, 18 GB unified memory).</p>
</div>


## Features

| Category | What is measured |
|---|---|
| **Cold-start latency** | Model load time, TTFT, and memory at first request |
| **Warm TTFT & decode tokens/s** | Responsiveness and sustained decode throughput after warm-up |
| **Prompt-length scaling** | Prefill cost and prefill tokens/s across 256 → 8192 tokens |
| **Output-length scaling** | Sustained decode speed across 32 → 1024 token outputs |
| **Repeated-run variance** | P95 / stddev / failure rate over 10–30 identical runs |
| **JSON & schema adherence** | Parse success rate and Pydantic schema validation |
| **Short coding tasks** | Unit-test pass rate for generated or repaired functions |
| **Long-context retrieval** | Fact-recall accuracy with position-varied planted facts |

**Additional capabilities:**

- Streaming `httpx` client with sub-millisecond TTFT precision
- YAML-driven prompt library — swap prompts without touching code
- `psutil` system stats (memory, CPU) captured per run
- JSON and CSV export for every result
- Single CLI entry point with category filtering, model override, and dry-run mode
- 33 unit tests that run without a live Ollama instance

---

## Quickstart

**Prerequisites:** [uv](https://github.com/astral-sh/uv), [Ollama](https://ollama.com) running locally, a pulled model (default: `llama3.2:3b`).

```bash
# Install dependencies
uv sync

# Verify Ollama is reachable (no inference)
uv run ollama-bench --dry-run

# Run the full suite
uv run ollama-bench

# Run specific categories
uv run ollama-bench --categories cold_start warm_latency variance

# Override model, repetition count, or context window
uv run ollama-bench --model llama3.2:3b --repetitions 5
uv run ollama-bench --num-ctx 16384

# Unit tests (no Ollama required)
uv run pytest tests/unit/ -v

# Integration tests (Ollama must be running)
uv run pytest tests/integration/ -v
```

Results are written to `results/raw/` (JSON) and `results/summaries/` (CSV + console table), including both prefill and decode tokens-per-second metrics.

---

## Project Structure

```
src/ollama_benchmark/
  config.py          BenchmarkConfig dataclass + YAML overlay loader
  schemas.py         Pydantic v2 schemas (request / response / result shapes)
  client.py          OllamaClient — streaming httpx with precise TTFT timing
  metrics.py         Aggregate stats (mean / median / P95 / stddev)
  runner.py          BenchmarkRunner — run_once / run_repeated orchestration
  cli.py             ollama-bench CLI entry point
  utils/             tokenizer, system_stats, prompts (YAML loader)
  validators/        json_schema (extract + Pydantic validate), coding (subprocess pytest)
  reporting/         summary table + JSON / CSV export
  benchmarks/        8 modules: cold_start, warm_latency, prompt_scaling,
                     output_scaling, variance, json_schema, coding, long_context

benchmarks/prompts/  YAML prompt files + coding tasks with test suites
tests/unit/          33 tests (no Ollama needed)
tests/integration/   Live Ollama tests (client, json_schema, coding harness)
results/
  raw/               Per-run JSON output
  summaries/         Aggregated CSV + console tables
```

---

## Known Limitations and Hardware Notes

### Context Window and Reasoning Models

Ollama sets `num_ctx` (the KV cache context window) automatically based on available unified memory:

| Unified memory | Ollama default `num_ctx` |
|---|---|
| < 24 GB (e.g. M3 Pro 18 GB) | 4096 tokens |
| ≥ 24 GB (e.g. M4 Pro / M5 Pro 24 GB+) | 32768 tokens |

**Why this matters for reasoning models:** models such as `phi4-mini-reasoning`, `qwen3` (thinking mode), and `deepseek-r1` generate a hidden chain-of-thought *before* emitting visible output. These thinking tokens consume context budget but are not reflected in the `prompt_tokens` or `tokens_generated` counts reported by the Ollama API. The actual context consumed per request is:

```
prompt_tokens + thinking_tokens (hidden) + visible_output_tokens
```

On a machine with < 24 GB unified memory, the 4096 default is insufficient for many benchmark tasks once the reasoning chain is accounted for. Symptoms of context overflow include:

- Output truncated well below the requested token count (e.g. `output_scaling_1024t` stopping at ~413 tokens)
- Incoherent word-soup output with stray control characters — the model wraps the context buffer and begins reading its own earlier reasoning tokens as user input
- JSON schema benchmarks entering runaway generation loops (18k+ tokens)

The benchmark suite explicitly sets `num_ctx = 8192` in `BenchmarkConfig` to provide a safe floor for 18 GB Apple Silicon hardware. If you are running on a machine with ≥ 24 GB unified memory, you can increase this in your YAML config overlay to match the hardware's natural default:

```yaml
# config_24gb.yaml
num_ctx: 32768
```

> **Implication for agentic workloads:** agentic applications typically require at least 64k tokens of context to hold tool call histories, multi-turn conversation state, retrieved documents, and long system prompts. An 18 GB machine capped at a practical `num_ctx` of 8192–16384 tokens is not a suitable host for production agentic workflows. This benchmark suite is scoped to single-turn inference quality and throughput — the results should not be extrapolated to multi-step agent performance.

### KV Cache Reuse and Repeated-Run Fairness

Ollama caches the KV prefill state keyed on the token sequence. For repeated identical prompts, subsequent runs skip the prefill phase entirely, making later runs in a series appear artificially faster. On reasoning models this additionally causes the previous run's thinking-token state to influence the next run's generation.

The suite mitigates this by injecting a unique nonce system message before each measured run (`cache_bust_between_runs: true` by default), forcing a full fresh prefill while keeping model weights loaded in memory.

---

## Roadmap

- [x] Validate full suite on Ollama 0.18.3
- [ ] Re-run on Ollama 0.19.0 once 18 GB-compatible MLX models are available
- [ ] Side-by-side comparison report (0.18.3 vs 0.19.0)
- [ ] Prompt-scaling coverage up to 16384 tokens
- [ ] Concurrent request benchmarks
- [ ] Model-switching and KV-cache behaviour tests
- [ ] Additional coding tasks and structured-output schemas
- [ ] HTML report output

---

## License

[MIT](https://opensource.org/licenses/MIT) © Kevin Toh
