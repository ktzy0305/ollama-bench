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
| **Warm TTFT & tokens/s** | Responsiveness and decode throughput after warm-up |
| **Prompt-length scaling** | Prefill cost across 256 → 8192 tokens |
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

# Override model or repetition count
uv run ollama-bench --model llama3.2:3b --repetitions 5

# Unit tests (no Ollama required)
uv run pytest tests/unit/ -v

# Integration tests (Ollama must be running)
uv run pytest tests/integration/ -v
```

Results are written to `results/raw/` (JSON) and `results/summaries/` (CSV + console table).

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
