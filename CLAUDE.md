# Ollama Version Benchmark

## Project Overview

This project aims to compare **Ollama 0.18.3** with **Ollama 0.19.0** on the same hardware using a reproducible benchmark suite. The system under test is an **Apple M3 Pro with 18 GB of unified memory**.

The benchmark suite is intended to evaluate both:

1. **Engine performance**
2. **Model behavior and capability**

The goal is to build a practical, repeatable test suite that can be run on both Ollama versions once suitable model support is available on Ollama 0.19.0 for devices with **18 GB unified memory**.

## Context

Ollama 0.19.0 introduces support for Apple Silicon inference through **Apple's MLX framework**, which is designed to better utilize unified memory on Mac devices. At the moment, the currently highlighted supported model is `qwen3.5:35b-a3b-coding-nvfp4`, which requires a Mac with **more than 32 GB of unified memory**.

Because this project is constrained to an Apple M3 Pro with **18 GB unified memory**, the benchmark suite must target models that fit within this memory budget. This makes the benchmark more representative of consumer-grade Apple Silicon hardware rather than only higher-end machines.

As a result, the benchmark suite will be designed and first validated on **Ollama 0.18.3**. The same suite can then be reused on **Ollama 0.19.0** once lower-memory-compatible MLX-supported models become available.

## Objective

The benchmark suite should satisfy the following objectives:

- Compare two Ollama versions under the same hardware and operating conditions
- Measure both runtime performance and output quality
- Focus on workloads that are realistic for local LLM users and developers
- Remain reproducible across repeated runs
- Be modular so that more tests and models can be added later

## Scope

This initial version of the suite will focus on **8 core benchmark categories**:

1. Cold-start latency
2. Warm TTFT and tokens per second
3. Prompt-length scaling
4. Output-length scaling
5. Repeated-run variance
6. JSON and schema adherence
7. Short coding tasks with unit tests
8. Long-context retrieval

These tests are intended to provide a balanced view of both system-level performance and practical model capability.

## Benchmark Design Principles

To ensure fair comparison across Ollama versions, the following conditions should remain fixed across runs:

- Same hardware device
- Same macOS version
- Same power mode and thermal conditions where possible
- Same model tag and quantization
- Same prompt set
- Same sampling parameters
- Same context length
- Same number of repetitions per test

The suite should also distinguish between:

- **Cold runs**, where the model has not yet been loaded or warmed up
- **Warm runs**, where the model and runtime state are already active

## Benchmark Requirements

### 1. Cold-Start Latency

This benchmark measures how quickly Ollama can serve the first request when the model is not yet warm.

#### Purpose

To capture the startup overhead of model loading and runtime initialization.

#### Metrics

- Request start timestamp
- Time to first token
- End-to-end latency
- Peak memory usage during startup
- Whether the first request succeeds without failure

#### Requirements

- The model must be unloaded or idle before each cold-start run
- Each test should be repeated multiple times
- Results should report average, minimum, maximum, and standard deviation

---

### 2. Warm TTFT and Tokens per Second

This benchmark measures interactive inference performance after the model is already loaded.

#### Purpose

To evaluate responsiveness and steady-state decoding speed during normal use.

#### Metrics

- **TTFT** (time to first token)
- **Decode throughput** in tokens per second
- End-to-end latency
- Peak and steady-state memory usage

#### Requirements

- A warm-up run must be performed before measurement
- Prompt and generation parameters must remain fixed
- Multiple repetitions should be used to reduce noise

---

### 3. Prompt-Length Scaling

This benchmark measures how performance changes as the input context becomes longer.

#### Purpose

To observe how each Ollama version behaves under increasing prompt size, especially for prefill-heavy workloads.

#### Suggested Prompt Sizes

- 256 tokens
- 2,048 tokens
- 8,192 tokens
- 16,384 tokens, if supported by the selected model and memory budget

#### Metrics

- TTFT
- Decode speed
- End-to-end latency
- Peak memory usage
- Failure rate
- Instability, truncation, or runtime errors

#### Requirements

- The output length should remain fixed while prompt length changes
- Prompts should be deterministic and reproducible
- The suite should record whether large prompts trigger memory pressure or swap behavior

---

### 4. Output-Length Scaling

This benchmark measures how generation performance changes as the requested response becomes longer.

#### Purpose

To separate startup and prefill cost from sustained token generation performance.

#### Suggested Output Lengths

- 32 tokens
- 128 tokens
- 512 tokens
- 1,024 tokens

#### Metrics

- Total latency
- Average decode tokens per second
- Completion success rate
- Stability across repeated runs

#### Requirements

- Input prompt must remain fixed
- Generation settings must remain fixed except for output length
- Repeated runs should be used to assess consistency

---

### 5. Repeated-Run Variance

This benchmark measures consistency across many runs of the same workload.

#### Purpose

To determine whether performance is stable or noisy across repeated executions.

#### Metrics

- Mean latency
- Median latency
- P95 latency
- Standard deviation
- Best-case and worst-case latency
- Failure or timeout count

#### Requirements

- The same exact prompt and generation settings must be used across all runs
- At least 10 to 30 repetitions should be performed per test
- Results should summarize both central tendency and spread

---

### 6. JSON and Schema Adherence

This benchmark evaluates how reliably the model produces structured output.

#### Purpose

To test a common real-world use case for local LLMs, especially in automation, agents, and developer tools.

#### Tasks

- Produce valid JSON
- Follow a specified schema
- Avoid extra text outside the JSON object
- Correctly generate nested fields, arrays, and typed values

#### Metrics

- JSON parse success rate
- Schema validation pass rate
- Number of malformed outputs
- Number of outputs requiring post-processing or repair

#### Requirements

- Each test case must include a clearly defined target schema
- Outputs should be programmatically validated
- Test cases should include both simple and moderately nested schemas

---

### 7. Short Coding Tasks with Unit Tests

This benchmark evaluates practical coding capability using small, testable problems.

#### Purpose

To measure whether the model can generate or repair short code snippets that work correctly.

#### Task Types

- Write a short function from a specification
- Fix a bug in a small code snippet
- Refactor code without changing behavior
- Generate a small utility function
- Explain a short function when needed as an auxiliary task

#### Metrics

- Syntax validity
- Unit test pass rate
- Exact match where appropriate
- Time to first passing solution, if multiple attempts are allowed

#### Requirements

- Tasks must be short and self-contained
- Each task must have deterministic unit tests
- The benchmark should clearly separate generation failure from test failure

---

### 8. Long-Context Retrieval

This benchmark evaluates whether the model can retrieve facts accurately from long input contexts.

#### Purpose

To measure practical long-context utility beyond simply fitting a long prompt into memory.

#### Task Design

- Provide a long prompt containing planted facts
- Ask questions whose answers depend on specific details in the context
- Vary the location of the relevant fact within the prompt

#### Metrics

- Retrieval accuracy
- Position sensitivity
- Hallucination rate
- Failure rate at longer contexts

#### Requirements

- Test prompts must be deterministic and reproducible
- Facts should be easy to score automatically
- The suite should measure performance degradation as relevant information appears deeper in the context

## System-Level Measurements

Where possible, the benchmark harness should also capture system-level statistics during each run:

- Peak unified memory usage
- Steady-state memory usage
- CPU utilization
- GPU utilization, if available
- Signs of memory pressure or swapping
- Run success or failure

These measurements will help distinguish whether a slowdown is caused by model behavior, runtime overhead, or memory constraints.

## Deliverables

The project should produce the following deliverables:

- A benchmark specification document
- A set of benchmark prompts and test cases
- Automated scripts to run the suite
- Structured output logs for each run
- Summary reports comparing metrics across test categories
- A format that can later be reused on Ollama 0.19.0 without changing the benchmark definitions

## Non-Goals for the Initial Version

The first version of the suite does **not** need to include:

- Large academic benchmark suites such as MMLU or GSM8K
- Massive agentic workflows
- Multi-machine distributed testing
- Comparison across many different hardware platforms

The initial focus is to build a strong, reproducible benchmark foundation for **Apple Silicon local inference** on a memory-constrained consumer machine.

## Success Criteria

This project will be considered successful if it results in a benchmark suite that can answer the following questions:

- Is one Ollama version faster on the same hardware?
- Is one version more memory efficient?
- Is performance stable across repeated runs?
- Does output quality remain usable for practical tasks?
- Does long-context behavior degrade gracefully?
- Can the same benchmark suite be reused later when Ollama 0.19.0 supports more compatible models?

## Future Extensions

Once more supported models become available for Ollama 0.19.0 on lower-memory Apple Silicon systems, the suite can be extended with:

- More model families and quantizations
- Concurrent request benchmarks
- Model switching and cache behavior tests
- Additional structured output tasks
- More advanced coding and reasoning evaluations

For now, the priority is to establish a reliable baseline suite on **Ollama 0.18.3** that is ready to be reused for a future **0.19.0** comparison.

## Architecture and Implementation Notes

Write from scratch, but the architecture should be modular and extensible, with clear separation of concerns. The main components could include:
- request runner for Ollama
- timing collection for cold start, TTFT, total latency, tok/s
- benchmark orchestration
- result aggregation
- long-context and prompt-scaling test runners

Use libraries for
- test execution: pytest
- benchmark-style statistics and regression comparison: pytest-benchmark if useful
- schema validation: pydantic
- coding task verification: pytest unit tests

pytest-benchmark already gives calibrated timing, statistics, comparison, and JSON export, which makes it useful for repeated-run analysis, but your suite is not just microbenchmarks, so it should support your harness rather than define the whole architecture. Pydantic is a strong fit for JSON/schema adherence because it supports JSON Schema generation and structured validation

### Suggested Source Code Structure

```
src/
  ollama_benchmark/
    __init__.py
    config.py
    client.py
    runner.py
    metrics.py
    models.py
    reporting/
      summary.py
      export.py
    benchmarks/
      cold_start.py
      warm_latency.py
      prompt_scaling.py
      output_scaling.py
      variance.py
      json_schema.py
      coding.py
      long_context.py
    validators/
      json_schema.py
      coding.py
    utils/
      tokenizer.py
      system_stats.py
      prompts.py

tests/
  unit/
    test_metrics.py
    test_runner.py
    test_validators.py
  integration/
    test_ollama_client.py
    test_json_schema_benchmark.py
    test_coding_benchmark.py

benchmarks/
  prompts/
    cold_start/
      basic_chat.yaml
    warm_latency/
      short_prompt.yaml
    prompt_scaling/
      256t.yaml
      2k.yaml
      8k.yaml
    output_scaling/
      32t.yaml
      128t.yaml
      512t.yaml
      1024t.yaml
    json_schema/
      simple_object.yaml
      nested_object.yaml
    coding/
      reverse_string/
        prompt.md
        tests.py
      two_sum/
        prompt.md
        tests.py
    long_context/
      fact_retrieval_01.yaml
      fact_retrieval_02.yaml

results/
  raw/
  summaries/
```