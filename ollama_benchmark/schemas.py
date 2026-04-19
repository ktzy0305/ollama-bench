from typing import Any
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Ollama /api/generate shapes
# ---------------------------------------------------------------------------


class GenerateRequest(BaseModel):
    model: str
    prompt: str
    stream: bool = True
    options: dict[str, Any] = Field(default_factory=dict)
    keep_alive: str = "5m"


class StreamChunk(BaseModel):
    model: str = ""
    response: str = ""
    done: bool = False
    eval_count: int | None = None
    eval_duration: int | None = None  # nanoseconds
    prompt_eval_count: int | None = None
    prompt_eval_duration: int | None = None  # nanoseconds
    load_duration: int | None = None  # nanoseconds


# ---------------------------------------------------------------------------
# Ollama /api/chat shapes
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: str = "user"
    content: str = ""
    thinking: str | None = None  # populated by reasoning models when thinking is enabled


class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    stream: bool = True
    options: dict[str, Any] = Field(default_factory=dict)
    keep_alive: str = "5m"


class ChatStreamChunk(BaseModel):
    model: str = ""
    message: ChatMessage = Field(default_factory=ChatMessage)
    done: bool = False
    eval_count: int | None = None
    eval_duration: int | None = None  # nanoseconds
    prompt_eval_count: int | None = None
    prompt_eval_duration: int | None = None  # nanoseconds
    load_duration: int | None = None  # nanoseconds


# ---------------------------------------------------------------------------
# Timing and system stats
# ---------------------------------------------------------------------------


class TimingResult(BaseModel):
    ttft_seconds: float
    total_seconds: float
    tokens_generated: int
    tokens_per_second: float
    decode_tokens_per_second: float = 0.0
    prefill_tokens_per_second: float = 0.0
    prompt_tokens: int
    load_duration_seconds: float | None = None
    raw_response_text: str = ""
    # Reasoning-model fields — populated when the model emits thinking tokens.
    # thinking_ttft_seconds: wall time to the first thinking token (model starts
    #   reasoning); ttft_seconds measures the first *visible* content token.
    # thinking_tokens: token count for the reasoning chain only (derived from
    #   the character length of thinking_text as a best-effort estimate when
    #   Ollama does not expose a separate thinking eval_count).
    thinking_ttft_seconds: float | None = None
    thinking_tokens: int = 0
    thinking_text: str = ""


class SystemStats(BaseModel):
    rss_mb_before: float
    rss_mb_after: float
    cpu_percent: float
    memory_percent: float


# ---------------------------------------------------------------------------
# Benchmark result
# ---------------------------------------------------------------------------


class BenchmarkRunResult(BaseModel):
    benchmark_name: str
    category: str
    timestamp: str
    model: str
    ollama_version: str | None = None
    prompt_label: str
    timing: TimingResult
    system_stats: SystemStats
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


# ---------------------------------------------------------------------------
# Aggregate statistics
# ---------------------------------------------------------------------------


class AggregateStats(BaseModel):
    mean: float
    median: float
    p95: float
    stddev: float
    min: float
    max: float
    count: int


# ---------------------------------------------------------------------------
# Top-level summary export
# ---------------------------------------------------------------------------


class BenchmarkSummary(BaseModel):
    suite_run_id: str
    timestamp: str
    config: dict[str, Any]
    ollama_version: str | None = None
    results: list[BenchmarkRunResult] = Field(default_factory=list)
    aggregates: dict[str, AggregateStats] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pydantic schemas used in the JSON adherence benchmark
# ---------------------------------------------------------------------------


class SimplePerson(BaseModel):
    name: str
    age: int
    email: str


class Address(BaseModel):
    street: str
    city: str
    zip_code: str


class NestedProfile(BaseModel):
    user: SimplePerson
    address: Address
    tags: list[str]
