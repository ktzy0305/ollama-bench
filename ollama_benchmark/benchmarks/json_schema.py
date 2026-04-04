from pathlib import Path

from pydantic import BaseModel

from ollama_benchmark.client import OllamaClient
from ollama_benchmark.config import BenchmarkConfig
from ollama_benchmark.schemas import BenchmarkRunResult, NestedProfile, SimplePerson
from ollama_benchmark.runner import BenchmarkRunner
from ollama_benchmark.utils.prompts import load_prompts_dir
from ollama_benchmark.validators.json_schema import run_json_validation

_PROMPTS_DIR = Path(__file__).parent.parent.parent / "benchmarks" / "prompts"

_PYDANTIC_MODEL_MAP: dict[str, type[BaseModel]] = {
    "simple_person": SimplePerson,
    "nested_profile": NestedProfile,
}


def run(config: BenchmarkConfig, client: OllamaClient) -> list[BenchmarkRunResult]:
    """
    JSON schema adherence benchmark.

    For each schema prompt, instructs the model to produce valid JSON matching
    the schema. Validates parse success and pydantic schema conformance.
    """
    schema_dir = _PROMPTS_DIR / "json_schema"
    specs = load_prompts_dir(schema_dir)

    runner = BenchmarkRunner(config, client)
    runner.set_version(client.get_version())

    all_results: list[BenchmarkRunResult] = []

    for spec in specs:
        pydantic_model_key = (spec.schema or {}).get("pydantic_model")
        model_class = (
            _PYDANTIC_MODEL_MAP.get(pydantic_model_key) if pydantic_model_key else None
        )

        parse_successes = 0
        schema_successes = 0
        n_runs = 5

        for i in range(n_runs):
            result = runner.run_once(
                prompt=spec.prompt,
                benchmark_name=f"json_schema_{spec.label}",
                category="json_schema",
                prompt_label=spec.label,
                mode="chat",
            )

            validation = run_json_validation(
                result.timing.raw_response_text, model_class
            )
            if validation.parse_success:
                parse_successes += 1
            if validation.schema_valid:
                schema_successes += 1

            result.metadata.update(
                {
                    "run_index": i,
                    "json_found": validation.json_found,
                    "parse_success": validation.parse_success,
                    "schema_valid": validation.schema_valid,
                    "validation_error": validation.error,
                }
            )
            all_results.append(result)

        print(
            f"  json_schema {spec.label}: parse={parse_successes}/{n_runs}  "
            f"schema={schema_successes}/{n_runs}"
        )

    return all_results
