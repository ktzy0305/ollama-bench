from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError


@dataclass
class JsonValidationResult:
    raw_text: str
    json_found: bool
    parse_success: bool
    schema_valid: bool
    parsed_data: dict[str, Any] | None
    error: str | None


def extract_json_from_text(text: str) -> str | None:
    """
    Try to extract a JSON object from text.

    First attempts a clean parse. Then scans for the first '{' and finds
    the matching closing '}' with balanced brace counting.
    """
    stripped = text.strip()

    # Strip markdown fences if present
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        # Remove first and last fence lines
        inner = "\n".join(lines[1:-1]) if len(lines) > 2 else ""
        stripped = inner.strip()

    # Try direct parse
    try:
        json.loads(stripped)
        return stripped
    except json.JSONDecodeError:
        pass

    # Scan for first '{'
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False
    for i, ch in enumerate(text[start:], start):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    return None

    return None


def validate_json_parse(text: str) -> tuple[bool, dict[str, Any] | None, str | None]:
    """Return (parse_success, parsed_dict, error_message)."""
    extracted = extract_json_from_text(text)
    if extracted is None:
        return False, None, "No JSON object found in text"
    try:
        parsed = json.loads(extracted)
        if not isinstance(parsed, dict):
            return False, None, f"Expected JSON object, got {type(parsed).__name__}"
        return True, parsed, None
    except json.JSONDecodeError as exc:
        return False, None, str(exc)


def validate_against_pydantic_model(
    data: dict[str, Any], model_class: type[BaseModel]
) -> tuple[bool, str | None]:
    """Return (valid, error_message)."""
    try:
        model_class.model_validate(data)
        return True, None
    except ValidationError as exc:
        return False, str(exc)


def run_json_validation(
    text: str, model_class: type[BaseModel] | None = None
) -> JsonValidationResult:
    parse_ok, parsed, parse_err = validate_json_parse(text)
    schema_valid = False
    error = parse_err

    if parse_ok and parsed is not None and model_class is not None:
        schema_valid, schema_err = validate_against_pydantic_model(parsed, model_class)
        if schema_err:
            error = schema_err
    elif parse_ok and model_class is None:
        schema_valid = True  # No schema to validate against

    return JsonValidationResult(
        raw_text=text,
        json_found=extract_json_from_text(text) is not None,
        parse_success=parse_ok,
        schema_valid=schema_valid,
        parsed_data=parsed if parse_ok else None,
        error=error,
    )
