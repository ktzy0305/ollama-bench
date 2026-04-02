from __future__ import annotations

import pytest

from ollama_benchmark.validators.coding import (
    extract_code_block,
    validate_syntax,
)
from ollama_benchmark.validators.json_schema import (
    extract_json_from_text,
    validate_against_pydantic_model,
    validate_json_parse,
)
from ollama_benchmark.models import SimplePerson, NestedProfile


class TestExtractJson:
    def test_clean_json_object(self):
        text = '{"name": "Alice", "age": 30, "email": "alice@example.com"}'
        result = extract_json_from_text(text)
        assert result is not None
        assert "Alice" in result

    def test_json_with_surrounding_prose(self):
        text = 'Here is the JSON:\n{"name": "Bob", "age": 25, "email": "bob@example.com"}\nThat is all.'
        result = extract_json_from_text(text)
        assert result is not None
        assert "Bob" in result

    def test_json_with_markdown_fence(self):
        text = (
            '```json\n{"name": "Carol", "age": 40, "email": "carol@example.com"}\n```'
        )
        result = extract_json_from_text(text)
        assert result is not None
        assert "Carol" in result

    def test_no_json_returns_none(self):
        result = extract_json_from_text("Just some plain text with no JSON.")
        assert result is None

    def test_nested_json(self):
        text = '{"user": {"name": "Dave", "age": 35, "email": "d@x.com"}, "address": {"street": "1 Main St", "city": "NYC", "zip_code": "10001"}, "tags": ["dev", "python"]}'
        result = extract_json_from_text(text)
        assert result is not None


class TestValidateJsonParse:
    def test_valid_json(self):
        text = '{"name": "Alice", "age": 30, "email": "alice@example.com"}'
        ok, parsed, err = validate_json_parse(text)
        assert ok is True
        assert parsed == {"name": "Alice", "age": 30, "email": "alice@example.com"}
        assert err is None

    def test_invalid_json(self):
        ok, parsed, err = validate_json_parse("not json at all")
        assert ok is False
        assert parsed is None
        assert err is not None

    def test_array_not_object(self):
        ok, parsed, err = validate_json_parse("[1, 2, 3]")
        assert ok is False


class TestValidateAgainstPydantic:
    def test_valid_simple_person(self):
        data = {"name": "Alice", "age": 30, "email": "alice@example.com"}
        ok, err = validate_against_pydantic_model(data, SimplePerson)
        assert ok is True
        assert err is None

    def test_invalid_simple_person_missing_field(self):
        data = {"name": "Alice", "age": 30}
        ok, err = validate_against_pydantic_model(data, SimplePerson)
        assert ok is False
        assert err is not None

    def test_invalid_simple_person_wrong_type(self):
        data = {"name": "Alice", "age": "not-an-int", "email": "a@b.com"}
        ok, err = validate_against_pydantic_model(data, SimplePerson)
        assert ok is False

    def test_valid_nested_profile(self):
        data = {
            "user": {"name": "Alice", "age": 30, "email": "a@b.com"},
            "address": {"street": "1 Main St", "city": "NYC", "zip_code": "10001"},
            "tags": ["dev", "python"],
        }
        ok, err = validate_against_pydantic_model(data, NestedProfile)
        assert ok is True


class TestExtractCodeBlock:
    def test_fenced_python(self):
        text = "Here is the solution:\n```python\ndef reverse_string(s):\n    return s[::-1]\n```\nEnd."
        result = extract_code_block(text)
        assert result is not None
        assert "def reverse_string" in result

    def test_generic_fence(self):
        text = "```\ndef foo():\n    pass\n```"
        result = extract_code_block(text)
        assert result is not None
        assert "def foo" in result

    def test_raw_function(self):
        text = "def bar(x):\n    return x + 1"
        result = extract_code_block(text)
        assert result is not None
        assert "def bar" in result

    def test_no_code_returns_none(self):
        result = extract_code_block("just some plain text")
        assert result is None


class TestValidateSyntax:
    def test_valid_python(self):
        code = "def foo(x):\n    return x * 2\n"
        ok, err = validate_syntax(code)
        assert ok is True
        assert err is None

    def test_syntax_error(self):
        code = "def foo(x\n    return x\n"
        ok, err = validate_syntax(code)
        assert ok is False
        assert err is not None
        assert "SyntaxError" in err

    def test_empty_string(self):
        ok, err = validate_syntax("")
        assert ok is True
