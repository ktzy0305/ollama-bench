from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CodingValidationResult:
    raw_code: str
    extracted_code: str | None
    syntax_valid: bool
    tests_passed: int
    tests_failed: int
    tests_total: int
    stdout: str
    stderr: str
    timeout_expired: bool
    error: str | None


def extract_code_block(text: str) -> str | None:
    """
    Extract Python code from model output.

    Prefers a fenced ```python ... ``` block. Falls back to any ``` ... ``` block.
    If neither is found, returns the text if it contains a 'def ' statement.
    """
    # Try ```python fence
    match = re.search(r"```python\s*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Try generic ``` fence
    match = re.search(r"```\s*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Fallback: return raw text if it looks like Python
    stripped = text.strip()
    if "def " in stripped:
        return stripped

    return None


def validate_syntax(code: str) -> tuple[bool, str | None]:
    """Return (syntax_valid, error_message)."""
    try:
        compile(code, "<generated>", "exec")
        return True, None
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"


def _parse_pytest_output(stdout: str) -> tuple[int, int]:
    """Parse pytest summary line to extract (passed, failed) counts."""
    passed = 0
    failed = 0
    # Look for patterns like "3 passed", "1 failed", "2 passed, 1 failed"
    for m in re.finditer(r"(\d+) (passed|failed|error)", stdout):
        count = int(m.group(1))
        kind = m.group(2)
        if kind == "passed":
            passed += count
        elif kind in ("failed", "error"):
            failed += count
    return passed, failed


def run_tests_against_code(
    generated_code: str,
    test_file_path: str | Path,
    timeout_seconds: float = 10.0,
) -> CodingValidationResult:
    """
    Validate generated code by running a pytest test file against it.

    The generated code is written to solution.py in a temp directory.
    The test file imports from 'solution', so PYTHONPATH is set to that directory.
    """
    extracted = extract_code_block(generated_code)

    if extracted is None:
        return CodingValidationResult(
            raw_code=generated_code,
            extracted_code=None,
            syntax_valid=False,
            tests_passed=0,
            tests_failed=0,
            tests_total=0,
            stdout="",
            stderr="",
            timeout_expired=False,
            error="No code block found in model output",
        )

    syntax_valid, syntax_error = validate_syntax(extracted)
    if not syntax_valid:
        return CodingValidationResult(
            raw_code=generated_code,
            extracted_code=extracted,
            syntax_valid=False,
            tests_passed=0,
            tests_failed=0,
            tests_total=0,
            stdout="",
            stderr="",
            timeout_expired=False,
            error=syntax_error,
        )

    tmpdir = tempfile.mkdtemp(prefix="ollama_bench_coding_")
    try:
        solution_path = Path(tmpdir) / "solution.py"
        solution_path.write_text(extracted, encoding="utf-8")

        env = {**os.environ, "PYTHONPATH": tmpdir}
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            str(test_file_path),
            "--import-mode=importlib",
            f"--rootdir={tmpdir}",
            "-v",
            "--tb=short",
            "-p",
            "no:cacheprovider",
        ]

        timeout_expired = False
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired:
            timeout_expired = True
            stdout = ""
            stderr = "Test execution timed out"

        passed, failed = _parse_pytest_output(stdout)
        total = passed + failed

        return CodingValidationResult(
            raw_code=generated_code,
            extracted_code=extracted,
            syntax_valid=True,
            tests_passed=passed,
            tests_failed=failed,
            tests_total=total,
            stdout=stdout,
            stderr=stderr,
            timeout_expired=timeout_expired,
            error=None,
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
