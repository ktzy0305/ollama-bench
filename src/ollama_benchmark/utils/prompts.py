from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PromptSpec:
    label: str
    prompt: str
    system: str | None = None
    schema: dict[str, Any] | None = None
    expected_answer: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def load_prompt(path: str | Path) -> PromptSpec:
    """Load a PromptSpec from a YAML file."""
    data: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
    return PromptSpec(
        label=data["label"],
        prompt=data["prompt"],
        system=data.get("system"),
        schema=data.get("schema"),
        expected_answer=data.get("expected_answer"),
        metadata=data.get("metadata", {}),
    )


def load_prompts_dir(directory: str | Path) -> list[PromptSpec]:
    """Load all *.yaml prompt files from a directory, sorted by label."""
    specs = [load_prompt(p) for p in sorted(Path(directory).glob("*.yaml"))]
    return sorted(specs, key=lambda s: s.label)
