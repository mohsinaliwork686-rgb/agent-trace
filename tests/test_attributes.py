"""The attribute names agent-trace writes, against the GenAI conventions' registry."""

from __future__ import annotations

import re
from pathlib import Path

from agent_trace import attributes

REGISTRY = Path(__file__).parent / "data" / "genai-semconv-v0.1.0.txt"
SOURCE = Path(attributes.__file__).read_text(encoding="utf-8")


def registry() -> set[str]:
    lines = REGISTRY.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def test_the_snapshot_holds_the_whole_v0_1_0_registry() -> None:
    names = registry()
    assert len(names) == 85
    assert all(name.startswith("gen_ai.") for name in names)


def test_every_gen_ai_name_is_in_the_v0_1_0_registry() -> None:
    unknown = attributes.GEN_AI_NAMES - registry()
    assert not unknown, f"not in GenAI semconv v0.1.0: {sorted(unknown)}"


def test_every_gen_ai_string_in_the_module_is_checked() -> None:
    # A name written as a literal but not collected into GEN_AI_NAMES would escape the test above.
    literals = set(re.findall(r'"(gen_ai\.[a-z0-9_.]+)"', SOURCE))
    assert literals == set(attributes.GEN_AI_NAMES)


def test_names_renamed_or_removed_before_v0_1_0_are_not_used() -> None:
    for old in (
        '"gen_ai.system"',
        '"gen_ai.usage.cache_creation.input_tokens"',
        '"gen_ai.workflow.name"',
        '"gen_ai.usage.prompt_tokens"',
    ):
        assert old not in SOURCE


def test_the_inference_operations_are_well_known_values() -> None:
    assert {"chat", "text_completion", "generate_content"} == attributes.INFERENCE_OPERATIONS
