"""Prompt templates, one per LLM role (AGENTS.md rule 7): system prompts, loaded by name."""

from collections.abc import Sequence
from importlib import resources
from typing import Any

from lite_mem.types import Memory

# The default template of each step (config and the step classes both use these).
EXTRACT = "extract_facts.j2"
EXTRACT_LEFT_OUT = "extract_left_out.j2"  # appended when an answer missed a name (extract.py)
CONTEXT = "context.j2"  # memories rendered for a prompt (lite_mem.context; not a role)
RESOLVE = "resolve_conflict.j2"
MERGE = "consolidate_merge.j2"
SUMMARISE = "consolidate_summarise.j2"


def load(name: str) -> str:
    """One template's text, by file name (e.g. `extract_facts.j2`)."""
    return (resources.files(__package__) / name).read_text(encoding="utf-8")


def listed(memories: Sequence[Memory]) -> list[dict[str, Any]]:
    """Memories as every prompt lists them: the fact, and a short id from its position ("m0",
    "m1", …) that the model names back (design §3); `picked` maps it to the memory. Not a bare
    integer: given 0..n, qwen3:8b stopped choosing UPDATE (0/8 vs 8/8, 2026-12-07)."""
    return [{"id": f"m{i}", "fact": m.content} for i, m in enumerate(memories)]


def picked(memories: Sequence[Memory], named: str | None) -> Memory | None:
    """The memory a model named by its `listed` id; None for no id, another form, or one not
    listed."""
    return {f"m{i}": m for i, m in enumerate(memories)}.get(named or "")
