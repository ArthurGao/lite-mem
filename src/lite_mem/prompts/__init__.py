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
    """Memories as every prompt lists them: the fact, and its position as the id the model names
    back (design §3); `picked` maps it to the memory."""
    return [{"id": i, "fact": m.content} for i, m in enumerate(memories)]


def picked(memories: Sequence[Memory], position: int | None) -> Memory | None:
    """The memory a model named by its `listed` position; None for no id or one not listed."""
    if position is None or not 0 <= position < len(memories):
        return None
    return memories[position]
