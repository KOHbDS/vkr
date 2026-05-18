"""
Вспомогательные утилиты для Deep Researcher.
"""

from .text_processing import strip_thinking_tokens
from .context_helpers import compile_context, prev_context_block, get_llm
from .coverage_helpers import calculate_task_coverage, calculate_novelty
from .structured_output import generate_search_query_with_structured_output, parse_xml_tool_calls
from .checkpointer import get_checkpointer, clear_checkpoints
from .search_results import (
    parse_hf_local_search_output,
    build_source_refs,
    render_docs_for_prompt,
)

__all__ = [
    "strip_thinking_tokens",
    "compile_context",
    "prev_context_block",
    "get_llm",
    "calculate_task_coverage",
    "calculate_novelty",
    "generate_search_query_with_structured_output",
    "parse_xml_tool_calls",
    "get_checkpointer",
    "clear_checkpoints",
    "parse_hf_local_search_output",
    "build_source_refs",
    "render_docs_for_prompt",
]
