# utils/context_helpers.py

"""
Функции для работы с контекстом и компиляции результатов.
"""

from typing import Dict, Any
from ..state import SummaryState
from ..configuration import Configuration


def prev_context_block(state: SummaryState, conf: Configuration) -> str:
    """
    Построить контекст из предыдущих evidence и summary.

    Args:
        state: Текущее состояние графа
        conf: Конфигурация

    Returns:
        str: Скомпилированный контекст
    """
    pieces = []
    if state.running_summary:
        pieces.append("Running summary:\n" + state.running_summary[:conf.dr_max_summary_chars])
    if state.research_evidence:
        last = state.research_evidence[-conf.dr_max_prev_evidence:]
        for i, ev in enumerate(last, 1):
            if not ev:
                continue
            pieces.append(f"[Evidence {i}]\n{ev[:conf.dr_max_prev_evidence_chars]}")
    return "\n\n".join(pieces).strip()


def _format_source(source: Any) -> str:
    if isinstance(source, dict):
        return (
            source.get("label")
            or source.get("file_path")
            or source.get("repo_path")
            or str(source)
        )
    return str(source)


def compile_context(state: SummaryState, configurable: Configuration) -> str:
    """
    Компилирует контекст из task_results или research_storage.
    """
    task_results = state.task_results or {}

    if task_results:
        context_parts = []
        context_parts.append("# Research results")
        context_parts.append(f"Question: {state.research_topic}")
        context_parts.append("")

        sorted_task_ids = sorted(
            task_results.keys(),
            key=lambda tid: (-task_results[tid].get("priority", 0), int(tid))
        )

        for task_id in sorted_task_ids:
            result = task_results[task_id]

            context_parts.append(f"## Task {task_id}: {result['question']}")
            context_parts.append(f"Intent: {result['intent']}")
            context_parts.append(f"Queries count: {result['queries_count']}")
            context_parts.append(f"Coverage: {result['coverage']:.0%}")

            if result.get("summary"):
                context_parts.append("")
                context_parts.append("Summary:")
                context_parts.append(result["summary"])

            if result.get("key_points"):
                context_parts.append("")
                context_parts.append("Key points:")
                for item in result["key_points"]:
                    context_parts.append(f"- {item}")

            if result.get("facts"):
                context_parts.append("")
                context_parts.append("Facts:")
                for fact in result["facts"]:
                    context_parts.append(f"- {fact}")

            if result.get("sources"):
                context_parts.append("")
                context_parts.append("Sources:")
                for source in result["sources"][:10]:
                    context_parts.append(f"- {_format_source(source)}")

            if result.get("stop_reason"):
                context_parts.append("")
                context_parts.append(f"Stop reason: {result['stop_reason']}")

            context_parts.append("")
            context_parts.append("---")
            context_parts.append("")

        context = "\n".join(context_parts)
        max_chars = configurable.dr_max_compiled_context_chars
        if len(context) > max_chars:
            context = context[:max_chars] + f"\n\n[TRUNCATED TO {max_chars} CHARS]"
        return context

    # fallback для graph_simple
    storage_entries = state.research_storage[-configurable.dr_max_storage_entries_for_context:]

    if not storage_entries:
        return state.running_summary or ""

    context_parts = []
    context_parts.append("# Research results")
    context_parts.append(f"Question: {state.research_topic}")
    context_parts.append("")

    for idx, entry in enumerate(storage_entries, 1):
        context_parts.append(f"## Search step {idx}")
        context_parts.append(f"Query: {entry.get('query', '')}")

        if entry.get("summary"):
            context_parts.append(f"Summary: {entry['summary']}")

        if entry.get("key_points"):
            context_parts.append("Key points:")
            for item in entry["key_points"]:
                context_parts.append(f"- {item}")

        if entry.get("facts"):
            context_parts.append("Facts:")
            for fact in entry["facts"]:
                context_parts.append(f"- {fact}")

        if entry.get("sources"):
            context_parts.append("Sources:")
            for source in entry["sources"][:5]:
                context_parts.append(f"- {_format_source(source)}")

        context_parts.append("")
        context_parts.append("---")
        context_parts.append("")

    context = "\n".join(context_parts)
    max_chars = configurable.dr_max_compiled_context_chars
    if len(context) > max_chars:
        context = context[:max_chars] + f"\n\n[TRUNCATED TO {max_chars} CHARS]"

    return context



def get_llm(configurable: Configuration):
    """
    Инициализировать LLM на основе конфигурации.

    Поддерживается только OpenRouterModel.
    """
    from ..models import OpenRouterModel

    if configurable.llm_provider != "custom":
        raise ValueError(f"Only custom provider supported, got: {configurable.llm_provider}")

    # Только OpenRouter, ключ берём из конфигурации (которая подтягивает ENV)
    return OpenRouterModel(
        model=configurable.openrouter_model,
        base_url=configurable.openrouter_base_url,
        api_key=configurable.openrouter_api_key,
        timeout=300,
        max_tokens=32000,
        temperature=configurable.temperature if hasattr(configurable, "temperature") else 0.7,
    )
