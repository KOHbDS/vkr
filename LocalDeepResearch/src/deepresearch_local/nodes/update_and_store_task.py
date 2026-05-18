# nodes/update_and_store_task.py

"""
Узел: Обновление coverage задачи и сохранение результатов.
"""

import copy
from typing import Dict, Any
from langchain_core.runnables import RunnableConfig

from ..state import SummaryState
from ..configuration import Configuration
from ..utils.coverage_helpers import calculate_task_coverage
from ..loggers.deep_research_logger import DeepResearchLogger


# ═══════════════════════════════════════════════════════════════════════════
# КОНСТАНТЫ
# ═══════════════════════════════════════════════════════════════════════════

MAX_SNIPPET_CHARS = 2000


# ═══════════════════════════════════════════════════════════════════════════
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ═══════════════════════════════════════════════════════════════════════════

def _get_logger(conf: Configuration, config: RunnableConfig) -> DeepResearchLogger:
    """Получить logger на основе конфигурации."""
    configurable = config.get("configurable", {})
    thread_id = configurable.get("thread_id", "unknown")
    
    return DeepResearchLogger(
        enable=conf.dr_log_enable,
        base_dir=conf.dr_log_base_dir,
        session_id=thread_id,
    )



def _get_current_task(state: SummaryState):
    """Получить текущую задачу из плана."""
    if not state.current_task_id:
        return None
    for sq in state.research_plan.get("subquestions", []):
        if sq["id"] == state.current_task_id:
            return sq
    return None


# ═══════════════════════════════════════════════════════════════════════════
# ФУНКЦИЯ УЗЛА
# ═══════════════════════════════════════════════════════════════════════════

def update_and_store_task(state: SummaryState, config: RunnableConfig) -> dict:
    """
    Обновляет coverage и сохраняет агрегированный результат задачи.
    """
    configurable = Configuration.from_runnable_config(config)
    logger = _get_logger(configurable, config)

    current_task = _get_current_task(state)
    if not current_task:
        return {}

    task_id = current_task["id"]
    plan = copy.deepcopy(state.research_plan)

    # 1. Обновляем coverage
    for sq in plan.get("subquestions", []):
        if sq["id"] == task_id:
            is_llm_complete = "TASK_COMPLETE" in (state.search_query or "").upper()
            sq["coverage"] = calculate_task_coverage(sq, state, is_llm_complete, configurable)
            logger.log("update_coverage", "updated", {"task_id": task_id, "coverage": sq["coverage"]})
            break

    updated_task = None
    for sq in plan.get("subquestions", []):
        if sq["id"] == task_id:
            updated_task = sq
            break

    if not updated_task:
        return {"research_plan": plan, "running_summary": ""}

    task_queries = [
        qh["query"] for qh in state.query_history
        if qh.get("task_id") == task_id
    ]

    task_storage_entries = [
        entry for entry in state.research_storage
        if entry.get("task_id") == task_id
    ]

    def dedupe_strs(items):
        seen = set()
        result = []
        for item in items:
            if not isinstance(item, str):
                continue
            item = item.strip()
            if not item or item in seen:
                continue
            seen.add(item)
            result.append(item)
        return result

    facts = dedupe_strs(
        fact
        for entry in task_storage_entries
        for fact in entry.get("facts", [])
    )

    key_points = dedupe_strs(
        point
        for entry in task_storage_entries
        for point in entry.get("key_points", [])
    )

    source_refs = []
    seen_sources = set()
    for entry in task_storage_entries:
        for src in entry.get("sources", []):
            label = src.get("label", "") if isinstance(src, dict) else str(src)
            if not label or label in seen_sources:
                continue
            seen_sources.add(label)
            source_refs.append(src)

    summary_parts = []
    for entry in task_storage_entries:
        summary = entry.get("summary")
        if isinstance(summary, str) and summary.strip():
            summary_parts.append(summary.strip())

    merged_summary = "\n".join(summary_parts)
    if not merged_summary:
        merged_summary = state.running_summary or ""

    task_result = {
        "question": updated_task["question"],
        "intent": updated_task.get("intent", "general"),
        "summary": merged_summary[:configurable.dr_max_summary_chars],
        "key_points": key_points,
        "facts": facts,
        "queries": task_queries,
        "queries_count": len(task_queries),
        "sources": source_refs,
        "sources_count": len(source_refs),
        "coverage": updated_task["coverage"],
        "completed": True,
        "priority": updated_task.get("priority", 3),
        "stop_reason": state.stop_reason,
        "storage_entries_count": len(task_storage_entries),
    }

    existing_results = dict(state.task_results) if state.task_results else {}
    existing_results[str(task_id)] = task_result

    return {
        "research_plan": plan,
        "task_results": existing_results,
        "running_summary": "",
        "knowledge_gap": None,
        "search_direction": None,
        "stop_reason": None,
        "reflection_confidence": 0.0,
    }
