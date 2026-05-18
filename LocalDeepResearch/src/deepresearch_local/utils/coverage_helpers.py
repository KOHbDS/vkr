# utils/coverage_helpers.py

"""
Функции для расчёта coverage и novelty запросов.
"""

from typing import Dict, List, Any
from ..state import SummaryState
from ..configuration import Configuration
from ..prompts.helpers import get_min_queries_for_intent, get_min_summary_chars_for_intent


def calculate_novelty(new_query: str, prev_queries: List[str]) -> float:
    """
    Рассчитать новизну запроса используя Jaccard similarity.

    Args:
        new_query: Новый запрос
        prev_queries: Список предыдущих запросов

    Returns:
        float: Оценка новизны (0.0-1.0), где 1.0 - полностью уникальный
    """
    if not prev_queries:
        return 1.0
    
    new_words = set(new_query.lower().split())
    novelty = 1.0
    
    for prev_q in prev_queries:
        prev_words = set(prev_q.lower().split())
        if new_words and prev_words:
            jaccard = len(new_words & prev_words) / len(new_words | prev_words)
            novelty = min(novelty, 1.0 - jaccard)
    
    return novelty


def calculate_task_coverage(
    task: Dict,
    state: SummaryState,
    is_llm_complete: bool,
    configurable: Configuration
) -> float:
    """
    Умная оценка coverage на основе метрик.

    Args:
        task: Объект задачи из research_plan
        state: Текущее состояние графа
        is_llm_complete: Сказал ли LLM TASK_COMPLETE
        configurable: Конфигурация

    Returns:
        float: Coverage от 0.0 до 1.0
    """
    task_id = task["id"]
    intent = task.get("intent", "general")
    
    queries = [qh for qh in state.query_history if qh.get("task_id") == task_id]
    queries_count = len(queries)
    min_queries = get_min_queries_for_intent(intent)
    query_ratio = min(queries_count / min_queries, 1.0) if min_queries > 0 else 1.0
    
    evidence_blocks = []
    for qh in queries:
        iter_idx = qh.get("iteration")
        if iter_idx is not None and iter_idx < len(state.research_evidence):
            evidence_blocks.append(state.research_evidence[iter_idx])
    evidence_ratio = min(len(evidence_blocks) / max(min_queries, 1), 1.0)
    
    sources_set = set()
    for qh in queries:
        iter_idx = qh.get("iteration")
        if iter_idx is not None and iter_idx < len(state.sources_gathered):
            for line in state.sources_gathered[iter_idx].splitlines():
                if line.strip():
                    sources_set.add(line.strip())
    source_ratio = min(len(sources_set) / 2, 1.0)
    
    summary_len = len(state.running_summary or "")
    min_summary_len = get_min_summary_chars_for_intent(intent)
    summary_ratio = min(summary_len / min_summary_len, 1.0) if min_summary_len > 0 else 1.0
    
    objective_score = (
        query_ratio * 0.30 +
        evidence_ratio * 0.25 +
        source_ratio * 0.20 +
        summary_ratio * 0.25
    )
    
    if is_llm_complete:
        if objective_score >= 0.7:
            return 1.0
        elif objective_score >= 0.5:
            return 0.85
        else:
            return max(objective_score, 0.6)
    
    return objective_score
