# routers/route_after_reflection.py

"""
Роутер после узла reflect_on_summary с проверкой MAX_ITERATIONS.
"""

from typing_extensions import Literal
from langchain_core.runnables import RunnableConfig

from ..state import SummaryState
from ..configuration import Configuration
from ..prompts.helpers import get_min_queries_for_intent


def _get_current_task(state: SummaryState):
    """Получить текущую задачу из плана."""
    if not state.current_task_id:
        return None
    for sq in state.research_plan.get("subquestions", []):
        if sq["id"] == state.current_task_id:
            return sq
    return None


def route_after_reflection(
    state: SummaryState, 
    config: RunnableConfig
) -> Literal["generate_query", "update_and_store_task"]:
    """
    Роутер после reflect с проверкой MAX_ITERATIONS.

    Args:
        state: Текущее состояние графа
        config: Конфигурация LangGraph

    Returns:
        str: "generate_query" или "update_and_store_task"
    """
    conf = Configuration.from_runnable_config(config)
    
    current_task = _get_current_task(state)
    
    if not current_task:
        return "update_and_store_task"
    
    task_queries = [qh for qh in state.query_history if qh.get("task_id") == state.current_task_id]
    current_iteration = len(task_queries)
    
    intent = current_task.get("intent", "general")
    min_queries = get_min_queries_for_intent(intent)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ✅ ПРОВЕРКА 0: HARD LIMIT ИТЕРАЦИЙ (новая проверка!)
    # ═══════════════════════════════════════════════════════════════════════════
    
    if current_iteration >= conf.dr_max_iterations_per_task:
        reason = f"⚡ HARD LIMIT: {current_iteration}/{conf.dr_max_iterations_per_task} → FORCE STOP"
        return "update_and_store_task"
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ✅ ПРОВЕРКА 1: EARLY STOPPING по CONFIDENCE
    # ═══════════════════════════════════════════════════════════════════════════
    
    if (state.reflection_confidence >= conf.dr_early_stop_confidence and 
        current_iteration >= min_queries):
        reason = f"⚡ EARLY STOP: confidence {state.reflection_confidence:.2f} >= {conf.dr_early_stop_confidence} ({current_iteration} итераций)"
        return "update_and_store_task"
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ✅ ПРОВЕРКА 2: EARLY STOPPING по ITERATION + MODERATE CONFIDENCE
    # ═══════════════════════════════════════════════════════════════════════════
    
    if (current_iteration >= 3 and 
        state.reflection_confidence >= 0.65 and 
        current_iteration >= min_queries):
        reason = f"⚡ EARLY STOP: iteration {current_iteration} >= 3, confidence {state.reflection_confidence:.2f} >= 0.65"
        return "update_and_store_task"
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ПРОВЕРКА 3: LLM ГОВОРИТ TASK_COMPLETE
    # ═══════════════════════════════════════════════════════════════════════════
    
    if state.search_query and "TASK_COMPLETE" in state.search_query.upper():
        # Проверяем минимум (strict mode)
        if conf.dr_force_min_queries_by_intent and current_iteration < min_queries:
            reason = f"COMPLETE, но минимум не выполнен: {current_iteration}/{min_queries} → ИГНОРИРУЕМ"
            return "generate_query"
        
        # Минимум выполнен - завершаем
        reason = f"TASK_COMPLETE + минимум ОК ({current_iteration}/{min_queries})"
        return "update_and_store_task"
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ПРОВЕРКА 4: МАКСИМУМ ЗАПРОСОВ (legacy check)
    # ═══════════════════════════════════════════════════════════════════════════
    
    if current_iteration >= conf.dr_max_queries_per_task:
        reason = f"Достигнут максимум: {current_iteration}/{conf.dr_max_queries_per_task}"
        return "update_and_store_task"
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ПРОДОЛЖИТЬ
    # ═══════════════════════════════════════════════════════════════════════════
    
    reason = f"CONTINUE ({current_iteration} итераций, confidence {state.reflection_confidence:.2f})"
    return "generate_query"
