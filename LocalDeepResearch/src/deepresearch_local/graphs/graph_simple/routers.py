# graphs/graph_simple/routers.py

"""
Специфичные роутеры для graph_simple.
"""

from typing_extensions import Literal
from langchain_core.runnables import RunnableConfig

from ...state import SummaryState
from ...configuration import Configuration


def route_simple_reflection(
    state: SummaryState, 
    config: RunnableConfig
) -> Literal["generate_query", "synthesize_final_answer"]:
    """
    Упрощённый роутер: проверяет только TASK_COMPLETE и max_iterations.

    Args:
        state: Текущее состояние графа
        config: Конфигурация LangGraph

    Returns:
        str: "generate_query" или "synthesize_final_answer"
    """
    conf = Configuration.from_runnable_config(config)
    
    task_queries = [qh for qh in state.query_history if qh.get("task_id") == 1]
    current_iteration = len(task_queries)
    
    # Проверка 1: Hard limit итераций
    if current_iteration >= conf.dr_max_iterations_per_task:
        return "synthesize_final_answer"
    
    # Проверка 2: Early stop по confidence
    if state.reflection_confidence >= conf.dr_early_stop_confidence:
        return "synthesize_final_answer"
    
    # Проверка 3: LLM говорит TASK_COMPLETE
    if state.search_query and "TASK_COMPLETE" in state.search_query.upper():
        return "synthesize_final_answer"
    
    # Проверка 4: Максимум запросов
    if current_iteration >= conf.dr_max_queries_per_task:
        return "synthesize_final_answer"
    
    # Продолжить
    return "generate_query"
