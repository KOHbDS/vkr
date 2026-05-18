# graphs/graph_simple/nodes.py

"""
Специфичные ноды для graph_simple.
"""

from langchain_core.runnables import RunnableConfig

from ...state import SummaryState
from ...configuration import Configuration


def init_simple_plan(state: SummaryState, config: RunnableConfig):
    """
    Создаёт minimal план с одной задачей из research_topic.

    Args:
        state: Текущее состояние графа
        config: Конфигурация LangGraph

    Returns:
        dict: Обновления состояния (research_plan, current_task_id)
    """
    plan = {
        "subquestions": [
            {
                "id": 1,
                "question": state.research_topic,
                "priority": 5,
                "intent": "general",
                "expected_sources": ["code"],
                "complexity": "moderate",
                "expected_queries": 3,
                "coverage": 0.0
            }
        ],
        "backend": "code",
        "target_coverage": 0.8
    }
    
    return {
        "research_plan": plan,
        "current_task_id": 1,
        "search_direction": f"Найти прямые технические сведения по теме: {state.research_topic}"
    }
