# nodes/select_next_task.py

"""
Узел: Выбор следующей незавершённой задачи по приоритету.
"""

from langchain_core.runnables import RunnableConfig

from ..state import SummaryState
from ..configuration import Configuration
from ..loggers.deep_research_logger import DeepResearchLogger


# ═══════════════════════════════════════════════════════════════════════════
# ФУНКЦИЯ УЗЛА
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



def select_next_task(state: SummaryState, config: RunnableConfig):
    """
    Выбор следующей незавершённой задачи по приоритету.

    Args:
        state: Текущее состояние графа
        config: Конфигурация LangGraph

    Returns:
        dict: Обновления состояния (current_task_id)
    """
    configurable = Configuration.from_runnable_config(config)
    logger = _get_logger(configurable, config)
    
    plan = state.research_plan
    subquestions = plan.get("subquestions", [])
    target_coverage = plan.get("target_coverage", 0.8)
    
    uncovered = [sq for sq in subquestions if sq["coverage"] < target_coverage]
    
    if not uncovered:
        logger.log("select_next_task", "all_covered", {})
        return {"current_task_id": None}
    
    next_task = sorted(uncovered, key=lambda x: (-x["priority"], x["id"]))[0]
    
    logger.log("select_next_task", "selected", {
        "task_id": next_task["id"],
        "question": next_task["question"]
    })
    
    return {"current_task_id": next_task["id"]}
