# routers/check_completion.py

"""
Роутер между задачами: выбрать следующую или перейти к финальному ответу.
"""

from typing_extensions import Literal
from langchain_core.runnables import RunnableConfig

from ..state import SummaryState
from ..configuration import Configuration
from ..loggers.deep_research_logger import DeepResearchLogger


def _get_logger(conf: Configuration, config: RunnableConfig) -> DeepResearchLogger:
    """Получить logger на основе конфигурации."""
    configurable = config.get("configurable", {})
    thread_id = configurable.get("thread_id", "unknown")
    
    return DeepResearchLogger(
        enable=conf.dr_log_enable,
        base_dir=conf.dr_log_base_dir,
        session_id=thread_id,
    )



def check_completion(
    state: SummaryState, 
    config: RunnableConfig
) -> Literal["select_next_task", "synthesize_final_answer"]:
    """
    Роутер между задачами.

    Args:
        state: Текущее состояние графа
        config: Конфигурация LangGraph

    Returns:
        str: "select_next_task" или "synthesize_final_answer"
    """
    configurable = Configuration.from_runnable_config(config)
    logger = _get_logger(configurable, config)
    
    plan = state.research_plan
    target_coverage = plan.get("target_coverage", 0.8)
    
    all_covered = all(sq["coverage"] >= target_coverage for sq in plan.get("subquestions", []))
    loops_exhausted = state.research_loop_count >= configurable.max_total_graph_iterations
    
    logger.log("check_completion", "decision", {
        "all_covered": all_covered,
        "loops_exhausted": loops_exhausted
    })
    
    if all_covered or loops_exhausted:
        return "synthesize_final_answer"
    return "select_next_task"
