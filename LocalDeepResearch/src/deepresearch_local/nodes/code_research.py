# nodes/code_research.py

"""
Узел: Выполнение поиска через HFLocalSearchTool.
"""

import json
from langchain_core.runnables import RunnableConfig

from ..state import SummaryState
from ..configuration import Configuration
from ..loggers.deep_research_logger import DeepResearchLogger
from ..tools import HFLocalSearchTool, HFLocalBM25SearchTool


def _get_logger(conf: Configuration, config: RunnableConfig) -> DeepResearchLogger:
    configurable = config.get("configurable", {})
    thread_id = configurable.get("thread_id", "unknown")

    return DeepResearchLogger(
        enable=conf.dr_log_enable,
        base_dir=conf.dr_log_base_dir,
        session_id=thread_id,
    )


def code_research(state: SummaryState, config: RunnableConfig):
    """
    Детерминированный search step.
    Берёт state.search_query и один раз вызывает HFLocalSearchTool или HFLocalBM25SearchTool.
    """
    configurable = Configuration.from_runnable_config(config)
    logger = _get_logger(configurable, config)

    query = (state.search_query or "").strip()

    if not query or query.upper() in {"TASK_COMPLETE", "CONTINUE"}:
        logger.log("code_research", "skipped", {"query": query})
        return {
            "research_notes": [f"Search skipped for marker query: {query}"]
        }

    if "HFLocalSearchTool" not in configurable.allowed_tools and "HFLocalBM25SearchTool" not in configurable.allowed_tools:
        raise RuntimeError("HFLocalSearchTool or HFLocalBM25SearchTool is not enabled in allowed_tools")

    if "HFLocalSearchTool" in configurable.allowed_tools:
        try:
            out = HFLocalSearchTool.invoke({"query": query})
            status = "success"
        except Exception as e:
            out = json.dumps({"error": str(e)}, ensure_ascii=False)
            status = "error"

        logger.log_tool_call(
            "code_research",
            tool_name="HFLocalSearchTool",
            args={"query": query},
            output=out,
            call_id=None,
            iteration=state.research_loop_count,
        )

        preview = (out or "")[:configurable.dr_max_prev_evidence_chars]
        t= 'HFLocalSearchTool'
    elif "HFLocalBM25SearchTool" in configurable.allowed_tools:
        try:
            out = HFLocalBM25SearchTool.invoke({"query": query})
            status = "success"
        except Exception as e:
            out = json.dumps({"error": str(e)}, ensure_ascii=False)
            status = "error"

        logger.log_tool_call(
            "code_research",
            tool_name="HFLocalSearchTool",
            args={"query": query},
            output=out,
            call_id=None,
            iteration=state.research_loop_count,
        )

        preview = (out or "")[:configurable.dr_max_prev_evidence_chars]
        t = 'HFLocalBM25SearchTool'

    return {
        "web_research_results": [out],
        "research_evidence": [preview],
        "research_loop_count": state.research_loop_count + 1,
        "research_notes": [
            f"query={query}\n"
            f"tool={t}\n"
            f"status={status}\n"
            f"response_chars={len(out or '')}"
        ],
    }
