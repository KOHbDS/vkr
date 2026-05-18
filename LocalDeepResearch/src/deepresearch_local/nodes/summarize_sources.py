# nodes/summarize_sources.py

"""
Узел: разбор последнего search result и сохранение полезных данных в structured storage.
"""

import json
from typing import List, Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from ..state import SummaryState
from ..configuration import Configuration
from ..utils.text_processing import strip_thinking_tokens
from ..utils.context_helpers import get_llm
from ..utils.search_results import (
    parse_hf_local_search_output,
    build_source_refs,
    render_docs_for_prompt,
)
from ..loggers.deep_research_logger import DeepResearchLogger


SUMMARIZER_INSTRUCTIONS = """Ты извлекаешь полезные данные из найденных фрагментов кода и документации.

TASK
1. Прочитай входные документы.
2. Выдели только подтверждённые факты.
3. Сформируй компактное резюме именно по текущему поисковому шагу.
4. Не добавляй ничего, чего нет во входных документах.

RULES
1. Используй только факты из документов.
2. Если в документах есть конкретные file_path, классы, методы, endpoints, конфиги — укажи их.
3. Не выдумывай архитектуру, если её нельзя подтвердить.
4. Верни только JSON.

OUTPUT FORMAT
{
  "summary": "Короткое техническое резюме",
  "key_points": [
    "Короткий важный поинт 1",
    "Короткий важный поинт 2"
  ],
  "facts": [
    "Подтверждённый факт 1",
    "Подтверждённый факт 2"
  ]
}
"""


def _get_logger(conf: Configuration, config: RunnableConfig) -> DeepResearchLogger:
    configurable = config.get("configurable", {})
    thread_id = configurable.get("thread_id", "unknown")

    return DeepResearchLogger(
        enable=conf.dr_log_enable,
        base_dir=conf.dr_log_base_dir,
        session_id=thread_id,
    )


def _get_current_task(state: SummaryState):
    if not state.current_task_id:
        return None
    for sq in state.research_plan.get("subquestions", []):
        if sq["id"] == state.current_task_id:
            return sq
    return None


def _strip_code_fences(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def _safe_json_parse(content: str) -> Dict[str, Any]:
    try:
        return json.loads(_strip_code_fences(content))
    except Exception:
        return {}


def _clean_string_list(items: Any, limit: int) -> List[str]:
    if not isinstance(items, list):
        return []
    cleaned: List[str] = []
    seen = set()

    for item in items:
        if not isinstance(item, str):
            continue
        item = item.strip()
        if not item:
            continue
        if item in seen:
            continue
        seen.add(item)
        cleaned.append(item)
        if len(cleaned) >= limit:
            break

    return cleaned


def _append_running_summary(existing: str, addition: str, max_chars: int) -> str:
    existing = (existing or "").strip()
    addition = (addition or "").strip()

    if not existing:
        merged = addition
    elif not addition:
        merged = existing
    else:
        merged = f"{existing}\n\n{addition}"

    if len(merged) <= max_chars:
        return merged

    # Для reflect важнее последние накопленные данные
    return merged[-max_chars:]


def summarize_sources(state: SummaryState, config: RunnableConfig):
    """
    Обрабатывает последний search result:
    - парсит JSONL вручную
    - дропает oversized docs
    - извлекает summary / key_points / facts
    - сохраняет structured entry в research_storage
    """
    configurable = Configuration.from_runnable_config(config)
    logger = _get_logger(configurable, config)

    latest_raw = state.web_research_results[-1] if state.web_research_results else ""
    current_task = _get_current_task(state)
    current_task_text = current_task["question"] if current_task else state.research_topic

    docs = parse_hf_local_search_output(
        raw=latest_raw,
        max_snippet_chars=configurable.dr_max_doc_snippet_chars,
        max_docs=2,
    )
    source_refs = build_source_refs(docs)

    # Берём iteration из последнего query_history, чтобы не было рассинхрона
    current_iteration = 0
    if state.query_history:
        current_iteration = state.query_history[-1].get("iteration", 0)

    if not docs:
        empty_summary = (
            f"По запросу '{state.search_query}' не получено валидных компактных документов "
            f"после парсинга и фильтрации."
        )

        storage_entry = {
            "task_id": state.current_task_id,
            "iteration": current_iteration,
            "query": state.search_query,
            "summary": empty_summary,
            "key_points": [],
            "facts": [],
            "sources": [],
        }

        return {
            "running_summary": _append_running_summary(
                state.running_summary,
                empty_summary,
                configurable.dr_max_summary_chars,
            ),
            "research_storage": [storage_entry],
            "sources_gathered": [""],
        }

    docs_block = render_docs_for_prompt(docs)

    messages = [
        SystemMessage(content=SUMMARIZER_INSTRUCTIONS),
        HumanMessage(
            content=(
                f"Тема исследования: {state.research_topic}\n"
                f"Текущая задача: {current_task_text}\n"
                f"Текущий поисковый запрос: {state.search_query}\n\n"
                f"Документы:\n{docs_block}"
            )
        ),
    ]

    llm = get_llm(configurable)
    res = llm.invoke(messages)
    content = res.content or ""

    if configurable.strip_thinking_tokens:
        content = strip_thinking_tokens(content)

    parsed = _safe_json_parse(content)

    summary = parsed.get("summary", "") if isinstance(parsed, dict) else ""
    if not isinstance(summary, str):
        summary = ""
    summary = summary.strip()

    key_points = _clean_string_list(
        parsed.get("key_points", []),
        configurable.dr_max_key_points_per_storage_entry,
    )
    facts = _clean_string_list(
        parsed.get("facts", []),
        configurable.dr_max_facts_per_storage_entry,
    )

    if not summary:
        summary = f"По запросу '{state.search_query}' найдено {len(docs)} валидных документа(ов)."

    compact_block_lines = [
        f"Запрос: {state.search_query}",
        f"Резюме: {summary}",
    ]
    if key_points:
        compact_block_lines.append("Ключевые поинты:")
        compact_block_lines.extend(f"- {item}" for item in key_points)

    compact_block = "\n".join(compact_block_lines)

    storage_entry = {
        "task_id": state.current_task_id,
        "iteration": current_iteration,
        "query": state.search_query,
        "summary": summary,
        "key_points": key_points,
        "facts": facts,
        "sources": source_refs,
    }

    logger.log_llm_invoke(
        "summarize_sources",
        messages=[],
        result={
            "summary": summary,
            "key_points_count": len(key_points),
            "facts_count": len(facts),
            "sources_count": len(source_refs),
        },
        stage="summarize",
        iteration=current_iteration,
    )

    return {
        "running_summary": _append_running_summary(
            state.running_summary,
            compact_block,
            configurable.dr_max_summary_chars,
        ),
        "research_storage": [storage_entry],
        "sources_gathered": ["\n".join(src["label"] for src in source_refs)],
    }
