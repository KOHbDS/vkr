# nodes/generate_query.py

"""
Узел: Генерация поискового запроса на основе direction от reflect.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from ..state import SummaryState
from ..configuration import Configuration
from ..utils.structured_output import generate_search_query_with_structured_output
from ..utils.coverage_helpers import calculate_novelty
from ..loggers.deep_research_logger import DeepResearchLogger


# ═══════════════════════════════════════════════════════════════════════════
# ПРОМПТЫ ДЛЯ УЗЛА
# ═══════════════════════════════════════════════════════════════════════════

QUERY_WRITER_INSTRUCTIONS = """Ты формируешь один следующий поисковый запрос для исследования кода.

INPUT
Текущая задача:
{current_question}
Intent: {intent}

Предыдущие запросы:
{previous_queries}

Направление следующего поиска:
{search_direction}

Найденные термины:
{found_terms}

Краткое резюме:
{brief_summary}

RULES
1. Сгенерируй один конкретный запрос.
2. Не повторяй предыдущие запросы дословно или по смыслу.
3. Используй найденные термины, если они релевантны.
4. Следуй направлению поиска.
5. Если дальнейший поиск не нужен, верни query = "TASK_COMPLETE".

OUTPUT FORMAT
Верни JSON:
{{"query": "...", "rationale": "..."}}
"""

JSON_MODE_QUERY_INSTRUCTIONS = """

Верни строго JSON без markdown и без дополнительных пояснений.

Формат:
{
  "query": "один конкретный поисковый запрос",
  "rationale": "краткое объяснение, почему этот запрос подходит"
}
"""
TOOL_CALLING_QUERY_INSTRUCTIONS = """

Верни structured output с полями:
- query: один конкретный поисковый запрос
- rationale: краткое объяснение, почему запрос подходит
"""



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



def _get_current_task(state: SummaryState):
    """Получить текущую задачу из плана."""
    if not state.current_task_id:
        return None
    for sq in state.research_plan.get("subquestions", []):
        if sq["id"] == state.current_task_id:
            return sq
    return None


def generate_query(state: SummaryState, config: RunnableConfig):
    """
    Генерация поискового запроса на основе direction от reflect.

    Args:
        state: Текущее состояние графа
        config: Конфигурация LangGraph

    Returns:
        dict: Обновления состояния (search_query, query_history)
    """
    configurable = Configuration.from_runnable_config(config)
    logger = _get_logger(configurable, config)
    
    current_task = _get_current_task(state)
    
    if not current_task:
        return {"search_query": state.research_topic}
    
    prev_queries = [qh["query"] for qh in state.query_history if qh.get("task_id") == state.current_task_id]
    
    # Получаем DIRECTION от reflect
    search_direction = state.search_direction or state.knowledge_gap or ""
    found_terms = state.found_terms or []
    
    # ПРОВЕРКА КАЧЕСТВА direction
    is_direction_quality = (
        search_direction and 
        search_direction not in ["", "(пусто)", "Общий обзор темы", "Общий обзор темы и основные компоненты"] and
        len(search_direction) > 20
    )
    
    # Если direction некачественный
    if not is_direction_quality:
        warning_msg = f"⚠️ reflect вернул низкокачественное направление: '{search_direction}'"
        logger.log("generate_query", "poor_direction_warning", {
            "direction": search_direction,
            "found_terms": found_terms,
            "queries_count": len(prev_queries)
        })
        
        # FALLBACK: для первого запроса - используем вопрос задачи
        if len(prev_queries) == 0:
            return {
                "search_query": current_task["question"],
                "query_history": [{
                    "query": current_task["question"],
                    "task_id": state.current_task_id,
                    "novelty_score": 1.0,
                    "iteration": state.research_loop_count
                }]
            }
        
        # Для второго+ запроса - пытаемся извлечь термины из резюме сами
        else:
            import re
            summary_text = state.running_summary or ""
            capitalized = re.findall(r'\b[A-Z][a-zA-Z]{2,}(?:[A-Z][a-z]+)*\b', summary_text)
            endpoints = re.findall(r'/api/[a-z0-9/]+', summary_text)
            
            extracted_terms = list(dict.fromkeys(capitalized[:5] + [e.split('/')[-1] for e in endpoints[:3]]))
            
            if extracted_terms:
                search_direction = f"Найти дополнительные детали про {', '.join(extracted_terms[:3])}"
            else:
                search_direction = f"Дополнительная информация по теме: {current_task['question']}"
            
            logger.log("generate_query", "auto_extracted_terms", {
                "extracted": extracted_terms,
                "fallback_direction": search_direction
            })
    
    # Формируем found_terms для промпта
    found_terms_str = ", ".join(found_terms[:8]) if found_terms else "(извлечь из резюме)"
    
    # Краткое резюме
    brief_summary = (state.running_summary or "")[:400]
    
    formatted_prompt = QUERY_WRITER_INSTRUCTIONS.format(
        current_question=current_task["question"],
        intent=current_task.get("intent", "general"),
        previous_queries="\n".join(f"  {i+1}. {q}" for i, q in enumerate(prev_queries)) if prev_queries else "  (нет предыдущих)",
        search_direction=search_direction,
        found_terms=found_terms_str,
        brief_summary=brief_summary
    )
    
    suffix = JSON_MODE_QUERY_INSTRUCTIONS
    sys_msg = formatted_prompt + suffix

    
    class Query(BaseModel):
        query: str = Field(description="Поисковый запрос на русском")
        rationale: str = Field(description="Как запрос следует direction")
    
    messages = [
        SystemMessage(content=sys_msg),
        HumanMessage(content="Сформулируй запрос на основе направления поиска:")
    ]
    
    result = generate_search_query_with_structured_output(
        configurable=configurable,
        messages=messages,
        tool_class=Query,
        fallback_query=current_task["question"],
        tool_query_field="query",
        json_query_field="query"
    )
    
    new_query = result.get("query", current_task["question"])
    novelty = calculate_novelty(new_query, prev_queries)
    
    # Только логирование (БЕЗ КОРРЕКЦИИ!)
    if prev_queries and novelty < 0.3:
        logger.log("generate_query", "LOW_NOVELTY_ERROR", {
            "query": new_query,
            "novelty": novelty,
            "direction_was": search_direction,
            "message": "❌ ДУБЛИКАТ! Проблема в reflect - не даёт конкретное направление!"
        })
    
    query_record = {
        "query": new_query,
        "task_id": state.current_task_id,
        "novelty_score": novelty,
        "iteration": state.research_loop_count
    }

    
    logger.log_llm_invoke("generate_query", messages=[], result={
        "search_query": new_query,
        "novelty": novelty
    }, stage="generate_query", iteration=state.research_loop_count)
    
    return {"search_query": new_query, "query_history": [query_record]}
