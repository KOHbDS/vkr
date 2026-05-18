# nodes/synthesize_final_answer.py

"""
Узел: Компиляция всех результатов и создание начального финального ответа.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from ..state import SummaryState
from ..configuration import Configuration
from ..utils.text_processing import strip_thinking_tokens
from ..utils.context_helpers import get_llm, compile_context
from ..loggers.deep_research_logger import DeepResearchLogger


# ═══════════════════════════════════════════════════════════════════════════
# ПРОМПТ ДЛЯ УЗЛА
# ═══════════════════════════════════════════════════════════════════════════

FINAL_ANSWER_INSTRUCTIONS = """Ты старший технический аналитик.

RULES
1. Используй только факты из CONTEXT.
2. Не добавляй внешние знания.
3. Если информации недостаточно, явно скажи об этом.
4. Приоритет: конкретные файлы, классы, методы, endpoints, конфиги, факты из поиска.

CONTEXT
{compiled_context}

QUESTION
{question}

REQUIRED OUTPUT STRUCTURE

## Short answer
Короткий прямой ответ на вопрос.

## What was found
Какие сущности, файлы, классы, методы, endpoints или документы были найдены.

## Detailed analysis
Структурированный технический разбор только по подтверждённым фактам.

## Limitations
Что не удалось подтвердить или чего не хватило.

## Sources
Только реальные источники из CONTEXT.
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



def synthesize_final_answer(state: SummaryState, config: RunnableConfig):
    """
    Компиляция всех результатов и создание НАЧАЛЬНОГО ответа (без улучшений).

    Args:
        state: Текущее состояние графа
        config: Конфигурация LangGraph

    Returns:
        dict: Обновления состояния (initial_answer, compiled_context, running_summary)
    """
    configurable = Configuration.from_runnable_config(config)
    logger = _get_logger(configurable, config)
    
    llm = get_llm(configurable)
    
    compiled_context = compile_context(state, configurable)
    
    sys_prompt = FINAL_ANSWER_INSTRUCTIONS.format(
        question=state.research_topic,
        compiled_context=compiled_context,
    )
    
    messages = [
        SystemMessage(content=sys_prompt),
        HumanMessage(content="Сформируй финальный ответ.")
    ]
    
    res = llm.invoke(messages)
    initial_answer = res.content or ""
    if configurable.strip_thinking_tokens:
        initial_answer = strip_thinking_tokens(initial_answer)
    
    logger.log_llm_invoke("synthesize_final_answer", 
        messages=[], 
        result={"initial_answer": initial_answer[:500]}, 
        stage="initial", 
        iteration=state.research_loop_count
    )
    
    return {
        "initial_answer": initial_answer,
        "compiled_context": compiled_context,
        "running_summary": initial_answer
    }
