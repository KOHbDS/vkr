# nodes/improve_answer.py

"""
Узел: Улучшение ответа на основе критики.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from ..state import SummaryState
from ..configuration import Configuration
from ..utils.text_processing import strip_thinking_tokens
from ..utils.context_helpers import get_llm
from ..loggers.deep_research_logger import DeepResearchLogger


# ═══════════════════════════════════════════════════════════════════════════
# ПРОМПТ ДЛЯ УЗЛА
# ═══════════════════════════════════════════════════════════════════════════

IMPROVEMENT_INSTRUCTIONS = """Ты улучшаешь технический ответ на основе критики.

QUESTION
{research_topic}

CURRENT ANSWER
{initial_answer}

CRITIQUE SCORE
{total_score}/1.0

MISSING FACTS
{missing_facts_list}

HALLUCINATIONS
{hallucinations_list}

SOURCE ERRORS
{source_errors_list}

IMPROVEMENTS
{improvements_list}

CONTEXT
{compiled_context}

RULES
1. Удали все неподтверждённые утверждения.
2. Добавь пропущенные факты, если они есть в контексте.
3. Сохрани строгую структуру ответа.
4. Не выдумывай источники.

REQUIRED OUTPUT STRUCTURE

## Short answer

## What was found

## Detailed analysis

## Limitations

## Sources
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



def improve_answer(state: SummaryState, config: RunnableConfig):
    """
    Улучшение ответа на основе критики.

    Args:
        state: Текущее состояние графа
        config: Конфигурация LangGraph

    Returns:
        dict: Обновления состояния (final_answer)
    """
    configurable = Configuration.from_runnable_config(config)
    logger = _get_logger(configurable, config)
    
    critique = state.critique
    initial_answer = state.initial_answer
    compiled_context = state.compiled_context
    
    if not critique or not initial_answer:
        return {"final_answer": initial_answer or ""}

    llm = get_llm(configurable)
    
    # Форматируем списки из критики
    missing_facts_list = "\n".join(
        f"{i+1}. {fact}" 
        for i, fact in enumerate(critique.get("missing_facts", []))
    ) or "Нет"
    
    hallucinations_list = "\n".join(
        f"{i+1}. ❌ {h}" 
        for i, h in enumerate(critique.get("hallucinations", []))
    ) or "Нет"
    
    source_errors_list = "\n".join(
        f"{i+1}. {err}" 
        for i, err in enumerate(critique.get("source_errors", []))
    ) or "Нет"
    
    improvements_list = "\n".join(
        f"{i+1}. {imp}" 
        for i, imp in enumerate(critique.get("improvements", []))
    ) or "Нет"
    
    sys_prompt = IMPROVEMENT_INSTRUCTIONS.format(
        research_topic=state.research_topic,
        initial_answer=initial_answer,
        total_score=critique.get("total_score", 0.0),
        missing_count=len(critique.get("missing_facts", [])),
        missing_facts_list=missing_facts_list,
        hallucinations_count=len(critique.get("hallucinations", [])),
        hallucinations_list=hallucinations_list,
        source_errors_count=len(critique.get("source_errors", [])),
        source_errors_list=source_errors_list,
        improvements_count=len(critique.get("improvements", [])),
        improvements_list=improvements_list,
        compiled_context=compiled_context[:20000]
    )
    
    messages = [
        SystemMessage(content=sys_prompt),
        HumanMessage(content="Создай улучшенный ответ в Markdown:")
    ]
    
    result = llm.invoke(messages)
    final_answer = result.content or initial_answer
    
    if configurable.strip_thinking_tokens:
        final_answer = strip_thinking_tokens(final_answer)
    
    logger.log_llm_invoke("improve_answer", 
        messages=[], 
        result={"final_answer": final_answer[:1000]}, 
        stage="improve", 
        iteration=state.research_loop_count
    )
    
    return {"final_answer": final_answer}
