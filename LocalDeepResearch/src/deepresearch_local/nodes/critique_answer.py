# nodes/critique_answer.py

"""
Узел: Критика начального ответа на предмет полноты и галлюцинаций.
"""

import json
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

CRITIQUE_INSTRUCTIONS = """Ты критический ревьюер технических ответов.

QUESTION
{research_topic}

ANSWER
{initial_answer}

CONTEXT
{compiled_context}

Проверь:
1. Полноту: все ли важные факты из контекста использованы.
2. Точность: есть ли утверждения, которых нет в контексте.
3. Источники: не добавлены ли несуществующие источники.
4. Структуру: соблюдены ли разделы:
   - Short answer
   - What was found
   - Detailed analysis
   - Limitations
   - Sources

Верни JSON:
{{
  "total_score": 0.8,
  "missing_facts": [],
  "hallucinations": [],
  "source_errors": [],
  "improvements": []
}}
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



def critique_answer(state: SummaryState, config: RunnableConfig):
    """
    Критика первоначального ответа.

    Args:
        state: Текущее состояние графа
        config: Конфигурация LangGraph

    Returns:
        dict: Обновления состояния (critique)
    """
    configurable = Configuration.from_runnable_config(config)
    logger = _get_logger(configurable, config)
    
    initial_answer = state.initial_answer
    compiled_context = state.compiled_context
    
    if not initial_answer:
        return {"critique": {}}

    llm = get_llm(configurable)
    
    sys_prompt = CRITIQUE_INSTRUCTIONS.format(
        research_topic=state.research_topic,
        initial_answer=initial_answer,
        compiled_context=compiled_context[:15000]
    )
    
    messages = [
        SystemMessage(content=sys_prompt),
        HumanMessage(content="Выполни детальную критику ответа и верни JSON:")
    ]
    
    result = llm.invoke(messages)
    content = result.content or ""
    
    if configurable.strip_thinking_tokens:
        content = strip_thinking_tokens(content)
    
    try:
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        critique = json.loads(content)
        
    except (json.JSONDecodeError, KeyError) as e:
        critique = {
            "total_score": 0.5,
            "missing_facts": [],
            "hallucinations": [],
            "source_errors": [],
            "improvements": ["Ошибка парсинга критики"]
        }
    
    logger.log_llm_invoke("critique_answer", 
        messages=[], 
        result={"critique": critique}, 
        stage="critique", 
        iteration=state.research_loop_count
    )

    return {"critique": critique}
