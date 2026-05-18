# nodes/research_plan.py

"""
Узел: Декомпозиция темы исследования на приоритетные подзадачи.
"""

import json
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from ..state import SummaryState
from ..configuration import Configuration
from ..utils.text_processing import strip_thinking_tokens
from ..utils.context_helpers import get_llm
from ..loggers.deep_research_logger import DeepResearchLogger
from ..prompts.helpers import get_min_queries_for_intent


# ═══════════════════════════════════════════════════════════════════════════
# ПРОМПТ ДЛЯ УЗЛА
# ═══════════════════════════════════════════════════════════════════════════

RESEARCH_PLAN_INSTRUCTIONS = """Ты планируешь техническое исследование по коду и документации.

INPUT
Тема исследования:
{research_topic}

RULES
1. Разбей тему на 2-{max_subquestions} подзадач.
2. Подзадачи должны быть смысловыми, а не техническими шагами исполнения.
3. Подзадачи должны быть пригодны для поиска по коду и документации.
4. Не создавай одну подзадачу.
5. Не создавай больше {max_subquestions} подзадач.

OUTPUT FORMAT
Верни только JSON:

{{
  "subquestions": [
    {{
      "id": 1,
      "question": "Конкретный вопрос",
      "priority": 5,
      "intent": "definition | implementation | architecture | how-to | troubleshooting",
      "expected_sources": ["HFLocalBase"],
      "complexity": "simple | moderate | complex",
      "expected_queries": 1
    }}
  ],
  "backend": "code",
  "target_coverage": 0.8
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



def research_plan(state: SummaryState, config: RunnableConfig):
    """
    Декомпозиция темы исследования на приоритетные подзадачи.

    Args:
        state: Текущее состояние графа
        config: Конфигурация LangGraph

    Returns:
        dict: Обновления состояния (research_plan, current_task_id)
    """
    configurable = Configuration.from_runnable_config(config)
    logger = _get_logger(configurable, config)
    
    llm = get_llm(configurable)
    max_subquestions = max(2, min(4, configurable.dr_max_iterations_per_task))
    formatted_prompt = RESEARCH_PLAN_INSTRUCTIONS.format(
        research_topic=state.research_topic,
        max_subquestions=max_subquestions,
    )
    
    messages = [
        SystemMessage(content=formatted_prompt),
        HumanMessage(content="Сгенерируй план исследования в JSON формате из 2-4 подзадач:")
    ]
    
    result = llm.invoke(messages)
    content = result.content or ""
    
    if configurable.strip_thinking_tokens:
        content = strip_thinking_tokens(content)
    
    content = content.strip()
    if content.startswith("```json"):
        content = content[7:]
    elif content.startswith("```"):
        content = content[3:]
    if content.endswith("```"):
        content = content[:-3]
    content = content.strip()
    
    try:
        plan = json.loads(content)
        
        subqs = plan.get("subquestions", [])
        if not subqs or len(subqs) < 2:
            raise ValueError(f"Недостаточно подзадач (нужно 2-4, получено {len(subqs)})")
        
        if len(subqs) > max_subquestions:
            subqs = subqs[:max_subquestions]
            plan["subquestions"] = subqs
        
        for i, sq in enumerate(subqs):
            if "id" not in sq:
                sq["id"] = i + 1
            if "coverage" not in sq:
                sq["coverage"] = 0.0
            if "priority" not in sq:
                sq["priority"] = 3
            if "intent" not in sq:
                sq["intent"] = "general"
            if "complexity" not in sq:
                sq["complexity"] = "moderate"
            if "expected_queries" not in sq:
                sq["expected_queries"] = get_min_queries_for_intent(sq.get("intent", "general"))
        
        if "backend" not in plan:
            plan["backend"] = "code"
        if "target_coverage" not in plan:
            plan["target_coverage"] = 0.8
            
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        logger.log("research_plan", "parse_error", {"error": str(e), "content": content[:500]})
        raise RuntimeError(f"LLM не сгенерировал корректный план: {e}\nОтвет: {content[:200]}")
    
    first_task_id = plan["subquestions"][0]["id"] if plan["subquestions"] else 1
    
    logger.log("research_plan", "created", {"plan": plan})
    
    return {"research_plan": plan, "current_task_id": first_task_id}
