# nodes/reflect_on_summary.py

"""
Узел: Анализ резюме с агрессивным early stopping.
"""

import json
import re
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field
from typing import List

from ..state import SummaryState
from ..configuration import Configuration
from ..utils.context_helpers import get_llm
from ..prompts.helpers import (
    get_min_queries_for_intent,
    get_min_summary_chars_for_intent,
    get_intent_specific_requirements
)
from ..loggers.deep_research_logger import DeepResearchLogger


# ═══════════════════════════════════════════════════════════════════════════
# ПРОМПТЫ ДЛЯ УЗЛА
# ═══════════════════════════════════════════════════════════════════════════

REFLECTION_INSTRUCTIONS = """Ты оцениваешь, достаточно ли данных собрано по текущей задаче.

INPUT
Текущая задача:
{current_question}
Intent: {intent}

Количество выполненных запросов:
{queries_count}

Минимум запросов для этого intent:
{min_queries}

Текущая итерация:
{current_iteration}

Предыдущие запросы:
{previous_queries_text}

Краткое накопленное summary:
{current_summary}

Недавние извлечённые findings:
{recent_findings_text}

RULES
1. Если не достигнут минимум запросов, не завершай задачу без веской причины.
2. Если данных уже достаточно для ответа на текущую задачу, верни TASK_COMPLETE.
3. search_direction должен быть конкретным.
4. knowledge_gap должен описывать, чего не хватает.
5. stop_reason должен кратко объяснять решение.

OUTPUT FORMAT
Верни JSON:
{{
  "found_terms": "term1, term2",
  "knowledge_gap": "Что именно ещё не найдено",
  "search_direction": "Какой следующий запрос нужен",
  "decision": "CONTINUE" или "TASK_COMPLETE",
  "confidence": 0.0,
  "stop_reason": "Почему принято это решение"
}}
"""
JSON_MODE_REFLECTION_INSTRUCTIONS = """

Верни строго JSON без markdown и без дополнительных пояснений.

Формат:
{
  "found_terms": "term1, term2",
  "knowledge_gap": "Что именно ещё не найдено",
  "search_direction": "Какой следующий запрос нужен",
  "decision": "CONTINUE или TASK_COMPLETE",
  "confidence": 0.0,
  "stop_reason": "Почему принято это решение"
}
"""

TOOL_CALLING_REFLECTION_INSTRUCTIONS = """

Верни structured output с полями:
- found_terms
- knowledge_gap
- search_direction
- decision
- confidence
- stop_reason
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


def reflect_on_summary(state: SummaryState, config: RunnableConfig):
    """
    Анализ резюме с агрессивным early stopping.

    Args:
        state: Текущее состояние графа
        config: Конфигурация LangGraph

    Returns:
        dict: Обновления состояния (search_query, knowledge_gap, found_terms, reflection_confidence)
    """
    configurable = Configuration.from_runnable_config(config)
    logger = _get_logger(configurable, config)
    
    current_task = _get_current_task(state)
    if not current_task:
        return {
            "search_query": "TASK_COMPLETE",
            "knowledge_gap": "Нет текущей задачи",
            "search_direction": "Дальнейший поиск не требуется",
            "found_terms": [],
            "reflection_confidence": 0.0,
            "stop_reason": "No current task"
        }
    
    prev_queries = [qh["query"] for qh in state.query_history if qh.get("task_id") == state.current_task_id]
    current_iteration = len(prev_queries)
    
    # ✅ АГРЕССИВНЫЙ EARLY STOPPING - проверка ДО вызова LLM
    if current_iteration >= configurable.dr_max_iterations_per_task:
        return {
            "search_query": "TASK_COMPLETE",
            "knowledge_gap": "Hard limit итераций достигнут",
            "search_direction": "Дальнейший поиск не требуется",
            "found_terms": [],
            "reflection_confidence": 0.75,
            "stop_reason": "Hard iteration limit reached"
        }
    
    # Подсчёт источников
    sources_set = set()
    task_iterations = [qh.get("iteration") for qh in state.query_history if qh.get("task_id") == state.current_task_id]
    for iteration in task_iterations:
        if iteration is not None and iteration < len(state.sources_gathered):
            for line in state.sources_gathered[iteration].splitlines():
                if line.strip():
                    sources_set.add(line.strip())
    sources_count = len(sources_set)
    
    intent = current_task.get("intent", "general")
    min_queries = get_min_queries_for_intent(intent)
    min_summary_chars = get_min_summary_chars_for_intent(intent)
    
    previous_queries_text = "\n".join(f"{i+1}. {q}" for i, q in enumerate(prev_queries)) if prev_queries else "Нет"
    
    hard_limit_warning = ""
    if len(prev_queries) < min_queries:
        hard_limit_warning = f"""
⚠️ КРИТИЧЕСКОЕ: Минимум НЕ выполнен!
   Статус: {len(prev_queries)}/{min_queries}
   ЗАПРЕЩЕНО decision="TASK_COMPLETE"!
"""
    
    # ✅ Early stop hint для LLM
    early_stop_hint = ""
    if current_iteration >= 3:
        early_stop_hint = f"""
💡 ПОДСКАЗКА: Уже {current_iteration} итераций выполнено.
   Если confidence >= {configurable.dr_early_stop_confidence}, можно завершать.
   Если не видишь явных пробелов → лучше остановиться (diminishing returns).
"""
    task_storage_entries = [
        entry for entry in state.research_storage
        if entry.get("task_id") == state.current_task_id
    ][-3:]

    recent_findings_lines = []
    for entry in task_storage_entries:
        recent_findings_lines.append(f"Query: {entry.get('query', '')}")
        for fact in entry.get("facts", [])[:5]:
            recent_findings_lines.append(f"- {fact}")

    recent_findings_text = "\n".join(recent_findings_lines) if recent_findings_lines else "Нет"

    formatted_prompt = REFLECTION_INSTRUCTIONS.format(
        research_topic=state.research_topic,
        current_question=current_task["question"],
        intent=intent,
        queries_count=len(prev_queries),
        current_iteration=current_iteration,
        min_queries=min_queries,
        sources_count=sources_count,
        summary_length=len(state.running_summary or ""),
        min_summary_chars=min_summary_chars,
        current_summary=state.running_summary or "(нет резюме)",
        previous_queries_text=previous_queries_text,
        hard_limit_warning=hard_limit_warning,
        early_stop_hint=early_stop_hint,
        early_stop_threshold=configurable.dr_early_stop_confidence,
        max_iterations=configurable.dr_max_iterations_per_task,
        intent_specific_requirements=get_intent_specific_requirements(intent),
        recent_findings_text=recent_findings_text,
    )
    
    suffix = TOOL_CALLING_REFLECTION_INSTRUCTIONS if configurable.use_tool_calling else JSON_MODE_REFLECTION_INSTRUCTIONS
    sys_msg = formatted_prompt + suffix
    
    class FollowUpAnalysis(BaseModel):
        found_terms: str = Field(
            default="",
            description="Термины из резюме через запятую"
        )
        knowledge_gap: str = Field(
            default="",
            description="КОНКРЕТНЫЙ пробел"
        )
        search_direction: str = Field(
            default="",
            description="КОНКРЕТНОЕ направление"
        )
        decision: str = Field(
            default="CONTINUE",
            description="TASK_COMPLETE или CONTINUE"
        )
        confidence: float = Field(
            default=0.5,
            description="0-1"
        )
        stop_reason: str = Field(
            default="",
            description="Краткое объяснение решения"
        )
    
    messages = [
        SystemMessage(content=sys_msg),
        HumanMessage(content="Выполни пошаговый анализ и заполни ВСЕ поля:")
    ]
    
    if configurable.use_tool_calling:
        llm = get_llm(configurable).bind_tools([FollowUpAnalysis])
        raw_result = llm.invoke(messages)
        
        if not getattr(raw_result, "tool_calls", None):
            result = {
                "found_terms": "",
                "knowledge_gap": "",
                "search_direction": "",
                "decision": "TASK_COMPLETE",
                "confidence": 0.5,
                "stop_reason": "Fallback after parsing failure"
            }
        else:
            tool_call = raw_result.tool_calls[0]
            
            try:
                tool_data = None
                
                if isinstance(tool_call, dict) and "args" in tool_call:
                    tool_data = tool_call["args"]
                elif hasattr(tool_call, "args"):
                    tool_data = tool_call.args
                elif isinstance(tool_call, dict) and "function" in tool_call:
                    func = tool_call["function"]
                    if isinstance(func, dict) and "arguments" in func:
                        args_str = func["arguments"]
                        tool_data = json.loads(args_str) if isinstance(args_str, str) else args_str
                elif hasattr(tool_call, "function"):
                    func = tool_call.function
                    if hasattr(func, "arguments"):
                        args_str = func.arguments
                        tool_data = json.loads(args_str) if isinstance(args_str, str) else args_str
                
                if tool_data is None:
                    raise ValueError("tool_data is None")
                
                result = tool_data
                
            except Exception as e:
                result = {
                    "found_terms": "",
                    "knowledge_gap": "",
                    "search_direction": "",
                    "decision": "TASK_COMPLETE",
                    "confidence": 0.5,
                    "stop_reason": "Fallback after parsing failure"
                }
        
    else:
        # JSON MODE
        llm = get_llm(configurable)
        raw_result = llm.invoke(messages)
        
        try:
            content = raw_result.content or ""
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            elif content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
            
            result = json.loads(content)
        except json.JSONDecodeError as e:
            result = {
                "found_terms": "",
                "knowledge_gap": "",
                "search_direction": "",
                "decision": "TASK_COMPLETE",
                "confidence": 0.5,
                "stop_reason": "Fallback after parsing failure"
            }
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ✅ АГРЕССИВНЫЙ EARLY STOPPING (после получения result от LLM)
    # ═══════════════════════════════════════════════════════════════════════════
    
    decision = result.get("decision", "TASK_COMPLETE")
    confidence = result.get("confidence", 0.5)
    
    # Правило 1: High confidence → STOP
    if confidence >= configurable.dr_early_stop_confidence and len(prev_queries) >= min_queries:
        decision = "TASK_COMPLETE"
    
    # Правило 2: Iteration >= 3 AND confidence >= 0.65 → STOP
    elif current_iteration >= 3 and confidence >= 0.65 and len(prev_queries) >= min_queries:
        decision = "TASK_COMPLETE"
    
    # Правило 3: Iteration >= max_iterations → FORCE STOP
    elif current_iteration >= configurable.dr_max_iterations_per_task:
        decision = "TASK_COMPLETE"
    
    # ФИНАЛЬНАЯ ОБРАБОТКА
    found_terms_str = result.get("found_terms", "")
    if found_terms_str and isinstance(found_terms_str, str):
        found_terms = [t.strip() for t in found_terms_str.split(",") if t.strip()]
    elif isinstance(found_terms_str, list):
        found_terms = found_terms_str
    else:
        found_terms = []
    
    knowledge_gap = result.get("knowledge_gap", "")
    search_direction = result.get("search_direction", "")
    
    # Автозаполнение если пусто
    if not found_terms or not search_direction or not knowledge_gap:
        if not found_terms and state.running_summary:
            summary_text = state.running_summary
            classes = re.findall(r'\b[A-Z][a-zA-Z]*(?:[A-Z][a-z]+)+\b', summary_text)
            endpoints = re.findall(r'/api/[a-z0-9/_]+', summary_text)
            urls = re.findall(r'https?://[^\s]+', summary_text)
            
            found_terms = list(dict.fromkeys(
                classes[:3] + 
                [e.split('/')[-2] for e in endpoints if len(e.split('/')) > 2][:2] +
                [u.split('/')[-1].split('.')[0] for u in urls][:2]
            ))[:5]
        
        if not found_terms:
            found_terms = ["требуется анализ"]
        
        if not knowledge_gap or not search_direction:
            if len(prev_queries) < min_queries:
                knowledge_gap = f"Минимум запросов не выполнен"
                search_direction = f"Углубить информацию по терминам: {', '.join(found_terms[:3])}"
            else:
                knowledge_gap = "Минимум выполнен"
                search_direction = "Дальнейший поиск не требуется"
    
    search_query = "CONTINUE" if decision == "CONTINUE" else "TASK_COMPLETE"
    
    logger.log_llm_invoke("reflect_on_summary", messages=[], result=result, 
                         stage="reflect", iteration=state.research_loop_count)
    
    return {
        "search_query": search_query,
        "knowledge_gap": knowledge_gap,
        "search_direction": search_direction,
        "found_terms": found_terms,
        "reflection_confidence": confidence,
        "stop_reason": result.get("stop_reason", ""),
    }
