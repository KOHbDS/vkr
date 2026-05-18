# graphs/graph_simple/graph.py

"""
Базовый граф: простой цикл поиска без сложной декомпозиции.

Структура:
1. Задали вопрос → init_simple_plan
2. Цикл поиска:
   - generate_query → формулируем запрос
   - code_research → ищем в базе
   - summarize_sources → обобщаем
   - reflect_on_summary → анализируем
   - route_simple_reflection → продолжить или завершить
3. synthesize_final_answer → финальный ответ
"""

from langgraph.graph import START, END, StateGraph

from ...state import SummaryState, SummaryStateInput, SummaryStateOutput
from ...configuration import Configuration
from ...utils.checkpointer import get_checkpointer  # ← добавить импорт

# Импорт ОБЩИХ нод
from ...nodes import (
    generate_query,
    code_research,
    summarize_sources,
    reflect_on_summary,
    synthesize_final_answer,
    critique_answer,
    improve_answer,
)


# Импорт СПЕЦИФИЧНЫХ нод и роутеров
from .nodes import init_simple_plan
from .routers import route_simple_reflection


# ═══════════════════════════════════════════════════════════════════════════
# СОЗДАНИЕ ГРАФА
# ═══════════════════════════════════════════════════════════════════════════

builder = StateGraph(
    SummaryState,
    input=SummaryStateInput,
    output=SummaryStateOutput,
    config_schema=Configuration
)

# Добавляем узлы
builder.add_node("init_simple_plan", init_simple_plan)
builder.add_node("generate_query", generate_query)
builder.add_node("code_research", code_research)
builder.add_node("summarize_sources", summarize_sources)
builder.add_node("reflect_on_summary", reflect_on_summary)
builder.add_node("synthesize_final_answer", synthesize_final_answer)
builder.add_node("critique_answer", critique_answer)
builder.add_node("improve_answer", improve_answer)


# ═══════════════════════════════════════════════════════════════════════════
# СВЯЗИ ГРАФА
# ═══════════════════════════════════════════════════════════════════════════

# Инициализация
builder.add_edge(START, "init_simple_plan")
builder.add_edge("init_simple_plan", "generate_query")

# Основной цикл поиска
builder.add_edge("generate_query", "code_research")
builder.add_edge("code_research", "summarize_sources")
builder.add_edge("summarize_sources", "reflect_on_summary")

# Условный переход после рефлексии
builder.add_conditional_edges("reflect_on_summary", route_simple_reflection, {
    "generate_query": "generate_query",
    "synthesize_final_answer": "synthesize_final_answer",
})

# Финал
builder.add_edge("synthesize_final_answer", "critique_answer")
builder.add_edge("critique_answer", "improve_answer")
builder.add_edge("improve_answer", END)


# ═══════════════════════════════════════════════════════════════════════════
# КОМПИЛЯЦИЯ ГРАФА
# ═══════════════════════════════════════════════════════════════════════════

# Используем утилиту для создания checkpointer (автоматически создаст директорию)
checkpointer = get_checkpointer(db_path="./data/app/checkpoints.db")

graph_simple = builder.compile(checkpointer=checkpointer)
