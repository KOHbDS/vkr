# graphs/graph_v1/graph.py

"""
Главный файл: сборка и компиляция графа Deep Researcher.
"""

from langchain_core.runnables import RunnableConfig
from langgraph.graph import START, END, StateGraph

from ...state import SummaryState, SummaryStateInput, SummaryStateOutput
from ...configuration import Configuration
from ...utils.checkpointer import get_checkpointer  # ← добавить импорт

# Импорт узлов
from ...nodes import (
    research_plan,
    select_next_task,
    generate_query,
    code_research,
    summarize_sources,
    reflect_on_summary,
    update_and_store_task,
    synthesize_final_answer,
    critique_answer,
    improve_answer,
)

# Импорт роутеров
from ...routers import route_after_reflection, check_completion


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
builder.add_node("research_plan", research_plan)
builder.add_node("select_next_task", select_next_task)
builder.add_node("generate_query", generate_query)
builder.add_node("code_research", code_research)
builder.add_node("summarize_sources", summarize_sources)
builder.add_node("reflect_on_summary", reflect_on_summary)
builder.add_node("update_and_store_task", update_and_store_task)
builder.add_node("synthesize_final_answer", synthesize_final_answer)
builder.add_node("critique_answer", critique_answer)
builder.add_node("improve_answer", improve_answer)

# ═══════════════════════════════════════════════════════════════════════════
# СВЯЗИ ГРАФА
# ═══════════════════════════════════════════════════════════════════════════

builder.add_edge(START, "research_plan")
builder.add_edge("research_plan", "select_next_task")
builder.add_edge("select_next_task", "generate_query")

builder.add_edge("generate_query", "code_research")
builder.add_edge("code_research", "summarize_sources")
builder.add_edge("summarize_sources", "reflect_on_summary")

builder.add_conditional_edges("reflect_on_summary", route_after_reflection, {
    "generate_query": "generate_query",
    "update_and_store_task": "update_and_store_task",
})

builder.add_conditional_edges("update_and_store_task", check_completion, {
    "select_next_task": "select_next_task",
    "synthesize_final_answer": "synthesize_final_answer",
})

builder.add_edge("synthesize_final_answer", "critique_answer")
builder.add_edge("critique_answer", "improve_answer")
builder.add_edge("improve_answer", END)


# ═══════════════════════════════════════════════════════════════════════════
# КОМПИЛЯЦИЯ ГРАФА С CHECKPOINTER
# ═══════════════════════════════════════════════════════════════════════════

# Используем утилиту для создания checkpointer (автоматически создаст директорию)
checkpointer = get_checkpointer(db_path="./data/app/checkpoints.db")

# Компилируем граф с checkpointer
graph = builder.compile(checkpointer=checkpointer)
