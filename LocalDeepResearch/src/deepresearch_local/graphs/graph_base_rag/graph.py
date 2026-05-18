# graphs/graph_base_rag/graph.py

from langgraph.graph import START, END, StateGraph

from ...state import SummaryState, SummaryStateInput, SummaryStateOutput
from ...configuration import Configuration
from ...utils.checkpointer import get_checkpointer

from ...nodes import (
    generate_query,
    code_research,
    summarize_sources,
    synthesize_final_answer,
    critique_answer,
    improve_answer,
)

builder = StateGraph(
    SummaryState,
    input=SummaryStateInput,
    output=SummaryStateOutput,
    config_schema=Configuration
)

builder.add_node("generate_query", generate_query)
builder.add_node("code_research", code_research)
builder.add_node("summarize_sources", summarize_sources)
builder.add_node("synthesize_final_answer", synthesize_final_answer)
builder.add_node("critique_answer", critique_answer)
builder.add_node("improve_answer", improve_answer)

builder.add_edge(START, "generate_query")
builder.add_edge("generate_query", "code_research")
builder.add_edge("code_research", "summarize_sources")
builder.add_edge("summarize_sources", "synthesize_final_answer")
builder.add_edge("synthesize_final_answer", "critique_answer")
builder.add_edge("critique_answer", "improve_answer")
builder.add_edge("improve_answer", END)

checkpointer = get_checkpointer(db_path="./data/app/checkpoints.db")
graph_base_rag = builder.compile(checkpointer=checkpointer)
