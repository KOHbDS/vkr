"""Коллекция графов для разных задач."""

from .graph_v1 import graph as graph_v1
from .graph_simple import graph_simple
from .graph_base_rag import graph_base_rag

# Словарь всех доступных графов
AVAILABLE_GRAPHS = {
    "graph_v1": graph_v1,          # Сложный граф с планированием
    "graph_simple": graph_simple,  # Базовый граф (простой цикл)
    "graph_base_rag": graph_base_rag,
}

def get_graph(name: str):
    """Получить граф по имени."""
    return AVAILABLE_GRAPHS.get(name, graph_simple)
