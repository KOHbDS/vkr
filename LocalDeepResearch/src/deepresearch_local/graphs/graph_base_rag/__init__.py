"""Базовый RAG-граф: один запрос -> поиск -> extraction -> финальный ответ."""

from .graph import graph_base_rag

__all__ = ["graph_base_rag"]
