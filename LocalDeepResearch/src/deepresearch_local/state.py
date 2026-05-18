# state.py

"""
Определение состояния графа Deep Researcher.
"""

import operator
from dataclasses import dataclass, field
from typing_extensions import Annotated
from typing import Optional, Dict, Any, List


@dataclass(kw_only=True)
class SummaryState:
    """Состояние графа Deep Researcher."""
    
    # Основная тема исследования
    research_topic: str = field(default=None)
    search_query: str = field(default=None)
    
    # Результаты поиска
    web_research_results: Annotated[list, operator.add] = field(default_factory=list)
    sources_gathered: Annotated[list, operator.add] = field(default_factory=list)
    research_evidence: Annotated[list, operator.add] = field(default_factory=list)
    research_notes: Annotated[list, operator.add] = field(default_factory=list)

    # Новое структурированное хранилище полезных данных
    research_storage: Annotated[list, operator.add] = field(default_factory=list)
    
    # Счётчики и резюме
    research_loop_count: int = field(default=0)
    running_summary: str = field(default=None)
    compiled_context: str = field(default="")

    # Планирование и отслеживание задач
    research_plan: Dict[str, Any] = field(default_factory=dict)
    current_task_id: Optional[int] = field(default=None)
    query_history: Annotated[list, operator.add] = field(default_factory=list)
    
    # Результаты по завершённым задачам
    task_results: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    # Метаданные от reflect для generate_query
    knowledge_gap: Optional[str] = field(default=None)
    search_direction: Optional[str] = field(default=None)
    found_terms: List[str] = field(default_factory=list)
    reflection_confidence: float = field(default=0.0)
    stop_reason: Optional[str] = field(default=None)
    
    # Финальный ответ
    initial_answer: str = field(default=None)
    critique: Dict[str, Any] = field(default_factory=dict)
    final_answer: str = field(default=None)


@dataclass(kw_only=True)
class SummaryStateInput:
    """Входные данные для графа."""
    research_topic: str = field(default=None)


@dataclass(kw_only=True)
class SummaryStateOutput:
    """Выходные данные графа."""
    running_summary: str = field(default=None)
    task_results: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    final_answer: str = field(default=None)
