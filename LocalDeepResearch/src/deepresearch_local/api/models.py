# api/models.py

"""
Pydantic модели для REST API.
"""

from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field
from datetime import datetime


# ═══════════════════════════════════════════════════════════════════════════
# REQUEST MODELS
# ═══════════════════════════════════════════════════════════════════════════

class ResearchRequest(BaseModel):
    """Запрос на запуск исследования."""
    
    question: str = Field(
        ...,
        min_length=10,
        max_length=100000,
        description="Вопрос для исследования",
        example="Как работает аутентификация в системе?"
    )
    
    graph: Literal["graph_v1", "graph_simple", "graph_base_rag"] = Field(
        default="graph_simple",
        description="Тип графа для выполнения"
    )
    
    model: Literal["OpenRouter"] = Field(
        default="OpenRouter",
        description="LLM модель"
    )
    
    # OpenRouter специфичные параметры
    openrouter_model: Optional[str] = Field(
        default=None,
        description="OpenRouter model name (если model=OpenRouter)",
        example="anthropic/claude-3.5-sonnet"
    )
    
    openrouter_api_key: Optional[str] = Field(
        default=None,
        description="OpenRouter API key (если model=OpenRouter)"
    )
    
    # Инструменты
    tools: List[Literal["HFLocalBM25SearchTool", "HFLocalSearchTool"]] = Field(
        default=["HFLocalSearchTool"],
        description="Список инструментов для поиска"
    )
    
    # Лимиты
    max_queries_per_task: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Максимум запросов на задачу"
    )
    
    max_iterations_per_task: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Максимум итераций на задачу"
    )
    
    # Phoenix трейсинг
    enable_phoenix: bool = Field(
        default=False,
        description="Включить Phoenix трейсинг"
    )
    
    # Метаданные
    user_id: Optional[str] = Field(
        default=None,
        description="ID пользователя для группировки запросов"
    )
    
    priority: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Приоритет выполнения (1=низкий, 10=высокий)"
    )


# ═══════════════════════════════════════════════════════════════════════════
# RESPONSE MODELS
# ═══════════════════════════════════════════════════════════════════════════

class ResearchTaskStatus(BaseModel):
    """Статус выполнения задачи."""
    
    task_id: str = Field(
        ...,
        description="Уникальный ID задачи"
    )
    
    status: Literal["pending", "running", "completed", "failed"] = Field(
        ...,
        description="Статус задачи"
    )
    
    progress: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Прогресс выполнения (0.0-1.0)"
    )
    
    current_node: Optional[str] = Field(
        default=None,
        description="Текущий узел графа"
    )
    
    question: str = Field(
        ...,
        description="Исходный вопрос"
    )
    
    created_at: datetime = Field(
        ...,
        description="Время создания задачи"
    )
    
    started_at: Optional[datetime] = Field(
        default=None,
        description="Время начала выполнения"
    )
    
    completed_at: Optional[datetime] = Field(
        default=None,
        description="Время завершения"
    )
    
    error: Optional[str] = Field(
        default=None,
        description="Сообщение об ошибке (если status=failed)"
    )
    
    # Метрики
    total_iterations: int = Field(
        default=0,
        description="Количество выполненных итераций"
    )
    
    log_preview: List[str] = Field(
        default_factory=list,
        description="Последние 10 строк лога",
        max_length=10
    )


class ResearchTaskResult(ResearchTaskStatus):
    """Результат выполнения задачи (расширяет Status)."""
    
    final_answer: Optional[str] = Field(
        default=None,
        description="Финальный ответ"
    )
    
    task_results: Dict[str, Any] = Field(
        default_factory=dict,
        description="Структурированные результаты по задачам"
    )
    
    thread_id: Optional[str] = Field(
        default=None,
        description="LangGraph thread_id для трейсинга"
    )
    
    trace_id: Optional[str] = Field(
        default=None,
        description="Phoenix trace_id для детального трейсинга"
    )
    
    full_log: List[str] = Field(
        default_factory=list,
        description="Полный лог выполнения"
    )
    
    trajectory: List[str] = Field(
        default_factory=list,
        description="Траектория выполнения (последовательность узлов)"
    )
    
    research_storage: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Структурированные результаты исследования"
    )


class ResearchTaskCreated(BaseModel):
    """Ответ при создании задачи."""
    
    task_id: str = Field(
        ...,
        description="Уникальный ID созданной задачи"
    )
    
    status: str = Field(
        default="pending",
        description="Начальный статус"
    )
    
    message: str = Field(
        default="Task created successfully",
        description="Сообщение о результате"
    )
    
    status_url: str = Field(
        ...,
        description="URL для проверки статуса"
    )
    
    result_url: str = Field(
        ...,
        description="URL для получения результата"
    )


class TaskListResponse(BaseModel):
    """Список задач."""
    
    tasks: List[ResearchTaskStatus] = Field(
        ...,
        description="Список задач"
    )
    
    total: int = Field(
        ...,
        description="Общее количество задач"
    )
    
    pending: int = Field(
        default=0,
        description="Количество задач в очереди"
    )
    
    running: int = Field(
        default=0,
        description="Количество выполняющихся задач"
    )
    
    completed: int = Field(
        default=0,
        description="Количество завершенных задач"
    )
    
    failed: int = Field(
        default=0,
        description="Количество проваленных задач"
    )


class HealthResponse(BaseModel):
    """Статус здоровья API."""
    
    status: str = Field(
        default="healthy",
        description="Статус сервиса"
    )
    
    version: str = Field(
        default="1.0.0",
        description="Версия API"
    )
    
    uptime_seconds: float = Field(
        ...,
        description="Время работы в секундах"
    )
    
    active_tasks: int = Field(
        default=0,
        description="Количество активных задач"
    )
    
    total_tasks: int = Field(
        default=0,
        description="Всего задач обработано"
    )


class ErrorResponse(BaseModel):
    """Ответ с ошибкой."""
    
    error: str = Field(
        ...,
        description="Тип ошибки"
    )
    
    message: str = Field(
        ...,
        description="Описание ошибки"
    )
    
    details: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Дополнительные детали"
    )
