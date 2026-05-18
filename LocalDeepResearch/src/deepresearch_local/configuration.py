# configuration.py

"""
Конфигурация для Deep Researcher с локальными моделями и инструментами.
"""

import os
from pydantic import BaseModel, Field
from typing import Any, Optional, List, Literal
from langchain_core.runnables import RunnableConfig


class Configuration(BaseModel):
    """Configuration for Deep Researcher with local models and tools only."""

    # ═══════════════════════════════════════════════════════════
    # 🔥 УПРАВЛЕНИЕ ЦИКЛАМИ
    # ═══════════════════════════════════════════════════════════
    
    max_total_graph_iterations: int = Field(
        default=100,
        ge=20,
        le=300,
        title="🔒 Лимит итераций графа",
        description="Глобальная защита от зацикливания (рекомендуется 100-150)",
    )
    
    dr_max_queries_per_task: int = Field(
        default=3,
        ge=1,
        le=10,
        title="📊 Макс запросов на задачу",
        description="Лимит поисковых запросов для одной подзадачи (1-10)",
    )
    
    dr_max_iterations_per_task: int = Field(
        default=3,
        ge=1,
        le=8,
        title="⚡ Hard limit итераций",
        description="Жёсткий лимит research loop для одной задачи (рекомендуется 3)",
    )
    
    dr_force_min_queries_by_intent: bool = Field(
        default=True,
        title="✅ Строгий минимум по intent",
        description="Игнорировать TASK_COMPLETE если не достигнут минимум запросов",
    )
    
    dr_auto_fix_duplicate_queries: bool = Field(
        default=True,
        title="🔧 Автокоррекция дубликатов",
        description="Автоматически модифицировать запросы с низким novelty",
    )
    
    dr_early_stop_confidence: float = Field(
        default=0.80,
        ge=0.5,
        le=0.95,
        title="🎯 Early stop confidence",
        description="Минимальный confidence для досрочного завершения задачи (0.5-0.95)",
    )

    # ═══════════════════════════════════════════════════════════
    # 🤖 LLM МОДЕЛИ
    # ═══════════════════════════════════════════════════════════
    
    local_llm: Literal["OpenRouter"] = Field(
        default="OpenRouter",
        title="🤖 Модель LLM",
        description="Выберите модель для исследования",
    )
    
    llm_provider: Literal["custom"] = Field(
        default="custom",
        title="Провайдер LLM",
        description="Провайдер: custom для внутренних моделей",
    )
    
    use_tool_calling: bool = Field(
        default=True,
        title="Tool Calling",
        description="Использовать tool calling для вызова инструментов",
    )
    
    strip_thinking_tokens: bool = Field(
        default=True,
        title="Убирать <think>",
        description="Удалять теги <think> из ответов",
    )

    # ═══════════════════════════════════════════════════════════
    # 🔗 ENDPOINTS
    # ═══════════════════════════════════════════════════════════
    
    lmstudio_base_url: str = Field(
        default="https://aiar01.finam.ru/api/chat/v1",
        title="KodaChat URL",
        description="URL для KodaChat API",
    )
    
    finam_minimax_base_url: str = Field(
        default="http://10.128.192.190:9660/v1",
        title="FinamMiniMax URL",
        description="URL для FinamMiniMax API",
    )
    
    finam_minimax_api_key: str = Field(
        default="fnm-chat-a18fb8f8-de4d-4013-86ee-a998a8d4fa93",
        title="FinamMiniMax API Key",
        description="API ключ для FinamMiniMax",
    )
    
    # ═══════════════════════════════════════════════════════════
    # 🌐 OPENROUTER / LITELLM
    # ═══════════════════════════════════════════════════════════
    
    openrouter_base_url: str = Field(
        default="https://litellm.finam.ru/v1",
        title="LiteLLM Proxy URL",
        description="URL для LiteLLM прокси (OpenRouter, Anthropic, etc.)",
    )
    
    openrouter_api_key: str = Field(
        default="",
        title="LiteLLM API Key",
        description="API ключ для LiteLLM прокси",
    )
    
    openrouter_model: str = Field(
        default="openrouter/z-ai/glm-4.6",
        title="OpenRouter Model",
        description="Название модели в LiteLLM (например: openrouter/anthropic/claude-3.5-sonnet)",
    )

    # ═══════════════════════════════════════════════════════════
    # 🔧 ИНСТРУМЕНТЫ
    # ═══════════════════════════════════════════════════════════
    
    allowed_tools: List[Literal["HFLocalSearchTool", "HFLocalBM25SearchTool"]] = Field(
        default=["HFLocalSearchTool"],
        title="🔧 Разрешённые инструменты",
        description="Выберите инструменты для поиска",
    )
    
    dr_parallel_tool_execution: bool = Field(
        default=True,
        title="⚡ Параллельные tools",
        description="Выполнять несколько tool вызовов параллельно для ускорения",
    )

    # ═══════════════════════════════════════════════════════════
    # 📝 КОНТЕКСТ И EVIDENCE
    # ═══════════════════════════════════════════════════════════
    dr_max_doc_snippet_chars: int = Field(
        default=4000,
        ge=500,
        le=12000,
        title="Максимум символов на snippet",
        description="Если snippet_text длиннее — документ отбрасывается",
    )

    dr_max_facts_per_storage_entry: int = Field(
        default=8,
        ge=1,
        le=20,
        title="Максимум facts на итерацию",
        description="Сколько фактов сохранять в structured storage за один search step",
    )

    dr_max_key_points_per_storage_entry: int = Field(
        default=6,
        ge=1,
        le=20,
        title="Максимум key points на итерацию",
        description="Сколько key points сохранять в structured storage за один search step",
    )

    dr_max_storage_entries_for_context: int = Field(
        default=20,
        ge=5,
        le=100,
        title="Максимум storage entries в final context",
        description="Сколько записей из storage брать в compiled context",
    )
    
    dr_max_prev_evidence: int = Field(
        default=5,
        ge=0,
        le=20,
        title="Предыдущие evidence",
        description="Количество предыдущих результатов в контексте",
    )
    
    dr_max_prev_evidence_chars: int = Field(
        default=8000,
        ge=1000,
        le=20000,
        title="Символов на evidence",
        description="Макс символов на одно evidence",
    )
    
    dr_max_summary_chars: int = Field(
        default=15000,
        ge=1000,
        le=50000,
        title="Символов summary",
        description="Макс символов для промежуточных summary",
    )
    
    dr_max_compiled_context_chars: int = Field(
        default=120000,
        ge=10000,
        le=200000,
        title="Итоговый контекст",
        description="Макс символов для финального контекста",
    )
    
    # ═══════════════════════════════════════════════════════════
    # ⚙️ ПОВЕДЕНИЕ
    # ═══════════════════════════════════════════════════════════
    
    dr_tool_followup_invoke: bool = Field(
        default=True,
        title="Повторный вызов после tools",
        description="Делать дополнительный запрос к LLM после выполнения инструментов",
    )
    
    dr_answer_refinement_iterations: int = Field(
        default=1,
        ge=0,
        le=3,
        title="Итераций улучшения ответа",
        description="Количество раз улучшить финальный ответ (0-3)",
    )

    # ═══════════════════════════════════════════════════════════
    # 📊 ЛОГИРОВАНИЕ
    # ═══════════════════════════════════════════════════════════
    
    dr_log_enable: bool = Field(
        default=True,
        title="Включить логи",
        description="Сохранять логи в JSONL файл",
    )
    
    dr_log_base_dir: str = Field(
        default="./data",
        title="Базовая директория логов",
        description="Логи сохраняются в ./data/YYYY-MM-DD/run_<id>.jsonl",
    )
    
    dr_log_include_messages: bool = Field(
        default=True,
        title="Логировать сообщения",
        description="Включать полные сообщения в логи",
    )

    dr_checkpoint_db_path: str = Field(
        default="./data/checkpoints.db",
        title="Путь к БД checkpoints",
        description="SQLite БД для сохранения состояния графа",
    )
    
    # ═══════════════════════════════════════════════════════════
    #  КОНСТРУКТОР ИЗ RUNNABLE CONFIG
    # ═══════════════════════════════════════════════════════════
    
    @classmethod
    def from_runnable_config(cls, config: Optional[RunnableConfig] = None) -> "Configuration":
        """
        Создаёт Configuration из RunnableConfig.
        UI параметры имеют приоритет над ENV переменными.
        """
        configurable = config.get("configurable", {}) if config else {}

        values: dict[str, Any] = {}

        for name in cls.model_fields.keys():
            if name in configurable:
                values[name] = configurable[name]
            else:
                env_val = os.environ.get(name.upper())
                if env_val is not None:
                    values[name] = env_val

        # allowed_tools из строки
        if "allowed_tools" in values and isinstance(values["allowed_tools"], str):
            values["allowed_tools"] = [t.strip() for t in values["allowed_tools"].split(",") if t.strip()]

        return cls(**values)
