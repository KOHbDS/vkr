# prompts/helpers.py

"""
Вспомогательные функции для промптов.
"""

from datetime import datetime


def get_current_date() -> str:
    """Возвращает текущую дату в удобочитаемом формате."""
    return datetime.now().strftime("%d.%m.%Y")


def get_min_queries_for_intent(intent: str) -> int:
    """Минимальное количество запросов для каждого типа задачи."""
    return {
        "definition": 1,
        "implementation": 2,
        "architecture": 2,
        "how-to": 2,
        "troubleshooting": 2,
    }.get(intent, 2)


def get_min_summary_chars_for_intent(intent: str) -> int:
    """Минимальная длина резюме для каждого типа задачи."""
    return {
        "definition": 800,
        "implementation": 2000,
        "architecture": 1500,
        "how-to": 1200,
        "troubleshooting": 1000,
    }.get(intent, 1000)


def get_intent_specific_requirements(intent: str) -> str:
    """Возвращает специфичные требования для каждого intent."""
    requirements = {
        "definition": """
   ✅ Определение термина
   ✅ Минимум 2 типа/варианта
   ✅ Пример использования
   ✅ Контекст применения в ФИНАМ
""",
        "implementation": """
   ✅ Конкретные файлы/классы/функции
   ✅ Примеры кода (минимум 1 фрагмент)
   ✅ Зависимости/импорты/API
   ✅ Конфигурация/параметры
""",
        "architecture": """
   ✅ Список компонентов (3+)
   ✅ Связи между компонентами
   ✅ Описание потока данных
   ✅ Диаграмма или текстовое описание структуры
""",
        "how-to": """
   ✅ Пошаговые инструкции (3+ шага)
   ✅ Параметры конфигурации
   ✅ Примеры команд/запросов
   ✅ Возможные проблемы и решения
""",
        "troubleshooting": """
   ✅ Список ошибок (2+)
   ✅ Причины каждой ошибки
   ✅ Конкретные способы решения
   ✅ Логи/примеры ошибок
""",
    }
    return requirements.get(intent, "   ✅ Полнота и конкретика ответа")


# ═══════════════════════════════════════════════════════════════════════════
# ОПИСАНИЕ ИНСТРУМЕНТОВ
# ═══════════════════════════════════════════════════════════════════════════

TOOL_DESCRIPTIONS = {
    "HFLocalSearchTool": (
        "Semantic kNN search по локальной базе кода через Elasticsearch. "
        "Аргументы: query (str). "
        "Всегда возвращает top-2 документа в JSONL. "
        "Поля: _score, file_extension, file_path, project_name, repo_path, snippet_text."
    ),
    "HFLocalBM25SearchTool": (
        "BM25 search по локальной базе кода через Elasticsearch. "
        "Аргументы: query (str). "
        "Всегда возвращает top-2 документа в JSONL. "
        "Поля: _score, file_extension, file_path, project_name, repo_path, snippet_text."
    ),
}


def render_allowed_tools_block(allowed_tool_names: list[str]) -> str:
    """Рендерит описание доступных инструментов."""
    names = [n for n in (allowed_tool_names or []) if n in TOOL_DESCRIPTIONS]
    if not names:
        return "Доступные инструменты:\n- (ни один не сконфигурирован)"

    lines = [f"- {n}: {TOOL_DESCRIPTIONS[n]}" for n in names]
    return "Доступные инструменты:\n" + "\n".join(lines)
