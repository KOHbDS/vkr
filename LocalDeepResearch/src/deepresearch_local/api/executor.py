# api/executor.py

"""
Background executor для запуска графов в отдельных потоках.
Поддерживает параллельное выполнение множественных задач.
"""

import threading
import time
from datetime import datetime
from typing import Dict, Any
from concurrent.futures import ThreadPoolExecutor, Future

from ..graphs import get_graph
from ..tracing import setup_phoenix
from .storage import get_storage


# ═══════════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ EXECUTOR
# ═══════════════════════════════════════════════════════════════════════════

MAX_WORKERS = 10  # Максимум параллельных задач


# ═══════════════════════════════════════════════════════════════════════════
# ГЛОБАЛЬНЫЙ THREAD POOL
# ═══════════════════════════════════════════════════════════════════════════

_executor = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="research_")
_active_futures: Dict[str, Future] = {}
_futures_lock = threading.Lock()


# ═══════════════════════════════════════════════════════════════════════════
# HELPER: Форматирование лога
# ═══════════════════════════════════════════════════════════════════════════

def _format_log_entry(node_name: str, node_data: Dict[str, Any], prev_task_id: int) -> str:
    """Форматирование событий графа в лог."""
    
    if node_name == "research_plan":
        plan = node_data.get("research_plan", {})
        tasks = plan.get("subquestions", [])
        return f"📋 Составлен План: {len(tasks)} задач"

    elif node_name == "init_simple_plan":
        return "📋 Инициализация простого плана"

    elif node_name == "select_next_task":
        current_task_id = node_data.get("current_task_id")
        if current_task_id != prev_task_id:
            return f"🎯 Задача #{current_task_id}"
        return None

    elif node_name == "generate_query":
        query = node_data.get("search_query", "")
        if not query or query in ["TASK_COMPLETE", "CONTINUE"]:
            return None
        return f"    🔍 Запрос: {query}"

    elif node_name == "code_research":
        results = node_data.get("web_research_results", [])
        raw = results[-1] if results else ""
        count = len([line for line in raw.splitlines() if line.strip()])
        return f"        Найдено результатов: {count}"

    elif node_name == "summarize_sources":
        entries = node_data.get("research_storage", [])
        facts_count = len(entries[-1].get("facts", [])) if entries else 0
        return f"        Извлечено фактов: {facts_count}"


    elif node_name == "reflect_on_summary":
        confidence = node_data.get("reflection_confidence", 0)
        return f"        💭 Анализ: confidence {confidence:.2f}"

    elif node_name == "update_and_store_task":
        return "    ✅ Задача завершена"

    elif node_name == "synthesize_final_answer":
        return "🎨 Синтез финального ответа"

    elif node_name == "critique_answer":
        return "🔎 Критика ответа"

    elif node_name == "improve_answer":
        return "✨ Улучшение ответа"

    return f"⚙️ {node_name}"


# ═══════════════════════════════════════════════════════════════════════════
# CORE: Функция выполнения графа
# ═══════════════════════════════════════════════════════════════════════════

# api/executor.py (строки ~130-140)

def _run_graph(task_id: str, question: str, params: Dict[str, Any]) -> None:
    """
    Выполнить граф в background потоке.
    """
    storage = get_storage()
    
    try:
        # Обновляем статус на running
        storage.update_task(
            task_id,
            status="running",
            started_at=datetime.utcnow()
        )
        
        # Получаем граф
        graph_name = params.get("graph", "graph_simple")
        graph = get_graph(graph_name)
        
        # Формируем thread_id
        thread_id = f"api_{task_id}"
        storage.update_task(task_id, thread_id=thread_id)
        
        # 🔥 УБИРАЕМ setup_phoenix() ОТСЮДА!
        # Phoenix уже инициализирован при старте API
        # phoenix_url определяется только для trace_id extraction
        from ..tracing import get_phoenix_url
        phoenix_url = get_phoenix_url() if params.get("enable_phoenix") else None
        
        # Формируем инструменты
        tools = params.get("tools", [])
        
        # Формируем конфигурацию
        runnable_config = {
            "configurable": {
                "thread_id": thread_id,
                "local_llm": params["model"],
                "allowed_tools": tools,
                "dr_max_queries_per_task": params["max_queries_per_task"],
                "dr_max_iterations_per_task": params["max_iterations_per_task"],
            }
        }
        
        # Добавляем OpenRouter параметры если нужно
        if params["model"] == "OpenRouter":
            if params.get("openrouter_model"):
                runnable_config["configurable"]["openrouter_model"] = params["openrouter_model"]
            if params.get("openrouter_api_key"):
                runnable_config["configurable"]["openrouter_api_key"] = params["openrouter_api_key"]
        
        # Счетчики
        node_count = 0
        current_task_id = None
        prev_task_id = None
        
        # Запускаем граф со streaming
        for event in graph.stream(
            {"research_topic": question},
            config=runnable_config,
            stream_mode="updates"
        ):
            for node_name, node_data in event.items():
                node_count += 1
                timestamp = datetime.utcnow().strftime('%H:%M:%S')
                
                # Отслеживание текущей задачи
                if node_name == "select_next_task":
                    current_task_id = node_data.get("current_task_id")
                
                # Форматируем лог
                log_entry = _format_log_entry(node_name, node_data, prev_task_id)
                
                if log_entry:
                    full_log_entry = f"[{timestamp}] {log_entry}"
                    storage.append_log(task_id, full_log_entry)
                
                # Обновляем prev_task_id
                if node_name == "select_next_task":
                    prev_task_id = current_task_id
                
                # Добавляем в траекторию
                storage.append_trajectory(task_id, node_name)
                
                # Обновляем прогресс
                storage.update_task(
                    task_id,
                    current_node=node_name,
                    progress=min(node_count / 30, 0.95),
                    total_iterations=node_count
                )
        
        # Получаем финальное состояние
        final_state = graph.get_state(runnable_config)
        final_answer = (
            final_state.values.get("final_answer") or 
            final_state.values.get("initial_answer") or 
            "Ответ не получен"
        )
        
        task_results = final_state.values.get("task_results", {})
        
        # Пытаемся получить trace_id из Phoenix (если включен)
        trace_id = None
        if phoenix_url:
            # TODO: Реализовать получение trace_id из Phoenix API
            # trace_id = fetch_trace_id_from_phoenix(phoenix_url, project_id, thread_id)
            pass
        research_storage = final_state.values.get("research_storage", [])
        # Обновляем задачу как завершенную
        storage.update_task(
            task_id,
            status="completed",
            progress=1.0,
            completed_at=datetime.utcnow(),
            final_answer=final_answer,
            task_results=task_results,
            trace_id=trace_id,
            research_storage=research_storage,
        )
        
    except Exception as e:
        # Логируем ошибку
        error_msg = f"❌ Ошибка выполнения: {str(e)}"
        storage.append_log(task_id, error_msg)
        
        storage.update_task(
            task_id,
            status="failed",
            error=str(e),
            completed_at=datetime.utcnow(),
            research_storage=research_storage,
        )
    
    finally:
        # Удаляем из активных futures
        with _futures_lock:
            if task_id in _active_futures:
                del _active_futures[task_id]


# ═══════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════

def submit_task(task_id: str, question: str, params: Dict[str, Any]) -> None:
    """
    Запустить задачу в background.
    
    Args:
        task_id: Уникальный ID задачи
        question: Вопрос для исследования
        params: Параметры выполнения
    """
    future = _executor.submit(_run_graph, task_id, question, params)
    
    with _futures_lock:
        _active_futures[task_id] = future


def cancel_task(task_id: str) -> bool:
    """
    Отменить выполнение задачи.
    
    Args:
        task_id: ID задачи
    
    Returns:
        bool: True если задача была отменена
    """
    with _futures_lock:
        if task_id in _active_futures:
            future = _active_futures[task_id]
            cancelled = future.cancel()
            
            if cancelled:
                storage = get_storage()
                storage.update_task(
                    task_id,
                    status="failed",
                    error="Cancelled by user",
                    completed_at=datetime.utcnow()
                )
            
            return cancelled
    
    return False


def get_active_tasks_count() -> int:
    """Получить количество активных задач."""
    with _futures_lock:
        return len(_active_futures)


def shutdown(wait: bool = True) -> None:
    """
    Остановить executor.
    
    Args:
        wait: Ждать завершения активных задач
    """
    _executor.shutdown(wait=wait)
